"""Native Gradual DBM with frozen downstream handles on controlled MCQA pairs."""

import math

import torch
import torch.nn.functional as F

from mcqa_dbm import _check_family, collect_source_states, gate_to_basis, slice_mask_bank
from mcqa_gradual_das import answer_label_ids, output_iia, output_label_ids, output_targets, set_seed
from mcqa_gradual_das_ap_cross_tokens import run_ap_intervention_and_capture_at
from mcqa_gradual_das_c import run_c_intervention_and_capture, run_frozen_mediator
from mcqa_mask_training import POSITIONS


class _NativeGate:
    """Implement swap_delta's handle interface without building a diagonal matrix."""

    def __init__(self, gate):
        self.gate = gate

    def delta(self, base, source):
        return (source - base) * self.gate


def _predictions(model, mini, source, gate, variable, layers, downstream, weights, output_ids):
    """Return direct and enabled auxiliary logits, keeping the path to the soft gate."""
    size = len(source)
    current = _NativeGate(gate)
    if variable == "AP":
        direct, at = run_ap_intervention_and_capture_at(
            model, mini, source, current, layers["AP"], layers["AT"], output_ids,
            POSITIONS["AP"], POSITIONS["AT"], size, True)
        generated = {"AT": at}
    else:
        direct, ap, at = run_c_intervention_and_capture(
            model, mini, source, current, layers["C"], layers["AP"], layers["AT"],
            output_ids, POSITIONS["C"], POSITIONS["AP"], POSITIONS["AT"], size, True)
        generated = {"AP": ap, "AT": at}
    predictions = {"iia": direct}
    for dst, (replay, readout) in weights.items():
        basis, W, b = downstream[dst]
        induced = generated[dst]
        if replay:
            positions = POSITIONS[dst]
            if isinstance(positions, str):
                positions = [positions]
            predictions["replay_" + dst] = run_frozen_mediator(
                model, mini, induced, basis, layers[dst], output_ids, positions, size, True)
        if readout:
            predictions["readout_" + dst] = F.linear(induced.flatten(1) @ basis, W, b)
    return predictions


def _targets(bank, variable, weights):
    targets = bank["intervention_targets"]
    y = targets[f"Y_after_{variable}_intervene"]
    result = {"iia": y}
    for dst, (replay, readout) in weights.items():
        if replay:
            result["replay_" + dst] = y
        if readout:
            result["readout_" + dst] = targets[f"{dst}_after_{variable}_intervene"]
    return result


def train_gdbm(model, tokenizer, train_bank, validation_bank, variable, layers,
               downstream, weights, args):
    """Fit one conditional AP or C mask. Weights map targets to (replay, readout)."""
    if variable not in ("AP", "C"):
        raise ValueError("G-DBM trains AP and C, reusing native AT")
    if not 0 <= layers["AP"] < layers["AT"] or (
            variable == "C" and not 0 <= layers["C"] < layers["AP"]):
        raise ValueError("G-DBM requires C < AP < AT")
    if min(args.epochs, args.train_batch_size, args.batch_size) < 1 or not 0 < args.lr < math.inf:
        raise ValueError("Invalid G-DBM optimizer settings")
    for bank in (train_bank, validation_bank):
        _check_family(bank, variable)
        if not len(bank["base_input_ids"]):
            raise ValueError(f"Empty controlled {variable} bank")

    scale = {"iia": 1.0}
    allowed = {"AT"} if variable == "AP" else {"AP", "AT"}
    if not set(weights) <= allowed or not set(weights) <= set(downstream):
        raise ValueError(f"Invalid or missing downstream dependency for {variable}")
    frozen = {}
    for dst, (replay, readout) in weights.items():
        if not (0 <= replay < math.inf and 0 <= readout < math.inf) or not (replay or readout):
            raise ValueError(f"Invalid enabled weights for {dst}")
        frozen[dst] = tuple(x.detach() for x in downstream[dst])
        if replay:
            scale["replay_" + dst] = replay
        if readout:
            scale["readout_" + dst] = readout

    set_seed(args.seed)
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    position, layer = POSITIONS[variable], layers[variable]
    labels = answer_label_ids(tokenizer)
    output_ids = output_label_ids(labels, args.output_space)
    train_source, cal_source = [
        collect_source_states(model, bank, layer, position, args.batch_size)
        for bank in (train_bank, validation_bank)
    ]
    train_targets = _targets(train_bank, variable, weights)
    cal_targets = _targets(validation_bank, variable, weights)
    y_ids = output_targets(train_targets["iia"], labels, args.output_space, device)
    fit_targets = {
        name: target.to(device=device, dtype=torch.long) if name.startswith("readout_") else y_ids
        for name, target in train_targets.items()
    }

    def predict(bank, source, ix, gate):
        return _predictions(model, slice_mask_bank(bank, ix), source[ix], gate,
                            variable, layers, frozen, weights, output_ids)

    @torch.no_grad()
    def calibrate(hard):
        # Keep the per-batch full-vocabulary logits off the host.
        correct = dict.fromkeys(scale, 0)
        for ix in torch.arange(len(cal_source)).split(args.batch_size):
            preds = predict(validation_bank, cal_source, ix, hard)
            for name, logits in preds.items():
                target = cal_targets[name][ix]
                if name.startswith("readout_"):
                    correct[name] += int((logits.argmax(-1).cpu() == target.cpu()).sum())
                else:
                    correct[name] += round(len(ix) * output_iia(logits, target, tokenizer, args.output_space))
            del preds, logits
        return {name: hits / len(cal_source) for name, hits in correct.items()}

    width = train_source.flatten(1).size(1)
    mask_logits = torch.nn.Parameter(torch.zeros(width, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW([mask_logits], lr=args.lr, weight_decay=0.)
    n = len(train_source)
    total_steps = args.epochs * math.ceil(n / args.train_batch_size)
    step, history, best_score = 0, [], -1.
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed + epoch))
        total_loss = 0.
        for ix in order.split(args.train_batch_size):
            step += 1
            fraction = step / total_steps
            temperature = (1 - fraction) + fraction * .01
            optimizer.zero_grad(set_to_none=True)
            gate = torch.sigmoid(mask_logits / temperature)
            predictions = predict(train_bank, train_source, ix, gate)
            loss = sum(scale[name] * F.cross_entropy(logits, fit_targets[name][ix])
                       for name, logits in predictions.items())
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ix)
            del predictions, loss
        if not math.isfinite(total_loss) or not torch.isfinite(mask_logits).all():
            raise FloatingPointError(f"Nonfinite G-DBM loss or mask at {variable} L{layer} epoch {epoch}")

        hard = mask_logits.detach() > 0
        metrics = calibrate(hard)
        score = min(metrics.values())
        count = int(hard.sum())
        history.append(dict(epoch=epoch, loss=total_loss / n, cal_iia=metrics["iia"],
                            cal_metrics=metrics, cal_score=score, selected_feature_count=count,
                            temperature=temperature))
        formatted = " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
        print(f"[{args.variant} {variable} {layers} epoch {epoch:02d}] loss={total_loss/n:.4f} "
              f"cal_{formatted} score={score:.4f} width={count}", flush=True)
        # Match train_fixed in mcqa_train_gradual_efficient_v2, including ties.
        if score > best_score or (variable == "C" and score == best_score):
            best_score, best_epoch, best_metrics = score, epoch, metrics
            best_logits = mask_logits.detach().cpu().clone()

    gate = best_logits > 0
    return dict(method=args.variant, variable=variable, layer=layer, token_position=position,
                feature_basis="native", seed=args.seed, gate=gate, mask_logits=best_logits,
                basis=gate_to_basis(gate), subspace_dim=int(gate.sum()),
                selected_feature_count=int(gate.sum()), best_epoch=best_epoch, history=history,
                cal_metrics=best_metrics, cal_iia=best_metrics["iia"], cal_score=best_score,
                output_space=args.output_space)
