"""Small CPU checks for the full MCQA evaluation path using synthetic banks."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


class Letters:
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(text.strip()) - ord("A")]}

    def decode(self, ids):
        return chr(ord("A") + ids[0])


class Blocks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])

    def forward(self, input_ids, **kwargs):
        x = torch.nn.functional.one_hot(input_ids, 2).float()
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=x)


def tiny_model():
    model = torch.nn.Module()
    model.config = SimpleNamespace(_name_or_path="tiny")
    model.model = Blocks()
    model.lm_head = torch.nn.Linear(2, 26, bias=False)
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[:2].copy_(torch.eye(2))
    return model


def tiny_banks(n, target):
    bank = {"pairs": [{"base_color": "red", "source_color": "red"}] * n}
    for side, value in [("base", 0), ("source", 1)]:
        bank[side + "_input_ids"] = torch.full((n, 5), value)
        bank[side + "_attention_mask"] = torch.ones(n, 5, dtype=torch.long)
        bank[side + "_position_by_id"] = {str(i): torch.full((n,), i) for i in range(5)}
        for field in ("_answer_label_ids", "_answer_pointer_ids"):
            bank[side + field] = torch.full((n,), value)
    bank["intervention_targets"] = {f"{var}_after_{src}_intervene": torch.full((n,), target)
                                    for src in ("AT", "AP", "C") for var in ("AP", "AT", "Y")}
    recipients = {(family, mediator, "different"): (bank, torch.arange(n), torch.zeros(n), torch.zeros(n))
                  for family, mediator in (("C_only", "AP"), ("C_only", "AT"), ("AP_only", "AT"))}
    return {var: bank for var in ("C", "AP", "AT")}, recipients


class TestMaskEvaluation(unittest.TestCase):
    def setUp(self):
        # Import without requiring model credentials, downloads or GPU-only libraries.
        with patch.dict(sys.modules, {
            "mcqa_neural_net": SimpleNamespace(load_gemma_model=None),
            "mcqa_constants": SimpleNamespace(NUM_CHOICES=4),
            "datasets": SimpleNamespace(load_from_disk=None),
        }):
            import mcqa_eval_all_settings as evaluator
            self.ev = evaluator

    def test_different_only_and_legacy(self):
        pair = dict(question="donor", AP_after_C_intervene=1,
                    AT_after_C_intervene="B", AT_after_AP_intervene="B")
        banks = {var: {"pairs": [pair]} for var in ("C", "AP")}
        pool = [dict(question="other", AP=0, AT="A", choices={"label": ["A", "B"]})]
        schedule = self.ev.schedules_for(banks, "controlled", 0, pool, ("different",))
        self.assertEqual(len(schedule), 3)
        self.assertTrue(all(k[-1] == "different" for k in schedule))
        pool.append(dict(question="same", AP=1, AT="B", choices={"label": ["A", "B"]}))
        self.assertEqual(len(self.ev.schedules_for(banks, "controlled", 0, pool)), 6)

    def test_sae_checkpoint_uses_gate_checksum(self):
        gate = torch.tensor([True, False, True])
        digest = hashlib.sha256(gate.numpy().tobytes()).hexdigest()
        handle = SimpleNamespace(shape=(2, 2))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "mcqa_sae": SimpleNamespace(load_sae_handle=lambda info, device: handle)}):
            cp, ro = Path(tmp) / "cp.pt", Path(tmp) / "ro.pt"
            torch.save(dict(variable="AT", layer=2, method="dbm", feature_basis="sae", seed=1,
                            gate=gate, basis=None, basis_sha256=digest, token_position="last_token"), cp)
            readout = dict(W_AT=torch.zeros(26, 2), b_AT=torch.zeros(26), basis_sha256=digest)
            torch.save(readout, ro)
            args = ((cp, ro), 2, "AT", "cpu", None, 1, "dbm", "sae")
            loaded, identity = self.ev.get_handle(*args)
            self.assertIs(loaded[0], handle)
            self.assertEqual(identity, digest)
            torch.save(dict(readout, basis_sha256="wrong"), ro)
            with self.assertRaisesRegex(ValueError, "different mask"):
                self.ev.get_handle(*args)

    def test_full_evaluation_and_resume(self):
        ev = self.ev
        model, tokenizer = tiny_model(), Letters()
        banks, recipients = {}, {}
        for setting, size, target in (("controlled", 1, 1), ("extra", 2, 0), ("invariance", 1, 0)):
            banks[setting], recipients[setting] = tiny_banks(size, target)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ev, "load_generated_dataset", return_value={}), \
                patch.object(ev, "make_banks", return_value=(banks, recipients, "pairs", "schedules")):
            def sae_handle(info, device):
                # Exercise the nonlinear handle interface in every replay/restore path.
                gate = info["gate"]
                return SimpleNamespace(device=device, shape=(len(gate), int(gate.sum())),
                                       project=lambda x: x.relu()[:, gate],
                                       delta=lambda x, y: (y.relu() - x.relu()) * gate)

            sae = patch.dict(sys.modules, {"mcqa_sae": SimpleNamespace(load_sae_handle=sae_handle)})
            sae.start()
            self.addCleanup(sae.stop)
            for seed, (method, basis_name) in enumerate(
                    (("plot", "native"), ("dbm", "pca"), ("dbm", "sae"))):
                args = SimpleNamespace(seed=seed, data_path=tmp, controlled_size=1, extra_size=2,
                                       invariance_size=1, batch_size=2, output_space="full",
                                       feature_basis=basis_name, force=False)
                root = Path(tmp) / f"{method}_seed_{seed}"
                for var, layer, pos, basis in (
                    ("C", 0, "0", torch.eye(2, 1)),
                    ("AP", 1, ["0", "1", "2", "3"], torch.eye(8, 3)),
                    ("AT", 2, "4", torch.eye(2) * (0.5 if method == "plot" else 1.0)),
                ):
                    d = root / "trained_handles" / f"{var}_L{layer}"
                    d.mkdir(parents=True)
                    if var == "C" and basis_name == "pca":
                        basis.zero_()  # empty hard mask with a bias-only readout
                    torch.save(dict(variable=var, layer=layer, method=method, feature_basis=basis_name,
                                    subspace_dim=int((basis.sum(1) > 0).sum()),
                                    gate=basis.sum(1) > 0, seed=seed, token_position=pos,
                                    basis=None if basis_name == "sae" else basis), d / f"das_{var.lower()}.pt")
                    torch.save({f"W_{var}": torch.zeros(2, basis.shape[1]), f"b_{var}": torch.zeros(2),
                                "color_to_class": {"red": 0}}, d / f"{var.lower()}_readout_LogisticRegression.pt")
                ev.evaluate_masks(model, tokenizer, root, method, [(2, 1, 0)], args)
                # A factor 0.5*I patches only a quarter of the AT delta, retaining
                # class A. Replacing it by an orthogonal projection would select B.
                for regime, folder in ev.MASK_FOLDERS.items():
                    result = json.loads((root / folder / "AT_L2__AP_L1__C_L0/metrics.json").read_text())
                    self.assertEqual(result["widths"], {"AT": 2, "AP": 3, "C": 0 if basis_name == "pca" else 1})
                    self.assertEqual(result["method"], method)
                    self.assertTrue((root / folder / "config_summary.csv").exists())
                    for values in result["recipient"].values():
                        self.assertTrue(all(key.endswith("_different") for key in values))
                    if regime == "sensitive":
                        self.assertEqual(result["n_examples_per_variable"], 3)
                        self.assertAlmostEqual(result["metrics"]["AT"]["Y_after_AT"],
                                               2/3 if method == "plot" else 1/3)
                with patch.object(ev, "evaluate_bank", side_effect=AssertionError):
                    ev.evaluate_masks(model, tokenizer, root, method, [(2, 1, 0)], args)
                self.assertTrue(all(not layer._forward_hooks for layer in model.model.layers))
                with self.assertRaisesRegex(ValueError, "C < AP < AT"):
                    ev.evaluate_masks(model, tokenizer, root, method, [(1, 1, 0)], args)
