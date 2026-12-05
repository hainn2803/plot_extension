#!/usr/bin/env python3
"""Recipient-different replay on the ORIGINAL MCQA invariance donor banks.
Run from plot_extension. Uses existing invariance and recipient evaluators.
Only evaluates C->AP, C->AT, AP->AT. Never trains or changes handles.
"""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
import mcqa_eval_invariance_random as inv
from mcqa_eval_gradual_completed_recipient import (
    prepare_recipient_banks, eval_induced_recipients,
)

METHODS = ['SDAS', '020202', '202020', '222200', '222222']
VARIABLES = ('C', 'AP', 'AT')
C_LAYERS = [0]
AP_LAYERS = list(range(4, 16))
AT_LAYERS = [23, 24, 25]
SPECS = [('AP_only', 'AP', 'AT', 4102),
         ('C_only', 'C', 'AP', 4202),
         ('C_only', 'C', 'AT', 4302)]
VERSION = 1


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    inv.save_json(path, obj)


def run_name(method, seed):
    if method == 'SDAS':
        return f'results_standard_all_layers_controlled_seed{seed}_no_distractor'
    return f'results_gradual_{method}_selected_layers_controlled_seed{seed}_no_distractor'


def config_name(at, ap, c):
    return f'AT_L{at}__AP_L{ap}__C_L{c}'


def local_result(root, name):
    return root / 'eval_invariance' / name / 'metrics.json'


def central_result(bank_folder, root, name, output_space):
    # Exact original evaluator layout, including absolute path hash.
    method = inv.infer_method(root)
    root_hash = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:8]
    base = bank_folder / output_space / 'if_metrics_v1'
    exact = base / f'{method}_{root.name}_{root_hash}' / name / 'metrics.json'
    if exact.is_file():
        return exact
    candidates = sorted(base.glob(f'{method}_{root.name}_*/{name}/metrics.json'))
    if len(candidates) > 1:
        raise RuntimeError(f'Ambiguous central results: {candidates}')
    return candidates[0] if candidates else None


def build_schedules(sets, seed):
    # Both sides were clean-correct in the original bank. Use source_question
    # for source states, not the donor base question (random invariance pairs
    # can cross questions). The pool and schedule are independent of method.
    by_prompt = {}
    for variable in VARIABLES:
        for pair in sets[variable]:
            for side in ('base', 'source'):
                question = pair['question'] if side == 'base' else pair['source_question']
                state = {
                    'prompt': pair[f'{side}_prompt'],
                    'choices': pair[f'{side}_choices'],
                    'color': pair[f'{side}_color'],
                    'AP': int(pair[f'{side}_AP']),
                    'AT': str(pair[f'{side}_AT']),
                    'question': question,
                }
                previous = by_prompt.get(state['prompt'])
                if previous is not None and previous != state:
                    raise ValueError('Inconsistent factual recipient state')
                by_prompt[state['prompt']] = state
    pool = list(by_prompt.values())
    schedules = {}
    for family, variable, mediator, offset in SPECS:
        rng = random.Random(seed + offset)
        schedule = []
        for donor in sets[variable]:
            # Invariance: upstream swap has same value, so downstream
            # counterfactual mediator target is the FACTUAL BASE value.
            target = donor[f'base_{mediator}']
            target = int(target) if mediator == 'AP' else str(target)
            excluded = {donor['question'], donor['source_question']}
            eligible = []
            for candidate in pool:
                if candidate['question'] in excluded:
                    continue
                if candidate[mediator] == target:
                    continue
                labels = candidate['choices']['label']
                if mediator == 'AP' and not 0 <= target < len(labels):
                    continue
                if mediator == 'AT' and target not in labels:
                    continue
                eligible.append(candidate)
            if not eligible:
                raise RuntimeError(f'No different recipient: {variable}->{mediator}, {target}')
            recipient = rng.choice(eligible)
            assert recipient[mediator] != target
            schedule.append({'recipient': recipient, 'mediator_target': target})
        schedules[(family, mediator, 'different')] = schedule
    return schedules


def get_banks(model, tokenizer, dataset, args, seed, roots):
    # Find existing pair bank; match copied core metrics by pairs_sha256.
    expected = set()
    for root in roots:
        for at, ap, c in itertools.product(AT_LAYERS, AP_LAYERS, C_LAYERS):
            p = local_result(root, config_name(at, ap, c))
            if p.is_file():
                value = read_json(p).get('signature', {})
                if isinstance(value, dict) and value.get('pairs_sha256'):
                    expected.add(value['pairs_sha256'])
    if len(expected) > 1:
        raise RuntimeError(f'Seed {seed}: existing core results use different banks: {expected}')
    candidates = []
    for p in sorted(args.bank_root.glob(f'banks_seed{seed}_n{args.eval_size}_*/pairs.json')):
        obj = read_json(p)
        if obj.get('metadata', {}).get('seed') != seed:
            continue
        if expected and digest(obj['pairs']) not in expected:
            continue
        candidates.append((obj['pairs'], p.parent))
    if candidates:
        hashes = {digest(sets) for sets, _ in candidates}
        if len(hashes) != 1:
            raise RuntimeError(f'Seed {seed}: ambiguous bank folders; use --bank-root with the original bank parent')
        sets, folder = candidates[0]
        print(f'[REUSE BANK] {folder / "pairs.json"}', flush=True)
    else:
        bank_args = SimpleNamespace(seed=seed, eval_size=args.eval_size,
                                    batch_size=args.batch_size)
        sets, folder = inv.load_pair_sets(model, tokenizer, dataset, bank_args, args.bank_root)
    pair_hash = digest(sets)
    if expected and pair_hash not in expected:
        raise RuntimeError(f'Seed {seed}: cannot reproduce original bank; refusing to merge different donor pairs')
    for var in VARIABLES:
        assert len(sets[var]) == args.eval_size
        field = inv.FIELDS[var]
        for pair in sets[var]:
            assert pair[f'base_{field}'] == pair[f'source_{field}']
            assert pair['target_Y'] == pair['base_Y']
            assert pair['base_prompt'] != pair['source_prompt']
    banks = {v: inv.create_invariance_bank(sets[v], tokenizer) for v in VARIABLES}
    schedules = build_schedules(sets, seed)
    serialized = {'.'.join(key): value for key, value in schedules.items()}
    schedule_hash = digest(serialized)
    schedule_path = folder / f'recipient_different_v{VERSION}_schedule.json'
    save_json(schedule_path, {'pairs_sha256': pair_hash, 'schedule_sha256': schedule_hash,
                              'schedules': serialized})
    recipient_banks = prepare_recipient_banks(tokenizer, schedules)
    print(f'[BANK] seed {seed}: {args.eval_size} donors per variable, {len(schedules)} transfer types', flush=True)
    return folder, pair_hash, schedule_hash, banks, recipient_banks


def handles_for(root, at, ap, c):
    names = {'AT': f'AT_L{at}', 'AP': f'AP_L{ap}', 'C': f'C_L{c}'}
    if inv.infer_method(root) == 'GDAS':
        names['AP'] = f'AT_L{at}__AP_L{ap}'
        names['C'] = config_name(at, ap, c)
    paths = {}
    for var in VARIABLES:
        folder = root / 'trained_handles' / names[var]
        cp = folder / f'das_{var.lower()}.pt'
        ro = folder / f'{var.lower()}_readout_LogisticRegression.pt'
        for p in (cp, ro):
            if not p.is_file():
                raise FileNotFoundError(p)
        paths[var] = (cp, ro)
    return paths


def merge_core(root, name, bank_folder, record, pair_hash, artifact_hashes, output_space):
    local = local_result(root, name)
    central = central_result(bank_folder, root, name, output_space)
    sources = [p for p in (local, central) if p is not None and p.is_file()]
    if not sources:
        # Don't create a core metrics.json containing only recipient scores.
        # Cached sidecar is ready to merge when ordinary invariance completes.
        print(f'[PENDING CORE] {local}', flush=True)
        return False
    for source in sources:
        obj = read_json(source)
        sig = obj.get('signature', {})
        if not isinstance(sig, dict) or sig.get('pairs_sha256') != pair_hash:
            raise RuntimeError(f'Core bank mismatch: {source}')
        if sig.get('artifacts') != artifact_hashes:
            raise RuntimeError(f'Core checkpoint mismatch: {source}')
        if sig.get('output_space') != output_space:
            raise RuntimeError(f'Core output-space mismatch: {source}')
        obj['recipient'] = record['recipient']
        # Keep original signature and all core metrics unchanged.
        obj['recipient_version'] = VERSION
        # Full recipient provenance is retained in recipient_different.json.
        save_json(source, obj)
    if not local.is_file():
        save_json(local, obj)
    return True


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--bank-root', type=Path, default=None)
    parser.add_argument('--data-path', default='randomized_copycolors_include_ap_at_no_distractor')
    parser.add_argument('--eval-size', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--output-space', choices=['full', 'az'], default='full')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.bank_root is None:
        args.bank_root = args.root / 'results_invariance_random'
    args.bank_root = args.bank_root.resolve()
    if min(args.eval_size, args.batch_size) < 1:
        parser.error('Sizes must be positive')
    configs = list(itertools.product(AT_LAYERS, AP_LAYERS, C_LAYERS))
    # Preflight every checkpoint before using GPU.
    plan = {}
    for seed in args.seeds:
        plan[seed] = []
        for method in args.methods:
            root = args.root / run_name(method, seed)
            for at, ap, c in configs:
                paths = handles_for(root, at, ap, c)
                plan[seed].append((method, root, at, ap, c, paths))
        print(f'[PLAN] seed {seed}: {len(plan[seed])} configs', flush=True)
    if args.plan_only:
        return

    model, tokenizer = inv.load_gemma_model()
    model.eval()
    device = next(model.parameters()).device
    dataset = inv.load_generated_dataset(args.data_path)
    hashes = {}
    for seed, jobs in plan.items():
        roots = list(dict.fromkeys(job[1] for job in jobs))
        folder, pair_hash, schedule_hash, banks, recipients = get_banks(
            model, tokenizer, dataset, args, seed, roots)
        ap_cache = {}
        merged = 0
        for index, (method, root, at, ap, c, paths) in enumerate(jobs, 1):
            name = config_name(at, ap, c)
            artifacts = {}
            for var in VARIABLES:
                artifacts[var] = []
                for p in paths[var]:
                    if p not in hashes:
                        hashes[p] = inv.hash_file(p)
                    artifacts[var].append(hashes[p])
            metadata = {'version': VERSION, 'seed': seed, 'pairs_sha256': pair_hash,
                        'schedule_sha256': schedule_hash, 'artifacts': artifacts,
                        'layers': {'C': c, 'AP': ap, 'AT': at},
                        'output_space': args.output_space}
            sidecar = root / 'eval_invariance' / name / 'recipient_different.json'
            record = None
            if sidecar.is_file() and not args.force:
                cached = read_json(sidecar)
                if cached.get('metadata') == metadata:
                    record = cached
            if record is None:
                handles = {}
                layers = {'AT': at, 'AP': ap, 'C': c}
                for var in VARIABLES:
                    cp, ro = paths[var]
                    Q, layer, pos = inv.load_ckpt(cp, device)
                    if layer != layers[var]:
                        raise ValueError(f'Wrong checkpoint layer: {cp}')
                    W, b, info = inv.load_readout(ro, var, device)
                    handles[var] = (Q, pos, W, b, info)
                if not isinstance(handles['AP'][1], list) or len(handles['AP'][1]) != 4:
                    raise ValueError('Expected 4 cross-token AP positions')
                ap_key = (at, ap, *artifacts['AP'], *artifacts['AT'])
                recipient, induced_at = eval_induced_recipients(
                    model, tokenizer, banks, recipients, handles, (at, ap, c),
                    args.batch_size, args.output_space, ap_cache.get(ap_key))
                # Only C=0, so avoid retaining many GPU tensors for no reuse.
                if len(C_LAYERS) > 1:
                    ap_cache[ap_key] = induced_at
                record = {'metadata': metadata, 'recipient': recipient}
                save_json(sidecar, record)
                del handles, Q, W, b, induced_at
            else:
                print(f'[REUSE RECIPIENT] {sidecar}', flush=True)
            merged += int(merge_core(root, name, folder, record, pair_hash, artifacts, args.output_space))
            c_metrics = record['recipient']['C_only']
            ap_metrics = record['recipient']['AP_only']
            print(f'[{index}/{len(jobs)}] seed={seed} {method} {name}: '
                  f'C->AP={c_metrics["Y_after_AP_replay_recipient_different"]:.4f} '
                  f'C->AT={c_metrics["Y_after_AT_replay_recipient_different"]:.4f} '
                  f'AP->AT={ap_metrics["Y_after_AT_replay_recipient_different"]:.4f}', flush=True)
        print(f'[DONE] seed {seed}: {len(jobs)} recipient configs, {merged} merged into core metrics.json', flush=True)


if __name__ == '__main__':
    main()
