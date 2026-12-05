"""Full IF metrics on random same-value interchange evaluation for C -> AP -> AT -> Y.
Run from the original MCQA repo (gradual-das-mcqa branch).
Supply one or more local SDAS/GDAS result directories as positional arguments.
No model training or checkpoint writes.
"""
import argparse
import csv
import hashlib
import os
from urllib.parse import urlparse, unquote
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch

from mcqa_load_randomized_ap_at_c import (
    PAIR_FIELDS, load_generated_dataset, predict_correct,
    color_position, option_color_positions, option_label_positions, symbol_position,
)
from mcqa_neural_net import load_gemma_model
from mcqa_train_grid_gradual_das import (
    load_ckpt, load_readout, eval_at, eval_ap, eval_c,
)

VARIABLES = ('C', 'AP', 'AT')
FIELDS = {'C': 'color', 'AP': 'AP', 'AT': 'AT'}


def normalize_color(text):
    return str(text).strip().casefold()


def factual_states(dataset):
    states = {}
    for row in dataset:
        variants = [row]
        for field in PAIR_FIELDS.values():
            variants.append(row[field])
        for sample in variants:
            state = {
                'question': row['question_key'],
                'prompt': sample['prompt'],
                'choices': sample['choices'],
                'color': normalize_color(sample['color']),
                'AP': int(sample['answer_position']),
                'AT': str(sample['answer']),
                'Y': str(sample['answer']),
            }
            prompt = state['prompt']
            if prompt in states:
                old = states[prompt]
                for field in FIELDS.values():
                    assert old[field] == state[field], prompt
            else:
                states[prompt] = state
    return [states[prompt] for prompt in sorted(states)]


def clean_factual_states(model, tokenizer, states, batch_size):
    # The existing factual filter only needs prompt and Y for both sides.
    # Self-pairs here are ONLY for clean filtering, never for intervention.
    checks = []
    for state in states:
        checks.append({'base_prompt': state['prompt'], 'source_prompt': state['prompt'],
                       'base_Y': state['Y'], 'source_Y': state['Y']})
    kept = predict_correct(model, tokenizer, checks, batch_size, {})
    good = {pair['base_prompt'] for pair in kept}
    return [state for state in states if state['prompt'] in good]


def make_pair(base, source, variable):
    pair = {'split': 'test', 'question': base['question'],
            'source_question': source['question'], 'pair_type': f'{variable}_invariance'}
    for side, state in (('base', base), ('source', source)):
        for field in ('prompt', 'choices', 'color', 'AP', 'AT', 'Y'):
            pair[f'{side}_{field}'] = state[field]
    pair['target_Y'] = base['Y']
    assert base[FIELDS[variable]] == source[FIELDS[variable]]
    assert base['prompt'] != source['prompt']
    return pair


def make_invariance_pairs(states, variable, size, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    field = FIELDS[variable]
    for state in states:
        groups[state[field]].append(state)
    bases = [state for state in states if len(groups[state[field]]) > 1]
    capacity = sum(len(group) * (len(group) - 1) for group in groups.values())
    if size > capacity:
        raise ValueError(f'{variable}: requested {size} pairs, only {capacity} possible')
    pairs = []
    seen = set()
    # Uniform base, uniform source conditional on same variable, distinct prompt.
    # No constraints on other variables, question identity, or source Y.
    for _ in range(max(10000, size * 1000)):
        base = rng.choice(bases)
        source = rng.choice(groups[base[field]])
        while base['prompt'] == source['prompt']:
            source = rng.choice(groups[base[field]])
        key = (base['prompt'], source['prompt'])
        if key in seen:
            continue
        seen.add(key)
        pairs.append(make_pair(base, source, variable))
        if len(pairs) == size:
            return pairs
    raise RuntimeError(f'{variable}: sampling exhausted; obtained {len(pairs)}/{size}')


def create_invariance_bank(pairs, tokenizer):
    # Deliberately bypass create_bank(): it computes unrelated C targets and
    # rejects otherwise valid AP/AT pairs when source C is not a base option.
    # Reuse the original token-position functions, including cross-token AP.
    bank = {'pairs': pairs}
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for side in ('base', 'source'):
        prompts = [pair[f'{side}_prompt'] for pair in pairs]
        inputs = tokenizer(prompts, padding=True, return_tensors='pt')
        bank[f'{side}_input_ids'] = inputs['input_ids'].long()
        bank[f'{side}_attention_mask'] = inputs['attention_mask'].long()
        positions = defaultdict(list)
        for pair in pairs:
            prompt = pair[f'{side}_prompt']
            positions['color'].append(color_position(prompt, tokenizer))
            positions['golden_letter'].append(symbol_position(prompt, pair[f'{side}_AT'], tokenizer))
            slot = pair['source_AP']
            label = pair[f'{side}_choices']['label'][slot]
            positions['source_ap_slot_label'].append(symbol_position(prompt, label, tokenizer))
            for i, pos in enumerate(option_label_positions(prompt, tokenizer)):
                positions[f'label_{i}'].append(pos)
            for i, pos in enumerate(option_color_positions(prompt, tokenizer)):
                positions[f'color_{i}'].append(pos)
        positions = {key: torch.tensor(value, dtype=torch.long) for key, value in positions.items()}
        positions['last_token'] = inputs['attention_mask'].sum(1).long() - 1
        bank[f'{side}_position_by_id'] = positions
    # Only targets used by the intervention under evaluation are read by eval_*.
    # For same-value swaps every downstream causal target is the factual base.
    base_ap = torch.tensor([p['base_AP'] for p in pairs], dtype=torch.long)
    base_at = torch.tensor([ord(p['base_AT']) - ord('A') for p in pairs], dtype=torch.long)
    bank['base_answer_label_ids'] = base_at
    bank['source_answer_label_ids'] = torch.tensor([ord(p['source_AT']) - ord('A') for p in pairs])
    bank['base_answer_pointer_ids'] = base_ap
    bank['source_answer_pointer_ids'] = torch.tensor([p['source_AP'] for p in pairs])
    bank['pair_types'] = [p['pair_type'] for p in pairs]
    bank['intervention_targets'] = {
        'C_after_C_intervene': [p['base_color'] for p in pairs],
        'AP_after_C_intervene': base_ap,
        'AT_after_C_intervene': base_at,
        'Y_after_C_intervene': base_at,
        'AP_after_AP_intervene': base_ap,
        'AT_after_AP_intervene': base_at,
        'Y_after_AP_intervene': base_at,
        'AT_after_AT_intervene': base_at,
        'Y_after_AT_intervene': base_at,
    }
    return bank


def local_root(value):
    if value.startswith(('https://', 'http://')):
        parsed = urlparse(value)
        prefix = '/hainn2803/plot_extension/tree/gradual-das-mcqa/'
        if parsed.netloc != 'github.com' or not parsed.path.startswith(prefix):
            raise ValueError('Expected a folder URL on the gradual-das-mcqa branch')
        value = unquote(parsed.path[len(prefix):])
    root = Path(value).expanduser().resolve()
    if not (root / 'trained_handles').is_dir():
        raise FileNotFoundError(f'{root}/trained_handles not found; use the local checkout with checkpoints')
    return root


def infer_method(root):
    trained = root / 'trained_handles'
    if any(trained.glob('AT_L*__AP_L*/das_ap.pt')) or 'gradual' in root.name.lower():
        return 'GDAS'
    if any(trained.glob('AP_L*/das_ap.pt')) or 'standard' in root.name.lower():
        return 'SDAS'
    raise ValueError(f'Cannot infer SDAS/GDAS from {root}')


def save_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    os.replace(temp, path)


def load_pair_sets(model, tokenizer, dataset, args, output):
    states = factual_states(dataset['test'])
    fingerprint = hashlib.sha256(json.dumps(states, sort_keys=True).encode()).hexdigest()
    metadata = {'version': 2, 'pool_sha256': fingerprint, 'seed': args.seed,
                'size': args.eval_size, 'model': str(model.config._name_or_path),
                'tokenizer': str(tokenizer.name_or_path), 'batch_size': args.batch_size}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    folder = output / f'banks_seed{args.seed}_n{args.eval_size}_{digest}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'pairs.json'
    if path.exists():
        payload = json.loads(path.read_text())
        if payload['metadata'] != metadata:
            raise ValueError(f'Pair cache mismatch: {path}')
        sets = payload['pairs']
        print(f'[REUSE BANKS] {path}', flush=True)
    else:
        print(f'[DATA] {len(states)} unique held-out prompts; checking clean predictions', flush=True)
        clean = clean_factual_states(model, tokenizer, states, args.batch_size)
        print(f'[DATA] {len(clean)} clean-correct prompts', flush=True)
        sets = {}
        for index, var in enumerate(VARIABLES):
            sets[var] = make_invariance_pairs(clean, var, args.eval_size, args.seed + 100 * index)
        save_json(path, {'metadata': metadata, 'pairs': sets})
    for var in VARIABLES:
        pairs = sets[var]
        assert len(pairs) == args.eval_size
        keys = set()
        for pair in pairs:
            field = FIELDS[var]
            assert pair[f'base_{field}'] == pair[f'source_{field}']
            assert pair['target_Y'] == pair['base_Y']
            key = (pair['base_prompt'], pair['source_prompt'])
            assert key[0] != key[1] and key not in keys
            keys.add(key)
        with (folder / f'{var}_pairs.jsonl').open('w') as f:
            for pair in pairs:
                f.write(json.dumps(pair) + '\n')
        print(f'[BANK] {var}: {len(pairs)} pairs, Y different = '
              f'{sum(p["base_Y"] != p["source_Y"] for p in pairs)}', flush=True)
    return sets, folder


def discover_configs(root, method, args):
    pattern = re.compile(r'AT_L(\d+)__AP_L(\d+)__C_L(\d+)')
    configs = set()
    profiles = sorted(root.glob('eval_configs*'))
    # Prefer the controlled main experiment when its results are available.
    controlled = root / 'eval_configs_controlled'
    if controlled.is_dir() and any(controlled.glob('*/metrics.json')):
        profiles = [controlled]
    for profile in profiles:
        for path in profile.glob('AT_L*__AP_L*__C_L*/metrics.json'):
            match = pattern.fullmatch(path.parent.name)
            if match:
                configs.add(tuple(map(int, match.groups())))
    if not configs and method == 'GDAS':
        for path in (root / 'trained_handles').glob('AT_L*__AP_L*__C_L*/das_c.pt'):
            match = pattern.fullmatch(path.parent.name)
            if match:
                configs.add(tuple(map(int, match.groups())))
    if not configs and method == 'SDAS':
        for profile in profiles:
            selection = profile / 'selected_layers.json'
            if not selection.is_file():
                continue
            layers = json.loads(selection.read_text())['layers']
            for at in layers['AT']:
                for ap in layers['AP']:
                    for c in layers['C']:
                        if c < ap < at:
                            configs.add((at, ap, c))
    if not configs:
        raise ValueError(f'No selected/evaluated configurations in {root}; refusing full sweep')
    result = []
    for at, ap, c in sorted(configs):
        if not 0 <= c < ap < at:
            raise ValueError(f'Invalid layer ordering: {root} {(c, ap, at)}')
        layers = {'C': c, 'AP': ap, 'AT': at}
        if any(getattr(args, f'{var.lower()}_layers') is not None and layers[var] not in getattr(args, f'{var.lower()}_layers') for var in VARIABLES):
            continue
        names = {'AT': f'AT_L{at}', 'AP': f'AP_L{ap}', 'C': f'C_L{c}'}
        if method == 'GDAS':
            names['AP'] = f'AT_L{at}__AP_L{ap}'
            names['C'] = f'AT_L{at}__AP_L{ap}__C_L{c}'
        paths = {}
        for var in VARIABLES:
            folder = root / 'trained_handles' / names[var]
            cp = folder / f'das_{var.lower()}.pt'
            ro = folder / f'{var.lower()}_readout_LogisticRegression.pt'
            for path in (cp, ro):
                if not path.is_file():
                    raise FileNotFoundError(path)
            paths[var] = (cp, ro)
        result.append((method, root, layers, paths))
    if not result:
        raise ValueError(f'No matching configurations in {root}')
    print(f'[PLAN] {root.name}: {len(result)} configurations', flush=True)
    return result


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='*')
    parser.add_argument('--result-dir', '--method-dir', nargs='+', default=[])
    parser.add_argument('--sdas-root', action='append', default=[])
    parser.add_argument('--gdas-root', action='append', default=[])
    parser.add_argument('--data-path', default='randomized_copycolors_include_ap_at_no_distractor')
    parser.add_argument('--c-layers', nargs='+', type=int)
    parser.add_argument('--ap-layers', nargs='+', type=int)
    parser.add_argument('--at-layers', nargs='+', type=int)
    parser.add_argument('--eval-size', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-space', choices=['full', 'az'], default='full')
    parser.add_argument('--output-dir', default='results_invariance_random')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if min(args.eval_size, args.batch_size) < 1:
        parser.error('Sizes must be positive')
    specs = []
    for value in args.roots + args.result_dir:
        root = local_root(value)
        specs.append((infer_method(root), root))
    for method, values in [('SDAS', args.sdas_root), ('GDAS', args.gdas_root)]:
        for value in values:
            specs.append((method, local_root(value)))
    specs = list(dict.fromkeys(specs))
    if not specs:
        parser.error('Provide method folders')
    configs = []
    for method, root in specs:
        configs.extend(discover_configs(root, method, args))
    model, tokenizer = load_gemma_model()
    model.eval()
    device = next(model.parameters()).device
    dataset = load_generated_dataset(args.data_path)
    sets, bank_folder = load_pair_sets(model, tokenizer, dataset, args, Path(args.output_dir))
    banks = {}
    for var in VARIABLES:
        banks[var] = create_invariance_bank(sets[var], tokenizer)
    output = bank_folder / args.output_space / 'if_metrics_v1'
    pairs_hash = hashlib.sha256(json.dumps(sets, sort_keys=True).encode()).hexdigest()
    file_hashes = {}
    at_cache = {}
    ap_cache = {}
    summary = []

    def artifact_hash(path):
        if path not in file_hashes:
            file_hashes[path] = hash_file(path)
        return file_hashes[path]

    def load_handle(var, layers, paths):
        cp, ro = paths[var]
        Q, layer, pos = load_ckpt(cp, device)
        if layer != layers[var]:
            raise ValueError(f'Layer mismatch: {cp}')
        W, b, info = load_readout(ro, var, device)
        return Q, pos, W, b, info

    for index, (method, root, layers, paths) in enumerate(configs, 1):
        c, ap, at = layers['C'], layers['AP'], layers['AT']
        artifacts = {}
        for var in VARIABLES:
            artifacts[var] = [artifact_hash(path) for path in paths[var]]
        signature = {'version': 1, 'layers': layers, 'artifacts': artifacts,
                     'pairs_sha256': pairs_hash, 'output_space': args.output_space,
                     'model': str(model.config._name_or_path), 'batch_size': args.batch_size}
        root_hash = hashlib.sha256(str(root).encode()).hexdigest()[:8]
        method_folder = output / f'{method}_{root.name}_{root_hash}'
        result_path = method_folder / f'AT_L{at}__AP_L{ap}__C_L{c}' / 'metrics.json'
        saved = None
        if result_path.is_file() and not args.force:
            candidate = json.loads(result_path.read_text())
            if candidate.get('signature') == signature:
                saved = candidate
        at_key = (at, *artifacts['AT'])
        ap_key = (ap, *artifacts['AP'], *at_key)
        if saved is None:
            Q_at, pos_at, W_at, b_at, _ = load_handle('AT', layers, paths)
            Q_ap, pos_ap, W_ap, b_ap, _ = load_handle('AP', layers, paths)
            Q_c, pos_c, W_c, b_c, info_c = load_handle('C', layers, paths)
            if not isinstance(pos_ap, list) or len(pos_ap) != 4:
                raise ValueError(f'Expected cross-token AP checkpoint: {paths["AP"][0]}')
            if at_key not in at_cache:
                at_cache[at_key] = eval_at(model, tokenizer, banks['AT'], Q_at, at, pos_at,
                                           W_at, b_at, args.batch_size, args.output_space)
            if ap_key not in ap_cache:
                ap_cache[ap_key] = eval_ap(model, tokenizer, banks['AP'], Q_ap, ap, pos_ap,
                                           W_ap, b_ap, Q_at, at, pos_at, W_at, b_at,
                                           args.batch_size, args.output_space)
            c_metrics = eval_c(model, tokenizer, banks['C'], Q_c, c, pos_c, W_c, b_c,
                               info_c['color_to_class'], Q_ap, ap, pos_ap, W_ap, b_ap,
                               Q_at, at, pos_at, W_at, b_at, args.batch_size, args.output_space)
            saved = {'signature': signature, 'c_layer': c, 'ap_layer': ap, 'at_layer': at,
                     'C_invariance': c_metrics, 'AP_invariance': ap_cache[ap_key],
                     'AT_invariance': at_cache[at_key]}
            result_path.parent.mkdir(parents=True, exist_ok=True)
            save_json(result_path, saved)
            del Q_at, Q_ap, Q_c, W_at, W_ap, W_c, b_at, b_ap, b_c
        else:
            at_cache[at_key] = saved['AT_invariance']
            ap_cache[ap_key] = saved['AP_invariance']
        row = {'method': method, 'run': str(root), 'seed': args.seed,
               'c_layer': c, 'ap_layer': ap, 'at_layer': at}
        for var in VARIABLES:
            for name, value in saved[f'{var}_invariance'].items():
                row[f'{var}_invariance_{name}'] = float(value)
        summary.append(row)
        save_csv(method_folder / 'config_summary.csv', [r for r in summary if r['run'] == str(root)])
        save_csv(output / 'config_summary.csv', summary)
        print(f'[{index}/{len(configs)}] {root.name} C{c} AP{ap} AT{at}: '
              f'C joint={row["C_invariance_Joint_C_AP_AT_Y_after_C"]:.4f}, '
              f'AP joint={row["AP_invariance_Joint_AP_AT_Y_after_AP"]:.4f}, '
              f'AT joint={row["AT_invariance_Joint_AT_Y_after_AT"]:.4f}', flush=True)
    print(f'[SAVED] {output / "config_summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
