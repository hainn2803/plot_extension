"""Count true AP / color shortcut / neither using existing MCQA AP handles."""
import argparse
import csv
from pathlib import Path
import re
import unicodedata

import torch

import mcqa_eval_completed_standard as eval_module
from mcqa_load_randomized_ap_at_c import load_generated_dataset
from mcqa_neural_net import load_gemma_model
from mcqa_gradual_das import answer_label_ids, output_label_ids
from mcqa_train_grid_gradual_das import collect_states, run_das_intervention_generic, load_ckpt


def normalize_color(text):
    return str(text).strip().casefold()


def shortcut_targets(pair):
    base_labels = pair['base_choices']['label']
    source_colors = []
    for color in pair['source_choices']['text']:
        source_colors.append(normalize_color(color))
    base_color = normalize_color(pair['base_color'])
    true_target = base_labels[int(pair['source_AP'])]
    if source_colors.count(base_color) != 1:
        raise ValueError(f'Base color not unique in source options: {pair}')
    shortcut_ap = source_colors.index(base_color)
    shortcut_target = base_labels[shortcut_ap]
    assert true_target == pair['Y_after_AP_intervene']
    return true_target, shortcut_target


def prediction_letter(tokenizer, prediction, output_space):
    if output_space == 'az':
        return chr(ord('A') + int(prediction))
    return unicodedata.normalize('NFKC', tokenizer.decode([int(prediction)])).strip().upper()


def count_predictions(pairs, predictions):
    counts = {'true_ap': 0, 'shortcut': 0, 'neither': 0,
              'agreement': 0, 'all_correct': 0}
    rows = []
    for pair, prediction in zip(pairs, predictions):
        assert pair['base_AP'] != pair['source_AP']
        true_target, shortcut_target = shortcut_targets(pair)
        counts['all_correct'] += int(prediction == true_target)
        if true_target == shortcut_target:
            category = 'agreement'
        elif prediction == true_target:
            category = 'true_ap'
        elif prediction == shortcut_target:
            category = 'shortcut'
        else:
            category = 'neither'
        counts[category] += 1
        rows.append({'pair_type': pair['pair_type'], 'base_prompt': pair['base_prompt'],
                     'source_prompt': pair['source_prompt'], 'base_AP': pair['base_AP'],
                     'source_AP': pair['source_AP'], 'base_color': pair['base_color'],
                     'source_color': pair['source_color'], 'true_target': true_target,
                     'shortcut_target': shortcut_target, 'prediction': prediction,
                     'category': category})
    assert len(pairs) == len(predictions)
    return counts, rows


def discover_handles(root, method, ap_layers, at_layers):
    root = Path(root) / 'trained_handles'
    found = []
    for path in sorted(root.glob('*/das_ap.pt')):
        if method == 'SDAS':
            match = re.fullmatch(r'AP_L(\d+)', path.parent.name)
            if match is None:
                continue
            at_layer = None
            ap_layer = int(match.group(1))
        else:
            match = re.fullmatch(r'AT_L(\d+)__AP_L(\d+)', path.parent.name)
            if match is None:
                continue
            at_layer = int(match.group(1))
            ap_layer = int(match.group(2))
            if at_layers is not None and at_layer not in at_layers:
                continue
        if ap_layers is None or ap_layer in ap_layers:
            found.append((ap_layer, at_layer, path))
    if not found:
        raise FileNotFoundError(f'No matching {method} AP checkpoints under {root}')
    return sorted(found)


def save_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sdas-root', default=None)
    parser.add_argument('--gdas-root', default=None, help='Path to one GDAS method/seed directory')
    parser.add_argument('--data-path', default='randomized_copycolors_include_ap_at_no_distractor')
    parser.add_argument('--ap-layers', nargs='+', type=int, default=None)
    parser.add_argument('--at-layers', nargs='+', type=int, default=None)
    parser.add_argument('--pair-types', nargs='+', default=['AP_only', 'C_AP_AT'],
                        choices=['AP_only', 'AP_AT', 'C_AP_AT'])
    parser.add_argument('--eval-size', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-space', choices=['full', 'az'], default='full')
    parser.add_argument('--output-dir', default='results_ap_shortcut')
    args = parser.parse_args()
    if args.sdas_root is None and args.gdas_root is None:
        parser.error('Provide --sdas-root and/or --gdas-root')

    jobs = []
    for method, root in [('SDAS', args.sdas_root), ('GDAS', args.gdas_root)]:
        if root is None:
            continue
        for ap_layer, at_layer, path in discover_handles(root, method, args.ap_layers, args.at_layers):
            jobs.append((method, ap_layer, at_layer, path))

    model, tokenizer = load_gemma_model()
    device = next(model.parameters()).device
    dataset = load_generated_dataset(args.data_path)
    # Use the existing MCQA evaluator's selection, quotas, clean filter and seeds.
    eval_module.EVAL_CHANGING_ONLY = True
    bank = eval_module.build_eval_bank(
        model, tokenizer, dataset['test'], 'AP', args.pair_types,
        args.eval_size, args.batch_size, args.seed,
    )
    label_ids = answer_label_ids(tokenizer)
    output_ids = output_label_ids(label_ids, args.output_space)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for method, ap_layer, at_layer, path in jobs:
        Q, layer, positions = load_ckpt(path, device)
        assert layer == ap_layer
        assert isinstance(positions, list) and len(positions) == 4, positions
        source_states = collect_states(
            model, bank['source_input_ids'], bank['source_attention_mask'],
            bank['source_position_by_id'], layer, positions, args.batch_size,
        )
        logits = run_das_intervention_generic(
            model, bank, source_states, Q, layer, output_ids, positions,
            args.batch_size, require_grad=False,
        )
        predictions = []
        for token in logits.argmax(dim=-1):
            predictions.append(prediction_letter(tokenizer, token, args.output_space))
        counts, rows = count_predictions(bank['pairs'], predictions)
        total = len(rows)
        n_disagree = counts['true_ap'] + counts['shortcut'] + counts['neither']
        row = {'method': method, 'seed': args.seed, 'ap_layer': layer,
               'at_layer': at_layer, 'true_ap': counts['true_ap'],
               'shortcut': counts['shortcut'], 'neither': counts['neither'],
               'n_disagree': n_disagree, 'n_agree': counts['agreement'],
               'n_total': total, 'sensitive_iia': counts['all_correct'] / total,
               'checkpoint': str(path)}
        summary.append(row)
        print(row, flush=True)
        name = f'{method}_AP_L{layer}'
        if at_layer is not None:
            name += f'_AT_L{at_layer}'
        save_csv(output_dir / f'{name}_predictions.csv', rows)
        save_csv(output_dir / 'summary.csv', summary)
        del logits, Q, source_states


if __name__ == '__main__':
    main()
