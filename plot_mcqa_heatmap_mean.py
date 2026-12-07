import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import argparse

ROOT = Path('.')
SEEDS = [0, 1, 2, 3, 4]
OUTPUT = Path('figures')
VARIABLES = ['C', 'AP', 'AT']
ALPHA = 0.05
CMAP = LinearSegmentedColormap.from_list('paper_blue', ['#f5f8ff', '#1b64a2'])

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def draw_colorbar(fig):
    # Same physical size and position as the Addition figure.
    height = fig.get_figheight()
    cax = fig.add_axes([0.28, 0.216 / height, 0.44, 0.1755 / height])
    n_bins = 20
    for i, value in enumerate(np.linspace(0, 1, n_bins)):
        cax.add_patch(Rectangle((i, 0), 0.72, 1,
                                facecolor=CMAP(value), edgecolor='none'))
    cax.set_xlim(0, n_bins - 0.28)
    cax.set_ylim(0, 1)
    cax.axis('off')
    cax.text(-0.6, 0.5, '0%', ha='right', va='center',
             fontsize=11, color='#666666')
    cax.text(n_bins + 0.2, 0.5, '100%', ha='left', va='center',
             fontsize=11, color='#666666')


def plot_heatmap(scores, layers, promising, output, highlight=False):
    n_vars, n_layers = scores.shape
    # Retain the Addition cell height; add one row for MCQA.
    cell_height = 2.7 * 0.53 / 2
    height = 1.269 + n_vars * cell_height
    fig, ax = plt.subplots(figsize=(16, height))
    fig.subplots_adjust(left=0.055, right=0.98,
                        top=1 - 0.189 / height, bottom=1.08 / height)
    ax.pcolormesh(scores, cmap=CMAP, vmin=0, vmax=1,
                  edgecolors='white', linewidth=0.5)
    ax.set_xlim(0, n_layers)
    ax.set_ylim(n_vars, 0)
    ax.set_xticks(np.arange(n_layers) + 0.5)
    ax.set_xticklabels(layers, fontsize=10)
    ax.set_yticks(np.arange(n_vars) + 0.5)
    ax.set_yticklabels(VARIABLES, fontsize=14, fontweight='bold', rotation=0)
    ax.set_xlabel('Layer', fontsize=12, labelpad=7)
    ax.tick_params(axis='both', length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n_vars):
        for j in range(n_layers):
            value = scores[i, j]
            color = 'white' if value >= 0.65 else '#222222'
            ax.text(j + 0.5, i + 0.5, f'{value * 100:.1f}',
                    ha='center', va='center', fontsize=10, color=color)

    if highlight:
        for i, variable in enumerate(VARIABLES):
            selected = promising[variable]
            if len(selected) == 0:
                continue
            groups = np.split(selected, np.where(np.diff(selected) != 1)[0] + 1)
            for group in groups:
                start, end = group[0], group[-1]
                rect = Rectangle((start + 0.03, i + 0.03),
                                 end - start + 1 - 0.06, 0.94,
                                 fill=False, edgecolor='#C62828',
                                 linewidth=2.0, zorder=10)
                ax.add_patch(rect)

    draw_colorbar(fig)
    name = 'mcqa_sdas_d128_mean_promising_layers' if highlight else 'mcqa_sdas_d128_mean_annotated'
    for extension in ['pdf', 'png']:
        path = output / f'{name}.{extension}'
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.05,
                    facecolor='white')
        print(f'Saved: {path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError('alpha must be between 0 and 1')
    args.output.mkdir(parents=True, exist_ok=True)

    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Duplicate seed IDs')

    matrices = []
    layers = np.arange(26)
    for seed in args.seeds:
        path = args.root / f'results_standard_all_layers_controlled_seed{seed}_no_distractor' / 'summary.csv'
        df = pd.read_csv(path)
        data = df.pivot(index='variable', columns='layer', values='cal_iia')
        data = data.loc[VARIABLES].sort_index(axis=1)
        if not np.array_equal(data.columns.to_numpy(), layers):
            raise ValueError(f'Expected layers 0–25: {path}')
        values = data.to_numpy(dtype=float)
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f'Missing or invalid scores: {path}')
        matrices.append(values)
        print(f'Read seed {seed}: {path}')

    all_scores = np.stack(matrices, axis=0)
    scores = all_scores.mean(axis=0)
    std = all_scores.std(axis=0, ddof=1) if len(matrices) > 1 else np.full_like(scores, np.nan)

    promising = {}
    for i, variable in enumerate(VARIABLES):
        best_iia = scores[i].max()
        threshold = best_iia - args.alpha
        selected = np.flatnonzero(scores[i] >= threshold - 1e-12)
        promising[variable] = selected
        print(f'{variable}: best={best_iia:.4f}, threshold={threshold:.4f}, '
              f'promising={layers[selected].tolist()}')

    rows = []
    for i, variable in enumerate(VARIABLES):
        for j, layer in enumerate(layers):
            rows.append({'variable': variable, 'layer': layer,
                         'n_seeds': len(args.seeds), 'mean_cal_iia': scores[i, j],
                         'std_cal_iia': std[i, j], 'promising': j in promising[variable]})
    pd.DataFrame(rows).to_csv(args.output / 'mcqa_sdas_d128_mean_summary.csv', index=False)

    plot_heatmap(scores, layers, promising, args.output, highlight=False)
    plot_heatmap(scores, layers, promising, args.output, highlight=True)


if __name__ == '__main__':
    main()
