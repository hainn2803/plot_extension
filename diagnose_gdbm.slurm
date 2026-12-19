#!/bin/bash -l
#SBATCH --job-name=gdbm_diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Run from plot_extension on gradual-das-mcqa. Only the Slurm logs are written.
# sbatch diagnose_gdbm.slurm --seed 0 --c 0 --ap 6 --at 23
set -eo pipefail
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate "${MCQA_ENV:-$HOME/workspace/condaenv/MCQA}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
exec python -u - "$@" <<'PY'
"""Read-only check of native GDBM-O. Gradients are recomputed, not historical logs."""
import argparse
import math
from pathlib import Path
import torch
import torch.nn.functional as F
import mcqa_gdbm as g
from mcqa_dbm import collect_source_states, slice_mask_bank
from mcqa_eval_all_settings import get_handle
from mcqa_gdbm_training import _predictions, _targets
from mcqa_gradual_das import answer_label_ids, output_targets, output_iia, set_seed
from mcqa_mask_training import POSITIONS, controlled_banks
from mcqa_train_gradual_efficient_v2 import handle_path, readout_file, file_sha256

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--coef', type=int, choices=(1, 2), nargs='+', help='Default: all available runs')
p.add_argument('--c', type=int, default=0)
p.add_argument('--ap', type=int, default=6)
p.add_argument('--at', type=int, default=23)
p.add_argument('--device', default='cuda')
p.add_argument('--baseline-root', default='results_mcqa_masks')
p.add_argument('--data-path', default='randomized_copycolors_include_ap_at_no_distractor')
opt = p.parse_args()
layers = dict(AT=opt.at, AP=opt.ap, C=opt.c)
triple = (opt.at, opt.ap, opt.c)
if not 0 <= opt.c < opt.ap < opt.at:
    p.error('Expected C < AP < AT')
args = g.parse_args(['--variant', 'gdbm_o', '--seed', str(opt.seed), '--device', opt.device,
                     '--baseline-root', opt.baseline_root, '--data-path', opt.data_path])
ref = g.preflight(args, [triple])
runs = []
for k in dict.fromkeys(opt.coef or [1, 2]):
    variant = g.parse_args(['--variant', 'gdbm_o', '--coef', str(k)])
    root = variant.result_root / 'native' / f'gdbm_o_seed_{opt.seed}'
    cpath = handle_path(root, 'C', *triple)
    if not cpath.is_file() and not opt.coef:
        print(f'[skip] coefficient {k}: {cpath} not available')
        continue
    if not cpath.is_file():
        raise FileNotFoundError(cpath)
    manifest = g.pipe.read_json(root / 'run_manifest.json')
    if (manifest['method'] != 'gdbm_o' or list(triple) not in manifest['grid']
            or manifest['loss_weights']['C'] != {'AP': [k, k]}):
        raise ValueError(f'Unexpected GDBM-O configuration in {root}')
    runs.append((k, root, cpath, manifest))
if not runs:
    raise SystemExit('No GDBM-O C checkpoint yet. Check the seed, layers and working directory.')

model, tokenizer = g.pipe.load_model(args)
model.eval().requires_grad_(False)
device = next(model.parameters()).device
set_seed(opt.seed)
banks, shared = controlled_banks(model, tokenizer, args, opt.seed)
actual = g.pipe.manifest_for(model, tokenizer, args, 'dbm', opt.seed, ref['layers'], banks, shared)
for m in [ref] + [r[3] for r in runs]:
    for key in ('seed', 'model', 'tokenizer', 'feature_basis', 'positions', 'output_space',
                'sampled_sha256', 'data', 'batch_size', 'train_size', 'cal_size'):
        if m[key] != actual[key]:
            raise ValueError(f'Manifest mismatch for {key}. Stopping before comparison.')
train, cal, _ = banks['C']
del banks, shared
print(f'[matched] seed={opt.seed} {layers} C_only TRAIN={args.train_size} CAL={args.cal_size}')
train_source = collect_source_states(model, train, opt.c, POSITIONS['C'], args.batch_size)
source = collect_source_states(model, cal, opt.c, POSITIONS['C'], args.batch_size)
weights = {'AP': (1., 1.)}
targets = _targets(cal, 'C', weights)

def load_c(path, method):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    required = dict(variable='C', layer=opt.c, seed=opt.seed, method=method,
                    token_position=POSITIONS['C'], feature_basis='native', output_space='full')
    if any(ck[key] != v for key, v in required.items()) or not torch.equal(
            ck['mask_logits'] > 0, ck['gate']):
        raise ValueError(f'Wrong C mask at {path}')
    return ck

def load_ap(paths, method):
    (q, pos, w, b, _), _ = get_handle(paths, opt.ap, 'AP', device, None, opt.seed, method, 'native')
    if pos != POSITIONS['AP']:
        raise ValueError('AP token positions mismatch')
    return {'AP': (q.detach(), w.detach(), b.detach())}

@torch.no_grad()
def score(name, gate, ap):
    hits = dict.fromkeys(targets, 0)
    for ix in torch.arange(len(source)).split(args.batch_size):
        pred = _predictions(model, slice_mask_bank(cal, ix), source[ix], gate.to(device),
                            'C', layers, ap, weights, None)
        for key, logits in pred.items():
            y = targets[key][ix]
            if key == 'readout_AP':
                hits[key] += int((logits.argmax(-1).cpu() == y.cpu()).sum())
            else:
                hits[key] += round(len(ix) * output_iia(logits, y, tokenizer, 'full'))
        del pred, logits
    row = {key: value/len(source) for key, value in hits.items()}
    print('[CAL]', name, ' '.join(f'{k}={v:.2%}' for k, v in row.items()))
    return row

def validate(result, expected, path):
    for key, value in expected.items():
        if abs(result[key] - value) > 1e-6:
            raise ValueError(f'CAL mismatch at {path} for {key}: saved={value}, scored={result[key]}')

def gradient_check(tag, theta, temp, ap, k, n):
    # Use the same first TRAIN minibatch for both snapshots. No optimizer or parameter updates.
    ix = torch.randperm(len(train['base_input_ids']),
                        generator=torch.Generator().manual_seed(opt.seed + 1))[:n]
    mini = slice_mask_bank(train, ix)
    src = train_source[ix]
    z = theta.detach().clone().to(device).requires_grad_(True)
    gate = torch.sigmoid(z / temp)
    pred = _predictions(model, mini, src, gate, 'C', layers, ap, weights, None)
    y = _targets(train, 'C', weights)
    ids = output_targets(y['iia'][ix], answer_label_ids(tokenizer), 'full', device)
    labels = {'iia': ids, 'replay_AP': ids, 'readout_AP': y['readout_AP'][ix].long().to(device)}
    print(f'[TRAIN {tag}] n={len(ix)} T={temp:.5f} '
          f'gate_in_(0.01,0.99)={((gate>.01)&(gate<.99)).float().mean().item():.2%}')
    grads = {}
    for name, logits in pred.items():
        loss = F.cross_entropy(logits, labels[name])
        if not loss.requires_grad:
            raise RuntimeError(f'{name} is detached')
        grad, = torch.autograd.grad(loss, z, retain_graph=True)
        if not torch.isfinite(grad).all():
            raise FloatingPointError(f'Non-finite gradient in {name}')
        grads[name] = grad * (1 if name == 'iia' else k)
        print(f'  {name} CE={loss.item():.6g} grad_norm={grad.norm().item():.6g} '
              f'weighted_norm={grads[name].norm().item():.6g} '
              f'nonzero={grad.count_nonzero().item()}/{grad.numel()}')
    r = grads['replay_AP']
    for name, grad in [('iia', grads['iia']), ('readout_AP', grads['readout_AP']),
                       ('combined', sum(grads.values()))]:
        denom = r.norm() * grad.norm()
        cosine = f'{(torch.dot(r, grad) / denom).item():+.5f}' if denom > 0 else 'undefined (zero norm)'
        print(f'  cos(replay_AP,{name})={cosine}')
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Unexpected LM gradients')

dbm_c_path = g.pipe.handle_paths(args.dbm_dir, 'C', opt.c)[0]
dbm_c = load_c(dbm_c_path, 'dbm')
dbm_ap = load_ap(g.pipe.handle_paths(args.dbm_dir, 'AP', opt.ap), 'dbm')
baseline = score('C=DBM AP=DBM', dbm_c['gate'], dbm_ap)
validate(baseline, {'iia': dbm_c['cal_iia']}, dbm_c_path)
for k, root, cpath, manifest in runs:
    c = load_c(cpath, 'gdbm_o')
    ap_paths = handle_path(root, 'AP', *triple), readout_file(root, 'AP', *triple)
    if (c['conditioning'] != layers or c['weights'] != {'AP': (k, k)}
            or tuple(c['dependencies']['AP']) != tuple(map(file_sha256, ap_paths))):
        raise ValueError(f'Wrong AP dependency or weights for {cpath}')
    ap = load_ap(ap_paths, 'gdbm_o')
    epoch = c['best_epoch']
    temp = next(h['temperature'] for h in c['history'] if h['epoch'] == epoch)
    theta = c['mask_logits']
    print(f'[GDBM-O] coef={k} best_epoch={epoch} '
          f'C_gate_flips_vs_DBM={(dbm_c["gate"] != c["gate"]).sum().item()}/{theta.numel()}')
    n = manifest['params']['train_batch_size']
    total_steps = manifest['params']['epochs'] * math.ceil(args.train_size / n)
    gradient_check('init', torch.zeros_like(theta), 1-.99/total_steps, ap, k, n)
    gradient_check('best snapshot', theta, temp, ap, k, n)
    result = score('C=GDBM-hard AP=GDBM', c['gate'], ap)
    validate(result, c['cal_metrics'], cpath)
    print(f'[matched] hard replay delta vs DBM={(result["replay_AP"]-baseline["replay_AP"])*100:+.2f} pp')
    score('C=GDBM-soft AP=GDBM', torch.sigmoid(theta/temp), ap)
    score('C=DBM AP=GDBM', dbm_c['gate'], ap)
    score('C=GDBM-hard AP=DBM', c['gate'], dbm_ap)
    del ap
print('[done] No training, evaluation outputs or checkpoints changed.')
PY
