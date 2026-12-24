#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

DATA_PATH=randomized_copycolors_include_ap_at_no_distractor
ROOT=${ROOT:-results_dim_ablation_shared_banks}
read -r -a SEED_LIST <<< "${SEEDS:-0}"
read -r -a DIM_LIST <<< "${DIMS:-32 64 128 256}"
read -r -a CONFIGS <<< "${GDAS_CONFIGS:-020200 202020 222200 222222}"
# Only AP and C are learned by GDAS. AT comes from the frozen SDAS run.
# Separate new checkpoints and metrics from previously completed AP10 runs.
GDAS_AP_EPOCHS=${GDAS_AP_EPOCHS:-20}
case "$GDAS_AP_EPOCHS" in
    20) GDAS_SUFFIX=_ep20 ;;
    10) GDAS_SUFFIX= ;;
    *) echo "Expected GDAS_AP_EPOCHS=20 or 10" >&2; exit 1 ;;
esac
GDAS_RUNS=("${CONFIGS[@]/%/$GDAS_SUFFIX}")
AT_LAYERS=(23 24 25)
AP_LAYERS=(5 6 7 8 9 10 11 12 13 14 15)
C_LAYERS=(0)

STAGE=${STAGE:-all}
case "$STAGE" in all|train|eval) ;; *) echo "Invalid STAGE=$STAGE" >&2; exit 1;; esac

for FILE in mcqa_train_all_layers_no_eval.py mcqa_train_gradual_efficient_v2.py mcqa_eval_all_settings.py mcqa_eval_selected_layers.py mcqa_eval_gradual_completed_recipient.py mcqa_eval_invariance_random.py; do
    [[ -f "$FILE" ]] || { echo "Missing $FILE" >&2; exit 1; }
done

# Keep controlled training independent of the repo's mixed-training defaults.
# For GDAS, import the corresponding SDAS AT checkpoint/readout, including
# provenance and cache metadata, BEFORE its AT stage decides whether to train.
train_controlled() {
    python3 -u - "$@" <<'PY'
import hashlib
import fcntl
import json
import shutil
import sys
from pathlib import Path
import torch
import mcqa_train_gradual_efficient_v2 as gdas

method, sdas_root, bank_root = sys.argv[1:4]
sys.argv = [method] + sys.argv[4:]
sdas_root = Path(sdas_root).resolve()
bank_root = Path(bank_root).resolve()
bank_root.mkdir(parents=True, exist_ok=True)
pairs = {v: [f"{v}_only"] for v in ("AT", "AP", "C")}

def configure():
    gdas.TRAIN_PAIR_TYPES = {v: list(p) for v, p in pairs.items()}
    gdas.CAL_TEST_PAIR_TYPES = {v: list(p) for v, p in pairs.items()}
    gdas.CHANGING_ONLY_CAL_TEST = True

configure()
gdas.AT_LAYERS = [23, 24, 25]
gdas.AP_LAYERS = list(range(5, 16))
gdas.C_LAYERS = [0]

# Freeze the actual tokenized banks once per seed, not once per method/dim.
import mcqa_load_randomized_ap_at_c as loader
original_make_banks = gdas.make_banks
original_readout_banks = gdas.build_shared_readout_banks
source_hashes = {
    Path(module.__file__).name: gdas.file_sha256(Path(module.__file__))
    for module in (gdas, loader)
}


def bank_metadata(model, tokenizer, data_path, seed, batch_size):
    return {
        "version": 1,
        "dataset": gdas.dataset_stamp(data_path),
        "model": str(model.config._name_or_path),
        "tokenizer": str(tokenizer.name_or_path),
        "seed": seed,
        "batch_size": batch_size,
        "source_sha256": source_hashes,
        "train_pair_types": gdas.TRAIN_PAIR_TYPES,
        "cal_test_pair_types": gdas.CAL_TEST_PAIR_TYPES,
        "changing_only_cal_test": gdas.CHANGING_ONLY_CAL_TEST,
    }


def frozen_bank(name, metadata, build):
    with (bank_root / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return frozen_bank_locked(name, metadata, build)


def frozen_bank_locked(name, metadata, build):
    path = bank_root / f"{name}.pt"
    manifest = bank_root / f"{name}.json"
    if path.exists() or manifest.exists():
        if not path.is_file() or not manifest.is_file():
            raise RuntimeError(f"Incomplete shared bank: {path}. Inspect before restarting.")
        saved = json.loads(manifest.read_text())
        if saved["metadata"] != metadata:
            raise RuntimeError(f"Shared bank settings changed: {manifest}. Use a new ROOT.")
        if gdas.file_sha256(path) != saved["sha256"]:
            raise RuntimeError(f"Shared bank checksum mismatch: {path}")
        print(f"[reuse shared bank] {name}: {saved['sha256']}", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)

    # Do not attach freshly sampled data to checkpoints from an older run.
    if any(bank_root.parent.glob("dim*/**/trained_handles/*/*.pt")):
        raise RuntimeError(f"Missing shared bank {name} but checkpoints already exist. Use a new ROOT.")
    banks = build()
    tmp = path.with_suffix(".tmp")
    torch.save(banks, tmp)
    sha = gdas.file_sha256(tmp)
    tmp.replace(path)
    gdas.write_json_atomic(manifest, {"metadata": metadata, "sha256": sha})
    print(f"[saved shared bank] {name}: {sha}", flush=True)
    return banks


def shared_make_banks(model, tokenizer, data_path, train_size, cal_size,
                      test_size, batch_size, seed, with_test):
    meta = bank_metadata(model, tokenizer, data_path, seed, batch_size)
    meta.update(train_size=train_size, cal_size=cal_size, test_size=test_size)
    banks = frozen_bank("intervention_banks", meta, lambda: original_make_banks(
        model, tokenizer, data_path, train_size, cal_size, test_size,
        batch_size, seed, with_test=True,
    ))
    for var, (train, cal, test) in banks.items():
        for bank, size in ((train, train_size), (cal, cal_size), (test, test_size)):
            if len(bank["pairs"]) != size:
                raise RuntimeError(f"Wrong frozen bank size: {var}")
            if any(p["pair_type"] != f"{var}_only" for p in bank["pairs"]):
                raise RuntimeError(f"Wrong pair type in frozen bank: {var}")
    # Preserve the original GDAS API when no stage-level test is requested.
    if with_test:
        return banks
    return {var: (train, cal, None) for var, (train, cal, test) in banks.items()}


def shared_readout_banks(model, tokenizer, data_path, train_size,
                         val_size, batch_size, seed):
    meta = bank_metadata(model, tokenizer, data_path, seed, batch_size)
    meta.update(train_size=train_size, val_size=val_size)
    return frozen_bank("readout_banks", meta, lambda: original_readout_banks(
        model, tokenizer, data_path, train_size, val_size, batch_size, seed,
    ))


gdas.make_banks = shared_make_banks
gdas.build_shared_readout_banks = shared_readout_banks

if method == "standard":
    import mcqa_train_all_layers_no_eval as sdas
    for variable in pairs:
        sdas.SPECS[variable]["pair_types"] = list(pairs[variable])
    sdas.configure_pair_types = configure
    sdas.build_shared_readout_banks = shared_readout_banks
    sdas.main()
elif method == "gradual":
    original_hparams = gdas.stage_hyperparameters
    original_train = gdas.train_fixed
    original_fit = gdas.fit_one_readout

    def import_shared_at(variable, layers, args, dependencies):
        hparams = original_hparams(variable, layers, args, dependencies)
        if variable != "AT":
            return hparams

        layer = layers[0]
        if args.force:
            raise RuntimeError("--force is incompatible with shared SDAS AT")
        source = gdas.handle_path(sdas_root, "AT", layer)
        source_ro = gdas.readout_file(sdas_root, "AT", layer)
        target = gdas.handle_path(args.root, "AT", layer)
        target_ro = gdas.readout_file(args.root, "AT", layer)
        if not source.is_file() or not source_ro.is_file():
            raise FileNotFoundError(f"Missing SDAS AT L{layer}: {source} / {source_ro}")

        info = torch.load(source, map_location="cpu", weights_only=False)
        expected = {
            "variable": "AT", "layer": layer, "seed": args.seed,
            "subspace_dim": args.at_dim, "token_position": gdas.AT_TOKEN,
            "epochs": args.at_epochs, "lr": args.lr,
            "train_batch_size": args.train_batch_size,
            "eval_batch_size": args.batch_size, "output_space": args.output_space,
        }
        for key, value in expected.items():
            if info.get(key) != value:
                raise RuntimeError(f"SDAS AT mismatch: {source}: {key}={info.get(key)!r}, expected {value!r}")
        basis = info["basis"].detach().cpu().contiguous()
        ro = torch.load(source_ro, map_location="cpu", weights_only=False)
        if basis.ndim != 2 or basis.shape[1] != args.at_dim:
            raise RuntimeError(f"Wrong AT basis dimension: {source}")
        if ro["W_AT"].shape[-1] != args.at_dim or ro["W_AT"].shape[0] != ro["b_AT"].numel():
            raise RuntimeError(f"Wrong AT readout dimension: {source_ro}")

        # Record actual SDAS origin, not a claim that GDAS trained this AT.
        source_sha = gdas.file_sha256(source)
        readout_sha = gdas.file_sha256(source_ro)
        hparams.update({
            "trainer": "SDAS_shared_AT",
            "source_checkpoint_sha256": source_sha,
            "source_readout_sha256": readout_sha,
            "test_enabled": True,
            "test_size": args.te_size,
        })
        signature = gdas.stable_digest(hparams)
        basis_sha = hashlib.sha256(basis.numpy().tobytes()).hexdigest()
        handle_id = {"training_signature": signature, "basis_sha256": basis_sha}
        rparams = gdas.readout_hyperparameters("AT", args, handle_id)
        rsig = gdas.stable_digest(rparams)
        valid_ckpt, _ = gdas.checkpoint_matches(target, signature, hparams)
        valid_ro, _ = gdas.readout_matches(target_ro, rsig)
        if valid_ckpt:
            valid_ckpt = gdas.checkpoint_identity(target) == handle_id
        if valid_ro:
            valid_ro = gdas.file_sha256(target_ro) == readout_sha

        if not valid_ckpt:
            # Adapt only the schema/metadata; preserve the actual SDAS tensor.
            converted = dict(info)
            converted.update({
                "conditioning": {"AT": layer, "AP": None, "C": None},
                "cal": (float(info["cal_iia"]),),
                "test": (float(info["test_iia"]),),
                "cal_score": float(info["cal_iia"]),
                "training_signature": signature,
                "hyperparameters": hparams,
                "basis_sha256": basis_sha,
                "shared_at_source": str(source),
                "shared_at_readout_source": str(source_ro),
            })
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".shared.tmp")
            torch.save(converted, temp)
            temp.replace(target)
        if not valid_ro:
            target_ro.parent.mkdir(parents=True, exist_ok=True)
            temp = target_ro.with_suffix(".shared.tmp")
            shutil.copyfile(source_ro, temp)
            temp.replace(target_ro)
            gdas.write_json_atomic(gdas.readout_meta_file(target_ro), {
                "readout_signature": rsig,
                "hyperparameters": rparams,
                "file_sha256": readout_sha,
            })
        if not gdas.checkpoint_matches(target, signature, hparams)[0]:
            raise RuntimeError(f"Imported AT checkpoint rejected: {target}")
        if not gdas.readout_matches(target_ro, rsig)[0]:
            raise RuntimeError(f"Imported AT readout rejected: {target_ro}")
        if gdas.checkpoint_identity(target) != handle_id or gdas.file_sha256(target_ro) != readout_sha:
            raise RuntimeError(f"Shared AT tensors/readout mismatch: {target}")
        print(f"[shared SDAS AT] seed={args.seed} dim={args.at_dim} layer={layer}: {source}", flush=True)
        return hparams

    def train_without_at(model, tokenizer, variable, *args, **kwargs):
        if variable == "AT":
            raise RuntimeError("GDAS attempted to retrain shared AT")
        return original_train(model, tokenizer, variable, *args, **kwargs)

    def fit_without_at(model, checkpoint_path, readout_path, variable, *args, **kwargs):
        if variable == "AT":
            raise RuntimeError("GDAS attempted to refit shared AT readout")
        return original_fit(model, checkpoint_path, readout_path, variable, *args, **kwargs)

    gdas.stage_hyperparameters = import_shared_at
    gdas.train_fixed = train_without_at
    gdas.fit_one_readout = fit_without_at
    gdas.main()
else:
    raise ValueError(method)
PY
}

for SEED in "${SEED_LIST[@]}"; do
    for DIM in "${DIM_LIST[@]}"; do
        RUN_DIR="$ROOT/seed${SEED}/dim${DIM}"
        SDAS_DIR="$RUN_DIR/SDAS"
        BANK_DIR="$ROOT/seed${SEED}/shared_training_banks"
        mkdir -p "$RUN_DIR/logs"
        if [[ "$STAGE" != eval ]]; then
        echo "========== SEED=$SEED | DIM=$DIM | TRAIN =========="

        train_controlled standard "$SDAS_DIR" "$BANK_DIR" \
            --data-path "$DATA_PATH" --result-dir "$SDAS_DIR" \
            --variables AT --layers 23,24,25 --dim "$DIM" --seed "$SEED" \
            2>&1 | tee "$RUN_DIR/logs/train_SDAS_AT.log"
        train_controlled standard "$SDAS_DIR" "$BANK_DIR" \
            --data-path "$DATA_PATH" --result-dir "$SDAS_DIR" \
            --variables AP --layers 5,6,7,8,9,10,11,12,13,14,15 --dim "$DIM" --seed "$SEED" \
            2>&1 | tee "$RUN_DIR/logs/train_SDAS_AP.log"
        train_controlled standard "$SDAS_DIR" "$BANK_DIR" \
            --data-path "$DATA_PATH" --result-dir "$SDAS_DIR" \
            --variables C --layers 0 --dim "$DIM" --seed "$SEED" \
            2>&1 | tee "$RUN_DIR/logs/train_SDAS_C.log"

        for CONFIG in "${CONFIGS[@]}"; do
            GDAS_DIR="$RUN_DIR/GDAS_${CONFIG}${GDAS_SUFFIX}"
            echo "GDAS ${CONFIG} | shared SDAS AT=10 | AP=$GDAS_AP_EPOCHS C=20 | $GDAS_DIR"
            train_controlled gradual "$SDAS_DIR" "$BANK_DIR" \
                --data-path "$DATA_PATH" --result-dir "$GDAS_DIR" \
                --at-dim "$DIM" --ap-dim "$DIM" --c-dim "$DIM" \
                --at-epochs 10 --ap-epochs "$GDAS_AP_EPOCHS" --c-epochs 20 \
                --ap-lambda-med "${CONFIG:0:1}" --ap-lambda-readout "${CONFIG:1:1}" \
                --c-lambda-ap-med "${CONFIG:2:1}" --c-lambda-ap-readout "${CONFIG:3:1}" \
                --c-lambda-at-med "${CONFIG:4:1}" --c-lambda-at-readout "${CONFIG:5:1}" \
                --seed "$SEED" \
                2>&1 | tee "$RUN_DIR/logs/train_GDAS_${CONFIG}${GDAS_SUFFIX}.log"
        done

        fi
        if [[ "$STAGE" != train ]]; then
            echo "========== SEED=$SEED | DIM=$DIM | EVAL =========="
            python3 -u mcqa_eval_all_settings.py \
                --run-dir "$RUN_DIR" --data-path "$DATA_PATH" \
                --seed "$SEED" --dim "$DIM" \
                --controlled-size 300 --extra-size 300 --invariance-size 300 \
                --at-layers "${AT_LAYERS[@]}" --ap-layers "${AP_LAYERS[@]}" \
                --c-layers "${C_LAYERS[@]}" --configs "${GDAS_RUNS[@]}" \
                2>&1 | tee "$RUN_DIR/logs/eval_full_recipient_v2${GDAS_SUFFIX}.log"
        fi
        echo "========== DONE: SEED=$SEED | DIM=$DIM | STAGE=$STAGE =========="
    done
done

echo "All requested stages completed."
