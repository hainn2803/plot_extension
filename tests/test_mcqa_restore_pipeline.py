"""Exercise saved-bank replay, checkpoint selection, reporting and resume on CPU."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import mcqa_eval_restore as restore
from test_mcqa_mask_eval import tiny_model, Letters
from test_mcqa_restore_hooks import CopyC, ChooseAT


class Tokenizer(Letters):
    pad_token_id = 0
    name_or_path = "tiny"

    def __call__(self, prompts, **kwargs):
        ids = torch.zeros(len(prompts), 6, dtype=torch.long)
        ids[:, 0] = torch.tensor([int(s.startswith("B")) for s in prompts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def donors(f, v):
    inv = f == "invariance"
    kind = f"{v}_invariance" if inv else f"{v}_only" if f == "controlled" else "C_AP_AT"
    pair = dict(split="test", pair_type=kind, target_Y="A", C_after_C_intervene="blue",
                AP_after_AP_intervene=1, AP_after_C_intervene=1)
    for side, value in (("base", 0), ("source", int(not inv))):
        letter = "AB"[value]
        for field, x in dict(Y=letter, AT=letter, AP=value, color=["red", "blue"][value],
                             choices={"label": list("ABCD")}, prompt=letter + side).items():
            pair[f"{side}_{field}"] = x
    for var in ("C", "AP", "AT"):
        for y in ("Y", "AT"):
            pair[f"{y}_after_{var}_intervene"] = "B"
    return [dict(pair, question=i) for i in range(300)]


def write_grid(root, ap_epochs=20):
    for c, ap, at in restore.GRID:
        for var, layer, pos, q in [("AT", at, "last_token", torch.eye(2, 32)),
                                   ("AP", ap, [f"color_{i}" for i in range(4)], torch.eye(8, 32)),
                                   ("C", c, "color", torch.eye(2, 32))]:
            name = {"AT": f"AT_L{at}", "AP": f"AT_L{at}__AP_L{ap}",
                    "C": f"AT_L{at}__AP_L{ap}__C_L{c}"}[var]
            path = root / "trained_handles" / name / f"das_{var.lower()}.pt"
            if not path.exists():
                path.parent.mkdir(parents=True)
                hp = dict(seed=0, dim=32, epochs={"AP": ap_epochs, "AT": 10, "C": 20}[var])
                if var == "AP":
                    hp.update(lambda_med=2, lambda_readout=2, at_layer=at)
                if var == "C":
                    hp.update(lambda_ap_med=2, lambda_ap_readout=2, lambda_at_med=0,
                              lambda_at_readout=0, at_layer=at, ap_layer=ap)
                torch.save(dict(variable=var, layer=layer, token_position=pos, basis=q,
                                hyperparameters=dict(hp, dependencies={"AT": {"handle": "old"}}),
                                training_signature="stale", basis_sha256="old"), path)


class RestorePipelineTest(unittest.TestCase):
    def test_legacy_paths_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy = base / "results_gradual_020202_selected_layers_controlled_seed0_no_distractor"
            (legacy / "trained_handles").mkdir(parents=True)
            args = restore.parse_args(["--root", str(base / "new"), "--check-all", "--gdas-ap-epochs", "20"])
            self.assertEqual(restore.method_root(args, 128, "GDAS-R").name, "GDAS_020202_ep20")
            args.gdas_ap_epochs = 10
            self.assertEqual(restore.method_root(args, 128, "GDAS-R"), legacy)
            self.assertNotEqual(restore.method_root(args, 32, "GDAS-R"), legacy)

    def test_default_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            args = restore.parse_args(["--method", "GDAS-O", "--dim", "32", "--root", tmp])
            root = Path(tmp) / "seed0/dim32/GDAS_222200"
            write_grid(root, ap_epochs=10)
            plan = restore.checkpoint_plan(restore.method_root(args, 32, args.method), args.method)
            self.assertEqual(len(restore.load_checkpoints(args, plan)), 69)

    def test_pooled_counts(self):
        families = {}
        for family, n, k in [("controlled", 0, 0), ("extra", 3, 1), ("invariance", 4, 4)]:
            families[family] = {v: dict(n_total=4, eligible_indices=list(range(n)),
                                        n_restored={"AP": k, "AT": k}) for v in ("C", "AP")}
        rows = list(restore.regime_rows(families))
        self.assertIsNone(rows[0]["restore_pct"])
        self.assertAlmostEqual(rows[3]["restore_pct"], 100 / 3)
        self.assertEqual(rows[6]["restore_pct"], 100)

    def test_saved_grid_and_resume(self):
        model = tiny_model()
        model.model.layers.extend(torch.nn.Identity() for _ in range(23))
        model.model.layers[1] = CopyC()
        model.model.layers[21] = ChooseAT()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(sys.modules, {"mcqa_neural_net": SimpleNamespace(load_gemma_model=None),
                                         "mcqa_constants": SimpleNamespace(NUM_CHOICES=4),
                                         "datasets": SimpleNamespace(load_from_disk=None)}):
            import mcqa_eval_all_settings as ev
            root = Path(tmp) / "trained"
            dest = Path(tmp) / "results"
            folder = root / "seed0/dim32/GDAS_222200_ep20"
            write_grid(folder)
            banks = {f: {v: donors(f, v) for v in ("C", "AP")} for f in restore.FAMILIES}
            file = root / "seed0/dim64/evaluation_banks_full_recipient_v2/evaluation_pairs.json"
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps(dict(seed=0, banks=banks, pair_sha256="stale")))
            argv = ["--root", str(root), "--output-dir", str(dest), "--method", "GDAS-O",
                    "--dim", "32", "--gdas-ap-epochs", "20", "--batch-size", "300"]
            with contextlib.ExitStack() as stack:
                for module in (ev.invariance, sys.modules["mcqa_load_randomized_ap_at_c"]):
                    for field, pos in (("color_position", 0), ("symbol_position", 1),
                                       ("option_label_positions", range(1, 5)),
                                       ("option_color_positions", range(1, 5))):
                        stack.enter_context(patch.object(module, field, return_value=pos))
                restore.main(argv, loaded=(model, Tokenizer()))
                out = dest / "d32/seed_0/GDAS-O"
                (out / "settings.json").write_text('{"test_pairs_sha256":"previous"}')
                cache = out / "AT_L23__AP_L5__C_L0.json"
                old = json.loads(cache.read_text())
                old.pop("config")
                old["signature"] = {"handles": "stale", "settings": "old"}
                cache.write_text(json.dumps(old))
                with patch.object(model.model, "forward", side_effect=AssertionError("cached forward")):
                    restore.main(argv, loaded=(model, Tokenizer()))
            out = dest / "d32/seed_0/GDAS-O"
            self.assertEqual(json.loads((out / "test_pairs.json").read_text()), banks)
            with (out / "per_config.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 297)
            for r in rows:
                self.assertEqual(int(r["n_eligible"]), 600 if r["regime"] == "sensitive" else 300)
                self.assertEqual(float(r["restore_pct"]), 100)
            with (out / "summary.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 9)
            with self.assertRaisesRegex(ValueError, "lambda_med"):
                args = restore.parse_args(argv + ["--method", "GDAS-R"])
                restore.load_checkpoints(args, restore.checkpoint_plan(folder, args.method))
            file.write_text(json.dumps(dict(seed=0, banks=banks)))
            self.assertEqual(restore.saved_pairs(args, 32), banks)


if __name__ == "__main__":
    unittest.main()
