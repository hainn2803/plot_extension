"""Check MCQA DBM paths and donor selection without loading model weights."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mcqa_eval_dbm_restore as dbm
from dbm_sdas_grid import REQUIRED
from mcqa_mask_pipeline import handle_paths


def donors(tag):
    result = {}
    for family in dbm.FAMILIES:
        result[family] = {}
        for v in ("C", "AP"):
            kind = dict(controlled=f"{v}_only", extra="C_AP_AT", invariance=f"{v}_invariance")[family]
            pair = dict(split="test", pair_type=kind, base_Y="A", base_AT="A", target_Y="A",
                        base_color="blue", source_color="blue", base_AP=1, source_AP=1,
                        source_prompt=tag)
            pair[f"Y_after_{v}_intervene"] = "A" if family == "invariance" else "B"
            result[family][v] = [pair] * 300
    return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class InputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        clean = patch.dict(os.environ, MCQA_RESTORE_TEST_PAIRS="")
        clean.start()
        self.addCleanup(clean.stop)
        self.opts = ["--lambda", "1.0", "--basis", "pca", "--result-root",
                     str(self.root / dbm.TRAIN_ROOT), "--output-dir", str(self.root / dbm.OUTPUT_ROOT)]
        self.args = dbm.parse_args(self.opts)
        self.folder = Path("lambda_1/pca_std_rfull/dbm_seed_0")
        self.raw = self.root / "results_mcqa_restore_ap10/d64/seed_0/SDAS/test_pairs.json"
        self.shared = self.root / "results_dim_ablation_shared_banks/seed0/dim64/evaluation_banks_full_recipient_v2/evaluation_pairs.json"

    def test_preflight_and_sdas33_fallback(self):
        self.assertEqual(self.args.run, self.root / dbm.TRAIN_ROOT / self.folder)
        self.assertEqual(self.args.out, self.root / dbm.OUTPUT_ROOT / self.folder)
        with self.assertRaises(FileNotFoundError):
            dbm.main(self.opts + ["--check"])
        alt = self.root / dbm.GRID_ROOT / self.folder
        for v, layer in REQUIRED:
            path, _ = handle_paths(alt, v, layer)
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixture")
        self.assertEqual(dbm.parse_args(self.opts).run, alt)
        self.assertEqual(len(dbm.checkpoint_plan(alt)), 33)
        save(self.raw, donors("sdas"))
        with contextlib.redirect_stdout(io.StringIO()):
            dbm.main(self.opts + ["--check"])
        self.assertFalse(self.args.out.exists())
        handle_paths(alt, "AP", 5)[0].unlink()
        with self.assertRaisesRegex(FileNotFoundError, "AP_L5"):
            dbm.main(self.opts + ["--check"])

    def test_same_donors_for_all_jobs_and_resume(self):
        fallback = self.root / dbm.GRID_ROOT / "lambda_0.1/native/dbm_seed_0/evaluation_banks_different/evaluation_pairs.json"
        save(fallback, dict(seed=0, banks=donors("dbm"), pair_sha256="old"))
        self.assertEqual(dbm.saved_pairs(self.args)[0], fallback)
        save(self.shared, dict(seed=0, banks=donors("shared")))
        self.assertEqual(dbm.saved_pairs(self.args)[0], self.shared)
        save(self.raw, donors("sdas"))
        for basis in dbm.BASES:
            for lam in dbm.LAMBDAS:
                args = dbm.parse_args(self.opts + ["--lambda", str(lam), "--basis", basis])
                self.assertEqual(dbm.saved_pairs(args)[0], self.raw)
        current = self.root / "results_mcqa_restore/d64/seed_0/SDAS/test_pairs.json"
        save(current, donors("new"))
        self.assertEqual(dbm.saved_pairs(self.args)[0], current)
        self.args.test_pairs = fallback
        self.assertEqual(dbm.saved_pairs(self.args)[0], fallback)
        prior = self.args.out / "test_pairs.json"
        save(prior, donors("resume"))
        self.assertEqual(dbm.saved_pairs(self.args)[0], prior)
        self.args.force = True
        self.assertEqual(dbm.saved_pairs(self.args)[0], fallback)
        save(fallback, dict(seed=1, banks=donors("other")))
        with self.assertRaisesRegex(ValueError, "seed"):
            dbm.saved_pairs(self.args)

    def test_no_overwriting_training_summary(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            dbm.parse_args(self.opts + ["--output-dir", str(self.root / dbm.TRAIN_ROOT)])
