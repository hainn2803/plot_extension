"""Check that both target widths share a single regularized DBM sweep."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import test_mask_pipeline as fixture


class SparsePipelineTest(unittest.TestCase):
    setUp = fixture.PipelineTest.setUp

    def test_native(self):
        self.check_sweep("native", "native")

    def test_standardized_pca(self):
        self.check_sweep("pca", "pca_std_rfull")

    def test_sae(self):
        from mcqa_sae import _JumpReLU
        w = torch.cat([torch.eye(4), -torch.eye(4)])
        sae = _JumpReLU(dict(W_enc=w.T, W_dec=w, b_enc=torch.zeros(8),
                             b_dec=torch.zeros(4), threshold=torch.zeros(8)))
        with patch("mcqa_sae.load_sae", return_value=sae):
            self.check_sweep("sae", "sae")

    def check_sweep(self, basis, folder):
        import mcqa_dbm_sparse as sparse
        import mcqa_mask_pipeline as pipe
        from mcqa_eval_all_settings import MASK_FOLDERS

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            args = ["--stage", "all", "--methods", "dbm", "--feature-basis", basis,
                    "--seeds", "0", "--epochs", "1", "--device", "cpu", "--result-root", tmp,
                    "--data-path", str(data), "--train-size", "8", "--cal-size", "8",
                    "--readout-train-size", "8", "--readout-val-size", "8", "--controlled-size", "8",
                    "--extra-size", "8", "--invariance-size", "8", "--threshold-pct", "100",
                    "--dbm-targets", "1", "2", "--dbm-lambdas", "0.1", "1", "--dbm-refine", "0"]
            with patch.object(sparse, "train_dbm", wraps=sparse.train_dbm) as train:
                pipe.main(args)
                self.assertEqual(train.call_count, 18)
                self.assertCountEqual([call.kwargs["regularization_coefficient"] for call in train.call_args_list],
                                      [.1, 1.] * 9)
            for target in (1, 2):
                root = Path(tmp) / f"target{target}" / folder / "dbm_seed_0"
                self.assertEqual(pipe.read_json(root / "selected_layers_dbm.json")["dbm_target"], target)
                with (root / "summary.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 9)
                widths = {}
                for r in rows:
                    var, layer = r["variable"], int(r["layer"])
                    cp, ro = pipe.handle_paths(root, var, layer)
                    handle = torch.load(cp, map_location="cpu", weights_only=False)
                    probe = torch.load(ro, map_location="cpu", weights_only=False)
                    if basis == "sae":
                        self.assertIsNone(handle["basis"])
                        self.assertEqual(int(r["feature_dim"]), 32 if var == "AP" else 8)
                        self.assertEqual(handle["gate"].numel(), int(r["feature_dim"]))
                    self.assertEqual(int(r["target_width"]), target)
                    sweep = Path(tmp) / "sweep" / folder / "dbm_seed_0" / f"{var}_L{layer}"
                    with (sweep / "trials.csv").open() as f:
                        trials = list(csv.DictReader(f))
                    self.assertCountEqual([float(t["dbm_lambda"]) for t in trials], [.1, 1.])
                    best = min(trials, key=lambda t: (abs(int(t["width"]) - target),
                                                      -float(t["cal_iia"]), float(t["dbm_lambda"])))
                    self.assertEqual(r["dbm_lambda"], best["dbm_lambda"])
                    self.assertEqual(r["width"], best["width"])
                    self.assertTrue(torch.equal(handle["gate"], handle["mask_logits"] > 0))
                    widths[var, layer] = int(r["width"])
                    self.assertEqual(widths[var, layer], int(handle["gate"].sum()))
                    self.assertEqual(probe[f"W_{var}"].shape[1], max(1, widths[var, layer]))
                    self.assertEqual(probe["basis_sha256"], handle["basis_sha256"])
                # C at the final layer cannot affect the answer. A positive penalty
                # permits an empty mask even when a nonzero target was requested.
                self.assertEqual(widths["C", 2], 0)
                expected = {v: widths[v, l] for v, l in (("C", 0), ("AP", 1), ("AT", 2))}
                for regime in MASK_FOLDERS.values():
                    record = pipe.read_json(root / regime / "AT_L2__AP_L1__C_L0" / "metrics.json")
                    self.assertIsNone(record["dim"])
                    self.assertEqual(record["widths"], expected)
            with patch.object(sparse, "train_dbm", side_effect=AssertionError("retrained")):
                pipe.main(args)

            # A fixed-lambda run recovers only the requested lambda. Train the
            # one missing cell and run independent selection and evaluation.
            import mcqa_mask_training as training
            sweep = Path(tmp) / "sweep"
            (sweep / folder / "dbm_seed_0" / "C_L0" / "lambda_0.1.pt").unlink()
            fixed = args[:args.index("--dbm-targets")]
            fixed[fixed.index("--result-root") + 1] = str(Path(tmp) / "fixed")
            fixed += ["--reuse-dbm-trials", str(sweep), "--dbm-regularization", "0.1"]
            with patch.object(training, "train_dbm", wraps=training.train_dbm) as train:
                pipe.main(fixed)
                self.assertEqual(train.call_count, 1)
                self.assertEqual(train.call_args.kwargs["regularization_coefficient"], 0.1)
            run = Path(tmp) / "fixed" / folder / "dbm_seed_0"
            with (run / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9)
            self.assertEqual({r["dbm_lambda"] for r in rows}, {"0.1"})
            self.assertNotIn("target_width", rows[0])
            for regime in MASK_FOLDERS.values():
                self.assertTrue((run / regime / "AT_L2__AP_L1__C_L0" / "metrics.json").is_file())
