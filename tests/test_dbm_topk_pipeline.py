"""Exercise DBM Top-k from controlled training through all three test regimes."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import test_mask_pipeline as fixture


class TopKPipelineTest(unittest.TestCase):
    setUp = fixture.PipelineTest.setUp

    def test_native(self):
        self.check_sweep("native", 16)

    def test_standardized_pca(self):
        # Eight base/source pairs give min(16, 2*8-1) candidate AP axes.
        self.check_sweep("pca", 15)

    def test_sae(self):
        from mcqa_sae import _JumpReLU
        w = torch.cat([torch.eye(4), -torch.eye(4)])
        sae = _JumpReLU(dict(W_enc=w.T, W_dec=w, b_enc=torch.zeros(8),
                             b_dec=torch.zeros(4), threshold=torch.zeros(8)))
        # Six active latents exceed the hidden width but fit in the dictionary.
        with patch("mcqa_sae.load_sae", return_value=sae):
            self.check_sweep("sae", 32, k=6)

    def check_sweep(self, basis, ap_width, k=2):
        import mcqa_mask_pipeline as pipe
        from mcqa_eval_all_settings import MASK_FOLDERS

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            args = ["--stage", "all", "--methods", "dbm", "--feature-basis", basis,
                    "--seeds", "0", "--epochs", "2", "--device", "cpu", "--result-root", tmp,
                    "--data-path", str(data), "--train-size", "8", "--cal-size", "8",
                    "--readout-train-size", "8", "--readout-val-size", "8", "--controlled-size", "8",
                    "--extra-size", "8", "--invariance-size", "8", "--threshold-pct", "100",
                    "--dbm-top-k", str(k)]
            pipe.main(args)
            root = pipe.run_dir(pipe.parse_args(args), "dbm", 0)
            self.assertEqual(pipe.read_json(root / "run_manifest.json")["params"]["dbm_top_k"], k)
            with (root / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9)
            self.assertEqual({(r["variable"], int(r["layer"])) for r in rows},
                             {(v, l) for v in pipe.VARIABLES for l in range(3)})
            for r in rows:
                var, layer = r["variable"], int(r["layer"])
                cp, ro = pipe.handle_paths(root, var, layer)
                handle = torch.load(cp, map_location="cpu", weights_only=False)
                probe = torch.load(ro, map_location="cpu", weights_only=False)
                size = ap_width if var == "AP" else (8 if basis == "sae" else 4)
                self.assertEqual(int(r["feature_dim"]), size)
                self.assertEqual(int(r["width"]), k)
                self.assertEqual(handle["gate"].numel(), size)
                self.assertEqual(int(handle["gate"].sum()), k)
                if basis == "sae":
                    self.assertIsNone(handle["basis"])
                    self.assertEqual(handle["sae_id"], f"layer_{layer}/width_16k/canonical")
                else:
                    self.assertEqual(handle["basis"].shape, (16 if var == "AP" else 4, k))
                if basis == "pca":
                    self.assertEqual(handle["pca_fit"], "target_standardized_v1")
                    torch.testing.assert_close(handle["basis"], handle["pca_components"][:, handle["gate"]])
                self.assertEqual(probe[f"W_{var}"].shape[1], k)
                self.assertEqual(probe["basis_sha256"], handle["basis_sha256"])
                best = max(handle["history"], key=lambda e: e["cal_iia"])
                self.assertEqual((int(r["best_epoch"]), float(r["cal_iia"])),
                                 (best["epoch"], best["cal_iia"]))
            choice = pipe.read_json(root / "selected_layers_dbm.json")
            self.assertEqual(choice["dbm_top_k"], k)
            self.assertEqual(choice["configs"], [dict(C_layer=0, AP_layer=1, AT_layer=2)])
            for folder in MASK_FOLDERS.values():
                record = pipe.read_json(root / folder / "AT_L2__AP_L1__C_L0" / "metrics.json")
                self.assertEqual(record["dim"], k)
                self.assertEqual(record["widths"], {"C": k, "AP": k, "AT": k})
                self.assertIn("Y_via_AP_replay", record["metrics"]["C"])
            with patch("mcqa_mask_training.train_dbm", side_effect=AssertionError("retrained")):
                pipe.main(args)
            with self.assertRaises(ValueError):
                pipe.main(args[:-1] + [str(k + 1)])
