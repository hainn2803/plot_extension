"""DBM PCA regression checks against the target-specific standardized SVD."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from mcqa_dbm import fit_dbm_pca
from mcqa_mask_pipeline import parse_args, run_dir


class DBMPCA(unittest.TestCase):
    def test_standardize_batch_order_and_shape_limit(self):
        generator = torch.Generator().manual_seed(7)
        for d in (3, 16):
            x = torch.randn(10, d, generator=generator) * torch.arange(d)
            base, src = x.chunk(2)
            ordered = torch.cat([base[:3], src[:3], base[3:], src[3:]])
            z = (ordered - ordered.mean(0)) / ordered.std(0).clamp_min(1e-6)
            vh = torch.linalg.svd(z, full_matrices=False).Vh
            for rank in (None, 2, 512):
                with patch("mcqa_dbm._states", side_effect=[base, src]):
                    u = fit_dbm_pca(None, {"pair_types": ["C_only"]*5}, "C", 0, "color", rank, 3)
                k = min(9, d, rank or d)
                self.assertEqual(u.shape, (d, k))
                torch.testing.assert_close(u.abs(), vh[:k].T.abs())
        with self.assertRaisesRegex(ValueError, "controlled"):
            fit_dbm_pca(None, {"pair_types": ["AT_only"]}, "C", 0, "color", None, 3)

    def test_distinct_defaults_and_queued_legacy_jobs(self):
        with tempfile.TemporaryDirectory() as root:
            common = ["--result-root", root, "--feature-basis", "pca"]
            args = parse_args(common)
            self.assertEqual(run_dir(args, "plot", 0).parent.name, "pca_rfull")
            capped = parse_args(common + ["--methods", "plot", "--pca-rank", "512"])
            self.assertEqual(run_dir(capped, "plot", 0).parent.name, "pca_r512")
            self.assertEqual(run_dir(args, "dbm", 0).parent.name, "pca_std_rfull")
            old = Path(root) / "pca_r512/dbm_seed_0"
            old.mkdir(parents=True)
            (old / "run_manifest.json").write_text("{}")
            for stage in ("select", "eval"):
                args = parse_args(common + ["--stage", stage, "--pca-rank", "512"])
                self.assertEqual(run_dir(args, "dbm", 0), old)
            args = parse_args(common + ["--stage", "train", "--pca-rank", "512"])
            self.assertEqual(run_dir(args, "dbm", 0).parent.name, "pca_std_r512")
