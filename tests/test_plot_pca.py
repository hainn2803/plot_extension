"""Reference MCQA PLOT-PCA fitting and partition tests."""
import unittest
from unittest.mock import patch

import torch

from mcqa_plot_pca import equal_band_ids, fit_plot_pca


def train_banks():
    banks = {}
    for var, rows in (("C", [(0, 1), (2, 3)]), ("AP", [(0, 4), (2, 1)]),
                      ("AT", [(4, 5), (0, 1)])):
        bank = {
            "pair_types": [f"{var}_only"] * len(rows),
            "pairs": [dict(split="train", base_prompt=str(a), source_prompt=str(b))
                      for a, b in rows],
        }
        for side, ids in zip(("base", "source"), zip(*rows)):
            bank[f"{side}_input_ids"] = torch.tensor(ids).unsqueeze(1)
            bank[f"{side}_attention_mask"] = torch.ones(len(ids), 1)
            bank[f"{side}_position_by_id"] = {"color": torch.zeros(len(ids))}
        banks[var] = bank
    return banks


class PlotPCA(unittest.TestCase):
    def test_equal_bands(self):
        for rank, n, lengths in ((10, 4, [2, 2, 3, 3]), (8, 4, [2] * 4),
                                 (3, 8, [1] * 3), (11, 1, [11])):
            ids = equal_band_ids(rank, n)
            self.assertEqual(ids.device.type, "cpu")
            self.assertEqual(ids.dtype, torch.long)
            self.assertEqual(ids.tolist(), [i for i, size in enumerate(lengths)
                                            for _ in range(size)])
        for args in ((0, 1), (2, 0)):
            with self.assertRaises(ValueError):
                equal_band_ids(*args)

    def test_fit_all_unique_train_prompts_centered(self):
        x = torch.randn(6, 4, generator=torch.Generator().manual_seed(123))
        x = x * torch.tensor([10., 1., 0.01, 1e-8]) + 5
        seen = []

        def collect(model, bank, side, layer, position, bs):
            ix = bank[f"{side}_input_ids"].flatten()
            seen.extend(ix.tolist())
            self.assertEqual(len(ix), len(bank[f"{side}_position_by_id"]["color"]))
            return x[ix].reshape(-1, 2, 2)

        # Group 0 -> 1, 4. Group 2 -> 3, 1. Group 4 -> 5.
        unique = x[[0, 1, 4, 2, 3, 5]]
        vh = torch.linalg.svd(unique - unique.mean(0), full_matrices=False).Vh
        for cap, k in ((None, 3), (2, 2), (512, 3)):
            seen.clear()
            with patch("mcqa_plot_pca._states", side_effect=collect):
                u = fit_plot_pca(None, train_banks(), 2, ["a", "b"], cap, 4)
            self.assertEqual(sorted(seen), list(range(6)))
            self.assertTrue(u.is_contiguous())
            self.assertEqual(u.device.type, "cpu")
            self.assertEqual(u.dtype, torch.float32)
            torch.testing.assert_close(u.abs(), vh[:k].T.abs())

    def test_reject_leakage_and_constant_states(self):
        for split in ("validation", "test"):
            banks = train_banks()
            banks["AT"]["pairs"][-1]["split"] = split
            with self.assertRaisesRegex(ValueError, "training"):
                fit_plot_pca(None, banks, 0, "color", None, 32)
        with patch("mcqa_plot_pca._states", side_effect=lambda m, b, s, *_:
                   torch.ones(len(b[f"{s}_input_ids"]), 4)):
            with self.assertRaisesRegex(ValueError, "nonconstant"):
                fit_plot_pca(None, train_banks(), 0, "color", None, 32)
