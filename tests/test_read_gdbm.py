"""Offline comparison tests. The full 63-triple grid is required for every requested seed."""
import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import read_gdbm as reader


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.grid = list(reader.GRID)
        self.settings = {}
        self.missing = set()

        def run(directory, method, seed, detailed):
            self.assertEqual(directory, Path("runs/native") / f"{method}_seed_{seed}")
            if (method, seed) in self.missing:
                return None
            settings = dict(feature_basis="native", recipient_conditions=["different"],
                            pair_sha256=f"pairs-{seed}", recipient_sha256=f"recipients-{seed}",
                            model="tiny", version="test", output_space="full",
                            controlled_size=1, extra_size=1, invariance_size=1)
            if method == "gdbm_o":
                settings.update(self.settings)
            mu = 50 + 2 * seed + reader.METHODS.index(method)
            return self.grid, {("C", "IIA", "controlled"): (mu, 2 + seed)}, {}, {}, settings

        mock = patch.object(reader, "read_run", side_effect=run)
        mock.start()
        self.addCleanup(mock.stop)

    def test_seed_mean_sd_and_margins(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            reader.main(["--root", "runs", "--seeds", "0", "1", "--csv", tmp])
            with (Path(tmp) / "gdbm_comparison.csv").open() as f:
                row, = list(csv.DictReader(f))
            self.assertEqual(row["configs_per_seed"], "63")
            self.assertEqual(float(row["dbm_pct"]), 51)
            self.assertEqual(float(row["gdbm_r_sd_pp"]), 2.5)
            self.assertEqual(float(row["gdbm_o_minus_dbm_pp"]), 2)

    def test_mismatches_and_partial_seeds(self):
        for key in ["pair_sha256", "recipient_sha256", "model", "version"]:
            self.settings = {key: "mismatch"}
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader.compare(Path("runs"), [0])
        self.settings = {}
        self.missing.add(("gdbm_o", 1))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            reader.compare(Path("runs"), [0, 1])
        self.assertEqual(len(reader.compare(Path("runs"), [0])), 1)
        self.grid[-1] = (25, 13, 2)
        with self.assertRaisesRegex(ValueError, "63"):
            reader.compare(Path("runs"), [0])
