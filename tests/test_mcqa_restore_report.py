"""CPU-only checks for the MCQA restoration reader."""
import contextlib
import csv
import io
from itertools import product
import json
import os
from pathlib import Path
import tempfile
import unittest

import read_mcqa_restore as reader


def fixture(method, dim, seed):
    for regime, layers, (src, via) in product(reader.REGIMES, reader.GRID, reader.PATHS):
        c, ap, at = layers
        inv = regime == "invariance"
        n = 10 if inv else 2 if (ap, at) == (5, 23) else 1
        k = n if seed or (not inv and n == 2 and via == "AP") else 0
        if seed and not inv and method == "GDAS-R":
            n = k = 0
        yield dict(dim=dim, seed=seed, method=method, regime=regime, C_layer=c, AP_layer=ap,
                   AT_layer=at, intervention=src, mediator=via,
                   denominator="all" if inv else "successful_change",
                   n_total=20 if regime == "sensitive" else 10, n_eligible=n, n_restored=k,
                   restore_pct=100 * k / n if n else None)


class RestoreReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "d32" / "seed_0" / "SDAS"
        self.args = ["--root", str(self.root)]

    def write_jobs(self, dim, seed=0):
        for method in reader.METHODS:
            folder = self.root / f"d{dim}" / f"seed_{seed}" / method
            folder.mkdir(parents=True, exist_ok=True)
            reader.write_csv(folder / "per_config.csv", list(fixture(method, dim, seed)))

    def test_full_sweep_ignores_missing_or_conflicting_metadata(self):
        for dim in reader.DIMS:
            self.write_jobs(dim)
        for method in reader.METHODS:
            path = self.folder.parent / method / "settings.json"
            path.write_text(json.dumps({"test_pairs_sha256": method, "gdas_ap_epochs": 20,
                                        "at_handles": {"23": method}}))
        with contextlib.redirect_stdout(io.StringIO()):
            reader.main(self.args)
        with (self.root / "per_config.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 3564)
        with (self.root / "summary.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 108)

    def test_default_reader_includes_pre_rename_jobs(self):
        self.write_jobs(32)
        legacy = self.root / "results_mcqa_restore_ap10"
        legacy.mkdir()
        (self.root / "d32").rename(legacy / "d32")
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        with contextlib.redirect_stdout(io.StringIO()):
            reader.main(["--dims", "32"])
        self.assertTrue((self.root / "results_mcqa_restore/summary.csv").is_file())
        self.assertTrue((legacy / "d32/seed_0/SDAS/per_config.csv").exists())

    def test_reject_inconsistent_test_sizes(self):
        self.write_jobs(32)
        self.write_jobs(64)
        for dim in (32, 64):
            folder = self.root / f"d{dim}" / "seed_0"
            methods = ["GDAS-R"] if dim == 32 else reader.METHODS
            for method in methods:
                rows = list(fixture(method, dim, 0))
                for row in rows:
                    if row["regime"] == "sensitive":
                        row["n_total"] += 1
                reader.write_csv(folder / method / "per_config.csv", rows)
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                reader.main(self.args + ["--dims", "32", "64"])
            self.assertIn("Different TEST sizes", err.getvalue())
            self.write_jobs(dim)

    def test_equal_weight_per_configuration_then_seed(self):
        self.write_jobs(32)
        self.write_jobs(32, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            reader.main(self.args + ["--dims", "32", "--seeds", "0", "1"])
        with (self.root / "summary.csv").open() as stream:
            rows = {(r["method"], r["regime"], r["intervention"], r["mediator"]): r
                    for r in csv.DictReader(stream)}
        self.assertEqual(len(rows), 27)
        a = rows["SDAS", "controlled", "C", "AP"]
        self.assertAlmostEqual(float(a["mean_pct"]), (100 / 33 + 100) / 2)
        self.assertAlmostEqual(float(a["sd_pp"]), 50 / 33**.5)
        self.assertEqual(float(rows["SDAS", "controlled", "C", "AT"]["mean_pct"]), 50)
        b = rows["GDAS-R", "sensitive", "AP", "AT"]
        self.assertEqual((b["mean_pct"], b["valid_configs"]), ("", "33"))
        self.assertEqual(float(rows["GDAS-R", "invariance", "AP", "AT"]["mean_pct"]), 50)

    def test_reject_incomplete_and_corrupt_jobs(self):
        self.write_jobs(32)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            reader.main(self.args + ["--dims", "32", "--seeds", "0", "1"])
        self.assertIn("seed_1", err.getvalue())
        self.assertFalse((self.root / "summary.csv").exists())
        rows = list(fixture("SDAS", 32, 0))

        def reject(batch):
            reader.write_csv(self.folder / "per_config.csv", batch)
            with self.assertRaises(ValueError):
                reader.read_method(self.folder, 32, 0, "SDAS")

        reject(rows[:-1])
        reject(rows + rows[:1])
        for regime, changes in [
            ("controlled", dict(seed=1)),
            ("controlled", dict(denominator="all")),
            ("controlled", dict(restore_pct=30)),
            ("controlled", dict(n_eligible=1, n_restored=1)),  # C paths disagree
            ("invariance", dict(n_eligible=9)),
            ("sensitive", dict(n_restored=1, restore_pct=50)),  # lower count than Controlled
        ]:
            i = next(i for i, row in enumerate(rows) if row["regime"] == regime
                     and row["mediator"] == "AP" and row["AP_layer"] == 5 and row["AT_layer"] == 23)
            reject(rows[:i] + [dict(rows[i], **changes)] + rows[i + 1:])


if __name__ == "__main__":
    unittest.main()
