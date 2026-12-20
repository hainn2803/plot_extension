"""CPU checks for the MCQA DBM Restore CSV report."""

import contextlib
import csv
import io
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import read_mcqa_dbm_restore as reader
from mcqa_eval_restore import GRID, PATHS, REGIMES, write_csv


class DBMRestoreReportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, lam, basis, seed=0):
        path = self.root / f"lambda_{lam:g}" / basis / f"dbm_seed_{seed}" / "per_config.csv"
        rows = []
        for regime, (c, ap, at), (src, via) in product(REGIMES, GRID, PATHS):
            inv = regime == "invariance"
            # Only one Controlled configuration qualifies. Sensitive adds a successful
            # restoration to every configuration, so its denominators are not uniform.
            n = 10 if inv else int((c, ap, at) == GRID[0]) + int(regime == "sensitive")
            k = 5 if inv else int(regime == "sensitive")
            rows.append(dict(dbm_lambda=lam, basis=basis, seed=seed, method="dbm",
                             C_layer=c, AP_layer=ap, AT_layer=at, intervention=src, mediator=via,
                             regime=regime, denominator="all" if inv else "successful_change",
                             n_total=20 if regime == "sensitive" else 10,
                             n_eligible=n, n_restored=k, restore_pct=100 * k / n if n else None))
        write_csv(path, rows)
        return path, rows

    def run_report(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            reader.main(["--root", str(self.root), *args])
        return out.getvalue()

    def read(self, name):
        with (self.root / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_csv_only_sweep(self):
        for lam, basis in product((0.1, 1, 10, 100), ("native", "pca_std_rfull", "sae")):
            self.write(lam, basis)
        output = self.run_report()
        self.assertIn("valid=1/33", output)
        self.assertIn("SD=N/A", output)
        self.assertEqual(len(self.read("per_config.csv")), 3564)
        summary = self.read("summary.csv")
        self.assertEqual(len(summary), 108)
        self.assertEqual({(r["intervention"], r["mediator"]) for r in summary}, set(PATHS))
        for row in summary:
            self.assertIn(row["basis"], reader.BASES)
            self.assertIn(float(row["dbm_lambda"]), reader.LAMBDAS)
            if row["regime"] == "controlled":
                self.assertEqual(int(row["valid_configs"]), 1)
                self.assertEqual(float(row["mean_pct"]), 0)
                self.assertEqual(row["sd_pp"], "")
            elif row["regime"] == "sensitive":
                self.assertAlmostEqual(float(row["mean_pct"]), 100 - 50 / 33)
                self.assertAlmostEqual(float(row["sd_pp"]), 50 / 33**.5)
            else:
                self.assertEqual(float(row["mean_pct"]), 50)

    def test_subset_and_aliases(self):
        self.write(1, "pca_std_rfull", seed=1)
        self.run_report("--seed", "1", "--lambdas", "1", "1.0", "--basis", "pca", "pca_std_rfull")
        self.assertEqual(len(self.read("per_config.csv")), 297)
        rows = self.read("summary.csv")
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r["basis"] == "pca_std_rfull" and r["seed"] == "1" for r in rows))

    def test_mixed_test_sizes(self):
        self.write(10, "native")
        path, rows = self.write(10, "sae")
        for row in rows:
            if row["regime"] == "sensitive":
                row["n_total"] += 1
        write_csv(path, rows)
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            self.run_report("--lambdas", "10", "--basis", "native", "sae")
        self.assertIn("Different TEST sizes", errors.getvalue())

    def test_missing_or_mislabeled_runs(self):
        path, rows = self.write(0.1, "native")
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            self.run_report("--lambdas", "0.1")
        self.assertIn("pca_std_rfull", errors.getvalue())
        changes = [dict(basis="sae"), dict(dbm_lambda=1), dict(seed=1), dict(method="SDAS"),
                   dict(n_restored=2), dict(restore_pct=50), dict(n_eligible=2), dict(mediator="C")]
        invalid = [rows[:-1], rows + rows[:1]]
        invalid.extend([dict(rows[0], **change)] + rows[1:] for change in changes)
        for bad in invalid:
            write_csv(path, bad)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_report("--lambdas", "0.1", "--basis", "native")
        self.assertFalse((self.root / "summary.csv").exists())
        self.assertFalse((self.root / "per_config.csv").exists())


if __name__ == "__main__":
    unittest.main()
