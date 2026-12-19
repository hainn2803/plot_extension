"""One real CPU pipeline using tiny controlled MCQA and the existing native DBM trainer."""
from pathlib import Path
import tempfile
import unittest
import torch
from unittest.mock import patch
import test_mask_pipeline as fixture

import mcqa_gdbm as runner


class GridTests(unittest.TestCase):
    def test_fixed_grid_and_defaults(self):
        self.assertEqual(len(runner.GRID), 63)
        self.assertEqual(runner.GRID, tuple((at, ap, c) for at in [23,24,25]
                                            for ap in range(6,13) for c in [0,1,2]))
        self.assertEqual(len({r[:2] for r in runner.GRID}), 21)
        args = runner.parse_args([])
        self.assertEqual((args.seed, args.epochs), (0, 20))
        self.assertEqual(args.result_root, Path("results_mcqa_gdbm_coef1"))
        self.assertEqual(runner.WEIGHTS["gdbm_r"], {"AP":{"AT":(0,1)}, "C":{"AP":(0,1),"AT":(0,1)}})
        self.assertEqual(runner.WEIGHTS["gdbm_o"], {"AP":{"AT":(1,1)}, "C":{"AP":(1,1)}})


class IntegrationTests(unittest.TestCase):
    setUp = fixture.PipelineTest.setUp

    def test_both_variants_resume_and_frozen_at(self):
        import mcqa_mask_pipeline as pipeline
        import mcqa_gdbm as g
        from read_mcqa_masks import read_run
        with tempfile.TemporaryDirectory() as tmp:
            base, root, data = (Path(tmp)/x for x in ("baseline", "results", "data"))
            data.mkdir()
            pipeline.main(["--methods", "dbm", "--stage", "all", "--seeds", "0",
                           "--epochs", "1", "--threshold-pct", "100", "--device", "cpu",
                           "--data-path", str(data), "--result-root", str(base),
                           "--train-size", "8", "--cal-size", "8", "--readout-train-size", "8",
                           "--readout-val-size", "8", "--controlled-size", "8", "--extra-size", "8",
                           "--invariance-size", "8"])
            before = {p:p.stat().st_mtime_ns for p in base.rglob("*") if p.is_file()}
            for variant in g.WEIGHTS:
                a = g.parse_args(["--variant", variant, "--device", "cpu", "--epochs", "2",
                                  "--baseline-root", str(base), "--result-root", str(root),
                                  "--data-path", str(data)])
                a.controlled_size = a.extra_size = a.invariance_size = 8
                g.run(a, [(2,1,0)])
                run = root / "native" / (variant + "_seed_0")
                self.assertEqual(len(list(run.rglob("metrics.json"))), 3)
                cps = list(run.rglob("das_*.pt"))
                self.assertEqual(len(cps), 2)
                for cp in cps:
                    ck = torch.load(cp, map_location="cpu", weights_only=False)
                    self.assertNotIn("basis", ck)
                    self.assertEqual(ck["basis_format"], "native_gate_v1")
                    self.assertEqual(ck["method"], variant)
                    self.assertEqual(len(ck["history"]), 2)
                with patch("mcqa_gdbm_training.train_gdbm", side_effect=AssertionError("retrained")):
                    g.run(a, [(2,1,0)])
            self.assertEqual(before, {p:p.stat().st_mtime_ns for p in base.rglob("*") if p.is_file()})
            scores = []
            for method in ("dbm","gdbm_r","gdbm_o"):
                run = root / "native" / (method + "_seed_0")
                result = read_run(run, method, 0, True)
                self.assertEqual(result[0], [(2,1,0)])
                scores.append(result[1]["AT","IIA","controlled"])
            self.assertEqual(len(set(scores)), 1)
            self.assertFalse(any(root.rglob("*seed_1")))
