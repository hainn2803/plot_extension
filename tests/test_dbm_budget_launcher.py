"""Dry-run both DBM launchers through the actual Slurm script and CLI parser."""
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import mcqa_mask_pipeline as pipeline


class BudgetLauncherTests(unittest.TestCase):
    def tasks(self, launcher, seed=0):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for script in (launcher, "run_mcqa_masks.slurm"):
                shutil.copy(Path(pipeline.__file__).parent / script, root)
            for cmd, body in (("sbatch", 'echo "$@" >> jobs'), ("module", ":"), ("conda", ":"),
                              ("python", 'printf "%s\\n" "$@"')):
                path = root / cmd
                path.write_text("#!/bin/bash\n" + body + "\n")
                path.chmod(0o755)
            env = dict(os.environ, PATH=tmp + ":" + os.environ["PATH"], SLURM_SUBMIT_DIR=tmp)
            subprocess.run(["bash", launcher, str(seed)], env=env, cwd=root, check=True, capture_output=True)
            for job in (root / "jobs").read_text().splitlines():
                fields = job.split()
                self.assertNotIn("--dependency", job)
                self.assertNotIn("-d", fields)
                self.assertEqual([s for s in fields if s.startswith("--array")], [f"--array={seed}"])
                script = fields[fields.index("run_mcqa_masks.slurm"):]
                self.assertEqual(script[1], "dbm_all")
                argv = subprocess.check_output(["bash", *script], text=True, cwd=root,
                                               env=dict(env, SLURM_ARRAY_TASK_ID=str(seed))).splitlines()
                self.assertEqual(argv[:2], ["-u", "mcqa_mask_pipeline.py"])
                args = pipeline.parse_args(argv[2:])
                self.assertEqual((args.methods, args.stage, args.seeds), (["dbm"], "all", [seed]))
                self.assertEqual((args.epochs, args.layers, args.threshold_pct), (10, "all", 5))
                if args.feature_basis == "pca":
                    self.assertEqual((args.dbm_pca_mode, args.pca_rank), ("standardized", None))
                yield args

    def test_topk(self):
        tasks = list(self.tasks("submit_dbm_topk.sh"))
        self.assertCountEqual([(a.feature_basis, a.dbm_top_k) for a in tasks],
                              itertools.product(("native", "pca", "sae"), (64, 128)))
        for a in tasks:
            self.assertEqual(a.result_root, Path("results_mcqa_dbm_topk") / f"d{a.dbm_top_k}")

    def test_sparse(self):
        tasks = list(self.tasks("submit_dbm_targets.sh"))
        self.assertCountEqual([a.feature_basis for a in tasks], ["native", "pca", "sae"])
        for a in tasks:
            self.assertIsNone(a.dbm_top_k)
            self.assertEqual(a.result_root, Path("results_mcqa_dbm_sparse"))
            self.assertEqual(a.dbm_targets, [64, 128])
            self.assertEqual(a.dbm_lambdas, [.1, 1., 10., 100.])
            self.assertEqual(a.dbm_refine, 2)

    def test_fixed_lambda(self):
        for seed in (0, 1):
            jobs = list(self.tasks("submit_dbm_sparse.sh", seed))
            self.assertCountEqual([(a.feature_basis, a.dbm_regularization) for a in jobs],
                                  itertools.product(("native", "pca", "sae"), (.1, 1., 10., 100.)))
            for a in jobs:
                self.assertIsNone(a.dbm_targets)
                self.assertIsNone(a.dbm_top_k)
                self.assertIsNone(a.dbm_refine)
                self.assertEqual(a.result_root, Path("results_mcqa_dbm_lambda") / f"lambda_{a.dbm_regularization:g}")
