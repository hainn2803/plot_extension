import csv
import itertools
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import dbm_lambda_sdas33 as grid
import mcqa_mask_pipeline as pipe
from dbm_sdas_grid import REQUIRED, BASIS


class LambdaGridTest(unittest.TestCase):
    def test_eval_only(self):
        expected = list(itertools.product([23, 24, 25], range(5, 16), [0]))
        with tempfile.TemporaryDirectory() as tmp:
            old = Path.cwd()
            try:
                os.chdir(tmp)
                for lam, basis in itertools.product(grid.LAMBDAS, grid.BASES):
                    src = Path("results_mcqa_dbm_lambda") / f"lambda_{lam}" / basis / "dbm_seed_0"
                    args = pipe.parse_args(["--methods", "dbm", *BASIS[basis]])
                    rows = []
                    for v, layer in REQUIRED:
                        for path in pipe.handle_paths(src, v, layer):
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(b"fixture")
                        rows.append(dict(variable=v, layer=layer, seed=0, dbm_lambda=lam))
                    pipe.write_csv(src / "summary.csv", rows)
                    pipe.write_json(src / "run_manifest.json", dict(seed=0, method="dbm",
                        feature_basis=args.feature_basis, pca_rank=args.pca_rank, output_space="full",
                        params=dict(dbm_regularization=float(lam), dbm_pca_mode=args.dbm_pca_mode)))
                with patch.object(grid.subprocess, "run") as submit:
                    grid.main(["submit"])
                self.assertEqual(submit.call_count, 12)
                runs = set()
                for call in submit.call_args_list:
                    cmd = call.args[0]
                    self.assertEqual(cmd[1], "--array=5")
                    self.assertEqual(cmd[3:5], ["run_mcqa_masks.slurm", "eval"])
                    args = pipe.parse_args(["--stage", *cmd[4:], "--methods", "dbm", "--seeds", "0"])
                    dst = pipe.run_dir(args, "dbm", 0)
                    runs.add(dst)
                    self.assertEqual(pipe.read_json(dst / "run_manifest.json")["params"]["dbm_regularization"],
                                     args.dbm_regularization)
                    with (dst / "selected_layers_dbm.csv").open() as f:
                        self.assertEqual([tuple(map(int, row.values())) for row in csv.DictReader(f)], expected)
                    self.assertTrue((dst / "trained_handles").is_symlink())
                self.assertEqual(len(runs), 12)
            finally:
                os.chdir(old)
