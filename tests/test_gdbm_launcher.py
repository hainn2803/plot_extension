"""Exercise the two-seed Slurm entry points with test binaries."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import mcqa_gdbm as g


class Launcher(unittest.TestCase):
    def test_submit_two_variants_by_two_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("mcqa_gdbm.py", "mcqa_mask_pipeline.py", "submit_gdbm.sh", "run_gdbm.slurm"):
                shutil.copy(Path(g.__file__).parent / name, root)
            env = dict(os.environ, PATH=tmp + ':' + os.environ["PATH"], SLURM_SUBMIT_DIR=tmp)
            for cmd, body in [("sbatch", 'echo "$@" >> jobs'), ("module", ":"), ("conda", ":"),
                              ("python", 'echo "$@" >> runs')]:
                path = root / cmd
                path.write_text("#!/bin/bash\n" + body + "\n")
                path.chmod(0o755)
            def submit(*args):
                return subprocess.run(["bash", "submit_gdbm.sh", *args], cwd=root, env=env,
                                      capture_output=True)

            def native_inputs(seed):
                src = root / g.parse_args(["--seed", str(seed)]).dbm_dir
                src.mkdir(parents=True)
                manifest = dict(seed=seed, feature_basis="native", method="dbm", output_space="full",
                                train_size=800, cal_size=400, readout_sizes=[1300,520],
                                batch_size=32, params={"epochs":10})
                (src/"run_manifest.json").write_text(json.dumps(manifest))
                for var, layer in {pair for cfg in g.GRID for pair in zip(g.ORDER, cfg)}:
                    for p in g.pipe.handle_paths(src, var, layer):
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(b"x")

            native_inputs(0)
            # Missing seed 1 must not leave two seed 0 jobs running.
            self.assertNotEqual(submit().returncode, 0)
            self.assertFalse((root/"jobs").exists())
            native_inputs(1)
            for bad in [("1", "3"), ("", "both"), ("1", "1", "2")]:
                self.assertNotEqual(submit(*bad).returncode, 0)
                self.assertFalse((root/"jobs").exists())
            cases = [((), (0, 1), (1,)), (("0",), (0,), (1,)), (("1",), (1,), (1,)),
                     (("1", "2"), (1,), (2,)), (("1", "both"), (1,), (1, 2))]
            for args, seeds, coefs in cases:
                proc = submit(*args)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                jobs = (root/"jobs").read_text().splitlines()
                tasks = [(v, seed, w) for seed in seeds for w in coefs for v in ("gdbm_r", "gdbm_o")]
                self.assertEqual(jobs, [f"--job-name={v}_w{w}_s{seed} run_gdbm.slurm {v} {seed} {w}"
                                        for v, seed, w in tasks])
                for job in jobs:
                    subprocess.run(["bash", *job.split()[1:]], env=env, cwd=root, check=True)
                self.assertEqual((root/"runs").read_text().splitlines(),
                                 [f"-u mcqa_gdbm.py --variant {v} --seed {seed} --epochs 20 --coef {w}"
                                  for v, seed, w in tasks])
                (root/"jobs").unlink()
                (root/"runs").unlink()
