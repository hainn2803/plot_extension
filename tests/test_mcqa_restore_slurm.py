"""Run the MCQA Restore submission and job scripts without Slurm or a GPU."""
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class RestoreLauncherTests(unittest.TestCase):
    def test_independent_seed_zero_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for script in ("submit_mcqa_restore.sh", "eval_mcqa_restore.slurm"):
                shutil.copy(Path(__file__).resolve().parents[1] / script, root)
            job = (root / "eval_mcqa_restore.slurm").read_text()
            self.assertIn("#SBATCH --time=01:00:00", job)
            self.assertIn("#SBATCH --gres=gpu:1", job)
            self.assertNotIn("--array", job)
            self.assertNotIn("--dependency", job)
            for cmd, body in (("sbatch", 'echo "$@" >> jobs'), ("module", ":"), ("conda", ":"),
                              ("python", 'echo "$@" >> runs')):
                path = root / cmd
                path.write_text("#!/bin/bash\n" + body + "\n")
                path.chmod(0o755)
            env = dict(os.environ, PATH=tmp + ":" + os.environ["PATH"], SLURM_SUBMIT_DIR=tmp)

            def run(*args):
                return subprocess.run(["bash", *args], env=env, cwd=root, capture_output=True)

            self.assertEqual(run("submit_mcqa_restore.sh", "SDAS", "64").returncode, 2)
            for args in ((), ("GDAS-F", "64"), ("SDAS", "16"), ("GDAS-R", "128", "1")):
                self.assertEqual(run("eval_mcqa_restore.slurm", *args).returncode, 2)
            result = run("submit_mcqa_restore.sh")
            self.assertEqual(result.returncode, 0, result.stderr)
            tasks = list(itertools.product(("SDAS", "GDAS-R", "GDAS-O"), (32, 64, 128, 256)))
            jobs = (root / "jobs").read_text().splitlines()
            self.assertCountEqual(jobs, [
                f"--job-name=mcqa_restore_{m}_d{d} eval_mcqa_restore.slurm {m} {d}" for m, d in tasks
            ])
            for line in jobs:
                result = run(*line.split()[1:])
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertCountEqual((root / "runs").read_text().splitlines(), [
                f"-u mcqa_eval_restore.py --method {m} --dim {d} --seed 0" for m, d in tasks
            ])
