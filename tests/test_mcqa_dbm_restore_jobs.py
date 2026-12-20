"""Exercise DBM Restore submissions without Slurm, model files or GPUs."""

from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SUBMIT = "submit_mcqa_dbm_restore.sh"
WORKER = "eval_mcqa_dbm_restore.slurm"
EVAL = "mcqa_eval_dbm_restore.py"


class DBMRestoreJobsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, PATH=tmp.name + os.pathsep + os.environ["PATH"],
                        SLURM_SUBMIT_DIR=tmp.name, MCQA_RESTORE_TEST_PAIRS="shared pairs.json")
        for script in (SUBMIT, WORKER):
            shutil.copy(Path(__file__).resolve().parents[1] / script, self.root)
        for name, body in (
            ("module", ":"),
            ("conda", ":"),
            ("sbatch", 'echo "submit $*" >> calls'),
            ("python", """
                [[ "$MCQA_RESTORE_TEST_PAIRS" == "shared pairs.json" ]] || exit 1
                echo "python $*" >> calls
                [[ "$4 $6" != "$MISSING" ]]
            """),
        ):
            stub = self.root / name
            stub.write_text("#!/bin/bash\n" + body + "\n")
            stub.chmod(0o755)

    def shell(self, *args, check=True):
        return subprocess.run(["bash", *args], cwd=self.root, env=self.env, check=check,
                              capture_output=True, text=True)

    def calls(self):
        return (self.root / "calls").read_text().splitlines()

    def test_full_sweep(self):
        pairs = list(product(("0.1", "1", "10", "100"), ("native", "pca", "sae")))
        self.shell(SUBMIT)
        checks = [f"python {EVAL} --check --lambda {lam} --basis {basis} --seed 0" for lam, basis in pairs]
        submits = [f"submit --job-name=mcqa_restore_dbm_{basis}_{lam} {WORKER} {lam} {basis}" for lam, basis in pairs]
        self.assertEqual(self.calls(), checks + submits)
        script = (self.root / WORKER).read_text()
        self.assertIn("#SBATCH --gres=gpu:1", script)
        self.assertIn("#SBATCH --time=01:00:00", script)
        self.assertNotIn("--array", script)
        self.assertNotIn("--dependency", script)
        for lam, basis in pairs:
            self.shell(WORKER, lam, basis)
            self.assertEqual(self.calls()[-1], f"python -u {EVAL} --lambda {lam} --basis {basis} --seed 0")

    def test_no_submission_when_last_check_fails(self):
        self.env["MISSING"] = "100 sae"
        self.assertNotEqual(self.shell(SUBMIT, check=False).returncode, 0)
        self.assertEqual(len(self.calls()), 12)
        self.assertTrue(all(line.startswith("python ") for line in self.calls()))

    def test_invalid_input_and_single_job(self):
        for args in (("5",), ("10", "invalid"), ("1", "native", "extra")):
            self.assertNotEqual(self.shell(SUBMIT, *args, check=False).returncode, 0)
        self.assertFalse((self.root / "calls").exists())
        self.shell(SUBMIT, "10.0", "pca_std_rfull")
        self.assertEqual(self.calls(), [
            f"python {EVAL} --check --lambda 10 --basis pca --seed 0",
            f"submit --job-name=mcqa_restore_dbm_pca_10 {WORKER} 10 pca",
        ])
