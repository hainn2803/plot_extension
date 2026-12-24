"""Check the actual controlled train and evaluation commands without a GPU."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class GradualEpochsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = "mcqa_ablate_dim_full.sh"
        repo = Path(__file__).resolve().parents[1]
        shutil.copy(repo / self.script, self.root)
        for path in repo.glob("mcqa_*.py"):
            (self.root / path.name).touch()
        stub = self.root / "python3"
        stub.write_text('#!/bin/bash\necho "$@" >> commands\n')
        stub.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{temp.name}:{os.environ['PATH']}",
                        ROOT="runs", SEEDS="0", DIMS="64", STAGE="all")
        self.env.pop("GDAS_AP_EPOCHS", None)

    def launch(self, **overrides):
        subprocess.run(["bash", self.script], env={**self.env, **overrides},
                       cwd=self.root, check=True, capture_output=True)
        return [line.split() for line in (self.root / "commands").read_text().splitlines()]

    def test_twenty_epochs_share_at_and_evaluate_new_checkpoints(self):
        calls = self.launch()
        self.assertEqual([c[2] for c in calls[:3]], ["standard"] * 3)
        expected = ["020200", "202020", "222200", "222222"]
        self.assertEqual(len(calls), 8)
        for config, args in zip(expected, calls[3:7]):
            self.assertEqual(args[2:4], ["gradual", "runs/seed0/dim64/SDAS"])
            self.assertEqual(args[args.index("--result-dir") + 1], f"runs/seed0/dim64/GDAS_{config}_ep20")
            for var, epochs in (("at", "10"), ("ap", "20"), ("c", "20")):
                self.assertEqual(args[args.index(f"--{var}-epochs") + 1], epochs)
            self.assertEqual("".join(args[i + 1] for i, s in enumerate(args) if "-lambda-" in s), config)
        self.assertEqual(calls[-1][calls[-1].index("--configs") + 1:], [f"{c}_ep20" for c in expected])

    def test_legacy_evaluation(self):
        call, = self.launch(GDAS_AP_EPOCHS="10", STAGE="eval")
        self.assertEqual(call[call.index("--configs") + 1:], ["020200", "202020", "222200", "222222"])
