"""Regression coverage for selecting a single saved TEST bank without Torch."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mcqa_eval_restore as restore


class RestoreBankTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parent = self.root / "seed0"
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def write_bank(self, dim, donor="same", seed=0, corrupt=False):
        path = self.parent / f"dim{dim}/evaluation_banks_full_recipient_v2/evaluation_pairs.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        banks = {}
        for family in restore.FAMILIES:
            banks[family] = {}
            for var in ("C", "AP", "AT"):
                kind = {"controlled": f"{var}_only", "extra": "C_AP_AT",
                        "invariance": f"{var}_invariance"}[family]
                row = dict(split="test", pair_type=kind, base_Y="A", base_AT="A",
                           base_color="red", source_color="red", base_AP=0, source_AP=0,
                           target_Y="A", source_prompt=str(dim) if var == "AT" else donor)
                row[f"Y_after_{var}_intervene"] = "A" if family == "invariance" else "B"
                banks[family][var] = [row] * 300
        checksum = restore.digest(banks)
        path.write_text(json.dumps(dict(seed=seed, banks=banks, pair_sha256="bad" if corrupt else checksum)))
        return path, checksum

    def identity(self, checksum):
        path = self.parent / "shared_evaluation_identity_full_recipient_v2.json"
        path.write_text(json.dumps(dict(seed=0, pair_sha256=checksum)))

    def choose(self, dim, *options):
        args = restore.parse_args(["--check-all", "--root", str(self.root), *options])
        pairs = restore.saved_pairs(args, dim)
        restore.validate_pairs(pairs)
        return pairs["controlled"]["C"][0]["source_prompt"]

    def test_shared_identity_beats_local_bank_for_all_dimensions(self):
        self.write_bank(32, "different")
        _, checksum = self.write_bank(128, "shared")
        self.identity(checksum)
        for dim in restore.DIMS:
            self.assertEqual(self.choose(dim), "shared")

    def test_stale_identity_but_only_unused_at_differs(self):
        self.write_bank(64)
        self.write_bank(256)
        self.identity("0" * 64)
        self.assertEqual(self.choose(256), "same")

    def test_wrong_seed_and_corruption_cannot_be_pinned(self):
        for options in ({"corrupt": True}, {"seed": 1}):
            path, _ = self.write_bank(32, **options)
            for pin in ([], ["--test-pairs", str(path)]):
                with self.subTest(**options, pin=pin), self.assertRaises(ValueError):
                    self.choose(32, *pin)

    def test_ambiguous_donors_need_explicit_bank(self):
        first, _ = self.write_bank(32, "first")
        second, _ = self.write_bank(64, "second")
        self.identity("0" * 64)
        with self.assertRaises(ValueError):
            self.choose(32)
        self.assertEqual(self.choose(64, "--test-pairs", str(first)), "first")
        with patch.dict(os.environ, MCQA_RESTORE_TEST_PAIRS=str(second)):
            self.assertEqual(self.choose(32), "second")
