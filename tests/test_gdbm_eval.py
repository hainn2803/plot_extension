"""Exercise native DBM and gradual DBM evaluation on identical synthetic donors."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_mcqa_mask_eval import Letters, tiny_banks, tiny_model


def write_handle(root, name, var, layer, method, width):
    folder = root / "trained_handles" / name
    folder.mkdir(parents=True, exist_ok=True)
    cp = folder / f"das_{var.lower()}.pt"
    ro = folder / f"{var.lower()}_readout_LogisticRegression.pt"
    if not cp.exists():
        position = {"AT": "4", "AP": ["0", "1", "2", "3"], "C": "0"}[var]
        basis = torch.eye(8 if var == "AP" else 2, width)
        fields = {"basis": basis}
        if method != "dbm":
            gate = basis.sum(1) > 0
            fields = dict(basis_format="native_gate_v1", gate=gate,
                          basis_sha256=hashlib.sha256(gate.numpy().tobytes()).hexdigest())
        torch.save(dict(variable=var, layer=layer, method=method, feature_basis="native",
                        subspace_dim=width, seed=0, token_position=position, **fields), cp)
        torch.save({f"W_{var}": torch.zeros(2, width), f"b_{var}": torch.zeros(2),
                    "color_to_class": {"red": 0}}, ro)
    return cp, ro


class GradualMaskEval(unittest.TestCase):
    def test_matched_results_and_resume(self):
        with patch.dict(sys.modules, {
            "mcqa_neural_net": SimpleNamespace(load_gemma_model=None),
            "mcqa_constants": SimpleNamespace(NUM_CHOICES=4),
            "datasets": SimpleNamespace(load_from_disk=None),
        }):
            import mcqa_eval_all_settings as ev
        model = tiny_model()
        model.model.layers.append(torch.nn.Identity())
        tokenizer = Letters()
        configs = [(2, 1, 0), (3, 1, 0)]
        banks, recipients = {}, {}
        for setting, count, target in (("controlled", 1, 1), ("extra", 2, 0), ("invariance", 1, 0)):
            banks[setting], recipients[setting] = tiny_banks(count, target)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ev, "load_generated_dataset", return_value={}), \
                patch.object(ev, "make_banks", return_value=(banks, recipients, "pairs", "schedules")):
            args = SimpleNamespace(seed=0, data_path=tmp, controlled_size=1, extra_size=2,
                                   invariance_size=1, batch_size=2, output_space="full", force=False)
            src = Path(tmp) / "original"
            for at, ap, c in configs:
                for var, layer, width in (("AT", at, 2), ("AP", ap, 3), ("C", c, 1)):
                    write_handle(src, f"{var}_L{layer}", var, layer, "dbm", width)
            args.feature_basis = "native"
            ev.evaluate_masks(model, tokenizer, src, "dbm", configs, args)
            original = {cfg: ev.paths_for(src, "dbm", *cfg) for cfg in configs}
            for method in ("dbm", "gdbm_r", "gdbm_o"):
                root = Path(tmp) / method
                plan = {cfg: dict(original[cfg]) for cfg in configs}
                if method != "dbm":
                    for idx, cfg in enumerate(configs):
                        for var, layer in (("AP", 1), ("C", 0)):
                            plan[cfg][var] = write_handle(root, f"{cfg[0]}_{var}", var, layer, method, idx+1)
                ev.evaluate_gdbm(model, tokenizer, root, configs, args, plan, method)
                with patch.object(ev, "evaluate_bank", side_effect=AssertionError):
                    ev.evaluate_gdbm(model, tokenizer, root, configs, args, plan, method)
                for idx, cfg in enumerate(configs):
                    for folder in ev.MASK_FOLDERS.values():
                        file = Path(folder) / f"AT_L{cfg[0]}__AP_L1__C_L0" / "metrics.json"
                        result = json.loads((root / file).read_text())
                        baseline = json.loads((src / file).read_text())
                        self.assertEqual(result["method"], method)
                        self.assertEqual(result["metrics"]["AT"], baseline["metrics"]["AT"])
                        if method == "dbm":
                            self.assertEqual(result, baseline)
                        else:
                            self.assertEqual(result["widths"], {"AP": idx + 1, "AT": 2, "C": idx + 1})
                        self.assertTrue(all(key.endswith("_different") for metrics in
                                            result["recipient"].values() for key in metrics))
            with self.assertRaisesRegex(ValueError, "incompatible layer"):
                ev.evaluate_gdbm(model, tokenizer, Path(tmp) / "mixed", configs, args, original, "gdbm_o")
            with self.assertRaisesRegex(ValueError, "Wrong mask method"):
                ev.evaluate_gdbm(model, tokenizer, Path(tmp) / "mixed", configs[:1], args, original, "gdbm_o")
            with self.assertRaisesRegex(ValueError, "separate"):
                ev.evaluate_gdbm(model, tokenizer, src, configs, args, original, "dbm")
            settings = src / "evaluation_settings_different.json"
            settings.write_text(json.dumps({**json.loads(settings.read_text()), "pair_sha256": "bad"}))
            with self.assertRaisesRegex(RuntimeError, "differ from DBM"):
                ev.evaluate_gdbm(model, tokenizer, root, configs, args, plan, method)
