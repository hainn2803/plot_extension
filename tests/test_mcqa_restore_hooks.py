"""Exercise the three real DAS restoration hooks on a small CPU model."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_mcqa_mask_eval import tiny_model


class Letters:
    # Vocabulary IDs deliberately differ from the answer class IDs.
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(text.strip()) - ord("A") + 7]}

    def decode(self, ids):
        return " " + chr(ord("A") + ids[0] - 7)


class CopyC(torch.nn.Module):
    def forward(self, hidden):
        x = hidden.clone()
        x[:, -2] = hidden[:, -6]  # C -> fourth AP slot
        return x


class ChooseAT(torch.nn.Module):
    def forward(self, hidden):
        x = hidden.clone()
        # The second example bypasses AP. Restoring AP cannot recover its answer.
        bypass = hidden[:, -5, 1:2].bool()
        x[:, -1] = torch.where(bypass, hidden[:, -6], hidden[:, -2])
        return x


def make_bank(family):
    base = torch.tensor([0, 1, 0, 1, 0])
    source = base if family == "extra" else torch.tensor([1, 0, 0, 1, 1])
    gold = base.clone()
    if family == "controlled":
        gold[3] = 0  # Clean answer is wrong, yet the patch predicts the target.
    target = gold if family == "invariance" else 1 - gold
    bank = dict(pairs=[{} for _ in base], base_answer_label_ids=gold,
                intervention_targets={f"Y_after_{v}_intervene": target for v in ("C", "AP")})
    positions = ["color", "color_0", "color_1", "color_2", "color_3", "last_token"]
    for side, values in (("base", base), ("source", source)):
        ids = torch.zeros(5, 7, dtype=torch.long)
        ids[:, -6] = values
        ids[1, -5] = 1
        mask = torch.ones_like(ids)
        mask[:, 0] = (torch.arange(len(base)) + int(side == "source")) % 2
        bank[side + "_input_ids"] = ids
        bank[side + "_attention_mask"] = mask
        bank[side + "_position_by_id"] = {key: mask[:, 0] + i for i, key in enumerate(positions)}
    return bank


class TestRestoreHooks(unittest.TestCase):
    def test_mask_and_independent_restorations(self):
        model = tiny_model()
        model.model.layers[1] = CopyC()
        model.model.layers[2] = ChooseAT()
        with torch.no_grad():
            model.lm_head.weight.zero_()
            model.lm_head.weight[7:9].copy_(torch.eye(2))
        banks = {f: {v: make_bank(f) for v in ("C", "AP")}
                 for f in ("controlled", "extra", "invariance")}
        handles = {
            "C": (torch.eye(2), 0, "color", "c"),
            "AP": (torch.eye(8)[:, -2:], 1, [f"color_{i}" for i in range(4)], "ap"),
            "AT": (torch.eye(2), 2, "last_token", "at"),
        }
        with patch.dict(sys.modules, {
            "mcqa_neural_net": SimpleNamespace(load_gemma_model=None),
            "mcqa_constants": SimpleNamespace(NUM_CHOICES=4),
            "datasets": SimpleNamespace(load_from_disk=None),
        }), torch.no_grad():
            from mcqa_eval_restore import make_evaluator
            evaluate = make_evaluator(model, Letters(), banks, batch_size=2)
            result = evaluate(handles)
            # A different C basis at the same layer must invalidate direct predictions.
            inert = evaluate(dict(handles, C=(torch.zeros(2, 2), 0, "color", "inert")))

        c, ap = result["controlled"]["C"], result["controlled"]["AP"]
        self.assertFalse(c["clean_correct"][3])
        self.assertTrue(c["patched_correct"][3])
        self.assertEqual(c["eligible_indices"], [0, 1, 4])
        self.assertEqual(c["restored_correct"]["AP"], [True, False, True])
        self.assertEqual(c["n_restored"], {"AP": 2, "AT": 3})
        self.assertEqual(ap["eligible_indices"], [0, 4])
        self.assertEqual(ap["n_restored"], {"AT": 2})
        for var in ("C", "AP"):
            self.assertEqual(result["extra"][var]["eligible_indices"], [])
            self.assertEqual(result["invariance"][var]["eligible_indices"], list(range(5)))
        self.assertEqual(result["invariance"]["C"]["n_restored"], {"AP": 4, "AT": 5})
        self.assertEqual(result["invariance"]["AP"]["n_restored"], {"AT": 5})
        self.assertEqual(inert["controlled"]["C"]["eligible_indices"], [])
        self.assertEqual(inert["invariance"]["C"]["n_restored"], {"AP": 5, "AT": 5})
        self.assertTrue(all(not layer._forward_hooks for layer in model.model.layers))
