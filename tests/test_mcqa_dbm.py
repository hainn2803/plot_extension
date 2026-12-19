"""CPU regression tests for MCQA single- and joint-token gates and DBM."""

import unittest
from types import SimpleNamespace

import torch

from mcqa_dbm import (
    collect_source_states, fit_pca, fit_site_pca, gate_to_basis, mask_accuracy,
    run_mask_intervention, train_dbm,
)


POSITIONS = [f"color_{j}" for j in range(4)]


class Alphabet:
    # A-Z correspond to vocabulary ids 2-27, so az and full targets differ.
    def __call__(self, text, **kwargs):
        return {"input_ids": [2 + ord(text.strip()) - ord("A")]}

    def decode(self, ids):
        return chr(ord("A") + ids[0] - 2)


class TupleLayer(torch.nn.Module):
    def forward(self, x):
        return x, "preserve"


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([TupleLayer()])

    def forward(self, input_ids, attention_mask, **kwargs):
        h, aux = self.layers[0](torch.nn.functional.one_hot(input_ids, 3).float())
        if aux != "preserve":
            raise ValueError("Lost extra layer outputs")
        scores = (h * attention_mask[..., None]).sum(1, keepdim=True)
        return SimpleNamespace(last_hidden_state=scores.expand_as(h))


class Tiny(torch.nn.Module):
    config = SimpleNamespace(hidden_size=3)

    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.lm_head = torch.nn.Linear(3, 28, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[2:5].copy_(torch.eye(3))


def make_bank(var):
    # Each row has a different left-padding offset.
    ids = torch.tensor([[2, 2, 0, 0, 0, 0], [2, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]])
    mask = (ids != 2).long()
    source = torch.where(mask.bool(), 1 - ids, ids)
    source[:, -1] = 2
    positions = {k: torch.full((3,), i) for i, k in enumerate(POSITIONS)}
    positions.update(color=torch.zeros(3, dtype=torch.long), last_token=mask.sum(1) - 1)
    return dict(base_input_ids=ids, base_attention_mask=mask, base_position_by_id=positions,
                source_input_ids=source, source_attention_mask=mask, source_position_by_id=positions,
                pair_types=[f"{var}_only"] * 3,
                intervention_targets={f"Y_after_{var}_intervene": torch.tensor([1, 0, 1])})


class TestDBM(unittest.TestCase):
    def setUp(self):
        self.model = Tiny().eval().requires_grad_(False)
        self.tokenizer = Alphabet()

    def test_gate_matches_weighted_q_in_both_token_layouts(self):
        for pos in ("color", "last_token", POSITIONS):
            bank = make_bank("AP")
            source = collect_source_states(self.model, bank, 0, pos, 2)
            flat_width = 3 if isinstance(pos, str) else 12
            u = torch.linalg.qr(torch.randn(flat_width, 2, generator=torch.Generator().manual_seed(3))).Q
            for components in (None, u):
                gate = torch.linspace(.5, 1.5, flat_width if components is None else 2,
                                      requires_grad=True)
                logits = run_mask_intervention(self.model, bank, source, gate, 0, [2, 3, 4],
                                               pos, components)
                h = torch.nn.functional.one_hot(bank["base_input_ids"], 3).float()
                attention = bank["base_attention_mask"]
                clean = (h * attention[..., None]).sum(1)
                pad = (attention == 0).sum(1)
                coords = POSITIONS if isinstance(pos, list) else [pos]
                orig = torch.cat([h[torch.arange(3), pad + bank["base_position_by_id"][k]]
                                  for k in coords], 1)
                q = gate_to_basis(gate, components)
                delta = (source.flatten(1) - orig) @ q @ q.T
                expected = clean + delta.reshape(3, -1, 3).sum(1)
                torch.testing.assert_close(logits, expected)
                logits.square().sum().backward()
                self.assertGreater(float(gate.grad.abs().sum()), 0)
                self.assertFalse(self.model.model.layers[0]._forward_hooks)

    def test_empty_gate_and_cleanup_on_failure(self):
        self.assertFalse(gate_to_basis(torch.zeros(12)).any())
        bank = make_bank("C")
        with self.assertRaises(ValueError):
            run_mask_intervention(self.model, bank, torch.zeros(3, 3), torch.zeros(2),
                                  0, None, "color")
        # Fail after the layer hook is installed (invalid vocabulary id).
        with self.assertRaises(IndexError):
            run_mask_intervention(self.model, bank, torch.zeros(3, 3), torch.zeros(3),
                                  0, [99], "color")
        self.assertFalse(self.model.model.layers[0]._forward_hooks)

    def test_site_pca_and_effective_rank(self):
        for shape in ((7, 13), (13, 7)):
            x = torch.randn(*shape, generator=torch.Generator().manual_seed(71))
            u = fit_pca(x, 3)
            expected = torch.linalg.svd(x.double() - x.double().mean(0), full_matrices=False).Vh[:3]
            torch.testing.assert_close(u @ u.T, (expected.T @ expected).float())
            self.assertEqual(fit_pca(x, None).shape[1], min(shape[0] - 1, shape[1]))
        banks = {v: make_bank(v) for v in ("C", "AP", "AT")}
        u = fit_site_pca(self.model, banks, 0, POSITIONS, 512, 2)
        self.assertEqual(u.shape[0], 12)
        self.assertLess(u.shape[1], 12)
        torch.testing.assert_close(u.T @ u, torch.eye(u.size(1)))
        banks["C"]["pair_types"][0] = "C_AP_AT"
        with self.assertRaisesRegex(ValueError, "controlled"):
            fit_site_pca(self.model, banks, 0, POSITIONS, 512, 2)

    def test_hard_checkpoint_can_be_rescored_for_all_feature_bases(self):
        class ToySae:
            feature_dim = 24

            def patch(self, base, source, gate):
                return base + (source - base) * gate[:12]

        bank = make_bank("AP")
        donor = collect_source_states(self.model, bank, 0, POSITIONS, 2)
        for basis in (None, torch.eye(12), ToySae()):
            for space in ("az", "full"):
                ckpt = train_dbm(self.model, self.tokenizer, bank, bank, 0, "AP",
                                 POSITIONS, 2, .01, 2, 2, 0, components=basis, output_space=space)
                self.assertEqual(ckpt["gate"].dtype, torch.bool)
                self.assertIs(ckpt["basis"] is None, isinstance(basis, ToySae))
                self.assertEqual(ckpt["best_epoch"], 1)
                self.assertEqual(ckpt["history"][-1]["temperature"], .01)
                score = mask_accuracy(self.model, self.tokenizer, bank, donor, ckpt["gate"],
                                      0, POSITIONS, "AP", 2, space, basis)
                self.assertEqual(score, 1.)
                self.assertEqual(ckpt["cal_iia"], score)
                self.assertFalse(self.model.model.layers[0]._forward_hooks)
