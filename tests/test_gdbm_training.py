"""Exercise native G-DBM with a tiny differentiable C -> AP -> AT model."""

import unittest
from types import SimpleNamespace

import torch

from mcqa_dbm import collect_source_states, mask_accuracy, run_mask_intervention
from mcqa_gdbm_training import _predictions, train_gdbm
from mcqa_mask_training import POSITIONS

try:
    from test_mask_pipeline import TinyModel, Tokenizer
except ModuleNotFoundError:
    from tests.test_mask_pipeline import TinyModel, Tokenizer


def make_bank(var):
    ids = torch.zeros(3, 19, dtype=torch.long)
    ids[:, [6, 9, 12, 15]] = torch.arange(4)
    ids[:, [8, 11, 14, 17]] = torch.arange(4)
    source = ids.clone()
    if var == "C":
        source[:, 2] = 1
    source[:, [6, 9]] = torch.tensor([1, 0])
    if var == "AP":
        source[:, [8, 11]] = torch.tensor([1, 0])
    positions = {"color": 2, "color_0": 8, "color_1": 11, "color_2": 14,
                 "color_3": 17, "last_token": 18}
    by_id = {k: torch.full((3,), i, dtype=torch.long) for k, i in positions.items()}
    targets = {f"{dst}_after_{var}_intervene": torch.ones(3, dtype=torch.long)
               for dst in ("Y", "AP", "AT")}
    return dict(base_input_ids=ids, source_input_ids=source,
                base_attention_mask=torch.ones_like(ids), source_attention_mask=torch.ones_like(ids),
                base_position_by_id=by_id, source_position_by_id=by_id,
                pair_types=[var + "_only"] * 3, intervention_targets=targets)


class GDBMTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.model = TinyModel().eval().requires_grad_(False)
        self.tokenizer = Tokenizer()
        self.layers = dict(C=0, AP=1, AT=2)
        self.deps = {
            "AT": (torch.eye(4), torch.eye(4), torch.zeros(4)),
            "AP": (torch.eye(16), torch.eye(4).repeat_interleave(4, dim=1) / 4, torch.zeros(4)),
        }

    def test_each_enabled_term_propagates_through_frozen_handles(self):
        for var in ("AP", "C"):
            layer = self.layers[var]
            pos = POSITIONS[var]
            bank = make_bank(var)
            source = collect_source_states(self.model, bank, layer, pos, 2)
            gate = torch.full((source.flatten(1).size(1),), .5, requires_grad=True)
            weights = {"AT": (2., 2.)} if var == "AP" else {"AP": (2., 2.), "AT": (0., 2.)}
            preds = _predictions(self.model, bank, source, gate, var, self.layers,
                                 self.deps, weights, None)
            baseline = run_mask_intervention(self.model, bank, source, gate, layer, None, pos)
            torch.testing.assert_close(preds["iia"], baseline)
            for key, value in preds.items():
                grad, = torch.autograd.grad(value[:, 1].sum(), gate, retain_graph=True)
                self.assertGreater(float(grad.abs().sum()), 0, key)
            self.assertTrue(all(not layer._forward_hooks for layer in self.model.model.layers))

    def test_train_variants_and_rescore_hard_mask(self):
        cases = [
            ("AP", "gdbm_r", {"AT": (0., 2.)}, {"iia", "readout_AT"}),
            ("AP", "gdbm_o", {"AT": (2., 2.)}, {"iia", "replay_AT", "readout_AT"}),
            ("C", "gdbm_r", {"AP": (0., 2.), "AT": (0., 2.)}, {"iia", "readout_AP", "readout_AT"}),
            ("C", "gdbm_o", {"AP": (2., 2.)}, {"iia", "replay_AP", "readout_AP"}),
        ]
        for var, variant, weights, expected in cases:
            args = SimpleNamespace(variant=variant, epochs=2, seed=0, batch_size=2,
                                   train_batch_size=2, lr=.01, output_space="full")
            bank = make_bank(var)
            layers = {k: v for k, v in self.layers.items() if v >= self.layers[var]}
            deps = {k: tuple(x.clone().requires_grad_(True) for x in self.deps[k]) for k in weights}
            ckpt = train_gdbm(self.model, self.tokenizer, bank, bank, var, layers, deps, weights, args)
            self.assertEqual(set(ckpt["cal_metrics"]), expected)
            self.assertEqual(ckpt["cal_score"], min(ckpt["cal_metrics"].values()))
            self.assertEqual(ckpt["cal_iia"], 1.)
            self.assertEqual(ckpt["best_epoch"], 1 if var == "AP" else 2)
            self.assertEqual(ckpt["history"][-1]["temperature"], .01)
            self.assertTrue(torch.equal(ckpt["gate"], ckpt["mask_logits"] > 0))
            self.assertTrue(all(x.grad is None for values in deps.values() for x in values))
            self.assertTrue(all(x.grad is None for x in self.model.parameters()))
            source = collect_source_states(self.model, bank, ckpt["layer"], POSITIONS[var], 2)
            score = mask_accuracy(self.model, self.tokenizer, bank, source, ckpt["gate"],
                                  ckpt["layer"], POSITIONS[var], var, 2)
            self.assertEqual(score, ckpt["cal_iia"])
            self.assertTrue(all(not layer._forward_hooks for layer in self.model.model.layers))
