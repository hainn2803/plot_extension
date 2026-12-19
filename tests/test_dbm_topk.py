"""DBM feature budgets, straight-through gradients and hard CAL masks."""

import unittest
from unittest.mock import patch

import torch

import mcqa_dbm as dbm

try:
    from test_mcqa_dbm import Alphabet, POSITIONS, Tiny, make_bank
except ModuleNotFoundError:
    from tests.test_mcqa_dbm import Alphabet, POSITIONS, Tiny, make_bank


class DBMTopKTests(unittest.TestCase):
    def test_exact_budget_even_with_ties_and_nonpositive_logits(self):
        for width in (1599, 2304, 4 * 2304, 16384, 65536):
            for k in (64, 128):
                with self.subTest(width=width, k=k):
                    scores = torch.full((width,), -2.)
                    scores[-1] = -1.
                    expected = torch.arange(width) < k - 1
                    expected[-1] = True
                    hard = dbm.hard_mask(scores, k)
                    self.assertEqual(hard.dtype, torch.bool)
                    self.assertTrue(torch.equal(hard, expected))
                    self.assertTrue(torch.equal(dbm.training_mask(scores, .1, k), expected.float()))

    def test_invalid_budgets(self):
        for k in (-1, 0, 5, 1.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                dbm.hard_mask(torch.zeros(4), k)

    def test_straight_through_gradient_includes_unselected_coordinates(self):
        scores = torch.tensor([-.2, .3, 0., .4], requires_grad=True)
        soft = torch.sigmoid(scores / .5)
        self.assertTrue(torch.equal(dbm.training_mask(scores, .5), soft))
        self.assertTrue(torch.equal(dbm.hard_mask(scores), scores > 0))
        gate = dbm.training_mask(scores, .5, 2)
        self.assertTrue(torch.equal(gate, torch.tensor([0., 1., 0., 1.])))
        weights = torch.tensor([2., -3., 5., 7.])
        (gate * weights).sum().backward()
        torch.testing.assert_close(scores.grad, weights * soft * (1 - soft) / .5)
        self.assertTrue((scores.grad[gate == 0] != 0).all())

    def test_one_joint_ap_budget_during_training_calibration_and_rescoring(self):
        model, tokenizer, bank = Tiny(), Alphabet(), make_bank("AP")
        k = 2
        with patch.object(dbm, "run_mask_intervention", wraps=dbm.run_mask_intervention) as run:
            ckpt = dbm.train_dbm(model, tokenizer, bank, bank, 0, "AP", POSITIONS,
                                 2, .01, 2, 2, 0, top_k=k)
        self.assertEqual({call.args[3].requires_grad for call in run.call_args_list}, {True, False})
        for call in run.call_args_list:
            gate = call.args[3]
            self.assertEqual(gate.shape, (4 * 3,))
            self.assertEqual(gate.sum().item(), k)
            self.assertTrue(((gate == 0) | (gate == 1)).all())
        self.assertEqual([r["selected_feature_count"] for r in ckpt["history"]], [k, k])
        self.assertEqual(ckpt["dbm_top_k"], k)
        self.assertEqual(ckpt["subspace_dim"], k)
        self.assertEqual(ckpt["basis"].shape, (4 * 3, k))
        self.assertTrue(torch.equal(ckpt["gate"], dbm.hard_mask(ckpt["mask_logits"], k)))
        torch.testing.assert_close(ckpt["basis"].sum(1), ckpt["gate"].float())
        source = dbm.collect_source_states(model, bank, 0, POSITIONS, 2)
        score = dbm.mask_accuracy(model, tokenizer, bank, source, ckpt["gate"], 0, POSITIONS, "AP", 2)
        self.assertEqual(score, ckpt["cal_iia"])
        self.assertEqual(score, max(r["cal_iia"] for r in ckpt["history"]))

    def test_standardized_pca_budget_is_over_joint_components(self):
        model, tokenizer, bank = Tiny(), Alphabet(), make_bank("AP")
        pcs = dbm.fit_dbm_pca(model, bank, "AP", 0, POSITIONS, None, 2)
        self.assertEqual(pcs.shape, (12, 5))  # 4 positions x 3 features, 2N - 1 PCs
        args = (model, tokenizer, bank, bank, 0, "AP", POSITIONS, 2, .01, 2, 2, 0)
        with self.assertRaises(ValueError):
            dbm.train_dbm(*args, components=pcs, top_k=6)
        ckpt = dbm.train_dbm(*args, components=pcs, top_k=2)
        gate = ckpt["gate"]
        self.assertEqual(gate.shape, (5,))
        self.assertEqual(gate.sum().item(), 2)
        self.assertEqual([r["selected_feature_count"] for r in ckpt["history"]], [2, 2])
        torch.testing.assert_close(ckpt["basis"], pcs[:, gate], rtol=0, atol=0)
        source = dbm.collect_source_states(model, bank, 0, POSITIONS, 2)
        score = dbm.mask_accuracy(model, tokenizer, bank, source, gate, 0, POSITIONS,
                                  "AP", 2, components=pcs)
        self.assertEqual(score, ckpt["cal_iia"])
