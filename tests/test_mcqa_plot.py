"""CPU checks for the MCQA coarse layer and fine feature PLOT steps."""

import unittest

import torch

from mcqa_plot import VARIABLES, _transport, coarse_shortlist, fit_plot, plot_candidates, plot_cost


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.labels = {
            "C": ([0, 1], [1, 17]),
            "AP": ([2, 4, 22], [25, 5, 7]),
            "AT": ([1], [2]),
        }

    def logits(self, var, mask):
        # Each of the three blocks reproduces exactly one controlled swap.
        base, target = [torch.eye(26)[ids] for ids in self.labels[var]]
        if mask is None:
            return base
        i = 2 * VARIABLES.index(var)
        return base + 3 + mask[..., i, None, None] * (target - base)

    def test_resume_mid_family_does_not_double_count(self):
        import mcqa_plot as plot
        labels = {v: (torch.tensor([0]), torch.tensor([1])) for v in plot.VARIABLES}
        def logits(var, gate):
            strength = 0. if gate is None else float(gate[:20].sum())
            return torch.tensor([[0., strength]])
        states = []
        expected = plot.fit_plot(40, 1, logits, labels, save_progress=states.append)
        self.assertEqual(states[2]["completed"], 64)
        actual = plot.fit_plot(40, 1, logits, labels, resume=states[2])
        torch.testing.assert_close(actual["cost"], expected["cost"])
        torch.testing.assert_close(actual["transport"], expected["transport"])

    def test_joint_matching_and_batched_masks(self):
        fit = fit_plot(5, 2, self.logits, self.labels)
        torch.testing.assert_close(fit["cost"], 2 * (1 - torch.eye(3)))
        for i, var in enumerate(VARIABLES):
            gate, meta = next(plot_candidates(fit, var, (1,), (2.,)))
            self.assertEqual(meta["block_indices"], [i])
            torch.testing.assert_close(gate, 2. * (torch.arange(5) // 2 == i))
        batched = fit_plot(5, 2, self.logits, self.labels, mask_batch_size=2)
        torch.testing.assert_close(fit["transport"], batched["transport"])

    def test_single_site_marginals_and_partial_last_block(self):
        full = plot_cost(5, 5, self.logits, self.labels)
        torch.testing.assert_close(full, torch.full((3, 1), 2.))
        for beta in (None, 0.1, 3.):
            single = fit_plot(5, 8, self.logits, self.labels, beta=beta)
            torch.testing.assert_close(single["transport"], torch.full_like(full.double(), 1/3))
            candidates = list(plot_candidates(single, "AP", (1, 2, 4), (1.,)))
            self.assertEqual(len(candidates), 1)
            expected = 1 if beta is None else 1/3
            torch.testing.assert_close(candidates[0][0], torch.ones(5) * expected)

    def test_weighted_soft_gate_and_stable_ties(self):
        fit = fit_plot(5, 2, self.logits, self.labels)
        fit["transport"] = _transport(2. * (1 - torch.eye(3)), 1.)
        gate, meta = next(plot_candidates(fit, "AT", (2,), (1.,)))
        self.assertEqual(meta["block_indices"], [2, 0])
        self.assertGreater(gate[4], gate[0])
        self.assertAlmostEqual(float(gate[::2].sum()), 1., places=6)
        self.assertEqual(gate[2], 0.)

    def test_sinkhorn_matches_independent_scaling_iterations(self):
        cost = torch.tensor([[0., .7, 3., 1.], [.1, 4., 2., .5], [.4, .1, 2., .7]],
                            dtype=torch.float64)
        for beta in (None, 0.1, 0.3, 1., 3.):
            kernel = torch.exp(-cost / 0.5)
            rho = 1. if beta is None else beta / (beta + .5)
            v = torch.ones_like(cost[0])
            for _ in range(500):
                u = (1 / 3) / (kernel @ v)
                v = (.25 / (kernel.T @ u)) ** rho
            expected = u[:, None] * kernel * v[None, :]
            mass = _transport(cost, 0.5, beta)
            torch.testing.assert_close(mass, expected, rtol=1e-8, atol=1e-10)
            torch.testing.assert_close(mass.sum(1), torch.ones_like(u) / 3)
            if beta is None:
                torch.testing.assert_close(mass.sum(0), torch.ones_like(v) / 4)
            else:
                self.assertGreater(mass.sum(0).std().item(), 0.01)

    def test_coarse_uot_shortlists_and_cal_cache(self):
        layers = [2, 5, 8, 9, 11, 14, 15, 16]
        cost = torch.ones(3, len(layers))
        for row in range(3):
            cost[row, row] = 0
        calls = []

        def score(var, layer):
            calls.append((var, layer))
            return 0.5

        result = coarse_shortlist(layers, cost, 0.5, [0.1, 0.3, 1., 3.], 6, score)
        for i, var in enumerate(VARIABLES):
            selected = result["shortlist"][var]
            self.assertEqual(len(selected), 6)
            self.assertEqual(selected[0], layers[i])
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(result["selected_beta"], 0.1)
        all_ties = coarse_shortlist(layers, cost * 0, 0.5, [1.], 2, score)
        self.assertTrue(all(row == layers[:2] for row in all_ties["shortlist"].values()))

    def test_optional_transition_groups_prevent_cancellation(self):
        self.labels["AP"] = ([3, 4], [4, 3])
        with self.assertWarnsRegex(UserWarning, "mean label delta is zero"):
            fit_plot(5, 2, self.logits, self.labels)
        fit = fit_plot(5, 2, self.logits, self.labels,
                       signature_mode="transition_label_delta_norm")
        torch.testing.assert_close(fit["cost"], 2 * (1 - torch.eye(3)))

    def test_invalid_training_inputs(self):
        self.labels["C"] = ([1], [1])
        with self.assertRaisesRegex(ValueError, "controlled C_only"):
            fit_plot(5, 2, self.logits, self.labels)
        with self.assertRaisesRegex(ValueError, "beta"):
            _transport(torch.ones(3, 8), 0.5, 0.)


if __name__ == "__main__":
    unittest.main()
