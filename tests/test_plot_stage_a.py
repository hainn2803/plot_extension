"""Stage A tests for shared UOT selection and prescribed token sites."""

import unittest
from unittest.mock import patch

import torch

from mcqa_plot import VARIABLES, _transport, coarse_shortlist


class StageATests(unittest.TestCase):
    def test_joint_grid_caches_calibration_and_selects_one_layer(self):
        # Two candidates per row. The second can outperform the top mass.
        plans = {
            (0.5, 0.1): [0, 0, 0],
            (0.5, 1.0): [1, 0, 0],
            (2.0, 0.1): [0, 1, 1],
            (2.0, 1.0): [0, 0, 1],
        }

        def solve(cost, eps, beta):
            return torch.tensor([[0.1, 0.2, 0.0] if i == 0 else [0.0, 0.2, 0.1]
                                 for i in plans[eps, beta]])

        calls = []

        def score(var, layer):
            calls.append((var, layer))
            return {5: 0.8, 7: 0.2, 9: 1.0}[layer]

        with patch("mcqa_plot._transport", side_effect=solve):
            result = coarse_shortlist([5, 7, 9], torch.zeros(3, 3), [0.5, 2.0],
                                      [0.1, 1.0], 2, score)
        self.assertEqual([(t["epsilon"], t["beta"]) for t in result["trials"]], list(plans))
        self.assertEqual((result["epsilon"], result["selected_beta"]), (2.0, 0.1))
        self.assertEqual(result["selected_layers"], {"C": 5, "AP": 9, "AT": 9})
        self.assertEqual(result["shortlist"]["C"], [7, 5])
        self.assertAlmostEqual(result["trials"][2]["mean_best_cal_iia"], 2.8 / 3)
        self.assertEqual(result["trials"][2]["selected_layers"], result["selected_layers"])
        self.assertCountEqual(calls, [(v, l) for v in VARIABLES for l in (5, 7, 9)])
        self.assertEqual(len(result["full_layer_cal"]), 9)

    def test_each_site_uses_all_abstract_rows(self):
        # Matching rows are flat. The other rows at each token site determine
        # which layer incurs less competition for mass.
        cost = torch.zeros(3, 3, 2)
        for i in range(3):
            cost[i, :, i % 2] = 6.0
            cost[i, i] = 0.0
        result = coarse_shortlist([8, 4], cost, 0.5, [1.0], 2, lambda v, l: 0.5)
        self.assertEqual(result["selected_layers"], {"C": 8, "AP": 4, "AT": 8})
        trial = result["trials"][0]
        for i, var in enumerate(VARIABLES):
            expected = _transport(cost[i], 0.5, 1.0).tolist()
            self.assertEqual(trial["transport_by_site"][var], expected)
            self.assertEqual(trial["transport"][i], expected[i])

    def test_stable_ties_and_shortlist_restriction(self):
        def score(var, layer):
            self.assertIn(layer, (9, 3))
            return 0.5

        result = coarse_shortlist([9, 3, 1], torch.zeros(3, 3), [2., 1.], [1., 0.1], 2, score)
        self.assertEqual((result["epsilon"], result["selected_beta"]), (2., 1.))
        self.assertEqual(result["selected_layers"], dict.fromkeys(VARIABLES, 9))

    def test_invalid_grid_and_calibration(self):
        for cost, eps, beta, cal in [(torch.zeros(2, 3, 1), 1., 1., 1.),
                                     (torch.zeros(3, 1), [], 1., 1.),
                                     (torch.zeros(3, 1), 1., None, 1.),
                                     (torch.zeros(3, 1), 1., 1., float("nan"))]:
            with self.assertRaises(ValueError):
                coarse_shortlist([0], cost, eps, [beta], 1, lambda v, l: cal)
