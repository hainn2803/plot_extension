"""Calibration and search space from run_delta_mcqa_one_seed_unified_iia.sh."""
import unittest
import torch

from mcqa_mask_pipeline import parse_args
from mcqa_plot import VARIABLES, plot_candidates, shared_epsilon, signature_token_ids


class StageBTests(unittest.TestCase):
    def test_defaults(self):
        a = parse_args(["--methods", "plot", "--feature-basis", "pca"])
        self.assertEqual(a.plot_layer_top_k, 6)
        self.assertEqual(a.plot_layer_betas, [.1, .3, 1., 3.])
        self.assertEqual(a.plot_layer_epsilon, [.5, 1., 2., 4.])
        self.assertEqual(a.plot_epsilon, [.5, 1., 2., 4.])
        self.assertEqual(a.plot_top_k, [1, 2, 4])
        self.assertEqual(a.plot_strengths, [.5, 1., 2., 4.])
        self.assertEqual(a.plot_block_sizes, [16,32,48,64,128,144,192,256,288,384,576,768])
        self.assertEqual(a.plot_pca_bands, [1,2,4,8,16,32,64])
        self.assertEqual(a.batch_size, 64)
        self.assertIsNone(a.pca_rank)
        self.assertIsNone(a.plot_beta)
        self.assertEqual(a.plot_signature_mode, "family_label_delta_norm")

    def test_shared_epsilon_and_first_tie(self):
        scores = {"C": [.99, .60, .60], "AP": [.1, .92, .92], "AT": [.67, .99, .99]}
        eps = [.5, 1., 2.]
        best = {v: {e: {"cal_iia": x} for e, x in zip(eps, scores[v])} for v in VARIABLES}
        winner, trials = shared_epsilon(best, eps)
        self.assertEqual(winner, 1.)
        self.assertEqual(trials[1]["scores"]["C"], .6)

    def test_shared_epsilon_uses_best_layer_per_target_and_preserves_every_gate(self):
        from mcqa_mask_training import PlotSearch
        search = object.__new__(PlotSearch)
        search.args = parse_args(["--methods", "plot", "--plot-use-shortlist", "--plot-epsilon", ".5", "1"])
        layers = {"C": [0, 1], "AP": [1, 2], "AT": [2, 3]}
        # Epsilon .5 wins if one averages all sites or keeps only the first layer.
        # Epsilon 1 wins by the mean of each variable's best site.
        def fine(layer, var, root):
            return {eps: dict(cal_iia=score, selected=dict(site=[var, layer], epsilon=eps))
                    for eps, score in [(.5, .8), (1., .9 if layer == layers[var][-1] else .2)]}
        search.fine = fine
        plan = search.prepare(layers, None)
        self.assertEqual(plan["epsilon"], 1.)
        self.assertEqual(len(search.winners), 6)
        for v in VARIABLES:
            for layer in layers[v]:
                self.assertEqual(search.winners[v, layer], fine(layer, v, None)[1.])

    def test_nonuniform_band_coverage_and_strength(self):
        fit = dict(transport=torch.tensor([[.1, .2, .7]] * 3), epsilon=1., beta=None,
                   block_size=1, block_ids=torch.tensor([0, 1, 1, 2, 2]), num_bands=3,
                   hidden_size=5, signature_mode="family_label_delta_norm")
        gate, meta = next(plot_candidates(fit, "AP", [2], [4.]))
        torch.testing.assert_close(gate, torch.tensor([0., 2., 2., 7., 7.]) * (4/9))
        self.assertEqual(meta["num_bands"], 3)

    def test_space_and_bare_variants(self):
        def tokenizer(s, **kwargs):
            if s == " A":
                return {"input_ids": [0, 1]}
            return {"input_ids": [ord(s[-1]) + 100 * (len(s) - 1)]}
        ids = signature_token_ids(tokenizer)
        self.assertEqual(len(ids), 52)
        self.assertEqual(ids[:4], [65, 65, 166, 66])

    def test_frozen_layers_are_independent_per_seed(self):
        import tempfile
        import mcqa_mask_pipeline as pipeline
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(["--methods", "plot", "--result-root", tmp, "--stage", "select"])
            for seed in (0, 1):
                root = pipeline.run_dir(args, "plot", seed)
                root.mkdir(parents=True)
                manifest = dict(version=2, method="plot", seed=seed, feature_basis="native",
                                layers=list(range(6)), pca_rank=None, params={"plot_layer_top_k": 6})
                pipeline.write_json(root / "run_manifest.json", manifest)
                layers = dict(C=seed, AP=seed+2, AT=seed+4)
                pipeline.write_json(root / "coarse_layers.json", dict(
                    layers=manifest["layers"], signature=pipeline.stage_a_signature(manifest),
                    selected_layers=layers, shortlist={v: manifest["layers"] for v in VARIABLES}))
                rows = []
                for v, layer in layers.items():
                    for path in pipeline.handle_paths(root, v, layer):
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                    rows.append(dict(variable=v, layer=layer, seed=seed, cal_iia=.75))
                pipeline.write_csv(root / "summary.csv", rows)
            selections = pipeline.select_layers(args, "plot")
            for seed, s in enumerate(selections):
                self.assertEqual(s["seeds"], [seed])
                self.assertEqual(s["configs"], [dict(C_layer=seed, AP_layer=seed+2, AT_layer=seed+4)])
