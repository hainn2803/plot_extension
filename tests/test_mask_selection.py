"""Cross-seed CAL selection and stale/partial result guards (no GPU)."""

import tempfile
import unittest

import mcqa_mask_pipeline as pipeline


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = pipeline.parse_args(["--result-root", tmp.name, "--stage", "select"])
        self.layers = list(range(5))
        self.scores = {"C": [1., .95, .1, .1, .1],
                       "AP": [.1, .8, 1., .95, .1],
                       "AT": [.1, .1, .1, .7, .9]}

    def make(self, method):
        for seed in self.args.seeds:
            root = pipeline.run_dir(self.args, method, seed)
            root.mkdir(parents=True)
            manifest = dict(method=method, seed=seed, feature_basis="native", pca_rank=None,
                            layers=self.layers, params={"plot_layer_top_k": 2})
            pipeline.write_json(root / "run_manifest.json", manifest)
            chosen = {v: self.layers for v in self.scores}
            if method == "plot":
                chosen = {"C": [0, 1 + seed], "AP": [2, 3], "AT": [3, 4]}
                pipeline.write_json(root / "coarse_layers.json", dict(
                    layers=self.layers, shortlist=chosen, signature=pipeline.stage_a_signature(manifest)))
            rows = []
            for var in chosen:
                for layer in chosen[var]:
                    for path in pipeline.handle_paths(root, var, layer):
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                    score = self.scores[var][layer]
                    if var == "C" and layer == 1:
                        score = 1. if seed == 0 else .90
                    rows.append(dict(variable=var, layer=layer, seed=seed, cal_iia=score))
            pipeline.write_csv(root / "summary.csv", rows)
        return root, rows

    def test_cross_seed_threshold_inclusive_and_complete(self):
        root, rows = self.make("dbm")
        choice = pipeline.select_layers(self.args, "dbm")
        self.assertEqual(choice["layers"], {"C": [0, 1], "AP": [2, 3], "AT": [4]})
        self.assertEqual(len(choice["configs"]), 4)
        for bad in (rows[:-1], rows + rows[:1]):
            pipeline.write_csv(root / "summary.csv", bad)
            with self.assertRaises(ValueError):
                pipeline.select_layers(self.args, "dbm")

    def test_uot_intersection_skips_partial_seeds(self):
        self.make("plot")
        choice = pipeline.select_layers(self.args, "plot")
        self.assertEqual(choice["layers"]["C"], [0])
        self.assertEqual(len(choice["configs"]), 2)

    def test_staged_shortlists_use_per_seed_feature_scores(self):
        self.make("plot")
        for seed in self.args.seeds:
            root = pipeline.run_dir(self.args, "plot", seed)
            manifest = pipeline.read_json(root / "run_manifest.json")
            manifest["version"] = 2
            manifest["params"]["plot_use_shortlist"] = True
            coarse = pipeline.read_json(root / "coarse_layers.json")
            coarse.update(signature=pipeline.stage_a_signature(manifest),
                          selected_layers={"C": 0, "AP": 2, "AT": 3})
            pipeline.write_json(root / "run_manifest.json", manifest)
            pipeline.write_json(root / "coarse_layers.json", coarse)
        first, second = pipeline.select_layers(self.args, "plot")
        # AP3 lies exactly 5 pp below AP2. AT4 beats the Stage A winner AT3.
        self.assertEqual(first["layers"], dict(C=[0, 1], AP=[2, 3], AT=[4]))
        self.assertEqual(second["layers"], dict(C=[0], AP=[2, 3], AT=[4]))
        self.assertEqual([len(s["configs"]) for s in (first, second)], [4, 2])
        self.assertEqual([s["seeds"] for s in (first, second)], [[0], [1]])

    def test_no_valid_chain(self):
        self.scores["AT"] = [1., 0., 0., 0., 0.]
        self.make("dbm")
        with self.assertRaisesRegex(ValueError, "No C < AP < AT"):
            pipeline.select_layers(self.args, "dbm")

    def test_basis_and_default_training_options(self):
        self.assertEqual(self.args.epochs, 10)
        self.assertEqual(self.args.seeds, [0, 1])
        for basis, folder in [("identity", "native"), ("pca", "pca_std_rfull"), ("sae", "sae")]:
            args = pipeline.parse_args(["--feature-basis", basis])
            self.assertEqual(pipeline.run_dir(args, "dbm", 0).parent.name, folder)
            if basis == "sae":
                self.assertEqual(args.methods, ["dbm"])
