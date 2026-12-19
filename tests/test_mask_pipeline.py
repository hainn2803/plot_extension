"""Exercise the real controlled banks, mask training, and MCQA IF evaluator offline."""
import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

COLORS = ("red", "blue", "green", "yellow")


class Split(list):
    def __getitem__(self, index):
        return [row[index] for row in self] if isinstance(index, str) else super().__getitem__(index)


def small_dataset():
    # Rotate colors and answer letters independently so C_only preserves AP/AT,
    # AP_only preserves C/AT, and AT_only preserves C/AP.
    def sample(question, color, position, answer):
        texts = [COLORS[(color + i - position) % 4] for i in range(4)]
        labels = ["ABCD"[(answer + i - position) % 4] for i in range(4)]
        prompt = f"{question} is {texts[position]}. What color\n"
        prompt += "".join(f"{k}. {v}\n" for k, v in zip(labels, texts)) + "Answer"
        return dict(prompt=prompt, choices=dict(text=texts, label=labels), color=texts[position],
                    answer_position=position, answer=labels[position])

    def row(split, i):
        q, x, y = f"{split}{i}", i % 4, (i + 1) % 4
        return dict(sample(q, x, x, x), question_key=q,
                    color_counterfactual=sample(q, y, x, x),
                    answerPosition_counterfactual=sample(q, x, y, x),
                    randomLetter_counterfactual=sample(q, x, x, y),
                    answerPosition_letter_counterfactual=sample(q, x, y, y),
                    color_position_letter_counterfactual=sample(q, y, y, y))

    return {s: Split(row(s, i) for i in range(12)) for s in ("train", "validation", "test")}


class Batch(dict):
    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class Tokenizer:
    name_or_path = "tiny-mcqa"
    pad_token_id = 31
    padding_side = "left"

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            ids = torch.tensor([self(prompt)["input_ids"] for prompt in text])
            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))
        tokens = list(re.finditer(r"\w+|\.", text))
        ids = []
        for match in tokens:
            token = match.group()
            if len(token) == 1 and token.isupper():
                ids.append(ord(token) - ord("A"))
            elif token in COLORS:
                ids.append(26 + COLORS.index(token))
            else:
                ids.append(30)
        return dict(input_ids=ids, offset_mapping=[m.span() for m in tokens])

    def decode(self, ids, **kwargs):
        return chr(ord("A") + int(ids[0]))


class Backbone(torch.nn.Module):
    def __init__(self, layers_per_stage):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(3 * layers_per_stage))
        self.layers_per_stage = layers_per_stage

    def stage(self, index, hidden):
        for offset in range(self.layers_per_stage):
            hidden = self.layers[index * self.layers_per_stage + offset](hidden)
        return hidden

    def forward(self, input_ids, **kwargs):
        # Stage 0 stores C. Stage 1 writes the match flag to each option
        # color. Stage 2 uses those flags to copy the matching answer label.
        labels, slots = [6, 9, 12, 15], [8, 11, 14, 17]
        ids = torch.where(input_ids >= 26, input_ids - 26, input_ids)
        x = torch.nn.functional.one_hot(ids % 4, 4).float()
        x[:, -1] = x[:, 2]
        x = self.stage(0, x)
        y = x.clone()
        y[:, slots] = (x[:, 2:3] * x[:, slots]).sum(-1, keepdim=True)
        y = self.stage(1, y)
        out = y.clone()
        out[:, -1] = (y[:, slots] * x[:, labels]).sum(1)
        return SimpleNamespace(last_hidden_state=self.stage(2, out))


class TinyModel(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self, layers_per_stage=1):
        super().__init__()
        self.model = Backbone(layers_per_stage)
        self.config = SimpleNamespace(_name_or_path="tiny-mcqa", hidden_size=4,
                                      num_hidden_layers=len(self.model.layers))
        self.lm_head = torch.nn.Linear(4, 32, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[:4] = 3 * torch.eye(4)

    def forward(self, **kwargs):
        return SimpleNamespace(logits=self.lm_head(self.model(**kwargs).last_hidden_state))


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Isolate the local model and dataset substitutions from other tests.
        def isolate(name):
            return name.startswith("mcqa_") or name == "datasets"

        def pop_local():
            return {k: sys.modules.pop(k) for k in list(sys.modules) if isolate(k)}

        old = pop_local()
        self.addCleanup(sys.modules.update, old)
        self.addCleanup(pop_local)
        self.model = TinyModel().eval().requires_grad_(False)
        self.tokenizer = Tokenizer()
        self.dataset = small_dataset()
        sys.modules["mcqa_constants"] = SimpleNamespace(NUM_CHOICES=4)
        sys.modules["datasets"] = SimpleNamespace(load_from_disk=lambda path: self.dataset)
        sys.modules["mcqa_neural_net"] = SimpleNamespace(
            load_gemma_model=lambda *a, **kw: (self.model, self.tokenizer))

    def test_native_train_select_eval(self):
        self.run_pipeline("native")

    def test_pca_train_select_eval(self):
        self.run_pipeline("pca", "--pca-rank", "2")

    def test_sae_train_select_eval(self):
        from mcqa_sae import _JumpReLU
        w = torch.cat([torch.eye(4), -torch.eye(4)])
        sae = _JumpReLU(dict(W_enc=w.T, W_dec=w, b_enc=torch.zeros(8),
                             b_dec=torch.zeros(4), threshold=torch.zeros(8)))
        with patch("mcqa_sae.load_sae", return_value=sae):
            self.run_pipeline("sae")

    def run_pipeline(self, basis, *extra):
        import mcqa_mask_pipeline as pipeline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            methods = ["dbm"] if basis == "sae" else ["plot", "dbm"]
            argv = [
                "--methods", *methods, "--stage", "all", "--seeds", "0",
                "--layers", "0,1,2", "--threshold-pct", "100", "--epochs", "1",
                "--batch-size", "4", "--train-batch-size", "4",
                "--output-space", "az" if basis == "pca" else "full",
                "--result-root", tmp, "--data-path", str(data), "--device", "cpu",
                "--train-size", "8", "--cal-size", "8", "--readout-train-size", "8",
                "--readout-val-size", "8", "--controlled-size", "8", "--extra-size", "8",
                "--invariance-size", "8", "--plot-layer-top-k", "1",
                "--plot-block-sizes", "2", "4", "16",
                "--plot-top-k", "1", "--plot-strengths", "1", "--feature-basis", basis, *extra,
            ]
            pipeline.main(argv)
            for method in methods:
                run, = root.rglob(f"{method}_seed_0")
                with (run / "summary.csv").open() as file:
                    rows = list(csv.DictReader(file))
                expected = {(v, i) for v in ("C", "AP", "AT") for i in range(3)}
                if method == "plot":
                    coarse = json.loads((run / "coarse_layers.json").read_text())
                    self.assertEqual(coarse["shortlist"], {"C": [0], "AP": [1], "AT": [2]})
                    expected = {("C", 0), ("AP", 1), ("AT", 2)}
                self.assertEqual(len(rows), len(expected))
                self.assertEqual({(r["variable"], int(r["layer"])) for r in rows}, expected)
                files = list(run.rglob("AT_L2__AP_L1__C_L0/metrics.json"))
                self.assertEqual(len(files), 3)
                records = [json.loads(path.read_text()) for path in files]
                self.assertEqual(sorted(r["n_examples_per_variable"] for r in records), [8, 8, 16])
                for record in records:
                    self.assertIn("Y_via_AT_replay", record["metrics"]["AP"])
                    self.assertIn("Y_restored_via_AP", record["metrics"]["C"])
                    self.assertIn("Joint_AT_Y_after_AT", record["metrics"]["AT"])
                    self.assertIn("_recipient_different", str(record["recipient"]))
                    self.assertNotIn("_recipient_same", str(record["recipient"]))
                    if basis in ("native", "sae"):
                        for v in ("C", "AP", "AT"):
                            self.assertEqual(record["metrics"][v][f"Y_after_{v}"], 1.0)
            self.assertTrue(all(not layer._forward_hooks for layer in self.model.model.layers))

    def plot_args(self, root):
        (root / "data").mkdir()
        return ["--methods", "plot", "--seeds", "0", "--device", "cpu",
                "--data-path", str(root / "data"), "--train-size", "8", "--cal-size", "8",
                "--readout-train-size", "8", "--readout-val-size", "8",
                "--controlled-size", "8", "--extra-size", "8", "--invariance-size", "8"]

    def test_plot_one_layer_native_then_pca_reuses_coarse_and_resumes(self):
        import mcqa_mask_pipeline as pipeline
        from mcqa_mask_training import PlotSearch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.plot_args(root) + ["--result-root", tmp]
            pipeline.main(args)
            pca_args = args + ["--feature-basis", "pca", "--reuse-coarse-root", str(root / "native")]
            with patch.object(PlotSearch, "coarse", side_effect=AssertionError("recomputed Stage A")):
                pipeline.main(pca_args)
                with patch.object(PlotSearch, "inputs", side_effect=AssertionError("recomputed signatures")):
                    pipeline.main(pca_args)
            runs = [root / name / "plot_seed_0" for name in ("native", "pca_rfull")]
            self.assertEqual(*[(r / "coarse_layers.json").read_bytes() for r in runs])
            for run in runs:
                a = pipeline.read_json(run / "coarse_layers.json")
                b = pipeline.read_json(run / "stage_b_selection.json")
                choice = pipeline.read_json(run / "selected_layers_plot.json")
                self.assertEqual(len(a["trials"]), 16)
                self.assertTrue(all(len(ls) == 3 for ls in a["shortlist"].values()))
                self.assertEqual(b["layers"], {"C": 0, "AP": 1, "AT": 2})
                self.assertEqual(b["layers"], a["selected_layers"])
                self.assertEqual(len(b["trials"]), 4)
                self.assertEqual({m["epsilon"] for m in b["selected"].values()}, {b["epsilon"]})
                self.assertIsNone(choice["threshold_pct"])
                self.assertEqual(len(choice["configs"]), 1)
                self.assertEqual(len(list(run.rglob("metrics.json"))), 3)
                self.assertEqual(len(list((run / "trained_handles").glob("*"))), 3)

    def test_plot_full_shortlist_selects_after_stage_b(self):
        import mcqa_mask_pipeline as pipeline
        from mcqa_mask_training import PlotSearch
        from mcqa_eval_all_settings import MASK_FOLDERS

        # Repeated depths ensure multiple equally good layers per variable.
        self.model = TinyModel(layers_per_stage=2).eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self.plot_args(root) + [
                "--plot-layer-top-k", "6", "--threshold-pct", "5", "--plot-layer-epsilon", "1",
                "--plot-layer-betas", "1", "--plot-block-sizes", "16", "--plot-pca-bands", "1",
                "--plot-epsilon", "1", "2", "--plot-top-k", "1", "--plot-strengths", "1"]
            pipeline.main(args + ["--result-root", str(root / "baseline")])
            baseline = root / "baseline/native/plot_seed_0"
            original = (baseline / "summary.csv").read_bytes()
            for basis, folder in (("native", "native"), ("pca", "pca_rfull")):
                run = root / folder / "plot_seed_0"
                argv = args + ["--result-root", tmp, "--plot-use-shortlist", "--feature-basis", basis,
                               "--reuse-plot-root", str(baseline.parent)]
                with patch.object(PlotSearch, "coarse", side_effect=AssertionError("recomputed Stage A")):
                    with patch.object(PlotSearch, "inputs", autospec=True, side_effect=PlotSearch.inputs) as inputs:
                        pipeline.main(argv)
                        # Only native can reuse the three baseline Stage B caches.
                        self.assertEqual(inputs.call_count, 15 if basis == "native" else 18)
                    with patch.object(PlotSearch, "inputs", side_effect=AssertionError("recomputed signatures")):
                        pipeline.main(argv)
                plan = pipeline.read_json(run / "stage_b_selection.json")
                self.assertEqual(plan["layers"], pipeline.read_json(baseline / "coarse_layers.json")["shortlist"])
                with (run / "summary.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 18)
                for row in rows:
                    var, layer = row["variable"], int(row["layer"])
                    handle, _ = pipeline.handle_paths(run, var, layer)
                    saved = torch.load(handle, map_location="cpu", weights_only=False)
                    self.assertEqual(saved["selected"], plan["selected"][var][str(layer)])
                    self.assertEqual(saved["selected"]["epsilon"], plan["epsilon"])
                    self.assertEqual(saved["cal_iia"], float(row["cal_iia"]))
                choice = pipeline.read_json(run / "selected_layers_plot.json")
                self.assertEqual(choice["threshold_pct"], 5)
                self.assertEqual(choice["layers"], {"C": [0, 1], "AP": [0, 1, 2, 3], "AT": [4, 5]})
                self.assertEqual(len(choice["configs"]), 10)
                for folder_name in MASK_FOLDERS.values():
                    self.assertEqual(len(list((run / folder_name).glob("*/metrics.json"))), 10)
            self.assertEqual((baseline / "summary.csv").read_bytes(), original)
