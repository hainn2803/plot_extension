"""Run DBM Restore on all 33 triples using CPU checkpoints without readouts."""

import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import mcqa_eval_restore as scoring
import mcqa_sae as sae
from test_mcqa_mask_eval import tiny_model
from test_mcqa_restore_hooks import CopyC, ChooseAT
from test_mcqa_restore_pipeline import Tokenizer, donors


def write_masks(root, basis):
    positions = {"C": "color", "AP": [f"color_{i}" for i in range(4)], "AT": "last_token"}
    for var, layers in {"C": [0], "AP": range(5, 16), "AT": [23, 24, 25]}.items():
        for layer in layers:
            width = 8 if var == "AP" else 2
            axes = torch.eye(width)
            gate = torch.zeros(width, dtype=torch.bool)
            # Only the last AP slot carries the answer. At AP5 restore and
            # injection must both be inert, and AT23 cannot restore either path.
            inactive = layer in (5, 23)
            gate[-2:] = not inactive
            extra = {}
            if basis == "pca":
                # The difference of the one-hot states lies on just one PC.
                axes[-2:, -2:] = torch.tensor([[1., 1.], [1., -1.]]) / 2**.5
                gate[-2] = False
                extra.update(pca_rank=width, pca_fit="target_standardized_v1", pca_components=axes)
            q = torch.zeros(width, 1) if inactive else axes[:, gate]
            if basis == "sae":
                q = None
                extra.update(sae_release=sae.DEFAULT_RELEASE, sae_id=sae.DEFAULT_ID_TEMPLATE.format(layer=layer))
            folder = root / "trained_handles" / f"{var}_L{layer}"
            folder.mkdir(parents=True)
            torch.save(dict(method="dbm", variable=var, layer=layer, token_position=positions[var],
                            dbm_lambda=.1, seed=0, feature_basis=basis, output_space="full",
                            gate=gate, mask_logits=gate.float() * 2 - 1, basis=q,
                            subspace_dim=int(gate.sum()), basis_sha256="stale", **extra),
                       folder / f"das_{var.lower()}.pt")


class DBMRestorePipelineTest(unittest.TestCase):
    def test_all_bases_and_empty_masks(self):
        import mcqa_eval_dbm_restore as restore

        model = tiny_model()
        model.model.layers.extend(torch.nn.Identity() for _ in range(23))
        model.model.layers[1] = CopyC()
        model.model.layers[21] = ChooseAT()
        dictionary = sae._JumpReLU(dict(W_enc=torch.eye(2), W_dec=torch.eye(2),
                                         b_enc=torch.zeros(2), b_dec=torch.ones(2),
                                         threshold=torch.full((2,), .5)))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(sys.modules, {"mcqa_neural_net": SimpleNamespace(load_gemma_model=None),
                                         "mcqa_constants": SimpleNamespace(NUM_CHOICES=4),
                                         "datasets": SimpleNamespace(load_from_disk=None)}), \
                contextlib.ExitStack() as stack:
            import mcqa_eval_all_settings as ev
            for module in (ev.invariance, sys.modules["mcqa_load_randomized_ap_at_c"]):
                for field, pos in (("color_position", 0), ("symbol_position", 1),
                                   ("option_label_positions", range(1, 5)),
                                   ("option_color_positions", range(1, 5))):
                    stack.enter_context(patch.object(module, field, return_value=pos))
            root = Path(tmp)
            banks = {f: {v: donors(f, v) for v in ("C", "AP")} for f in scoring.FAMILIES}
            pairs = root / "evaluation_pairs.json"
            pairs.write_text(json.dumps(dict(seed=0, banks=banks, pair_sha256="stale")))
            for basis in ("native", "pca", "sae"):
                with self.subTest(basis=basis), patch.object(sae, "load_sae", return_value=dictionary):
                    folder = "pca_std_rfull" if basis == "pca" else basis
                    relative = Path("lambda_0.1") / folder / "dbm_seed_0"
                    write_masks(root / "trained" / relative, basis)
                    opts = ["--lambda", "0.1", "--basis", basis, "--seed", "0",
                            "--result-root", str(root / "trained"), "--test-pairs", str(pairs),
                            "--output-dir", str(root / "out"), "--batch-size", "300"]
                    restore.main(opts, loaded=(model, Tokenizer()))
                    out = root / "out" / relative
                    self.check_scores(out)
                    with patch.object(model.model, "forward", side_effect=AssertionError("cached forward")):
                        restore.main(opts, loaded=(model, Tokenizer()))
                    self.assertTrue(all(not layer._forward_hooks for layer in model.model.layers))

    def check_scores(self, out):
        with (out / "per_config.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertCountEqual(
            [(int(r["C_layer"]), int(r["AP_layer"]), int(r["AT_layer"]), r["regime"],
              r["intervention"], r["mediator"]) for r in rows],
            [(*triple, regime, *path) for triple in scoring.GRID
             for regime in scoring.REGIMES for path in scoring.PATHS])
        for r in rows:
            inv = r["regime"] == "invariance"
            n = 600 if r["regime"] == "sensitive" else 300
            empty = r["AP_layer"] == "5" and r["intervention"] == "AP" and not inv
            ineffective = ((r["mediator"] == "AP" and r["AP_layer"] == "5")
                           or (r["mediator"] == "AT" and r["AT_layer"] == "23"))
            self.assertEqual(int(r["n_eligible"]), 0 if empty else n)
            if empty:
                self.assertEqual(r["restore_pct"], "")
            else:
                self.assertEqual(float(r["restore_pct"]), 100 if inv or not ineffective else 0)
        with (out / "summary.csv").open() as stream:
            groups = list(csv.DictReader(stream))
        self.assertEqual(len(groups), 9)
        for r in groups:
            missing = r["regime"] != "invariance" and r["intervention"] == "AP"
            self.assertEqual(int(r["valid_configs"]), 30 if missing else 33)
