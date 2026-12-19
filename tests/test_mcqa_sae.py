"""Offline nonlinear SAE checks, including the four-token AP readout and replay."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

import mcqa_sae as sae


class GemmaScopeTest(unittest.TestCase):
    def setUp(self):
        # Deliberately nonlinear and non-invertible, with nonzero decoder bias.
        self.model = sae._JumpReLU(dict(
            W_enc=np.array([[1, -1, 0], [0, 0, 2]]),
            b_enc=np.array([.25, .25, 0]),
            threshold=np.array([.5, .5, .5]),
            W_dec=np.array([[1, 0], [-2, 0], [0, .25]]),
            b_dec=np.array([5, 9]),
        ))

    def test_ids_cover_all_layers(self):
        for layer in range(26):
            filename = sae._filename(sae.DEFAULT_ID_TEMPLATE.format(layer=layer))
            self.assertTrue(filename.startswith(f"layer_{layer}/width_16k/average_l0_"))
            self.assertTrue(filename.endswith("/params.npz"))
        self.assertEqual(sae._filename("layer_25/width_16k/canonical"),
                         "layer_25/width_16k/average_l0_116/params.npz")
        with self.assertRaises(ValueError):
            sae._filename("layer_26/width_16k/canonical")

    def test_jump_threshold_and_frozen_gate_gradient(self):
        site = sae.SaeSite(self.model, 1)
        base = torch.tensor([[.25, .25]])
        source = torch.tensor([[1., 1.]])
        torch.testing.assert_close(site.encode(base), torch.zeros(1, 3))
        gate = torch.tensor([.25, .5, .75], requires_grad=True)
        mixed = site.patch(base, source, gate)
        torch.testing.assert_close(mixed, torch.tensor([[.5625, .625]]))
        mixed.sum().backward()
        torch.testing.assert_close(gate.grad, torch.tensor([1.25, 0., .5]))
        self.assertFalse(any(p.requires_grad for p in site.sae.parameters()))

    def test_residual_and_null_mask(self):
        site = sae.SaeSite(self.model, 1)
        base, source = torch.tensor([[2., 1.]]), torch.tensor([[-2., -1.]])
        empty = site.handle(torch.zeros(3))
        self.assertEqual(empty.shape, (2, 1))
        torch.testing.assert_close(empty.project(base), torch.zeros(1, 1))
        torch.testing.assert_close(empty.delta(base, source), torch.zeros_like(base))
        actual = site.patch(base, source, torch.ones(3))
        residual = base - self.model.decode(self.model.encode(base))
        torch.testing.assert_close(actual, residual + self.model.decode(self.model.encode(source)))
        with self.assertRaises(ValueError):
            site.handle(torch.full((3,), .5))

    def test_ap_masks_each_token_and_reencodes_current_state(self):
        gate = torch.zeros(4, 3)
        gate[1, 1] = 1
        gate[3, 2] = 1
        checkpoint = dict(layer=6, gate=gate.flatten(), token_position=["a", "b", "c", "d"],
                          sae_id="layer_6/width_16k/canonical", sae_release=sae.DEFAULT_RELEASE)
        with patch.object(sae, "load_sae", return_value=self.model):
            handle = sae.load_sae_handle(checkpoint, "cpu")
        self.assertEqual(handle.shape, (8, 2))
        base = torch.tensor([[2., 1.] * 4])
        source = torch.tensor([[-2., -1.] * 4])
        torch.testing.assert_close(handle.project(base), torch.tensor([[0., 2.]]))
        torch.testing.assert_close(handle.project(source), torch.tensor([[2.25, 0.]]))
        change = handle.delta(base, source)
        torch.testing.assert_close(change, torch.tensor([[0., 0., -4.5, 0., 0., 0., 0., -.5]]))
        current = base + change
        restored = handle.delta(current, base)
        torch.testing.assert_close(restored, torch.tensor([[0., 0., 5.5, 0., 0., 0., 0., .25]]))
        self.assertFalse(torch.allclose(restored, -change))


if __name__ == "__main__":
    unittest.main()
