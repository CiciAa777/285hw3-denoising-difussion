import unittest

import torch

from histoddpm.common import build_model, read_json
from histoddpm.diffusion import GaussianDiffusion
from histoddpm.unet import TimeEmbedding, UNet


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_baseline_forward_backward(self):
        model = build_model(read_json("configs/baseline_64.json"))
        clean = torch.randn(1, 3, 64, 64)
        loss = GaussianDiffusion().loss(model, clean)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(model(clean, torch.tensor([10])).shape, clean.shape)
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(float(sum(g.abs().sum() for g in grads)), 0)

    def test_time_conditioning_and_spatial_generality(self):
        torch.manual_seed(5)
        embedding = TimeEmbedding(8, 32)
        self.assertFalse(torch.equal(embedding(torch.tensor([1])), embedding(torch.tensor([999]))))
        model = UNet([8, 16, 16], res_blocks=1, time_dim=32, dropout=0).eval()
        # Zero initialization deliberately hides conditioning until the residual/output heads learn.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.endswith("weight") and parameter.ndim >= 2 and torch.count_nonzero(parameter) == 0:
                    parameter.normal_(std=0.02)
        x = torch.randn(1, 3, 16, 16)
        self.assertFalse(torch.allclose(model(x, torch.tensor([0])), model(x, torch.tensor([999]))))
        self.assertEqual(model(torch.randn(1, 3, 32, 32), torch.tensor([3])).shape, (1, 3, 32, 32))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 15, 16), torch.tensor([3]))


if __name__ == "__main__":
    unittest.main()
