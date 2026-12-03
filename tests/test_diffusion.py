import math
import unittest

import torch
from torch import nn

from histoddpm.diffusion import GaussianDiffusion
from histoddpm.common import build_diffusion, read_json


class ZeroNoise(nn.Module):
    def forward(self, x, timesteps):
        return torch.zeros_like(x)


class DiffusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.diffusion = GaussianDiffusion()

    def test_cosine_matches_authors_discretization_and_has_finite_posterior(self):
        d = GaussianDiffusion(noise_schedule="cosine")
        curve = lambda u: math.cos((u+0.008)/1.008*math.pi/2)**2
        expected = torch.tensor([min(1-curve((i+1)/1000)/curve(i/1000), 0.999)
                                 for i in range(1000)])
        torch.testing.assert_close(d.betas, expected, atol=1e-7, rtol=1e-6)
        self.assertTrue(torch.all(d.alpha_bar[1:] < d.alpha_bar[:-1]))
        self.assertTrue(0 < float(d.alpha_bar[-1]) < 1e-8)
        x = torch.randn(2, 3, 4, 4)
        mean, variance = d.posterior(x, torch.tensor([0, 999]), torch.zeros_like(x))
        self.assertTrue(torch.isfinite(mean).all() and torch.isfinite(variance).all())
        self.assertEqual(float(variance[0]), 0)
        self.assertTrue(torch.isfinite(d.sample(ZeroNoise(), 1, 4, torch.device("cpu"), 12)).all())

    def test_legacy_config_preserves_linear_buffers_exactly(self):
        config = read_json("configs/baseline_64.json")
        legacy = build_diffusion(config)
        beta = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
        torch.testing.assert_close(legacy.betas, beta.float(), atol=0, rtol=0)
        torch.testing.assert_close(legacy.alpha_bar, (1-beta).cumprod(0).float(), atol=0, rtol=0)
        config["noise_schedule"] = "cosine"
        self.assertEqual(build_diffusion(config).noise_schedule, "cosine")

    def test_schedule_and_forward_noise_moments(self):
        d = self.diffusion
        self.assertEqual(d.timesteps, 1000)
        self.assertTrue(torch.all(d.betas[1:] >= d.betas[:-1]))
        self.assertTrue(torch.all(d.alpha_bar[1:] < d.alpha_bar[:-1]))
        self.assertLess(float(d.alpha_bar[-1]), 1e-4)
        clean = torch.full((20000, 1, 1, 1), 0.4)
        timesteps = torch.full((20000,), 499, dtype=torch.long)
        noisy = d.q_sample(clean, timesteps, torch.randn_like(clean))
        expected_mean = float(d.sqrt_alpha_bar[499])*0.4
        self.assertAlmostEqual(float(noisy.mean()), expected_mean, delta=0.02)
        self.assertAlmostEqual(float(noisy.var()), float(1-d.alpha_bar[499]), delta=0.03)

    def test_rediscretization_preserves_noise_curve_and_time_conditioning(self):
        for schedule in ("linear", "cosine"):
            reference = GaussianDiffusion(noise_schedule=schedule)
            exact = GaussianDiffusion(noise_schedule=schedule, reference_timesteps=1000)
            for name, value in reference.named_buffers():
                self.assertTrue(torch.equal(value, dict(exact.named_buffers())[name]))
            for steps in (250, 500):
                d = GaussianDiffusion(timesteps=steps, noise_schedule=schedule, reference_timesteps=1000)
                indices = torch.arange(1000//steps-1, 1000, 1000//steps)
                torch.testing.assert_close(d.alpha_bar, reference.alpha_bar[indices], rtol=1e-6, atol=1e-10)
                self.assertTrue(torch.all((d.betas > 0) & (d.betas < 1)))
                torch.testing.assert_close(d.model_timesteps(torch.arange(steps)), indices.float())
                self.assertAlmostEqual(float(d.alpha_bar[-1]), float(reference.alpha_bar[-1]), delta=1e-10)
                self.assertTrue(torch.isfinite(d.sample(ZeroNoise(), 1, 4, torch.device("cpu"), 12)).all())
        with self.assertRaises(ValueError):
            GaussianDiffusion(timesteps=500, reference_timesteps=250)

    def test_training_and_sampling_use_same_physical_time(self):
        class Recorder(ZeroNoise):
            def forward(self, x, timesteps):
                self.seen = timesteps.clone()
                return super().forward(x, timesteps)
        d, model = GaussianDiffusion(timesteps=250, reference_timesteps=1000), Recorder()
        clean, noise, t = torch.zeros(2, 3, 4, 4), torch.ones(2, 3, 4, 4), torch.tensor([0, 249])
        self.assertEqual(float(d.loss(model, clean, t, noise)), 1.0)
        torch.testing.assert_close(model.seen, torch.tensor([3., 999.]))
        d.p_sample(model, clean, t, noise)
        torch.testing.assert_close(model.seen, torch.tensor([3., 999.]))

    def test_oracle_reconstruction_and_posterior(self):
        d = self.diffusion
        clean = torch.rand(3, 3, 4, 4)*1.6-0.8
        noise = torch.randn_like(clean)
        t = torch.tensor([0, 499, 999])
        noisy = d.q_sample(clean, t, noise)
        torch.testing.assert_close(d.predict_x0(noisy, t, noise), clean, atol=3e-5, rtol=3e-5)
        mean, variance = d.posterior(noisy, t, noise)
        torch.testing.assert_close(mean[0], clean[0], atol=1e-6, rtol=1e-6)
        self.assertEqual(float(variance[0]), 0)
        self.assertTrue(torch.all(variance[1:] > 0))
        # Independent closed-form coefficients at an interior step.
        beta = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
        alpha = 1-beta
        bars = alpha.cumprod(0)
        k = 499
        expected = beta[k]*bars[k-1].sqrt()/(1-bars[k])*clean[1]
        expected += alpha[k].sqrt()*(1-bars[k-1])/(1-bars[k])*noisy[1]
        torch.testing.assert_close(mean[1], expected, atol=1e-6, rtol=1e-6)

    def test_final_reverse_step_does_not_add_noise(self):
        x = torch.randn(2, 3, 4, 4)
        t = torch.zeros(2, dtype=torch.long)
        a = self.diffusion.p_sample(ZeroNoise(), x, t, torch.ones_like(x)*1e6)
        b = self.diffusion.p_sample(ZeroNoise(), x, t, torch.zeros_like(x))
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_full_chain_seed_and_mode_restore(self):
        model = ZeroNoise().train()
        initial = torch.get_rng_state().clone()
        a = self.diffusion.sample(model, 2, 4, torch.device("cpu"), 123)
        b = self.diffusion.sample(model, 2, 4, torch.device("cpu"), 123)
        c = self.diffusion.sample(model, 2, 4, torch.device("cpu"), 124)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(torch.equal(a, c))
        self.assertTrue(model.training)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
