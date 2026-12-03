"""DDPM forward process, epsilon objective, and full ancestral posterior sampler."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, noise_schedule="linear",
                 reference_timesteps=None):
        super().__init__()
        if timesteps < 2 or not 0 < beta_start <= beta_end < 1:
            raise ValueError("Invalid diffusion schedule")
        self.timesteps = timesteps
        self.noise_schedule = noise_schedule
        self.reference_timesteps = reference_timesteps
        if reference_timesteps is not None and (not isinstance(reference_timesteps, int)
                                                or reference_timesteps < timesteps):
            raise ValueError("Reference timestep count must be an integer at least as large as T")
        schedule_steps = timesteps if reference_timesteps is None else reference_timesteps
        if noise_schedule == "linear":
            # Preserve the original baseline schedule exactly, including legacy checkpoints.
            beta = torch.linspace(beta_start, beta_end, schedule_steps, dtype=torch.float64)
        elif noise_schedule == "cosine":
            # Nichol & Dhariwal (2021), authors' improved-diffusion implementation.
            u = torch.arange(schedule_steps+1, dtype=torch.float64)/schedule_steps
            curve = torch.cos((u+0.008)/1.008*math.pi/2).square()
            beta = (1-curve[1:]/curve[:-1]).clamp(max=0.999)
        else:
            raise ValueError(f"Unknown noise schedule: {noise_schedule}")
        if reference_timesteps is not None and reference_timesteps != timesteps:
            # Rediscretize one finite cumulative-noise curve; never truncate the reference.
            log_curve = torch.cat([torch.zeros(1, dtype=torch.float64), torch.log1p(-beta).cumsum(0)])
            locations = torch.arange(timesteps+1, dtype=torch.float64)*reference_timesteps/timesteps
            left = locations.floor().long()
            right = (left+1).clamp(max=reference_timesteps)
            weight = locations-left
            matched = log_curve[left]*(1-weight)+log_curve[right]*weight
            beta = -torch.expm1(matched[1:]-matched[:-1])
            # Do not reapply a cap to aggregated cosine betas: that would change terminal SNR.
        if not torch.all((beta > 0) & (beta < 1)):
            raise ValueError("Diffusion betas must lie strictly between zero and one")
        alpha = 1-beta
        cumulative = alpha.cumprod(0)
        previous = torch.cat([torch.ones(1, dtype=torch.float64), cumulative[:-1]])
        buffers = {"betas": beta, "alpha_bar": cumulative,
                   "sqrt_alpha_bar": cumulative.sqrt(), "sqrt_one_minus_alpha_bar": (1-cumulative).sqrt(),
                   "posterior_variance": beta*(1-previous)/(1-cumulative),
                   "posterior_x0": beta*previous.sqrt()/(1-cumulative),
                   "posterior_xt": alpha.sqrt()*(1-previous)/(1-cumulative)}
        for name, value in buffers.items():
            self.register_buffer(name, value.float())

    @staticmethod
    def extract(buffer, timesteps, x):
        return buffer.gather(0, timesteps).reshape(-1, *([1]*(x.ndim-1)))

    def model_timesteps(self, timesteps):
        if self.reference_timesteps is None or self.reference_timesteps == self.timesteps:
            return timesteps
        # Map physical noise time u=(t+1)/T to the original zero-based reference index.
        return (timesteps.float()+1)*(self.reference_timesteps/self.timesteps)-1

    def q_sample(self, clean, timesteps, noise):
        return (self.extract(self.sqrt_alpha_bar, timesteps, clean)*clean +
                self.extract(self.sqrt_one_minus_alpha_bar, timesteps, clean)*noise)

    def predict_x0(self, noisy, timesteps, predicted_noise):
        return ((noisy-self.extract(self.sqrt_one_minus_alpha_bar, timesteps, noisy)*predicted_noise)
                / self.extract(self.sqrt_alpha_bar, timesteps, noisy))

    def loss(self, model, clean, timesteps=None, noise=None):
        if timesteps is None:
            timesteps = torch.randint(self.timesteps, (len(clean),), device=clean.device)
        if noise is None:
            noise = torch.randn_like(clean)
        prediction = model(self.q_sample(clean, timesteps, noise), self.model_timesteps(timesteps))
        return F.mse_loss(prediction.float(), noise.float())

    def posterior(self, noisy, timesteps, predicted_noise):
        clean = self.predict_x0(noisy, timesteps, predicted_noise).clamp(-1, 1)
        mean = (self.extract(self.posterior_x0, timesteps, noisy)*clean +
                self.extract(self.posterior_xt, timesteps, noisy)*noisy)
        return mean, self.extract(self.posterior_variance, timesteps, noisy)

    def p_sample(self, model, noisy, timesteps, noise):
        mean, variance = self.posterior(noisy, timesteps, model(noisy, self.model_timesteps(timesteps)))
        mask = (timesteps != 0).reshape(-1, 1, 1, 1)
        return mean + mask*variance.sqrt()*noise

    @torch.inference_mode()
    def sample(self, model, count, image_size, device, seed, progress=False):
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((count, 3, image_size, image_size), device=device, generator=generator)
        indices = range(self.timesteps-1, -1, -1)
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices, desc="Reverse diffusion", leave=False)
        previous_mode = model.training
        model.eval()
        try:
            for index in indices:
                t = torch.full((count,), index, device=device, dtype=torch.long)
                noise = torch.randn(x.shape, device=device, generator=generator) if index else torch.zeros_like(x)
                x = self.p_sample(model, x, t, noise)
            return x.clamp(-1, 1)
        finally:
            model.train(previous_mode)
