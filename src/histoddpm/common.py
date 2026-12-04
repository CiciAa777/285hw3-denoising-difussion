"""Small configuration, reproducibility, and output helpers."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # JSON manifests/checkpoint identities must keep the same bytes across Windows and Linux.
    temporary = path.with_name(path.name+".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(value, indent=2, allow_nan=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name):
    device = torch.device("cuda" if name == "auto" and torch.cuda.is_available() else
                          "cpu" if name == "auto" else name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu only for local diagnostics.")
    return device


def environment():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                         text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    packages = {}
    for name in ["torch", "torchvision", "pytorch-ignite", "numpy", "Pillow", "scipy", "matplotlib"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "git_commit": commit}


def save_grid(images, path, columns=4):
    """Save model-space [-1,1] tensors without per-image contrast normalization."""
    pixels = ((images.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    n, _, height, width = pixels.shape
    rows = (n + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * height), "white")
    for i, item in enumerate(pixels):
        canvas.paste(Image.fromarray(item.permute(1, 2, 0).numpy()),
                     ((i % columns) * width, (i // columns) * height))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def build_model(config):
    from .unet import UNet
    return UNet(channels=config["channels"], res_blocks=config["res_blocks"],
                time_dim=config["time_dim"], dropout=config["dropout"],
                time_embedding_width=config.get("time_embedding_width"))


def build_diffusion(config):
    from .diffusion import GaussianDiffusion
    return GaussianDiffusion(config["timesteps"], config["beta_start"], config["beta_end"],
                             noise_schedule=config.get("noise_schedule", "linear"),
                             reference_timesteps=config.get("reference_timesteps"))


def validate_config(config):
    if config.get("noise_schedule", "linear") not in ("linear", "cosine"):
        raise ValueError("noise_schedule must be linear or cosine")
    if config["image_size"] % (2 ** (len(config["channels"]) - 1)):
        raise ValueError("image_size must be divisible by the U-Net downsampling factor")
    for key in ["microbatch", "accumulation", "max_updates", "eval_batch_size", "cpu_threads",
                "validation_every", "checkpoint_every", "log_every", "validation_draws"]:
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= config["ema_decay"] < 1 or config["learning_rate"] <= 0:
        raise ValueError("Invalid EMA decay or learning rate")
    if config["validation_draws"] > config["timesteps"]:
        raise ValueError("Too many validation strata for the timestep count")
