"""EMA and complete, atomic checkpoints for this project's own training runs."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import torch


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for target, source in zip(self.model.parameters(), model.parameters()):
            target.lerp_(source.detach().float(), 1-self.decay)
        for target, source in zip(self.model.buffers(), model.buffers()):
            target.copy_(source)


def random_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(path, model, ema, optimizer, scaler, config, step, consumed_batches,
                    split_hash, elapsed_seconds):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save({"version": 1, "model": model.state_dict(), "ema": ema.model.state_dict(),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "config": config, "step": step, "consumed_batches": consumed_batches,
                "split_sha256": split_hash, "rng": random_state(),
                "elapsed_seconds": elapsed_seconds}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, device="cpu"):
    # Training checkpoints contain Python/NumPy RNG state; load only project checkpoints you trust.
    return torch.load(path, map_location=device, weights_only=False)
