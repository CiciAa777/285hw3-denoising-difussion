"""Stage-1 diagnostic only: 16 fixed images, 200 tiny-model updates, full DDPM samples."""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from .checkpoint import EMA, load_checkpoint, save_checkpoint
from .common import (build_diffusion, build_model, choose_device, environment, file_hash,
                     read_json, save_grid, seed_all, write_json)
from .data import HistopathologyDataset


def diagnose(root, splits, output, device="cpu", updates=200):
    if updates < 100:
        raise ValueError("Use at least 100 updates for the two 50-update loss windows")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Diagnostic output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    config = read_json("configs/baseline_64.json")
    config.update(image_size=16, channels=[8, 16], res_blocks=1, time_dim=32,
                  dropout=0.0, microbatch=16, accumulation=1, learning_rate=0.002,
                  max_updates=updates, num_workers=0, cpu_threads=1)
    torch.set_num_threads(1)
    seed_all(config["seed"])
    dataset = HistopathologyDataset(root, splits, "train", 16)
    clean = torch.stack([dataset[i] for i in range(16)]).to(device)
    model, diffusion = build_model(config).to(device), build_diffusion(config).to(device)
    ema = EMA(model, config["ema_decay"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    t = torch.randint(diffusion.timesteps, (16,), device=device)
    noise = torch.randn_like(clean)
    losses, started = [], time.perf_counter()
    for update in range(updates):
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion.loss(model, clean, t, noise)
        if not torch.isfinite(loss):
            raise FloatingPointError("Diagnostic loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)
        losses.append(float(loss.detach()))
        if (update+1) % 50 == 0:
            print(f"Diagnostic {update+1}/{updates}: MSE={losses[-1]:.6f}", flush=True)
    first, last = sum(losses[:50])/50, sum(losses[-50:])/50
    if last >= first:
        raise AssertionError(f"Fixed-bank loss did not decrease: {first} -> {last}")
    path = output/"diagnostic.pt"
    save_checkpoint(path, model, ema, optimizer, scaler, config, updates, updates,
                    file_hash(splits), time.perf_counter()-started)
    restored = load_checkpoint(path, device)
    reloaded = build_model(config).to(device)
    reloaded.load_state_dict(restored["model"])
    model.eval(); reloaded.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(clean, t), reloaded(clean, t), rtol=0, atol=0)
    reloaded.load_state_dict(restored["ema"])
    images = diffusion.sample(reloaded, 4, 16, device, 2027)
    if not torch.isfinite(images).all():
        raise AssertionError("Non-finite samples")
    save_grid(images, output/"grid.png", columns=2)
    with (output/"losses.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["update", "train_mse"])
        writer.writerows(enumerate(losses, 1))
    summary = {"kind": "tiny fixed-bank diagnostic, not baseline training", "updates": updates,
               "images": 16, "image_size": 16, "first_50_mean": first, "last_50_mean": last,
               "checkpoint_roundtrip_exact": True, "sample_count": 4,
               "sampling_steps": diffusion.timesteps, "finite_samples": True,
               "elapsed_seconds": time.perf_counter()-started, "environment": environment()}
    write_json(output/"diagnostic.json", summary)
    write_json(output/"config.json", config)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/diagnostic")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(diagnose(args.data_root, args.splits, args.output, choose_device(args.device)))


if __name__ == "__main__":
    main()
