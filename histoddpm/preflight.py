"""Measure the actual DSMLP allocation on synthetic inputs before baseline training."""
from __future__ import annotations

import argparse
import time

import torch

from .checkpoint import EMA
from .common import (build_diffusion, build_model, choose_device, environment,
                     read_json, seed_all, validate_config, write_json)


def benchmark(config, device, updates=5, sample_count=4):
    validate_config(config)
    torch.set_num_threads(config["cpu_threads"])
    seed_all(config["seed"])
    model, diffusion = build_model(config).to(device), build_diffusion(config).to(device)
    ema = EMA(model, config["ema_decay"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    amp = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    clean = torch.rand(config["microbatch"], 3, config["image_size"], config["image_size"], device=device)*2-1

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def update():
        optimizer.zero_grad(set_to_none=True)
        for _ in range(config["accumulation"]):
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
                loss = diffusion.loss(model, clean)/config["accumulation"]
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimizer); scaler.update(); ema.update(model)

    for _ in range(2):
        update()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(); started = time.perf_counter()
    for _ in range(updates):
        update()
    sync(); seconds = (time.perf_counter()-started)/updates
    started = time.perf_counter()
    samples = diffusion.sample(ema.model, sample_count, config["image_size"], device, 2027)
    sync(); sample_seconds = time.perf_counter()-started
    if not torch.isfinite(samples).all():
        raise AssertionError("Sampling produced non-finite values")
    return {"environment": environment(), "config": config,
            "kind": "synthetic throughput/memory check; no baseline checkpoint is saved",
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds_per_optimizer_update": seconds,
            "compute_only_10k_update_seconds": seconds*10000,
            "full_sampler_image_count": sample_count, "full_sampler_seconds": sample_seconds,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            "note": "Training estimate excludes data loading, validation, checkpointing and final generation. Sampling throughput depends on batch size."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline_64.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--output", default="runs/preflight.json")
    args = parser.parse_args()
    if args.updates < 1 or args.sample_count < 1:
        parser.error("Counts must be positive")
    result = benchmark(read_json(args.config), choose_device(args.device), args.updates, args.sample_count)
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
