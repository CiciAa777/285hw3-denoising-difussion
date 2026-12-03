"""Generate reproducible PNG batches from an EMA checkpoint, without contrast rescaling."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .checkpoint import load_checkpoint
from .common import (build_diffusion, build_model, choose_device, file_hash,
                     save_grid, write_json)


def generate(checkpoint_path, output, count=1000, batch_size=16, seed=2027, device="cuda"):
    if count < 1 or batch_size < 1:
        raise ValueError("Sample count and batch size must be positive")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Sample output must be empty; use a separate directory per checkpoint/seed")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    import torch
    torch.set_num_threads(config.get("cpu_threads", 4))
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["ema"])
    model.eval()
    diffusion = build_diffusion(config).to(device)
    started, records, preview = time.perf_counter(), [], []
    for start in range(0, count, batch_size):
        batch = diffusion.sample(model, min(batch_size, count-start), config["image_size"],
                                 device, seed+start, progress=True).cpu()
        for offset, image in enumerate(batch):
            name = f"{start+offset:05d}.png"
            save_grid(image.unsqueeze(0), output/name, columns=1)
            records.append({"index": start+offset, "file": name, "batch_seed": seed+start,
                            "sha256": file_hash(output/name)})
            if len(preview) < 16:
                preview.append(image)
    save_grid(torch.stack(preview), output/"grid.png")
    result = {"checkpoint_sha256": file_hash(checkpoint_path), "checkpoint_step": checkpoint["step"],
              "split_sha256": checkpoint["split_sha256"], "image_size": config["image_size"],
              "timesteps": config["timesteps"], "weights": "EMA", "seed": seed,
              "batch_size": batch_size, "count": count, "samples": records,
              "configuration": config, "device": str(device),
              "elapsed_seconds": time.perf_counter()-started}
    write_json(output/"samples.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = generate(args.checkpoint, args.output, args.count, args.batch_size,
                      args.seed, choose_device(args.device))
    print({key: result[key] for key in ("count", "checkpoint_step", "elapsed_seconds")})


if __name__ == "__main__":
    main()
