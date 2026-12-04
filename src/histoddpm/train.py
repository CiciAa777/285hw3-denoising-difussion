"""Train a DDPM with accumulation, EMA, fixed validation draws, and exact data resume."""
from __future__ import annotations

import argparse
import csv
import os
import signal
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoint import (EMA, load_checkpoint, restore_random_state, save_checkpoint,
                         publish_latest, prune_checkpoints)
from .common import (build_diffusion, build_model, choose_device, environment, file_hash,
                     read_json, seed_all, validate_config, write_json)
from .data import HistopathologyDataset, TrainingBatches


def rewrite_loss_log(path, fields, rows):
    """Publish a fresh log inode; retain the previous file if storage rejects the write."""
    path = Path(path)
    temporary = path.with_name(path.name+".rewrite.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@torch.inference_mode()
def validation_loss(model, diffusion, dataset, config, device):
    """Same four stratified draws per image at every validation, independent of training RNG."""
    generator = torch.Generator().manual_seed(config["validation_seed"])
    loader = DataLoader(dataset, batch_size=config["eval_batch_size"], shuffle=False,
                        num_workers=0, generator=torch.Generator().manual_seed(0))
    model.eval()
    total, count = 0.0, 0
    for clean in loader:
        clean = clean.to(device)
        for draw in range(config["validation_draws"]):
            low = draw*diffusion.timesteps//config["validation_draws"]
            high = (draw+1)*diffusion.timesteps//config["validation_draws"]
            timesteps = torch.randint(low, high, (len(clean),), generator=generator).to(device)
            noise = torch.randn(clean.shape, generator=generator).to(device)
            value = diffusion.loss(model, clean, timesteps, noise)
            total += float(value)*len(clean)
            count += len(clean)
    return total/count


def train(config, data_root, splits, output, device, stop_after=None, resume=None, quiet=False,
          keep_steps=None):
    validate_config(config)
    device, output = torch.device(device), Path(output)
    torch.set_num_threads(config["cpu_threads"])
    seed_all(config["seed"])
    output.mkdir(parents=True, exist_ok=True)
    config_path, log_path = output/"config.json", output/"losses.csv"
    if config_path.exists():
        if not resume:
            raise FileExistsError("Run already exists; use --resume or a new --output")
        if read_json(config_path) != config:
            raise ValueError("Cannot change an existing run's configuration")
    elif resume:
        raise ValueError("Resume into the original run directory containing config.json")
    write_json(config_path, config)
    write_json(output/"environment.json", environment())
    split_hash = file_hash(splits)
    train_data = HistopathologyDataset(data_root, splits, "train", config["image_size"], augment=True)
    val_data = HistopathologyDataset(data_root, splits, "validation", config["image_size"])
    model, diffusion = build_model(config).to(device), build_diffusion(config).to(device)
    ema = EMA(model, config["ema_decay"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 betas=tuple(config["adam_betas"]), eps=config["adam_eps"])
    amp = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step, consumed, elapsed_before = 0, 0, 0.0
    if resume:
        checkpoint = load_checkpoint(resume, device)
        if checkpoint["config"] != config or checkpoint["split_sha256"] != split_hash:
            raise ValueError("Checkpoint configuration or split identity does not match")
        model.load_state_dict(checkpoint["model"])
        ema.model.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        step, consumed = checkpoint["step"], checkpoint["consumed_batches"]
        elapsed_before = checkpoint["elapsed_seconds"]
        restore_random_state(checkpoint["rng"])
    target = config["max_updates"] if stop_after is None else min(stop_after, config["max_updates"])
    if target <= step:
        raise ValueError("Requested stop is not after the checkpoint's completed update")
    batches = TrainingBatches(len(train_data), config["microbatch"], config["seed"], consumed)
    loader = DataLoader(train_data, batch_sampler=batches, num_workers=config["num_workers"],
                        pin_memory=device.type == "cuda", persistent_workers=config["num_workers"] > 0,
                        generator=torch.Generator().manual_seed(config["seed"]))
    iterator = iter(loader)
    fields = ["update", "train_mse", "ema_validation_mse", "grad_norm", "elapsed_seconds"]
    # A resumed checkpoint may precede the last flushed CSV row. Discard only that uncommitted tail.
    rows = []
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if int(row["update"]) <= step]
    rewrite_loss_log(log_path, fields, rows)
    stop = [False]
    handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        handlers[sig] = signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    started, skipped = time.perf_counter(), 0

    def save(path):
        save_checkpoint(path, model, ema, optimizer, scaler, config, step, consumed,
                        split_hash, elapsed_before+time.perf_counter()-started)

    try:
        with log_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            while step < target:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for _ in range(config["accumulation"]):
                    clean = next(iterator).to(device, non_blocking=True)
                    consumed += 1
                    with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
                        loss = diffusion.loss(model, clean)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss; run stopped")
                    losses.append(float(loss.detach()))
                    scaler.scale(loss/config["accumulation"]).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
                if not amp and not torch.isfinite(grad_norm):
                    raise FloatingPointError("Non-finite gradient norm; run stopped")
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if amp and scaler.get_scale() < old_scale:
                    skipped += 1
                    if skipped >= 20:
                        raise FloatingPointError("20 consecutive AMP overflows; reduce the microbatch or inspect numerics")
                    if stop[0]:
                        break
                    continue
                skipped = 0
                step += 1
                ema.update(model)
                val = ""
                if step % config["validation_every"] == 0 or step == target:
                    val = validation_loss(ema.model, diffusion, val_data, config, device)
                row = {"update": step, "train_mse": sum(losses)/len(losses),
                       "ema_validation_mse": val, "grad_norm": float(grad_norm),
                       "elapsed_seconds": elapsed_before+time.perf_counter()-started}
                writer.writerow(row)
                stream.flush()
                if not quiet and (step % config["log_every"] == 0 or step == target):
                    print(row, flush=True)
                if step % config["checkpoint_every"] == 0 or step == target or stop[0]:
                    stream.flush(); os.fsync(stream.fileno())
                    completed = output/"checkpoints"/f"step_{step:06d}.pt"
                    save(completed)
                    publish_latest(completed, output/"checkpoints"/"latest.pt")
                    if keep_steps is not None:
                        prune_checkpoints(output/"checkpoints", keep_steps, step)
                if stop[0]:
                    break
        if stop[0]:
            completed = output/"checkpoints"/f"step_{step:06d}.pt"
            save(completed)
            publish_latest(completed, output/"checkpoints"/"latest.pt")
            if keep_steps is not None:
                prune_checkpoints(output/"checkpoints", keep_steps, step)
        summary = {"completed_updates": step, "target_updates": target,
                   "interrupted": stop[0], "consumed_microbatches": consumed,
                   "elapsed_seconds": elapsed_before+time.perf_counter()-started,
                   "effective_batch": config["microbatch"]*config["accumulation"],
                   "split_sha256": split_hash}
        write_json(output/"training_summary.json", summary)
        return summary
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        del iterator, loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline_64.json")
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/baseline_64")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-updates", type=int, help="Stop early without changing the run configuration")
    parser.add_argument("--resume", help="Own checkpoint from this run")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    print(train(read_json(args.config), args.data_root, args.splits, args.output,
                choose_device(args.device), args.max_updates, args.resume, args.quiet))


if __name__ == "__main__":
    main()
