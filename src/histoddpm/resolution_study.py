"""Stage 3C: reuse the 64px control and train/evaluate a matched 128px DDPM."""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .analyze import comparisons, loss_curves
from .checkpoint import load_checkpoint
from .common import choose_device, environment, file_hash, read_json, write_json
from .preflight import benchmark
from .sample import generate
from .study import check_score, ensure_evaluation, ensure_training


def check_configuration(baseline, candidate):
    allowed = {"image_size", "microbatch", "accumulation"}
    if baseline["image_size"] != 64 or candidate["image_size"] != 128:
        raise ValueError("Stage 3C compares 64px and 128px")
    if {k: v for k, v in candidate.items() if k not in allowed} != {
            k: v for k, v in baseline.items() if k not in allowed}:
        raise ValueError("Only resolution and memory-driven microbatch/accumulation may change")
    if candidate["microbatch"]*candidate["accumulation"] != baseline["microbatch"]*baseline["accumulation"]:
        raise ValueError("Effective batch must match the baseline")


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepare_configuration(baseline, output, device, event):
    path, preflight = output/"configs/resolution_128.json", output/"preflight_128.json"
    if path.exists():
        candidate = read_json(path)
        check_configuration(baseline, candidate)
        if not preflight.exists() or read_json(preflight)["config"] != candidate:
            raise ValueError("Resolved configuration requires its matching preflight record")
        return candidate
    effective = baseline["microbatch"]*baseline["accumulation"]
    attempts = []
    for microbatch in dict.fromkeys([baseline["microbatch"], 8, 4, 2, 1]):
        if microbatch > baseline["microbatch"] or effective % microbatch:
            continue
        candidate = copy.deepcopy(baseline)
        candidate.update(image_size=128, microbatch=microbatch, accumulation=effective//microbatch)
        check_configuration(baseline, candidate)
        event("preflight", microbatch=microbatch, accumulation=candidate["accumulation"])
        release_memory()
        try:
            measured = benchmark(candidate, torch.device(device), updates=5, sample_count=4)
        except torch.cuda.OutOfMemoryError:
            attempts.append({"microbatch": microbatch, "status": "out_of_memory"})
            write_json(output/"preflight_attempts.json", attempts)
            continue
        attempts.append({"microbatch": microbatch, "status": "passed"})
        write_json(output/"preflight_attempts.json", attempts)
        write_json(preflight, measured)
        write_json(path, candidate)
        release_memory()
        return candidate
    raise RuntimeError("128px preflight failed even with microbatch 1; no training started")


def run_resolution_study(baseline, config_file, root, splits, output, device):
    baseline, output = Path(baseline), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = {"stage": "3C", "test_split_used": False}

    def event(phase, **details):
        for key in ("run", "update", "target_update", "microbatch", "accumulation", "count"):
            state.pop(key, None)
        state.update(status="running", phase=phase,
                     timestamp=datetime.now(timezone.utc).isoformat(), **details)
        write_json(output/"status.tmp.json", state)
        (output/"status.tmp.json").replace(output/"status.json")
        print(dict(state), flush=True)

    try:
        event("checking_64px_reference")
        base = read_json(config_file)
        if base["max_updates"] != 10000 or base["microbatch"]*base["accumulation"] != 32:
            raise ValueError("This comparison uses the selected 10k-update, batch-32 baseline")
        checkpoint = baseline/"checkpoints/step_010000.pt"
        original = load_checkpoint(checkpoint)
        if original["config"] != base or original["split_sha256"] != file_hash(splits):
            raise ValueError("Reference checkpoint/configuration/split mismatch")
        del original
        score64_path = baseline/"scores_010000.json"
        score64 = read_json(score64_path)
        check_score(score64, checkpoint, 1000, 2027, 16)
        if score64["split_sha256"] != file_hash(splits):
            raise ValueError("Reference score uses a different split")
        reference = output/"resolution_64"
        reference.mkdir(exist_ok=True)
        write_json(reference/"config.json", base)
        shutil.copy2(score64_path, reference/"scores_010000.json")
        write_json(reference/"reference.json", {"reused": True, "source_run": str(baseline.resolve()),
                   "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": file_hash(checkpoint),
                   "new_training_updates": 0})
        loss_curves(baseline, reference)
        event("reuse_64px_reference", validation_fid=score64["fid"])

        candidate = prepare_configuration(base, output, device, event)
        manifest = {"stage": "3C", "baseline_config": base, "candidate_config": candidate,
                    "baseline_checkpoint_sha256": score64["checkpoint_sha256"],
                    "split_sha256": file_hash(splits), "confirmation_updates": 10000,
                    "image_presentations_per_model": 320000, "sample_count": 1000,
                    "sample_seed": 2027, "sample_batch_size": 16,
                    "fid_real_count": 518, "fid_fake_count": 518, "test_split_used": False,
                    "selection": "Validation FID primary, native-resolution grids, IS, and compute; review after completion."}
        if (output/"study_config.json").exists() and read_json(output/"study_config.json") != manifest:
            raise ValueError("Existing 3C study settings differ; use a new output directory")
        write_json(output/"study_config.json", manifest)
        write_json(output/"environment.json", environment())
        run = output/"resolution_128"
        for target in (2000, 10000):
            release_memory()
            ensure_training(candidate, run, target, root, splits, device, event)
            loss_curves(run, run)
            if target == 2000:
                pilot = run/"pilot_samples"
                saved = run/"checkpoints/step_002000.pt"
                event("pilot_preview", run=str(run), update=target, count=16)
                if not (pilot/"samples.json").exists():
                    generate(saved, pilot, 16, 16, 2027, device)
                pilot_manifest = read_json(pilot/"samples.json")
                if (pilot_manifest["checkpoint_sha256"] != file_hash(saved)
                        or pilot_manifest["count"] != 16 or pilot_manifest["seed"] != 2027):
                    raise ValueError("Existing pilot preview has incompatible identity/settings")
        release_memory()
        score128_path, score128 = ensure_evaluation(
            run, 10000, root, splits, device, 1000, 2027, 16, "runs/feature_cache", event)
        event("comparing_resolutions")
        comparisons([score64_path, score128_path], output/"figures")
        native = output/"native_grids"
        native.mkdir(exist_ok=True)
        rows = []
        for size, source, score in [(64, baseline, score64), (128, run, score128)]:
            shutil.copy2(Path(score["generated_directory"])/"grid.png", native/f"{size}px_grid.png")
            summary = read_json(source/"training_summary.json")
            with (source/"losses.csv").open(newline="", encoding="utf-8") as stream:
                final = next(row for row in csv.DictReader(stream) if int(row["update"]) == 10000)
            rows.append({"resolution": size, "updates": 10000, "image_presentations": 320000,
                         "learning_rate": candidate["learning_rate"], "effective_batch": 32,
                         "fid": score["fid"], "inception_score": score["inception_score"],
                         "is_split_mean": score["is_split_mean"], "is_split_std": score["is_split_std"],
                         "ema_validation_mse": float(final["ema_validation_mse"]),
                         "training_seconds": summary["elapsed_seconds"],
                         "sampling_seconds": score["sampling_seconds"], "reused_control": size == 64,
                         "fid_real_count": 518, "fid_fake_count": 518, "is_count": 1000,
                         "checkpoint_sha256": score["checkpoint_sha256"]})
        with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        state.update(status="completed_pending_visual_review", phase="stage3c_complete",
                     timestamp=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=time.perf_counter()-started, comparison=str(output/"comparison.csv"),
                     native_grids=str(native), final_visual_review_required=True)
        write_json(output/"status.json", state)
        print(dict(state), flush=True)
        return state
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}",
                     timestamp=datetime.now(timezone.utc).isoformat())
        write_json(output/"status.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="runs/baseline_64")
    parser.add_argument("--config", default="configs/baseline_64.json")
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/stage3/3C")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_resolution_study(args.baseline, args.config, args.data_root, args.splits, args.output,
                         choose_device(args.device))


if __name__ == "__main__":
    main()
