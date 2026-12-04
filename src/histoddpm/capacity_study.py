"""Stage 3E: compare base widths 32/64/128 using the validated 3D settings."""
from __future__ import annotations

import argparse
import copy
import csv
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .analyze import comparisons, loss_curves
from .checkpoint import load_checkpoint
from .common import choose_device, environment, file_hash, read_json, write_json
from .preflight import benchmark
from .resolution_study import release_memory
from .sample import generate
from .study import check_score, ensure_evaluation, ensure_training


def capacity_configuration(selected, width):
    if width not in (32, 64, 128) or selected["channels"] != [64, 128, 128, 256]:
        raise ValueError("Compare base widths 32/64/128 with fixed multipliers [1,2,2,4]")
    if selected["max_updates"] != 10000 or selected["timesteps"] != 1000:
        raise ValueError("Keep the selected 10k-update, T=1000 budget")
    if selected["microbatch"]*selected["accumulation"] != 32:
        raise ValueError("Keep effective batch 32")
    config = copy.deepcopy(selected)
    config["channels"] = [width*m for m in (1, 2, 2, 4)]
    config["time_embedding_width"] = selected.get("time_embedding_width", selected["channels"][0])
    return config


def capacity_preflight(config, folder, device, event):
    config_path, measured_path = folder/"resolved_config.json", folder/"preflight.json"
    if config_path.exists():
        resolved = read_json(config_path)
        allowed = {"microbatch", "accumulation"}
        if ({k: v for k, v in resolved.items() if k not in allowed}
                != {k: v for k, v in config.items() if k not in allowed}
                or resolved["microbatch"]*resolved["accumulation"] != 32
                or read_json(measured_path)["config"] != resolved):
            raise ValueError("Existing capacity preflight/configuration mismatch")
        return resolved, read_json(measured_path)
    for micro in dict.fromkeys([config["microbatch"], 8, 4, 2, 1]):
        if micro > config["microbatch"] or 32 % micro:
            continue
        candidate = copy.deepcopy(config)
        candidate.update(microbatch=micro, accumulation=32//micro)
        event("preflight", base_channels=config["channels"][0], microbatch=micro)
        release_memory()
        try:
            measured = benchmark(candidate, torch.device(device), updates=5, sample_count=4)
        except torch.cuda.OutOfMemoryError:
            continue
        write_json(measured_path, measured)
        write_json(config_path, candidate)
        return candidate, measured
    raise RuntimeError("Capacity preflight could not fit microbatch 1; no trial training started")


def run_capacity_study(selection_file, root, splits, output, device):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = {"stage": "3E", "test_split_used": False}

    def event(phase, **details):
        for key in ("run", "update", "target_update", "count", "base_channels", "microbatch"):
            state.pop(key, None)
        state.update(status="running", phase=phase, timestamp=datetime.now(timezone.utc).isoformat(), **details)
        write_json(output/"status.tmp.json", state)
        (output/"status.tmp.json").replace(output/"status.json")
        print(dict(state), flush=True)

    try:
        event("checking_selected_3d_configuration")
        selection = read_json(selection_file)
        if selection["stage"] != "3D" or selection["status"] != "completed" or selection["test_split_used"]:
            raise ValueError("Complete validation-only 3D selection before starting 3E")
        selected = selection["selected_config"]
        capacity_configuration(selected, 64)
        reference = Path(selection["selected_run"])
        checkpoint = reference/"checkpoints/step_010000.pt"
        saved = load_checkpoint(checkpoint)
        if saved["config"] != selected or saved["split_sha256"] != file_hash(splits):
            raise ValueError("Selected reference/configuration/split mismatch")
        del saved
        source_score = reference/"scores_010000.json"
        control_score = read_json(source_score)
        check_score(control_score, checkpoint, 1000, 2027, 16)
        if (control_score["checkpoint_sha256"] != selection["selected_checkpoint_sha256"]
                or control_score["split_sha256"] != file_hash(splits)):
            raise ValueError("Selected score identity mismatch")
        manifest = {"stage": "3E", "source_selection_sha256": file_hash(selection_file),
                    "selected_config": selected, "changed_factor": "base_channels",
                    "base_channels": [32, 64, 128], "channel_multipliers": [1, 2, 2, 4],
                    "fixed_time_embedding_width": selected.get("time_embedding_width", selected["channels"][0]),
                    "time_dim": selected["time_dim"], "stability_pilot_updates": 2000,
                    "confirmation_updates": 10000, "image_presentations_per_model": 320000,
                    "confirmation_policy": "Train each stable alternative to matched 10k; 2k previews are stability diagnostics, not quality scores.",
                    "sample_count": 1000, "sample_seed": 2027, "sample_batch_size": 16,
                    "fid_real_count": 518, "fid_fake_count": 518, "test_split_used": False}
        if (output/"study_config.json").exists() and read_json(output/"study_config.json") != manifest:
            raise ValueError("Existing capacity study settings differ")
        write_json(output/"study_config.json", manifest)
        write_json(output/"environment.json", environment())
        write_json(output/"storage_policy.json", {"keep_steps": [2000, 5000, 10000],
                   "keep_current_resume_checkpoint": True, "latest_is_alias": True,
                   "note": "Storage policy only; model configuration and training budget are unchanged."})
        for width in (32, 64, 128):
            write_json(output/"configs"/f"planned_base_{width}.json", capacity_configuration(selected, width))
        control = output/"current_64"
        control.mkdir(exist_ok=True)
        write_json(control/"config.json", selected)
        write_json(control/"reference.json", {"reused": True, "source_run": str(reference.resolve()),
                   "checkpoint_sha256": file_hash(checkpoint)})
        shutil.copy2(source_score, control/"scores_010000.json")
        loss_curves(reference, control)
        # Paired synthetic measurements on this allocation make capacity cost comparable.
        _, control_measured = capacity_preflight(capacity_configuration(selected, 64), control, device, event)
        results = [(64, reference, control_score, control_measured)]
        score_files = [source_score]
        failures = []
        for width in (32, 128):
            trial = output/("small_32" if width == 32 else "large_128")
            config, measured = capacity_preflight(capacity_configuration(selected, width), trial, device, event)
            write_json(output/"configs"/f"base_{width}.json", config)
            try:
                for target in (2000, 10000):
                    release_memory()
                    ensure_training(config, trial, target, root, splits, device, event,
                                    keep_steps=(2000, 5000, 10000))
                    loss_curves(trial, trial)
                    if target == 2000:
                        pilot, saved = trial/"pilot_samples", trial/"checkpoints/step_002000.pt"
                        event("pilot_preview", run=str(trial), base_channels=width, update=2000, count=16)
                        if not (pilot/"samples.json").exists():
                            generate(saved, pilot, 16, 16, 2027, device)
                        preview = read_json(pilot/"samples.json")
                        if preview["checkpoint_sha256"] != file_hash(saved) or preview["count"] != 16 or preview["seed"] != 2027:
                            raise ValueError("Incompatible existing capacity preview")
                release_memory()
                path, score = ensure_evaluation(trial, 10000, root, splits, device, 1000, 2027, 16,
                                                "runs/feature_cache", event)
                if score["base_channels"] != width or score["time_embedding_width"] != 64:
                    raise ValueError("Capacity evaluation must identify the fixed time embedding and varied width")
                results.append((width, trial, score, measured)); score_files.append(path)
                comparisons(score_files, output/"figures")
            except FloatingPointError as error:
                failures.append({"base_channels": width, "status": "nonfinite_training", "error": str(error)})
                write_json(output/"failures.json", failures)
                continue
            write_json(output/"completed_trials.json", [{"base_channels": w, "fid": s["fid"], "score_run": str(r)}
                                                       for w, r, s, _ in results])
        event("comparing_capacities")
        native = output/"native_grids"; native.mkdir(exist_ok=True)
        rows = []
        for width, run, score, measured in results:
            shutil.copy2(Path(score["generated_directory"])/"grid.png", native/f"base_{width}_grid.png")
            rows.append({"base_channels": width, "parameters": measured["parameters"],
                         "image_size": selected["image_size"], "noise_schedule": selected.get("noise_schedule", "linear"),
                         "time_embedding_width": 64, "time_dim": selected["time_dim"],
                         "updates": 10000, "image_presentations": 320000,
                         "fid": score["fid"], "inception_score": score["inception_score"],
                         "is_split_mean": score["is_split_mean"], "is_split_std": score["is_split_std"],
                         "training_seconds": read_json(run/"training_summary.json")["elapsed_seconds"],
                         "sampling_seconds": score["sampling_seconds"],
                         "same_gpu_preflight_seconds_per_update": measured["seconds_per_optimizer_update"],
                         "preflight_peak_cuda_bytes": measured["peak_cuda_allocated_bytes"], "reused_control": width == 64,
                         "fid_real_count": 518, "fid_fake_count": 518, "is_count": 1000})
        with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write_json(output/"selection.json", {"provisional_lower_fid_base_channels": min(rows, key=lambda r: r["fid"])["base_channels"],
                   "final_visual_review_required": True, "test_split_used": False,
                   "note": "Review FID alongside IS, native grids, capacity cost and failures before carrying full config to 3F."})
        state.update(status="completed_pending_visual_review", phase="stage3e_complete",
                     timestamp=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started,
                     comparison=str(output/"comparison.csv"), failed_trials=failures, final_visual_review_required=True)
        write_json(output/"status.json", state); print(dict(state), flush=True)
        return state
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}", timestamp=datetime.now(timezone.utc).isoformat())
        write_json(output/"status.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", default="runs/stage3/best_after_3D.json")
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/stage3/3E")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_capacity_study(args.selection, args.data_root, args.splits, args.output, choose_device(args.device))


if __name__ == "__main__":
    main()
