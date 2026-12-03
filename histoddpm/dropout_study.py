"""Stage 3F: dropout-only comparisons using the validated Stage 3E configuration."""
from __future__ import annotations

import argparse
import copy
import csv
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from .analyze import comparisons, loss_curves
from .capacity_study import capacity_preflight
from .checkpoint import load_checkpoint
from .common import choose_device, environment, file_hash, read_json, write_json
from .resolution_study import release_memory
from .sample import generate
from .study import check_score, ensure_evaluation, ensure_training


def dropout_configuration(selected, rate):
    if rate not in (0.0, 0.1, 0.2, 0.3):
        raise ValueError("Dropout study supports 0, 0.1, 0.2 and optional cosine-only 0.3")
    if rate == 0.3 and selected.get("noise_schedule", "linear") != "cosine":
        raise ValueError("Dropout 0.3 is only an optional cosine-schedule trial")
    if selected["max_updates"] != 10000 or selected["timesteps"] != 1000:
        raise ValueError("Keep the selected 10k-update, T=1000 budget")
    if selected["microbatch"]*selected["accumulation"] != 32:
        raise ValueError("Keep the selected effective batch 32")
    config = copy.deepcopy(selected)
    config["dropout"] = rate
    return config


def run_dropout_study(selection_file, root, splits, output, device, include_cosine_03=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = {"stage": "3F", "test_split_used": False}

    def event(phase, **details):
        for key in ("run", "update", "target_update", "count", "dropout", "base_channels", "microbatch"):
            state.pop(key, None)
        state.update(status="running", phase=phase, timestamp=datetime.now(timezone.utc).isoformat(), **details)
        write_json(output/"status.tmp.json", state)
        (output/"status.tmp.json").replace(output/"status.json")
        print(dict(state), flush=True)

    try:
        event("checking_selected_3e_configuration")
        selection = read_json(selection_file)
        if selection["stage"] != "3E" or selection["status"] != "completed" or selection["test_split_used"]:
            raise ValueError("Complete validation-only 3E selection before starting 3F")
        selected = selection["selected_config"]
        rates = [0.0, 0.1, 0.2]
        if include_cosine_03:
            dropout_configuration(selected, 0.3)
            rates.append(0.3)
        if selected["dropout"] not in rates:
            raise ValueError("Selected control dropout must be one of the compared settings")
        dropout_configuration(selected, selected["dropout"])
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
        manifest = {"stage": "3F", "source_selection_sha256": file_hash(selection_file),
                    "selected_config": selected, "changed_factor": "dropout", "dropout_rates": rates,
                    "stability_pilot_updates": 2000, "confirmation_updates": 10000,
                    "image_presentations_per_model": 320000, "sample_count": 1000,
                    "sample_seed": 2027, "sample_batch_size": 16, "fid_real_count": 518,
                    "fid_fake_count": 518, "test_split_used": False,
                    "confirmation_policy": "Each stable alternative receives 10k total updates; no selection from early MSE/previews.",
                    "checkpoint_keep_steps": [2000, 5000, 10000], "latest_is_alias": True}
        if (output/"study_config.json").exists() and read_json(output/"study_config.json") != manifest:
            raise ValueError("Existing dropout study settings differ")
        write_json(output/"study_config.json", manifest)
        write_json(output/"environment.json", environment())
        control = output/"control"
        control.mkdir(exist_ok=True)
        write_json(control/"config.json", selected)
        shutil.copy2(source_score, control/"scores_010000.json")
        write_json(control/"reference.json", {"reused": True, "source_run": str(reference.resolve()),
                   "checkpoint_sha256": file_hash(checkpoint)})
        loss_curves(reference, control)
        _, measured = capacity_preflight(selected, control, device, event)
        results = [(selected["dropout"], reference, control_score, measured)]
        score_files, failures = [source_score], []
        for rate in rates:
            if rate == selected["dropout"]:
                continue
            label = str(rate).replace(".", "p")
            trial = output/f"dropout_{label}"
            requested = dropout_configuration(selected, rate)
            config, measured = capacity_preflight(requested, trial, device, event)
            write_json(output/"configs"/f"dropout_{label}.json", config)
            try:
                for target in (2000, 10000):
                    release_memory()
                    ensure_training(config, trial, target, root, splits, device, event,
                                    keep_steps=(2000, 5000, 10000))
                    loss_curves(trial, trial)
                    if target == 2000:
                        pilot, saved = trial/"pilot_samples", trial/"checkpoints/step_002000.pt"
                        event("pilot_preview", run=str(trial), dropout=rate, update=2000, count=16)
                        if not (pilot/"samples.json").exists():
                            generate(saved, pilot, 16, 16, 2027, device)
                        preview = read_json(pilot/"samples.json")
                        if preview["checkpoint_sha256"] != file_hash(saved) or preview["count"] != 16 or preview["seed"] != 2027:
                            raise ValueError("Incompatible existing dropout preview")
                release_memory()
                path, score = ensure_evaluation(trial, 10000, root, splits, device, 1000, 2027, 16,
                                                "runs/feature_cache", event)
                if score["dropout"] != rate or score["base_channels"] != selected["channels"][0]:
                    raise ValueError("Evaluation must identify dropout and preserve selected capacity")
                results.append((rate, trial, score, measured)); score_files.append(path)
                comparisons(score_files, output/"figures")
            except FloatingPointError as error:
                failures.append({"dropout": rate, "status": "nonfinite_training", "error": str(error)})
                write_json(output/"failures.json", failures)
                continue
            write_json(output/"completed_trials.json", [{"dropout": p, "fid": s["fid"], "score_run": str(r)}
                                                       for p, r, s, _ in results])
        event("comparing_dropout")
        native = output/"native_grids"; native.mkdir(exist_ok=True)
        rows = []
        for rate, run, score, measured in results:
            shutil.copy2(Path(score["generated_directory"])/"grid.png", native/f"dropout_{rate:g}_grid.png")
            rows.append({"dropout": rate, "base_channels": selected["channels"][0],
                         "parameters": measured["parameters"], "image_size": selected["image_size"],
                         "noise_schedule": selected.get("noise_schedule", "linear"),
                         "updates": 10000, "image_presentations": 320000,
                         "fid": score["fid"], "inception_score": score["inception_score"],
                         "is_split_mean": score["is_split_mean"], "is_split_std": score["is_split_std"],
                         "training_seconds": read_json(run/"training_summary.json")["elapsed_seconds"],
                         "sampling_seconds": score["sampling_seconds"],
                         "same_gpu_preflight_seconds_per_update": measured["seconds_per_optimizer_update"],
                         "preflight_peak_cuda_bytes": measured["peak_cuda_allocated_bytes"],
                         "reused_control": rate == selected["dropout"],
                         "fid_real_count": 518, "fid_fake_count": 518, "is_count": 1000})
        with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write_json(output/"selection.json", {"provisional_lower_fid_dropout": min(rows, key=lambda r: r["fid"])["dropout"],
                   "final_visual_review_required": True, "test_split_used": False,
                   "note": "Review FID, IS, native grids and cost before carrying full configuration into 3G."})
        state.update(status="completed_pending_visual_review", phase="stage3f_complete",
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
    parser.add_argument("--selection", default="runs/stage3/best_after_3E.json")
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/stage3/3F")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--include-cosine-03", action="store_true")
    args = parser.parse_args()
    run_dropout_study(args.selection, args.data_root, args.splits, args.output,
                      choose_device(args.device), args.include_cosine_03)


if __name__ == "__main__":
    main()
