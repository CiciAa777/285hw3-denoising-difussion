"""Stage 3D: compare linear and cosine schedules using the validated 3C selection."""
from __future__ import annotations

import argparse
import copy
import csv
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .analyze import comparisons, loss_curves
from .checkpoint import load_checkpoint
from .common import build_diffusion, choose_device, environment, file_hash, read_json, write_json
from .preflight import benchmark
from .resolution_study import release_memory
from .sample import generate
from .study import check_score, ensure_evaluation, ensure_training


def cosine_configuration(selected):
    if selected.get("noise_schedule", "linear") != "linear":
        raise ValueError("Stage 3D requires the selected linear-schedule control")
    if selected["timesteps"] != 1000 or selected["max_updates"] != 10000:
        raise ValueError("Use the confirmed T=1000, 10k-update setting")
    if selected["microbatch"]*selected["accumulation"] != 32:
        raise ValueError("Keep the selected effective batch 32")
    candidate = copy.deepcopy(selected)
    candidate["noise_schedule"] = "cosine"
    return candidate


def schedule_assets(selected, candidate, output):
    import matplotlib.pyplot as plt
    schedules = {name: build_diffusion(config) for name, config in [("linear", selected), ("cosine", candidate)]}
    steps = selected["timesteps"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    rows = [{"step": i+1, "normalized_time": (i+1)/steps} for i in range(steps)]
    for name, diffusion in schedules.items():
        cumulative = diffusion.alpha_bar.double().numpy()
        log_snr = np.log(cumulative)-np.log1p(-cumulative)
        axes[0].plot(np.arange(1, steps+1)/steps, cumulative, label=name)
        axes[1].plot(np.arange(1, steps+1)/steps, log_snr, label=name)
        for i, row in enumerate(rows):
            row.update({f"{name}_beta": float(diffusion.betas[i]),
                        f"{name}_alpha_bar": float(cumulative[i]), f"{name}_log_snr": float(log_snr[i])})
    axes[0].set(xlabel="Normalized diffusion time", ylabel="Cumulative alpha")
    axes[1].set(xlabel="Normalized diffusion time", ylabel="Log SNR")
    for ax in axes:
        ax.legend()
    for extension in ("png", "pdf"):
        fig.savefig(output/f"noise_schedules.{extension}", dpi=200)
    plt.close(fig)
    with (output/"noise_schedules.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run_schedule_study(selection_file, root, splits, output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started, state = time.perf_counter(), {"stage": "3D", "test_split_used": False}

    def event(phase, **details):
        for key in ("run", "update", "target_update", "count"):
            state.pop(key, None)
        state.update(status="running", phase=phase,
                     timestamp=datetime.now(timezone.utc).isoformat(), **details)
        write_json(output/"status.tmp.json", state)
        (output/"status.tmp.json").replace(output/"status.json")
        print(dict(state), flush=True)

    try:
        event("checking_selected_3c_configuration")
        selection = read_json(selection_file)
        if selection["stage"] != "3C" or selection["status"] != "completed" or selection["test_split_used"]:
            raise ValueError("Complete validation-only 3C selection before starting 3D")
        selected = selection["selected_config"]
        candidate = cosine_configuration(selected)
        reference = Path(selection["selected_run"])
        checkpoint = reference/"checkpoints/step_010000.pt"
        saved = load_checkpoint(checkpoint)
        if saved["config"] != selected or saved["split_sha256"] != file_hash(splits):
            raise ValueError("Selected checkpoint/configuration/split mismatch")
        del saved
        linear_path = reference/"scores_010000.json"
        linear = read_json(linear_path)
        check_score(linear, checkpoint, 1000, 2027, 16)
        if (linear["checkpoint_sha256"] != selection["selected_checkpoint_sha256"]
                or linear["split_sha256"] != file_hash(splits)):
            raise ValueError("Selected control score identity mismatch")
        manifest = {"stage": "3D", "source_selection_sha256": file_hash(selection_file),
                    "reference_run": str(reference), "reference_config": selected,
                    "candidate_config": candidate, "changed_factor": "noise_schedule",
                    "cosine_definition": {"offset": 0.008, "max_beta": 0.999,
                        "source": "https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py"},
                    "split_sha256": file_hash(splits), "stability_pilot_updates": 2000,
                    "confirmation_updates": 10000, "image_presentations_per_model": 320000,
                    "screening_rule": "Finite training and a 16-image 2k stability preview; stable candidate continues to 10k. No early quality claim.",
                    "sample_count": 1000, "sample_seed": 2027, "sample_batch_size": 16,
                    "fid_real_count": 518, "fid_fake_count": 518, "test_split_used": False}
        if (output/"study_config.json").exists() and read_json(output/"study_config.json") != manifest:
            raise ValueError("Existing 3D settings differ; use another output directory")
        write_json(output/"study_config.json", manifest)
        write_json(output/"configs/cosine.json", candidate)
        write_json(output/"environment.json", environment())
        control = output/"linear_reference"
        control.mkdir(exist_ok=True)
        write_json(control/"config.json", selected)
        shutil.copy2(linear_path, control/"scores_010000.json")
        write_json(control/"reference.json", {"reused": True, "source_run": str(reference.resolve()),
                   "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": file_hash(checkpoint)})
        loss_curves(reference, control)
        schedule_assets(selected, candidate, output)
        event("reuse_linear_control", reference_validation_fid=linear["fid"])
        preflight = output/"preflight_cosine.json"
        if not preflight.exists():
            event("preflight_cosine")
            release_memory()
            write_json(preflight, benchmark(candidate, device, updates=5, sample_count=4))
        if read_json(preflight)["config"] != candidate:
            raise ValueError("Preflight/configuration mismatch")
        run = output/"cosine"
        for target in (2000, 10000):
            release_memory()
            ensure_training(candidate, run, target, root, splits, device, event)
            loss_curves(run, run)
            if target == 2000:
                pilot, saved = run/"pilot_samples", run/"checkpoints/step_002000.pt"
                event("pilot_preview", run=str(run), update=2000, count=16)
                if not (pilot/"samples.json").exists():
                    generate(saved, pilot, 16, 16, 2027, device)
                preview = read_json(pilot/"samples.json")
                if preview["checkpoint_sha256"] != file_hash(saved) or preview["count"] != 16 or preview["seed"] != 2027:
                    raise ValueError("Incompatible existing pilot preview")
        release_memory()
        cosine_path, cosine = ensure_evaluation(run, 10000, root, splits, device, 1000, 2027, 16,
                                               "runs/feature_cache", event)
        if cosine["noise_schedule"] != "cosine":
            raise ValueError("Cosine evaluation must record its noise schedule")
        event("comparing_noise_schedules")
        comparisons([linear_path, cosine_path], output/"figures")
        rows = []
        native = output/"native_grids"; native.mkdir(exist_ok=True)
        for name, source, score in [("linear", reference, linear), ("cosine", run, cosine)]:
            shutil.copy2(Path(score["generated_directory"])/"grid.png", native/f"{name}_grid.png")
            rows.append({"noise_schedule": name, "image_size": selected["image_size"],
                         "updates": 10000, "image_presentations": 320000,
                         "fid": score["fid"], "inception_score": score["inception_score"],
                         "is_split_mean": score["is_split_mean"], "is_split_std": score["is_split_std"],
                         "training_seconds": read_json(source/"training_summary.json")["elapsed_seconds"],
                         "sampling_seconds": score["sampling_seconds"], "reused_control": name == "linear",
                         "fid_real_count": 518, "fid_fake_count": 518, "is_count": 1000})
        with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write_json(output/"selection.json", {"provisional_lower_fid_schedule": "cosine" if cosine["fid"] < linear["fid"] else "linear",
                   "final_visual_review_required": True, "test_split_used": False,
                   "note": "Review native grids, IS and compute before carrying the validated configuration into 3E."})
        state.update(status="completed_pending_visual_review", phase="stage3d_complete",
                     timestamp=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started,
                     comparison=str(output/"comparison.csv"), final_visual_review_required=True)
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
    parser.add_argument("--selection", default="runs/stage3/best_after_3C.json")
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/stage3/3D")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_schedule_study(args.selection, args.data_root, args.splits, args.output, choose_device(args.device))


if __name__ == "__main__":
    main()
