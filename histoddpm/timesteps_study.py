"""Stage 3G: matched-noise T=250/500/1000 using the validated Stage 3F selection."""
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
from .common import build_diffusion, choose_device, environment, file_hash, read_json, write_json
from .resolution_study import release_memory
from .sample import generate
from .study import check_score, ensure_evaluation, ensure_training


def timestep_configuration(selected, timesteps):
    if timesteps not in (250, 500, 1000):
        raise ValueError("Compare T=250, 500, 1000")
    if selected["timesteps"] != 1000 or selected["max_updates"] != 10000:
        raise ValueError("Keep the selected 10k-update control with T=1000")
    if selected["microbatch"]*selected["accumulation"] != 32:
        raise ValueError("Keep the selected effective batch 32")
    if selected.get("reference_timesteps", 1000) != 1000:
        raise ValueError("Use the selected 1000-step cumulative-noise reference")
    config = copy.deepcopy(selected)
    if timesteps != 1000:
        config.update(timesteps=timesteps, reference_timesteps=1000)
    return config


def schedule_assets(selected, output):
    import matplotlib.pyplot as plt
    import torch
    rows, checks = [], []
    reference = build_diffusion(selected)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    for steps in (250, 500, 1000):
        d = build_diffusion(timestep_configuration(selected, steps))
        indices = torch.arange(1000//steps-1, 1000, 1000//steps)
        torch.testing.assert_close(d.alpha_bar, reference.alpha_bar[indices], rtol=1e-6, atol=1e-10)
        if not torch.all((d.betas > 0) & (d.betas < 1)) or not torch.all(d.alpha_bar[1:] < d.alpha_bar[:-1]):
            raise ValueError("Invalid rediscretized schedule")
        if float(d.alpha_bar[-1]) >= 1e-4:
            raise ValueError("Terminal noise must remain near Gaussian")
        u = torch.arange(1, steps+1)/steps
        log_snr = (d.alpha_bar.log()-torch.log1p(-d.alpha_bar)).numpy()
        axes[0].plot(u.numpy(), d.alpha_bar.numpy(), label=f"T={steps}")
        axes[1].plot(u.numpy(), log_snr, label=f"T={steps}")
        rows.extend({"timesteps": steps, "step": j+1, "normalized_time": (j+1)/steps,
                     "model_time": float(d.model_timesteps(torch.tensor([j]))[0]),
                     "beta": float(d.betas[j]), "alpha_bar": float(d.alpha_bar[j]),
                     "log_snr": float(log_snr[j])} for j in range(steps))
        checks.append({"timesteps": steps, "terminal_alpha_bar": float(d.alpha_bar[-1]),
                       "terminal_snr": float(d.alpha_bar[-1]/(1-d.alpha_bar[-1])),
                       "max_beta": float(d.betas.max()), "matched_reference_points": True})
    for ax, ylabel in zip(axes, ("Cumulative alpha", "Log SNR")):
        ax.set(xlabel="Normalized diffusion time", ylabel=ylabel); ax.legend()
    for suffix in ("png", "pdf"):
        fig.savefig(output/f"timestep_schedules.{suffix}", dpi=200)
    plt.close(fig)
    with (output/"timestep_schedules.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(output/"schedule_checks.json", checks)


def run_timestep_study(selection_file, root, splits, output, device):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = {"stage": "3G", "test_split_used": False}

    def event(phase, **details):
        for key in ("run", "update", "target_update", "count", "dropout", "base_channels", "microbatch", "timesteps"):
            state.pop(key, None)
        state.update(status="running", phase=phase, timestamp=datetime.now(timezone.utc).isoformat(), **details)
        write_json(output/"status.tmp.json", state)
        (output/"status.tmp.json").replace(output/"status.json")
        print(dict(state), flush=True)

    try:
        event("checking_selected_3f_configuration")
        selection = read_json(selection_file)
        if selection["stage"] != "3F" or selection["status"] != "completed" or selection["test_split_used"]:
            raise ValueError("Complete validation-only 3F selection before starting 3G")
        selected = selection["selected_config"]
        steps_list = [250, 500, 1000]
        timestep_configuration(selected, 1000)
        schedule_assets(selected, output)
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
        manifest = {"stage": "3G", "source_selection_sha256": file_hash(selection_file),
                    "selected_config": selected, "changed_factor": "timesteps", "timesteps": steps_list,
                    "schedule_reference_steps": 1000,
                    "time_mapping": "(t+1)*1000/T-1",
                    "schedule_method": "Rediscretize the finite reference log-alpha-bar curve; preserve terminal SNR.",
                    "sampling_method": "Full own-T ancestral chain per separately trained model; random streams diverge across T.",
                    "stability_pilot_updates": 2000, "confirmation_updates": 10000,
                    "image_presentations_per_model": 320000, "sample_count": 1000,
                    "sample_seed": 2027, "sample_batch_size": 16, "fid_real_count": 518,
                    "fid_fake_count": 518, "test_split_used": False,
                    "confirmation_policy": "Each stable alternative receives 10k total updates; no selection from early MSE/previews.",
                    "checkpoint_keep_steps": [2000, 5000, 10000], "latest_is_alias": True}
        if (output/"study_config.json").exists() and read_json(output/"study_config.json") != manifest:
            raise ValueError("Existing timestep study settings differ")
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
        results = [(1000, reference, control_score, measured)]
        score_files, failures = [source_score], []
        for steps in steps_list:
            if steps == 1000:
                continue
            label = str(steps)
            trial = output/f"timesteps_{label}"
            requested = timestep_configuration(selected, steps)
            config, measured = capacity_preflight(requested, trial, device, event)
            write_json(output/"configs"/f"timesteps_{label}.json", config)
            try:
                for target in (2000, 10000):
                    release_memory()
                    ensure_training(config, trial, target, root, splits, device, event,
                                    keep_steps=(2000, 5000, 10000))
                    loss_curves(trial, trial)
                    if target == 2000:
                        pilot, saved = trial/"pilot_samples", trial/"checkpoints/step_002000.pt"
                        event("pilot_preview", run=str(trial), timesteps=steps, update=2000, count=16)
                        if not (pilot/"samples.json").exists():
                            generate(saved, pilot, 16, 16, 2027, device)
                        preview = read_json(pilot/"samples.json")
                        expected = {"checkpoint_sha256": file_hash(saved), "count": 16,
                                    "seed": 2027, "batch_size": 16, "timesteps": steps}
                        if any(preview.get(key) != value for key, value in expected.items()):
                            raise ValueError("Incompatible existing timestep preview")
                release_memory()
                path, score = ensure_evaluation(trial, 10000, root, splits, device, 1000, 2027, 16,
                                                "runs/feature_cache", event, sampling_steps=steps)
                if score["sampling_steps"] != steps or score["dropout"] != selected["dropout"] or score["base_channels"] != selected["channels"][0]:
                    raise ValueError("Evaluation must identify T and preserve selected dropout/capacity")
                results.append((steps, trial, score, measured)); score_files.append(path)
                comparisons(score_files, output/"figures", varying_factor="timesteps")
            except FloatingPointError as error:
                failures.append({"timesteps": steps, "status": "nonfinite_training", "error": str(error)})
                write_json(output/"failures.json", failures)
                continue
            write_json(output/"completed_trials.json", [{"timesteps": p, "fid": s["fid"], "score_run": str(r)}
                                                       for p, r, s, _ in results])
        event("comparing_timesteps")
        native = output/"native_grids"; native.mkdir(exist_ok=True)
        rows = []
        for steps, run, score, measured in results:
            shutil.copy2(Path(score["generated_directory"])/"grid.png", native/f"timesteps_{steps}_grid.png")
            rows.append({"timesteps": steps, "dropout": selected["dropout"], "base_channels": selected["channels"][0],
                         "parameters": measured["parameters"], "image_size": selected["image_size"],
                         "noise_schedule": selected.get("noise_schedule", "linear"),
                         "updates": 10000, "image_presentations": 320000,
                         "fid": score["fid"], "inception_score": score["inception_score"],
                         "is_split_mean": score["is_split_mean"], "is_split_std": score["is_split_std"],
                         "training_seconds": read_json(run/"training_summary.json")["elapsed_seconds"],
                         "sampling_seconds": score["sampling_seconds"],
                         "sampling_network_calls_per_image": steps,
                         "same_gpu_preflight_seconds_per_update": measured["seconds_per_optimizer_update"],
                         "preflight_peak_cuda_bytes": measured["peak_cuda_allocated_bytes"],
                         "reused_control": steps == 1000,
                         "fid_real_count": 518, "fid_fake_count": 518, "is_count": 1000})
        with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write_json(output/"selection.json", {"provisional_lower_fid_timesteps": min(rows, key=lambda r: r["fid"])["timesteps"],
                   "final_visual_review_required": True, "test_split_used": False,
                   "note": "Review FID, IS, native grids and cost before carrying full configuration into 3H."})
        state.update(status="completed_pending_visual_review", phase="stage3g_complete",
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
    parser.add_argument("--selection", default="runs/stage3/best_after_3F.json")
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/stage3/3G")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_timestep_study(args.selection, args.data_root, args.splits, args.output,
                      choose_device(args.device))


if __name__ == "__main__":
    main()
