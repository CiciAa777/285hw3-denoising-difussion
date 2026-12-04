"""Confirm promising settings at 10k and carry the lowest observed validation FID forward."""
from __future__ import annotations

import argparse
import copy
import csv
import math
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


STAGES = [("R1", "learning_rate", 4e-4), ("R2", "base_channels", 128),
          ("R3", "dropout", 0.0), ("R4", "timesteps", 500)]
EXISTING = ["runs/baseline_64", "runs/lr_4e-4", "runs/stage3/3E/large_128",
            "runs/stage3/3F/dropout_0p0", "runs/stage3/3G/timesteps_500"]


def candidate_configuration(selected, factor, value):
    if selected["max_updates"] != 10000 or selected["microbatch"]*selected["accumulation"] != 32:
        raise ValueError("Follow-up requires 10k updates and effective batch 32")
    config = copy.deepcopy(selected)
    if factor == "base_channels" and value == 128:
        config["time_embedding_width"] = selected.get("time_embedding_width", selected["channels"][0])
        config["channels"] = [128, 256, 256, 512]
    elif factor == "timesteps" and value == 500 and selected["timesteps"] == 1000:
        config.update(timesteps=500, reference_timesteps=1000)
    elif (factor, value) in [("learning_rate", 4e-4), ("dropout", 0.0)]:
        config[factor] = value
    else:
        raise ValueError("Unsupported follow-up factor/setting")
    return config


def lowest_fid(entries):
    for entry in entries:
        score = entry["score"]
        if not all(math.isfinite(score[k]) and score[k] > 0 for k in ("fid", "inception_score")):
            raise ValueError("Selection requires finite positive quality metrics")
    # Stable ties retain the first entry. There is no percentage or IS-ratio gate.
    return min(entries, key=lambda entry: entry["score"]["fid"])


def matching_run(config, pool, fallback):
    for folder in pool:
        folder = Path(folder)
        if (folder/"config.json").is_file() and read_json(folder/"config.json") == config:
            return folder
    return Path(fallback)


def verify_entry(run, splits):
    run = Path(run)
    checkpoint = run/"checkpoints/step_010000.pt"
    saved = load_checkpoint(checkpoint)
    config = saved["config"]
    if saved["step"] != 10000 or saved["split_sha256"] != file_hash(splits):
        raise ValueError("Reference checkpoint budget/split mismatch")
    del saved
    path = run/"scores_010000.json"
    score = read_json(path)
    check_score(score, checkpoint, 1000, 2027, 16, sampling_steps=config["timesteps"])
    if score["split_sha256"] != file_hash(splits):
        raise ValueError("Reference score split mismatch")
    return dict(run=str(run), config=config, score_file=str(path), score=score)


def confirm_candidate(config, run, evidence, root, splits, device, event):
    evidence.mkdir(parents=True, exist_ok=True)
    resolved, measured = capacity_preflight(config, evidence, device, event)
    # Exact resume must retain the old microbatch/data ordering as well as effective batch.
    if (run/"checkpoints/latest.pt").exists() and resolved != config:
        raise ValueError("Cannot change an existing run's microbatch for exact resume")
    config = resolved
    write_json(evidence/"requested_config.json", config)
    final = run/"checkpoints/step_010000.pt"
    if not final.exists():
        latest = run/"checkpoints/latest.pt"
        step = load_checkpoint(latest)["step"] if latest.exists() else 0
        if step == 2000 and run == Path("runs/lr_4e-4"):
            archive = evidence/"resume_source"
            if not (archive/"manifest.json").exists():
                archive.mkdir(parents=True, exist_ok=True)
                for name in ("config.json", "environment.json", "training_summary.json", "losses.csv"):
                    if (run/name).exists():
                        shutil.copy2(run/name, archive/name)
                write_json(archive/"manifest.json", dict(original_update=2000,
                           checkpoint_sha256=file_hash(run/"checkpoints/step_002000.pt"),
                           note="Original 3B checkpoint and scores remain; preserve pre-extension logs/summary here."))
        if step < 2000:
            release_memory()
            ensure_training(config, run, 2000, root, splits, device, event, keep_steps=(10000,))
            pilot = evidence/"pilot_samples"
            if not (pilot/"samples.json").exists():
                event("pilot_preview", run=str(run), update=2000)
                generate(run/"checkpoints/step_002000.pt", pilot, 16, 16, 2027, device)
        # Preserve the old LR trial's original 2k checkpoint. Fresh large models retain
        # final/current only; pilot images and all loss observations remain saved.
        keep = (2000, 10000) if run == Path("runs/lr_4e-4") else (10000,)
        release_memory()
        ensure_training(config, run, 10000, root, splits, device, event, keep_steps=keep)
    loss_curves(run, evidence)
    release_memory()
    ensure_evaluation(run, 10000, root, splits, device, 1000, 2027, 16,
                      "runs/feature_cache", event, sampling_steps=config["timesteps"])
    result = verify_entry(run, splits)
    result["preflight"] = measured
    return result


def check_protocol(entries):
    keys = ["protocol", "real_cache_key", "split_sha256", "split", "fid_real_count", "fid_fake_count",
            "is_count", "sample_seed", "sample_batch_size", "is_splits"]
    for entry in entries[1:]:
        for key in keys:
            if entry["score"][key] != entries[0]["score"][key]:
                raise ValueError(f"Follow-up evaluation protocol differs: {key}")


def run_followup(root, splits, output, device):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = dict(study="followup", status="running", test_split_used=False)

    def event(phase, **details):
        for key in ("run", "update", "target_update", "count", "base_channels", "microbatch"):
            state.pop(key, None)
        state.update(phase=phase, timestamp=datetime.now(timezone.utc).isoformat(), **details)
        write_json(output/"status.json", state); print(dict(state), flush=True)

    try:
        event("checking_reference")
        control = verify_entry("runs/baseline_64", splits)
        manifest = dict(study="followup", stages=STAGES, control_config=control["config"],
                        control_checkpoint_sha256=control["score"]["checkpoint_sha256"],
                        selection="Lowest observed validation FID; no percent-improvement or IS-ratio threshold. Final grids require review.",
                        optimizer_updates=10000, effective_batch=32, image_presentations=320000,
                        sample_count=1000, sample_seed=2027, sample_batch_size=16,
                        fid_real_count=518, fid_fake_count=518, test_split_used=False,
                        checkpoint_policy="Fresh runs retain final plus current resume; old LR keeps original 2k.")
        if (output/"study_config.json").exists() and read_json(output/"study_config.json") != json_compatible(manifest):
            raise ValueError("Existing follow-up settings differ")
        write_json(output/"study_config.json", manifest)
        write_json(output/"environment.json", environment())
        all_entries, ledger = [control], []
        pool = [Path(p) for p in EXISTING]
        for label, factor, value in STAGES:
            event("starting_comparison", comparison=label, factor=factor)
            config = candidate_configuration(control["config"], factor, value)
            evidence = output/label
            run = matching_run(config, pool, evidence/"candidate")
            if (run/"scores_010000.json").exists():
                event("reusing_completed_candidate", run=str(run))
                candidate = verify_entry(run, splits)
                if candidate["config"] != config:
                    raise ValueError("Reused candidate has a different configuration")
                evidence.mkdir(parents=True, exist_ok=True)
                loss_curves(run, evidence)
            else:
                candidate = confirm_candidate(config, run, evidence, root, splits, device, event)
            check_protocol([control, candidate])
            comparisons([control["score_file"], candidate["score_file"]], evidence/"figures",
                        varying_factor="timesteps" if factor == "timesteps" else None)
            chosen = lowest_fid([control, candidate])
            record = dict(comparison=label, changed_factor=factor, candidate_value=value,
                          incoming_run=control["run"], candidate_run=candidate["run"],
                          incoming_fid=control["score"]["fid"], candidate_fid=candidate["score"]["fid"],
                          provisional_selected_run=chosen["run"], selected_config=chosen["config"],
                          selected_fid=chosen["score"]["fid"], selected_is=chosen["score"]["inception_score"],
                          percent_threshold=None, final_visual_review_required=True, test_split_used=False)
            write_json(evidence/"decision.json", record)
            ledger.append(record); write_json(output/"decisions.json", ledger)
            all_entries.append(candidate); pool.append(run)
            control = chosen
            write_json(output/f"best_after_{label}.json", chosen)
        # Include the earlier nominal FID winner and efficiency candidate as references.
        for run in ("runs/stage3/3F/dropout_0p0", "runs/stage3/3G/timesteps_500", "runs/stage3/3E/large_128"):
            entry = verify_entry(run, splits)
            if entry["score"]["checkpoint_sha256"] not in {e["score"]["checkpoint_sha256"] for e in all_entries}:
                all_entries.append(entry)
        check_protocol(all_entries)
        rows = []
        native = output/"native_grids"; native.mkdir(exist_ok=True)
        for i, entry in enumerate(all_entries):
            s, c = entry["score"], entry["config"]
            shutil.copy2(Path(s["generated_directory"])/"grid.png", native/f"model_{i:02d}.png")
            rows.append(dict(run=entry["run"], learning_rate=c["learning_rate"], base_channels=c["channels"][0],
                             dropout=c["dropout"], timesteps=c["timesteps"], updates=10000, image_presentations=320000,
                             fid=s["fid"], inception_score=s["inception_score"], is_split_mean=s["is_split_mean"],
                             is_split_std=s["is_split_std"], sampling_seconds=s["sampling_seconds"],
                             training_seconds=read_json(Path(entry["run"])/"training_summary.json")["elapsed_seconds"],
                             checkpoint_sha256=s["checkpoint_sha256"], native_grid=f"native_grids/model_{i:02d}.png"))
        with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write_json(output/"selection.json", dict(provisional_lowest_fid=lowest_fid(all_entries),
                   final_visual_review_required=True, test_split_used=False,
                   note="No threshold. Review generated grids and IS; all results are single-seed validation estimates."))
        state.update(status="completed_pending_visual_review", phase="followup_complete",
                     elapsed_seconds=time.perf_counter()-started, timestamp=datetime.now(timezone.utc).isoformat())
        write_json(output/"status.json", state); print(state, flush=True)
        return state
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}", timestamp=datetime.now(timezone.utc).isoformat())
        write_json(output/"status.json", state)
        raise


def json_compatible(value):
    import json
    return json.loads(json.dumps(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--output", default="runs/stage3/followup")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_followup(args.data_root, args.splits, args.output, choose_device(args.device))


if __name__ == "__main__":
    main()
