"""Run the bounded Stage 3A/3B study, reusing completed baseline artifacts."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
from pathlib import Path

import torch

from .analyze import comparisons, loss_curves
from .checkpoint import load_checkpoint
from .common import choose_device, environment, file_hash, read_json, write_json
from .evaluate import evaluate
from .sample import generate
from .train import train


def screening_choice(baseline, alternatives, minimum_gain=0.05, minimum_is_ratio=0.95):
    """Predeclared screening heuristic, not a significance test or final model selection."""
    eligible = [result for result in alternatives
                if result["fid"] <= baseline["fid"]*(1-minimum_gain)
                and result["inception_score"] >= baseline["inception_score"]*minimum_is_ratio]
    return min(eligible, key=lambda result: result["fid"]) if eligible else None


def check_score(score, checkpoint, sample_count, seed, batch_size, sampling_steps=1000):
    expected = {"checkpoint_sha256": file_hash(checkpoint), "is_count": sample_count,
                "sample_seed": seed, "sample_batch_size": batch_size, "split": "validation",
                "sampling_steps": sampling_steps, "fid_real_count": 518, "fid_fake_count": 518}
    for key, value in expected.items():
        if score.get(key) != value:
            raise ValueError(f"Existing score is incompatible: {key}")


def ensure_evaluation(run, step, root, splits, device, count, seed, batch_size, cache, event,
                      sampling_steps=1000):
    run = Path(run)
    checkpoint = run/"checkpoints"/f"step_{step:06d}.pt"
    score_path = run/f"scores_{step:06d}.json"
    generated = run/f"generated_{step:06d}"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if score_path.is_file():
        score = read_json(score_path)
        check_score(score, checkpoint, count, seed, batch_size, sampling_steps)
        event("reuse_evaluation", run=str(run), update=step)
        return score_path, score
    event("sampling", run=str(run), update=step, count=count)
    if (generated/"samples.json").is_file():
        manifest = read_json(generated/"samples.json")
        expected = {"count": count, "seed": seed, "batch_size": batch_size,
                    "checkpoint_sha256": file_hash(checkpoint), "checkpoint_step": step,
                    "timesteps": sampling_steps}
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"Existing sample manifest differs: {key}")
    else:
        # Refuse to overwrite interrupted/unidentified image directories. Their paths are logged.
        generate(checkpoint, generated, count, batch_size, seed, device)
    event("evaluating", run=str(run), update=step)
    score = evaluate(generated, root, splits, "validation", score_path, cache, device, batch_size)
    check_score(score, checkpoint, count, seed, batch_size, sampling_steps)
    return score_path, score


def ensure_training(config, run, target, root, splits, device, event, keep_steps=None):
    run = Path(run)
    latest = run/"checkpoints"/"latest.pt"
    checkpoint = run/"checkpoints"/f"step_{target:06d}.pt"
    if checkpoint.is_file():
        existing = load_checkpoint(checkpoint)
        if existing["config"] != config or existing["split_sha256"] != file_hash(splits):
            raise ValueError("Completed trial checkpoint has an incompatible configuration or split")
        event("reuse_training", run=str(run), update=target)
        return
    if latest.is_file() and load_checkpoint(latest)["step"] >= target:
        raise ValueError("Latest checkpoint passed the requested milestone, but its milestone file is missing")
    event("training", run=str(run), target_update=target, learning_rate=config["learning_rate"])
    options = {} if keep_steps is None else {"keep_steps": keep_steps}
    result = train(config, root, splits, run, device, stop_after=target,
                   resume=latest if latest.exists() else None, **options)
    if result["interrupted"] or result["completed_updates"] != target:
        raise InterruptedError("Study training was interrupted; resume the study to continue")


def write_trial_table(path, rows):
    fields = ["trial", "status", "learning_rate", "update", "fid", "inception_score",
              "is_split_mean", "is_split_std", "score_file", "error"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_study(baseline, config_file, root, splits, output, device, rates, count=1000,
              seed=2027, batch_size=16, minimum_gain=0.05):
    output, baseline = Path(output), Path(baseline)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if len(rates) > 2 or len(rates) != len(set(rates)) or any(rate not in (1e-4, 4e-4) for rate in rates):
        raise ValueError("This bounded study supports at most the 1e-4 and 4e-4 alternatives")
    if count != 1000 or batch_size != 16 or seed != 2027:
        raise ValueError("Keep the baseline protocol: 1000 images, sample batch 16, seed 2027")
    baseline_config = read_json(config_file)
    original = load_checkpoint(baseline/"checkpoints"/"step_010000.pt")
    if original["config"] != baseline_config or original["split_sha256"] != file_hash(splits):
        raise ValueError("Study configuration/splits must match the saved baseline exactly")
    del original
    manifest = {"baseline_run": str(baseline), "baseline_config": baseline_config,
                "split_sha256": file_hash(splits), "learning_rates": rates,
                "sample_count": count, "sample_seed": seed, "sample_batch_size": batch_size,
                "screen_updates": 2000, "confirmation_updates": 10000,
                "minimum_relative_fid_gain": minimum_gain, "minimum_is_ratio": 0.95,
                "promotion_rule": "At most one alternative: >=5% screening FID improvement and no >5% aggregate IS decrease. Heuristic, not statistical significance; visual review remains required.",
                "test_split_used": False}
    manifest_path = output/"study_config.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Existing study has different settings; use a new --output")
    write_json(manifest_path, manifest)
    write_json(output/"environment.json", environment())
    state = {"status": "running", "phase": "initializing", "config": str(manifest_path)}

    def event(phase, **details):
        state.update(status="running", phase=phase, timestamp=datetime.now(timezone.utc).isoformat(), **details)
        temporary = output/"status.tmp.json"
        write_json(temporary, state)
        temporary.replace(output/"status.json")
        print({"phase": phase, **details}, flush=True)

    def evaluation(run, step):
        return ensure_evaluation(run, step, root, splits, device, count, seed, batch_size,
                                 "runs/feature_cache", event)

    trials = []
    try:
        event("stage3a_checkpoint_comparison")
        score_files, baseline_scores = {}, {}
        # Reuse the 10k result; evaluate 5k first because it is the nearest earlier checkpoint.
        for step in (10000, 5000, 2000):
            score_files[step], baseline_scores[step] = evaluation(baseline, step)
        comparisons([score_files[step] for step in (2000, 5000, 10000)], output/"progression")
        event("stage3a_complete", progression=str(output/"progression"))

        base = baseline_scores[2000]
        trials.append({"trial": "baseline", "status": "completed", "score_file": str(score_files[2000]), **base})
        candidates = []
        configs, runs = {}, {}
        for rate in rates:
            label = "lr_1e-4" if rate == 1e-4 else "lr_4e-4"
            config = copy.deepcopy(baseline_config)
            config["learning_rate"] = rate
            config_path = output/"configs"/f"{label}.json"
            write_json(config_path, config)
            run = Path("runs")/label
            configs[rate], runs[rate] = config, run
            try:
                ensure_training(config, run, 2000, root, splits, device, event)
            except FloatingPointError as error:
                trials.append({"trial": label, "status": "nonfinite_training", "learning_rate": rate,
                               "error": str(error)})
                write_trial_table(output/"screening.csv", trials)
                continue
            path, score = evaluation(run, 2000)
            candidates.append(score)
            trials.append({"trial": label, "status": "completed", "score_file": str(path), **score})
            write_trial_table(output/"screening.csv", trials)

        if candidates:
            comparisons([row["score_file"] for row in trials if row["status"] == "completed"],
                        output/"learning_rate_screening")
        choice = screening_choice(base, candidates, minimum_gain)
        decision = {"screening_baseline": base, "alternatives": candidates,
                    "provisional_promotion": choice["learning_rate"] if choice else None,
                    "rule": manifest["promotion_rule"], "final_visual_review_required": True,
                    "test_split_used": False}
        if choice:
            rate = choice["learning_rate"]
            event("stage3b_confirming_candidate", learning_rate=rate)
            ensure_training(configs[rate], runs[rate], 10000, root, splits, device, event)
            confirmed_path, confirmed = evaluation(runs[rate], 10000)
            comparisons([score_files[10000], confirmed_path], output/"confirmation")
            loss_curves(runs[rate], output/"confirmation")
            decision["confirmed_candidate"] = confirmed
            decision["quantitative_recommendation"] = (
                str(runs[rate]) if screening_choice(baseline_scores[10000], [confirmed], minimum_gain)
                else str(baseline))
        else:
            decision["quantitative_recommendation"] = str(baseline)
        write_json(output/"selection.json", decision)
        state.update(status="completed_pending_visual_review", phase="stage3a_stage3b_complete",
                     selection=str(output/"selection.json"), timestamp=datetime.now(timezone.utc).isoformat())
        write_json(output/"status.json", state)
        print(state, flush=True)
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
    parser.add_argument("--output", default="runs/stage3")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-4, 4e-4])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_study(args.baseline, args.config, args.data_root, args.splits, args.output,
              choose_device(args.device), args.learning_rates)


if __name__ == "__main__":
    main()
