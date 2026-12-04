"""Summarize completed experiments from saved results; never trains or evaluates models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/"results"
FIGURES = RESULTS/"figures"
ASSETS = ROOT/"runs/analysis/experiment_summary"
BLUE, ORANGE, GREY = "#167d9a", "#d77b24", "#a6adb7"
STAGES = {
    "3A": ("Training progression", "updates", 10000),
    "3B": ("Learning rate (2k screen)", "learning_rate", 0.0002),
    "3C": ("Image resolution", "resolution", 64),
    "3D": ("Noise schedule", "noise_schedule", "linear"),
    "3E": ("U-Net base channels", "base_channels", 64),
    "3F": ("Dropout", "dropout", 0.1),
    "3G": ("Diffusion timesteps", "timesteps", 500),
}
DECISIONS = {
    "3A": "10k selected; FID improves strongly by 5k, then more slowly. 20k not run.",
    "3B": "Retain 2e-4. 4e-4 improves screening FID 4.61%, below the prespecified 5% gate; no 10k promotion.",
    "3C": "Retain 64px: lower FID and about 3.4x lower training/sampling cost; 128px has finer textures and slightly higher IS.",
    "3D": "Retain linear: lower FID and slightly higher IS at 10k. Runtime is confounded by different GPUs.",
    "3E": "Retain base 64 under the close-result rule. Base 128 has lower observed FID, but only a 1.88% gain at higher cost and similar grids.",
    "3F": "Retain dropout 0.1 under the close-result rule. Dropout 0 has lower observed FID (3.09% gain), but very similar grids; its nominal win is preserved.",
    "3G": "Select T=500: lowest observed FID, comparable native detail and 2.12x faster sampling. The small FID difference remains uncertain.",
}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def collect():
    rows = []
    for stage, (_, factor, selected) in STAGES.items():
        source = RESULTS/"stages"/stage/"results.csv"
        for raw in csv.DictReader(source.open(encoding="utf-8")):
            value = raw[factor]
            if factor != "noise_schedule":
                value = float(value)
                if factor in ("updates", "resolution", "base_channels", "timesteps"):
                    value = int(value)
            steps = int(raw.get("updates", 10000))
            config = dict(resolution=64, learning_rate=0.0002, base_channels=64,
                          dropout=0.1, noise_schedule="linear", timesteps=1000)
            if stage != "3A":
                config[factor] = value
            run_id = "baseline_64"
            if stage == "3B" and value != 0.0002:
                run_id = f"lr_{value:g}"
            elif stage not in ("3A", "3B") and value != (64 if stage in ("3C", "3E") else "linear" if stage == "3D" else 0.1 if stage == "3F" else 1000):
                run_id = f"{stage}_{factor}_{value}"
            elapsed = raw.get("training_seconds", raw.get("training_elapsed_at_log_seconds"))
            rows.append(dict(stage=stage, factor=factor, setting=value, selected_for_stage=value == selected,
                             run_id=run_id, updates=steps, image_presentations=steps*32, **config,
                             parameters=int(raw.get("parameters", 13045443)),
                             fid=float(raw["fid"]), inception_score=float(raw.get("inception_score", raw.get("aggregate_is"))),
                             is_split_mean=float(raw["is_split_mean"]), is_split_std=float(raw["is_split_std"]),
                             training_seconds=float(elapsed), sampling_seconds=float(raw["sampling_seconds"]),
                             training_time_basis="checkpoint log" if stage in ("3A", "3B") else "completed training summary",
                             fid_real_count=int(raw["fid_real_count"]), fid_fake_count=int(raw["fid_fake_count"]),
                             is_count=int(raw["is_count"]), metric_split="validation", source_csv=str(source.relative_to(ROOT)).replace("\\", "/")))
    unique = {}
    for row in rows:
        key = (row["run_id"], row["updates"])
        if key in unique:
            assert abs(unique[key]["fid"]-row["fid"]) < 1e-10
            assert abs(unique[key]["inception_score"]-row["inception_score"]) < 1e-10
        unique[key] = row
        assert (row["fid_real_count"], row["fid_fake_count"], row["is_count"]) == (518, 518, 1000)
    assert len(rows) == 19 and len(unique) == 13
    assert len({r["run_id"] for r in rows}) == 11
    return rows, list(unique.values())


def export(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES/f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def overview(rows, metric):
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 7), layout="constrained")
    for ax, (stage, (title, _, _)) in zip(axes.flat, STAGES.items()):
        group = sorted((r for r in rows if r["stage"] == stage), key=lambda r: r["setting"])
        low = min(group, key=lambda r: r["fid"])
        colors = [BLUE if r["selected_for_stage"] else ORANGE if r is low else GREY for r in group]
        labels = [f"{r['setting']:g}" if isinstance(r["setting"], (int, float)) else r["setting"] for r in group]
        bars = ax.bar(range(len(group)), [r[metric] for r in group], color=colors, width=0.62)
        ax.bar_label(bars, labels=[f"{r[metric]:.2f}" if metric == "fid" else f"{r[metric]:.3f}" for r in group], padding=4, fontsize=9)
        ax.set(xticks=range(len(group)), xticklabels=labels,
               title=f"{stage}: {title}", ylim=(0, max(r[metric] for r in group)*1.22))
        ax.set_ylabel("Validation FID (lower is better)" if metric == "fid" else "Aggregate IS (higher is better)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    legend = axes.flat[-1]; legend.axis("off")
    legend.legend(handles=[Patch(color=BLUE, label="Selected / retained at this stage"),
                           Patch(color=ORANGE, label="Lowest FID, but not selected"),
                           Patch(color=GREY, label="Other setting")], loc="upper left", frameon=False, fontsize=10)
    legend.text(0, .56, "3A: 2k / 5k / 10k checkpoints\n3B: matched 2k screens only\n3C-3G: matched 10k updates\nControls reused, not retrained\n\n1,000 samples per evaluation\nFID: 518 real / 518 fake\nSingle training seed; no significance claims", transform=legend.transAxes, va="top", fontsize=10)
    fig.suptitle("Completed DDPM experiments: validation FID" if metric == "fid" else "Completed DDPM experiments: Inception Score", fontsize=15)
    export(fig, "experiment_fid_overview" if metric == "fid" else "experiment_is_overview")


def progression(rows):
    group = [r for r in rows if r["stage"] == "3A"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, metric, label in zip(axes, ("fid", "inception_score"), ("Validation FID", "Aggregate IS")):
        ax.plot([r["updates"] for r in group], [r[metric] for r in group], "o-", color=BLUE)
        for r in group:
            ax.annotate(f"{r[metric]:.2f}", (r["updates"], r[metric]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        ax.set(xlabel="Optimizer updates", ylabel=label, xticks=[2000, 5000, 10000])
        ax.margins(y=.18); ax.spines[["top", "right"]].set_visible(False)
    export(fig, "training_progression")


def tradeoff(rows):
    group = [r for r in rows if r["stage"] == "3G"]
    fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
    for r in group:
        x, y = r["sampling_seconds"]/60, r["fid"]
        ax.scatter(x, y, s=90, color=BLUE if r["setting"] == 500 else GREY)
        ax.annotate(f"T={r['setting']}\nFID {y:.2f}; IS {r['inception_score']:.3f}", (x, y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9)
    ax.set(xlabel="Minutes to generate 1,000 images (lower is better)", ylabel="Validation FID (lower is better)",
           title="3G: quality versus sampling cost", xlim=(1, 26), ylim=(141, 157))
    ax.spines[["top", "right"]].set_visible(False)
    export(fig, "timestep_quality_cost")


def loss_and_samples():
    paths = [ROOT/"runs/stage3/3A/baseline_64/losses.csv", ROOT/"runs/stage3/3G/timesteps_500/losses.csv"]
    if not all(p.exists() for p in paths):
        return ["Loss figure needs the two saved losses.csv files listed in the script."]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for ax, path, title in zip(axes, paths, ("Original baseline: T=1000", "Selected configuration: T=500")):
        records = list(csv.DictReader(path.open()))
        x = np.array([int(r["update"]) for r in records]); y = np.array([float(r["train_mse"]) for r in records])
        ax.plot(x, y, color=BLUE, alpha=.15, lw=.5)
        ax.plot(x[99:], np.convolve(y, np.ones(100)/100, mode="valid"), color=BLUE, label="Training: 100-update mean")
        val = [r for r in records if r.get("ema_validation_mse")]
        ax.plot([int(r["update"]) for r in val], [float(r["ema_validation_mse"]) for r in val], "o-", color=ORANGE, label="EMA validation")
        ax.set(title=title, xlabel="Optimizer updates", yscale="log")
        ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
        shutil.copy2(path, ASSETS/("baseline_losses.csv" if path == paths[0] else "selected_losses.csv"))
    axes[0].set_ylabel("Noise-prediction MSE (log scale)")
    fig.suptitle("Loss is diagnostic; different T values change the training noise grid", fontsize=11)
    export(fig, "baseline_selected_losses")
    panels = [("Baseline 2k", "3A/baseline_64/step_002000/grid.png"),
              ("Baseline 5k", "3A/baseline_64/step_005000/grid.png"),
              ("Baseline 10k", "3A/baseline_64/step_010000/grid.png"),
              ("128px, 10k", "3C/native_grids/128px_grid.png"),
              ("Dropout 0: lowest observed FID", "3F/native_grids/dropout_0_grid.png"),
              ("Selected T=500, 10k", "3G/native_grids/timesteps_500_grid.png")]
    if not all((ROOT/"runs/stage3"/p).exists() for _, p in panels):
        return ["Sample panel requires saved native grids listed in the script."]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    for ax, (title, relative) in zip(axes.flat, panels):
        path = ROOT/"runs/stage3"/relative
        with Image.open(path) as im:
            ax.imshow(im, interpolation="nearest")
        ax.set_title(title, fontsize=10); ax.axis("off")
        target = ASSETS/"native_grids"/relative.replace("/", "_")
        target.parent.mkdir(exist_ok=True); shutil.copy2(path, target)
    fig.suptitle("Fixed first-16 samples per checkpoint; 128px panel resized for display", fontsize=12)
    export(fig, "generated_examples")
    return []


def markdown_summary(rows):
    baseline = next(r for r in rows if r["stage"] == "3G" and r["setting"] == 1000)
    selected = next(r for r in rows if r["stage"] == "3G" and r["setting"] == 500)
    lines = ["# DDPM histopathology: completed experiment overview", "",
             "Experiments are complete through **3A-3G**. The later follow-up was stopped during image generation; it produced no new FID/IS scores. No training is running. This overview uses completed validation results only; test images were not scored.", "",
             "**11 trained configurations, 13 distinct evaluated checkpoints, seven controlled comparisons.** The 19 comparison rows reuse control results; they are not 19 independent runs.", "",
             "## Main outcome", "",
             "The frozen model is **64px, base channels 64, dropout 0.1, LR 2e-4, effective batch 32, EMA 0.999, T=500, 10k updates**. Its cumulative-noise curve is rediscretized from the original linear T=1000 reference. It is not a 500-step truncation.", "",
             "| Model | Validation FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Generate 1,000 (min) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for label, r in [("Original baseline, T=1000", baseline), ("Frozen selected model, T=500", selected)]:
        lines.append(f"| {label} | {r['fid']:.4f} | {r['inception_score']:.4f} | {r['is_split_mean']:.4f} ± {r['is_split_std']:.4f} | {r['training_seconds']/60:.2f} | {r['sampling_seconds']/60:.2f} |")
    lines += ["", "The selected model has **2.24% lower observed FID** and **2.12× faster sampling** (52.76% less sampling time) than the baseline at equal training exposure. The FID improvement is small and uncertain; the sampling-cost reduction is clear.", "",
              "**Lowest observed FID across all tested configurations was 142.5845 for dropout 0 with T=1000.** It was not carried forward under the conservative close-result rule. The large model also scored better than the incumbent. These nominal wins remain in the tables. T=500 with dropout 0 was never tested; do not describe the final model as the global optimum or a combination of all individually best settings.", "",
              "## Shared settings and evaluation", "",
              "| Setting | Original baseline | Frozen selected model |",
              "| --- | --- | --- |",
              "| Data | 5,179 PNG, 256×256 RGB; split 4,143 / 518 / 518 | Same split and images |",
              "| Task / training input | Unconditional RGB, 64×64, range [-1,1] | Same |",
              "| U-Net | Channels [64,128,128,256], two residual blocks/level, bottleneck attention; 13,045,443 parameters | Same |",
              "| Time conditioning | 64-D sinusoidal embedding → 256-D MLP; time indices 0…999 | Same embedding; mapped times 1,3,…999 |",
              "| Diffusion | T=1000, reference linear beta 1e-4…0.02 | T=500; aggregate pairs of reference intervals, same terminal SNR |",
              "| Objective / sampler | Epsilon-prediction MSE; fixed posterior variance; clipped x0; full ancestral sampling with EMA | Same; 500 reverse steps |",
              "| Optimization | Adam LR 2e-4, betas (0.9,0.999), eps 1e-8, no weight decay; clip norm 1 | Same |",
              "| Batch / budget | Microbatch 16 × accumulation 2 = 32; 10k updates / 320,000 presentations | Same |",
              "| Regularization / precision | Dropout 0.1, EMA 0.999; AMP training, float32 diffusion/sampling | Same |",
              "| Augmentation | Bilinear antialiased resize; random horizontal/vertical flips in training only | Same |",
              "| Seeds | Split 42; training 2026; validation bank 2029; generation 2027 | Same |",
              "| Generation / scoring | 1,000 fake images, sample batch 16; FID 518 real / first 518 fake; IS all 1,000 | Same; random streams diverge with T |",
              "| Features / preprocessing | Ignite FID, torchvision Inception-v3 pooled 2048-D, IMAGENET1K_V1; resize342/crop299/ImageNet normalization | Same, unchanged original real references |",
              "| Hardware | Blackwell MIG 1g.24gb medium GPU, 8 CPU / 16 GiB allocation | Same GPU model/node |", "",
              "Across individual comparisons, only the named factor changed. Resolution 128 used the same network widths; capacity trials fixed the time embedding at 64→256. Cosine follows s=0.008 with reference beta cap 0.999. T comparisons preserve the finite cumulative-noise curve and terminal SNR. The cosine trial ran on RTX A5000, so its runtime cannot be attributed solely to the schedule.", "",
              "FID is the primary metric within this fixed protocol; lower is better. IS measures diversity/confidence in ImageNet classes; higher does not establish histological realism. Split-IS standard deviation describes fixed groups of generated images, not uncertainty across training seeds or a significance test.", "",
              "## All controlled comparisons", "",
              "The control appears again where reused. Only 3B is a **2k** screening comparison; 3C-3G use **10k**. Compare settings within each stage. Training times for 3A/3B are checkpoint-log clocks; later tables use completed summaries including final save overhead.", ""]
    for stage, (title, _, _) in STAGES.items():
        lines += [f"### {stage} — {title}", "",
                  "| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in sorted((r for r in rows if r["stage"] == stage), key=lambda r: r["setting"]):
            label = f"{r['setting']:g}" if isinstance(r["setting"], (int, float)) else r["setting"]
            if r["selected_for_stage"]:
                label += " (selected/retained)"
            lines.append(f"| {label} | {r['updates']:,} | {r['fid']:.4f} | {r['inception_score']:.4f} | {r['is_split_mean']:.4f} ± {r['is_split_std']:.4f} | {r['training_seconds']/60:.2f} | {r['sampling_seconds']/60:.2f} |")
        lines += ["", DECISIONS[stage], ""]
    lines += ["## How to interpret the study", "",
              "1. **Training progression had the largest effect:** FID fell from 310.05 at 2k to 157.24 at 5k and 147.13 at 10k. Later improvements slowed; convergence was not established.",
              "2. **More pixels or capacity did not give a decisive gain at this budget:** 128px increased cost and worsened FID; base-128 gave only a small score improvement at higher cost. Its parameter count is 50.44M versus 13.05M for current and 3.51M for small.",
              "3. **Linear beat cosine in this specific 10k comparison.** This does not establish that linear is generally better at longer budgets.",
              "4. **Conservative selection matters:** LR 4e-4 won the short screen numerically but missed its predefined 5% promotion gate; its 10k quality is unknown. Large capacity and dropout 0 had better observed scores but were not retained. None of these decisions proves the retained setting is intrinsically superior.",
              "5. **T=500 offers the clearest efficiency tradeoff:** similar native detail and IS, the lowest observed FID in 3G, and roughly half the sampling cost. T=250 has the highest IS but worse FID.", "",
              "## Figures ready for review", "",
              "| Figure | Purpose |",
              "| --- | --- |",
              "| [FID overview](figures/experiment_fid_overview.png) / [PDF](figures/experiment_fid_overview.pdf) | Every stage, retained setting versus nominal lowest FID |",
              "| [IS overview](figures/experiment_is_overview.png) / [PDF](figures/experiment_is_overview.pdf) | Show where IS and FID disagree |",
              "| [Training progression](figures/training_progression.png) / [PDF](figures/training_progression.pdf) | Baseline quality at 2k/5k/10k |",
              "| [Loss curves](figures/baseline_selected_losses.png) / [PDF](figures/baseline_selected_losses.pdf) | Raw/smoothed training MSE and EMA validation MSE, baseline versus selected; diagnostic across T |",
              "| [Timestep quality/cost](figures/timestep_quality_cost.png) / [PDF](figures/timestep_quality_cost.pdf) | FID versus minutes per 1,000 generated images |",
              "| [Generated examples](figures/generated_examples.png) / [PDF](figures/generated_examples.pdf) | Fixed first-16 panels: 2k/5k/10k, 128px, dropout 0, selected T=500 |", "",
              "For two NeurIPS pages, prioritize a compact setup/results table, the loss/progression figure, generated examples and the timestep tradeoff; keep full tuning tables in the review package. The 128px panel is resized for display; its native grid is included separately. Panels are predetermined, not cherry-picked.", "",
              "## Limitations and remaining homework step", "",
              "All reported scores are **validation**, based on one training seed. The 518-image FID reference has rank-deficient 2048-D covariance and can give noisy small differences. ImageNet features are domain-mismatched, patient/slide grouping is unavailable, and 64px generation limits cellular detail. No clinical-validity, novelty or general-optimality claim is supported. These FID values are not interchangeable with clean-FID/TTUR scores.", "",
              "**No further experiments or training are scheduled.** No test images were used for metric-based selection. The user-edited final report is preserved as `report/hw3_ddpm_overleaf.zip`.", "",
              "## Reproducibility and source files", "",
              "- [All 19 comparison rows](experiment_results.csv), [13 unique evaluations](unique_evaluations.csv), and [source hashes / asset manifest](experiment_summary_manifest.json).",
              "- [Efficiency configuration and checkpoint identity](stages/3G/selection.json); original baseline is `configs/baseline_64.json`.",
              "- Source tables: "+", ".join(f"[{s}](stages/{s}/results.csv)" for s in STAGES)+".",
              "- Split SHA256: `63a6183501f9732d705f5320fbd5c259481c6b552641a767e410f8cc77eb4337`.",
              "- Inception weight SHA256: `0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef`.",
              "- Final-model training code: `aff1350`; DSMLP Python 3.11.9, torch 2.9.1+cu128, torchvision 0.24.1+cu128, Ignite 0.5.5, CUDA 12.8.",
              "- Raw run configs, checkpoints, sample manifests/PNGs, CSV losses and per-stage review remain under `runs/stage3/` and original persistent run paths. The baseline and selected checkpoint hashes are preserved in their selection records.",
              "- Regenerate tables/plots locally: `python scripts/summarize_results.py`. Summary metrics use tracked CSV inputs; sample/loss figures additionally require the saved run grids/logs. The command performs no training or metric computation.",
              "- Regenerated analysis exports stay under `runs/analysis/experiment_summary/` and its ZIP; no separate report-assets folder is needed.", ""]
    text = "\n".join(lines)
    (RESULTS/"experiment_summary.md").write_text(text, encoding="utf-8")
    export_text = text.replace("figures/", "").replace("stages/3G/selection.json", "selected_model.json")
    for stage in STAGES:
        export_text = export_text.replace(f"stages/{stage}/results.csv", f"stage3{stage[-1].lower()}_results.csv")
    (ASSETS/"README.md").write_text(export_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    FIGURES.mkdir(exist_ok=True); ASSETS.mkdir(parents=True, exist_ok=True)
    rows, unique = collect()
    write_csv(RESULTS/"experiment_results.csv", rows)
    write_csv(RESULTS/"unique_evaluations.csv", unique)
    overview(rows, "fid"); overview(rows, "inception_score"); progression(rows); tradeoff(rows)
    missing = loss_and_samples()
    markdown_summary(rows)
    source_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                     for p in sorted((RESULTS/"stages").glob("3*/results.csv"))}
    manifest = dict(trained_configurations=11, unique_evaluated_checkpoints=13,
                    comparison_rows_with_reused_controls=19, evaluated_images_per_checkpoint=1000,
                    source_csv_sha256=source_hashes, hash_text_normalization="UTF-8 with LF newlines",
                    removed_stage="3H: batch-size tuning; user ended experiments",
                    selected_configuration="results/stages/3G/selection.json", test_metrics_computed=False,
                    missing_optional_assets=missing, regenerate="python scripts/summarize_results.py")
    (RESULTS/"experiment_summary_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    for path in list(FIGURES.glob("*"))+[RESULTS/"experiment_results.csv", RESULTS/"unique_evaluations.csv", RESULTS/"experiment_summary_manifest.json"]:
        shutil.copy2(path, ASSETS/path.name)
    for stage in STAGES:
        shutil.copy2(RESULTS/"stages"/stage/"results.csv", ASSETS/f"stage3{stage[-1].lower()}_results.csv")
    shutil.copy2(RESULTS/"stages/3G/selection.json", ASSETS/"selected_model.json")
    shutil.copy2(ROOT/"configs/baseline_64.json", ASSETS/"baseline_config.json")
    with zipfile.ZipFile(ASSETS.with_suffix(".zip"), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ASSETS.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(ASSETS.parent))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
