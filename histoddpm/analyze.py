"""Export loss curves and controlled-comparison tables/panels; no report text is generated."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .common import read_json, write_json


def loss_curves(run, output):
    with (Path(run)/"losses.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No loss observations")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    x = np.array([int(row["update"]) for row in rows])
    y = np.array([float(row["train_mse"]) for row in rows])
    fig, ax = plt.subplots(figsize=(6.2, 3.5), layout="constrained")
    ax.plot(x, y, alpha=0.25, color="steelblue", linewidth=0.6, label="Raw training MSE")
    window = min(100, len(y))
    ax.plot(x[window-1:], np.convolve(y, np.ones(window)/window, mode="valid"),
            label=f"Training, {window}-update mean", color="steelblue")
    valid = [row for row in rows if row.get("ema_validation_mse")]
    if valid:
        ax.plot([int(row["update"]) for row in valid],
                [float(row["ema_validation_mse"]) for row in valid], "o-", label="EMA validation MSE")
    ax.set(xlabel="Optimizer updates", ylabel="Noise-prediction MSE")
    ax.legend(fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(output/f"loss_curves.{suffix}", dpi=200)
    plt.close(fig)


def comparisons(score_files, output, varying_factor=None):
    results = [{"noise_schedule": "linear", "base_channels": 64, "dropout": 0.1, **read_json(path)} for path in score_files]
    if not results:
        raise ValueError("Provide at least one score file")
    # Check comparisons really share the reference and metric protocol.
    for result in results[1:]:
        checked = ["protocol", "real_cache_key", "split", "fid_real_count", "fid_fake_count", "is_count",
                   "sample_seed", "sample_batch_size", "sampling_steps", "is_splits"]
        if varying_factor == "timesteps":
            checked.remove("sampling_steps")
        for key in checked:
            if result[key] != results[0][key]:
                raise ValueError(f"Incompatible comparison: {key} differs")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fields = ["update", "image_size", "learning_rate", "noise_schedule", "base_channels", "dropout", "fid", "inception_score", "is_split_mean",
              "is_split_std", "fid_real_count", "fid_fake_count", "is_count", "split", "sampling_steps", "sampling_seconds"]
    with (output/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in results)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    schedule_comparison = len({row["noise_schedule"] for row in results}) > 1
    capacity_comparison = len({row["base_channels"] for row in results}) > 1
    dropout_comparison = len({row["dropout"] for row in results}) > 1
    timestep_comparison = varying_factor == "timesteps" and len({row["sampling_steps"] for row in results}) > 1
    lr_comparison = len({row["update"] for row in results}) == 1 and len({row["learning_rate"] for row in results}) > 1
    x_key = "learning_rate" if lr_comparison else "update"
    grouping_key = "update" if lr_comparison else "learning_rate"
    settings = sorted({(row["image_size"], row[grouping_key]) for row in results})
    for size, setting in ([] if schedule_comparison or capacity_comparison or dropout_comparison or timestep_comparison else settings):
        group = sorted((r for r in results if (r["image_size"], r[grouping_key]) == (size, setting)),
                       key=lambda r: r[x_key])
        label = f"{size}px, {setting} updates" if lr_comparison else f"{size}px, lr={setting:g}"
        for ax, metric, ylabel in zip(axes, ("fid", "inception_score"), ("FID (lower is better)", "IS (higher is better)")):
            ax.plot([r[x_key] for r in group], [r[metric] for r in group], "o-", label=label)
            ax.set(xlabel="Learning rate" if lr_comparison else "Optimizer updates", ylabel=ylabel)
            if lr_comparison:
                ax.set_xscale("log")
                ax.set_xticks([r[x_key] for r in group], [f"{r[x_key]:g}" for r in group])
            ax.legend(fontsize=7)
    if schedule_comparison:
        for ax, metric, ylabel in zip(axes, ("fid", "inception_score"), ("FID (lower is better)", "IS (higher is better)")):
            ax.bar([r["noise_schedule"] for r in results], [r[metric] for r in results])
            ax.set(xlabel="Noise schedule", ylabel=ylabel)
    elif capacity_comparison:
        for ax, metric, ylabel in zip(axes, ("fid", "inception_score"), ("FID (lower is better)", "IS (higher is better)")):
            ax.bar([str(r["base_channels"]) for r in results], [r[metric] for r in results])
            ax.set(xlabel="U-Net base channels", ylabel=ylabel)
    elif dropout_comparison:
        for ax, metric, ylabel in zip(axes, ("fid", "inception_score"), ("FID (lower is better)", "IS (higher is better)")):
            ax.bar([str(r["dropout"]) for r in results], [r[metric] for r in results])
            ax.set(xlabel="Dropout probability", ylabel=ylabel)
    elif timestep_comparison:
        for ax, metric, ylabel in zip(axes, ("fid", "inception_score"), ("FID (lower is better)", "IS (higher is better)")):
            ax.bar([str(r["sampling_steps"]) for r in results], [r[metric] for r in results])
            ax.set(xlabel="Trained diffusion timesteps T", ylabel=ylabel)
    figure_name = "timesteps_metrics" if timestep_comparison else "dropout_metrics" if dropout_comparison else "capacity_metrics" if capacity_comparison else "noise_schedule_metrics" if schedule_comparison else "learning_rate_metrics" if lr_comparison else "quality_vs_updates"
    for suffix in ("png", "pdf"):
        fig.savefig(output/f"{figure_name}.{suffix}", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(results), figsize=(4*len(results), 4), squeeze=False, layout="constrained")
    for ax, result in zip(axes[0], results):
        with Image.open(Path(result["generated_directory"])/"grid.png") as image:
            ax.imshow(image, interpolation="nearest")
        schedule_label = f", {result['noise_schedule']}" if schedule_comparison else ""
        capacity_label = f", base={result['base_channels']}" if capacity_comparison else ""
        dropout_label = f", dropout={result['dropout']:g}" if dropout_comparison else ""
        timestep_label = f", T={result['sampling_steps']}" if timestep_comparison else ""
        ax.set_title(f"{result['update']} updates, {result['image_size']}px\nlr={result['learning_rate']:g}{schedule_label}{capacity_label}{dropout_label}{timestep_label}")
        ax.axis("off")
    fig.savefig(output/"sample_comparison.png", dpi=200)
    plt.close(fig)
    write_json(output/"sources.json", {"score_files": [str(Path(p).resolve()) for p in score_files]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Run directory containing losses.csv")
    parser.add_argument("--scores", nargs="*", help="Comparable evaluation JSON files")
    parser.add_argument("--output", default="runs/analysis")
    parser.add_argument("--varying-factor", choices=["timesteps"],
                        help="Allow own full-chain lengths to differ only in the Stage 3G comparison")
    args = parser.parse_args()
    if not args.run and not args.scores:
        parser.error("Supply --run and/or --scores")
    if args.run:
        loss_curves(args.run, args.output)
    if args.scores:
        comparisons(args.scores, args.output, varying_factor=args.varying_factor)


if __name__ == "__main__":
    main()
