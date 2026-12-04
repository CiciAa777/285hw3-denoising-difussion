"""Prepare the report's compact loss figure and verified result table from saved data."""
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "pdf.fonttype": 42})
models = [
    ("Baseline", "runs/stage3/3A/baseline_64/losses.csv", "#888888"),
    ("Dropout 0", "runs/stage3/3F/dropout_0p0/losses.csv", "#8b3c7d"),
    ("T=500", "runs/stage3/3G/timesteps_500/losses.csv", "#157a97"),
]
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.65), layout="constrained")
for name, relative, color in models:
    bundled = HERE/"data"/({"Baseline": "baseline_losses.csv", "Dropout 0": "dropout0_losses.csv", "T=500": "t500_losses.csv"}[name])
    with (bundled if bundled.exists() else ROOT/relative).open() as stream:
        rows = list(csv.DictReader(stream))
    x = np.array([int(row["update"]) for row in rows])
    y = np.array([float(row["train_mse"]) for row in rows])
    axes[0].plot(x[99:]/1000, np.convolve(y, np.ones(100)/100, mode="valid"), color=color, label=name, lw=1.0)
    valid = [row for row in rows if row.get("ema_validation_mse")]
    axes[1].plot([int(row["update"])/1000 for row in valid],
                 [float(row["ema_validation_mse"]) for row in valid], "o-", color=color, ms=2.3, lw=1.0)
for ax, title in zip(axes, ("Training (100-update mean)", "EMA validation")):
    ax.set(xlabel="Optimizer updates (thousands)", ylabel="Noise MSE", title=title,
           yscale="log", xticks=[0, 2, 4, 6, 8, 10], ylim=(0.02, 0.4))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, loc="upper right")
for suffix in ("png", "pdf"):
    fig.savefig(HERE/"figures"/f"losses.{suffix}", dpi=220)
plt.close(fig)

result_source = HERE/"results.csv" if (HERE/"results.csv").exists() else ROOT/"validation/unique_evaluations.csv"
with result_source.open() as stream:
    unique = list(csv.DictReader(stream))
assert len(unique) == 13
descriptions = [
    ("baseline_64", 2000, "Baseline, 2k checkpoint"),
    ("baseline_64", 5000, "Baseline, 5k checkpoint"),
    ("baseline_64", 10000, "Baseline, 10k reference"),
    ("lr_0.0001", 2000, r"Learning rate $1\times10^{-4}$"),
    ("lr_0.0004", 2000, r"Learning rate $4\times10^{-4}$"),
    ("3C_resolution_128", 10000, r"Resolution $128\times128$"),
    ("3D_noise_schedule_cosine", 10000, "Cosine schedule"),
    ("3E_base_channels_32", 10000, "Base channels 32"),
    ("3E_base_channels_128", 10000, "Base channels 128"),
    ("3F_dropout_0.0", 10000, "Dropout 0 (FID leader)"),
    ("3F_dropout_0.2", 10000, "Dropout 0.2"),
    ("3G_timesteps_250", 10000, r"Diffusion steps $T=250$"),
    ("3G_timesteps_500", 10000, r"Diffusion steps $T=500$"),
]
lines = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
         r"Change from baseline & Updates & IS $\uparrow$ & FID $\downarrow$ & Gen. (min) \\", r"\midrule"]
for run_id, step, label in descriptions:
    row = next(r for r in unique if r["run_id"] == run_id and int(r["updates"]) == step)
    fid, score = f"{float(row['fid']):.2f}", f"{float(row['inception_score']):.3f}"
    if run_id == "3F_dropout_0.0":
        fid = r"\textbf{"+fid+"}"
    if run_id == "3G_timesteps_250":
        score = r"\textbf{"+score+"}"
    lines.append(f"{label} & {step//1000}k & {score} & {fid} & {float(row['sampling_seconds'])/60:.2f} \\\\")
lines.extend([r"\bottomrule", r"\end{tabular}"])
(HERE/"tables/results.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
if result_source != HERE/"results.csv":
    shutil.copy2(result_source, HERE/"results.csv")
print("Prepared loss figure and 13-row result table from saved CSVs; no training/evaluation performed.")
