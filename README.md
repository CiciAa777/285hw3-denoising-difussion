# Histopathology image generation with DDPM

ECE 285 homework implementing [Ho et al. (2020)](https://arxiv.org/abs/2006.11239):
train an unconditional diffusion model on histopathology patches, generate images,
and evaluate them with FID and Inception Score using [PyTorch-Ignite](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/).

**Status:** experiments are stopped. The user-edited final report is
[hw3_ddpm_overleaf.zip](hw3_ddpm_overleaf.zip), preserved at the repository root.
The commands below document how to reproduce the workflow; they do not run automatically.

## Repository layout

| Path | Contents |
| --- | --- |
| `histoddpm/` | Dataset loading, U-Net, diffusion, training, sampling, evaluation and experiment scripts |
| `configs/` | Baseline and initial experiment settings |
| `tests/` | Component, resume, metric and experiment-orchestration tests |
| `data/` | Split lists and dataset audit; image files/downloads are local and ignored by Git |
| `runs/` | Local run outputs, checkpoints, logs and generated images; ignored by Git |
| `validation/` | Committed results: overview, tables, figures, per-stage records and verification |
| `docs/` | Historical roadmap, DSMLP run log and local verification notes |
| `hw3_ddpm_overleaf.zip` | Final edited report source and figures for Overleaf |

## 1. Set up the environment

Run from the repository root. Training uses a CUDA GPU; the completed runs used the
DSMLP medium-GPU environment with 8 CPUs and 16 GiB RAM. Reuse its compatible PyTorch/torchvision installation.

```bash
python -m pip install -e ".[evaluation]"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

## 2. Prepare and verify the dataset

Use the [Kaggle Histopathology collection](https://www.kaggle.com/datasets/rushilprajapati/data-final):
5,179 RGB images, originally 256 x 256. If images are already available, place them
under `data/histopathology/`; otherwise use the download helper.

```bash
python -m histoddpm.download_data       # only if the images are missing
python -m histoddpm.data --verify
python -m unittest discover -s tests -v
```

The fixed split is **4,143 train / 518 validation / 518 test** (seed 42).
Dataset files and model checkpoints are not included in a fresh Git clone.

## 3. Train the baseline

[Baseline configuration](configs/baseline_64.json): 64 x 64 RGB, U-Net channels
`[64,128,128,256]`, linear T=1000, noise-prediction MSE, Adam LR `2e-4`, effective
batch 32, dropout 0.1, EMA 0.999, and 10,000 optimizer updates.
Use a new output directory to preserve the completed experiments.

```bash
python -m histoddpm.preflight --config configs/baseline_64.json --output runs/preflight.json
python -m histoddpm.train --config configs/baseline_64.json --output runs/my_baseline
```

To resume an interrupted run, use the same configuration and directory:

```bash
python -m histoddpm.train --config configs/baseline_64.json --output runs/my_baseline \
  --resume runs/my_baseline/checkpoints/latest.pt
```

Each run saves its config, environment, loss CSV, training summary, and resumable checkpoints.

## 4. Generate images and compute metrics

```bash
python -m histoddpm.sample --checkpoint runs/my_baseline/checkpoints/step_010000.pt \
  --output runs/my_baseline/generated_010000 --count 1000 --batch-size 16 --seed 2027
python -m histoddpm.evaluate --generated runs/my_baseline/generated_010000 \
  --split validation --output runs/my_baseline/scores_010000.json
```

Sampling uses EMA weights and the checkpoint's full diffusion chain. FID compares
**518 real / 518 generated** images using pooled 2048-D Inception-v3 features; IS uses
**all 1,000 generated** images. Real/fake preprocessing, weights, seeds and counts are fixed.
Reported scores are validation estimates; test images were not scored.

## 5. Inspect the completed results

Start with the [experiment overview](validation/experiment_summary.md) or
[result index](validation/README.md). There are **13 completed checkpoint evaluations**
across training duration, learning rate, resolution, noise schedule, capacity, dropout and diffusion length.

| Model | Validation FID ? | IS ? | Generate 1,000 images |
| --- | ---: | ---: | ---: |
| Baseline: dropout 0.1, T=1000 | 147.13 | 3.2466 | 21.41 min |
| Lowest observed FID: dropout 0, T=1000 | **142.58** | **3.3184** | 20.22 min |
| Faster alternative: dropout 0.1, T=500 | 143.84 | 3.2499 | **10.12 min** |

The later LR4e-4 run reached 10k updates, but its sampling was cancelled before scoring.
It has no 10k FID/IS result; follow-up R2-R4 were not run. Small single-seed score differences
are uncertain, and ImageNet metrics do not establish clinical validity.

To recreate analysis from saved outputs:

```bash
python -m histoddpm.analyze --run runs/my_baseline --output runs/analysis/my_baseline
python -m histoddpm.summarize
```

The summary script reads saved stage tables and optional run logs/grids. It performs no
training or metric evaluation; generated bundles stay under `runs/analysis/`.
Stage-specific experiment drivers remain in `histoddpm/` for reproducibility.
See [the historical roadmap](docs/plan.md) for their original settings and decisions.
