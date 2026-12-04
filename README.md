# Histopathology DDPM (ECE285)

A scratch-built, unconditional DDPM following [Ho et al. (2020)](https://arxiv.org/abs/2006.11239).
The experiment roadmap is in [plan.md](plan.md). The baseline has completed training and validation evaluation on DSMLP;
see [the DSMLP run record](validation/DSMLP.md) for its configuration, checks, and monitoring commands.

The baseline uses 64-pixel RGB images, channels `[64,128,128,256]`, two residual blocks per level,
time embeddings, bottleneck attention, a 1,000-step linear schedule, epsilon-MSE, Adam at `2e-4`,
effective batch 32, EMA `0.999`, and a 10,000-update budget. Settings are explicit in
[configs/baseline_64.json](configs/baseline_64.json).

## 1. Prepare DSMLP

Use the assigned `ghcr.io/ucsd-ets/scipy-ml-notebook:2025.1-stable` session (8 CPUs, 16 GB RAM,
one medium GPU). From a terminal:

```bash
git clone https://github.com/CiciAa777/285hw3-denoising-difussion.git
cd 285hw3-denoising-difussion
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Run commands from the repository root; installation of this package is not required.
Reuse the container's torch installation. The core training path needs torch >= 2.3, NumPy,
Pillow, Matplotlib and tqdm. Evaluation additionally needs PyTorch-Ignite, SciPy and a torchvision
version compatible with torch. Check existing imports first. Install only missing packages, and
use the [official matching PyTorch/torchvision instructions](https://pytorch.org/get-started/previous-versions/)
if torchvision is absent. Do not upgrade the container's CUDA/torch stack blindly.

Upload the **existing** local `data/histopathology/` directory to the same path on DSMLP,
or explicitly download and extract the collection inside the GPU container:

```bash
python -m histoddpm.download_data
```

It contains 5,179 original 256-pixel RGB PNGs, approximately 504 MiB. Images and the multi-category
archive are deliberately excluded from Git. The inspected hash manifest is included in Git.
The download helper extracts only Histopathology, verifies every image against that manifest,
and reuses already verified images. The training loader itself never downloads data.

```bash
python -m histoddpm.data --verify
python -m unittest discover -s tests -v
python -m histoddpm.preflight --output runs/preflight.json
```

The first command verifies image hashes and creates/reuses `data/splits.json` (4,143 train,
518 validation, 518 test; seed 42). An incompatible existing split is rejected. The preflight
uses synthetic tensors for a few optimizer updates and a four-image full DDPM chain; it writes
timing/VRAM measurements and does not save a baseline model. GPU execution must be checked here;
the local machine was used for CPU verification only.

If memory is insufficient, change `microbatch` and `accumulation` in the configuration **before
creating the run**, keeping their product 32 (for example, 8 and 4). Preserve the same microbatch
and sample batch sizes across comparisons. Resuming a run with a changed configuration is rejected.

Optional repeat of the small Stage-1 diagnostic:

```bash
python -m histoddpm.diagnose --device cuda --output runs/diagnostic_dsmlp
```

This is a separate 16-pixel, 16-image, 200-update diagnostic; its grid is not a baseline result.

## 2. Start the baseline when ready

Choose a DSMLP directory that persists between sessions for `runs/`. Start with the 2k pilot:

```bash
python -m histoddpm.train --output runs/baseline_64 --max-updates 2000
```

Inspect `losses.csv`, `training_summary.json`, and a pilot sample grid before continuing.
Resume into the same run directory:

```bash
python -m histoddpm.train --output runs/baseline_64 \
  --resume runs/baseline_64/checkpoints/latest.pt
```

Default target: 10,000 updates. `--max-updates` is an early-stop limit, not a configuration change.
Ctrl+C / termination requests finish the current optimizer update and save `latest.pt`.
For forcibly killed sessions, resume the latest completed checkpoint. Model/optimizer/EMA/scaler,
training RNG and consumed minibatch index are saved. Prefetch does not change the resumed order.
Exact CPU resume is tested; CUDA numerical reproducibility depends on the server libraries/kernels.
Load only your own trusted training checkpoints.

Outputs include `config.json`, `environment.json`, raw/EMA validation loss records,
`checkpoints/step_002000.pt`, `step_005000.pt`, `step_010000.pt`, and `latest.pt`.
Validation uses fixed timestep-quartile/noise draws and never consumes the training RNG.
Only successful optimizer updates advance EMA or the completed-update counter.

## 3. Generate and evaluate

After the checkpoint exists, generate the pilot or final reference images:

```bash
python -m histoddpm.sample --checkpoint runs/baseline_64/checkpoints/step_002000.pt \
  --output runs/baseline_64/generated_002000 --count 1000
python -m histoddpm.evaluate --generated runs/baseline_64/generated_002000 \
  --output runs/baseline_64/scores_002000.json
```

Repeat for 5k/10k using different directories/score filenames. Sampling uses EMA and all 1,000
reverse steps. Output is individually numbered PNGs, a predetermined first-16 grid, and a manifest
with seeds, hashes, checkpoint/configuration identity and elapsed time. Batch size is part of the
random-stream protocol; keep it fixed when comparing checkpoints. No pretrained Inception weights
are needed to train; evaluation may download its ImageNet Inception weights on first use.

Metrics follow the [assigned Ignite tutorial](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/)
with explicit features: **2048-D pooled torchvision Inception-v3 features for FID**, softmax
probabilities for IS. Real reference images always come from unchanged originals. Both real and fake
images receive the pretrained weights' resize-342 / center-crop-299 / ImageNet normalization transform.
This is torchvision feature FID, not interchangeable with TTUR/clean-fid or Ignite's classifier-output
default. FID compares 518 real images with the first 518 generated images. IS uses all 1,000 and
reports aggregate plus ten groups of 100. Real features are cached by image content and protocol.
Cached features, warnings, version/weight identity and actual counts are recorded with the scores.
The evaluation CLI bounds PyTorch and native BLAS/LAPACK work to four threads (`--cpu-threads`),
using `threadpoolctl` for SciPy's native backends. This avoids oversubscribing the eight-CPU DSMLP
allocation. Sampling uses the checkpoint's `cpu_threads` setting.

Use validation scores throughout development. After model selection is frozen, generate a separate
final set with `--seed 2028`, then explicitly select the test reference:

```bash
python -m histoddpm.evaluate --generated runs/baseline_64/generated_final \
  --split test --final-evaluation --output runs/baseline_64/scores_test.json
```

The 518-image reference yields a rank-deficient 2048-D covariance and noisy FID. IS uses ImageNet
classes. Interpret scores with image examples; neither metric establishes clinical validity.

## 4. Controlled experiments and report-ready figures

To run the planned Stage 3A and bounded Stage 3B sequentially on the GPU:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u -m histoddpm.study
```

This reuses the existing 10k scores, evaluates the saved 5k/2k checkpoints on 1,000 samples each,
then screens learning rates `1e-4` and `4e-4` at 2k updates against the existing `2e-4` reference.
All configurations differ only in learning rate. At most one alternative is provisionally promoted
to 10k: it must reduce screening FID by at least 5% without reducing aggregate IS by more than 5%.
This is a predeclared screening heuristic, not statistical significance or a substitute for visual
review. Confirmation uses the same budget as the original 10k model. The test split is never used.

Progress and results are written to `runs/stage3/status.json`, `screening.csv`, `selection.json`,
and the `progression/`, `learning_rate_screening/`, and `confirmation/` figure directories.
Existing compatible finished phases are reused. If sampling was interrupted before its manifest
was written, the driver stops and preserves that partial directory rather than overwriting it.
Launch this command as a DSMLP batch job to release the GPU when it exits.

Stage 3C compares both resolutions, reusing the completed 64px, 10k reference:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u -m histoddpm.resolution_study
```

The worker checks the reference checkpoint/split, measures 128px memory/throughput, trains
128px to 2k, saves a 16-image stability preview, then resumes to 10k. The resolved configuration
differs only in resolution; an out-of-memory preflight may reduce microbatch while preserving
effective batch 32. It generates/evaluates 1,000 images at 10k with the unchanged validation
protocol, exports loss curves, a two-resolution comparison and native-resolution grids, then
exits to release the GPU. It never evaluates the test set or launches 3D.
Results and phase status are under `runs/stage3/3C/`; use a batch pod for this command.

After reviewing 3C and saving its full selection to `runs/stage3/best_after_3C.json`, run 3D:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u -m histoddpm.schedule_study
```

This reuses the selected configuration's 10k linear reference and trains a fresh cosine
model, changing only the noise schedule (offset 0.008, beta cap 0.999). It performs a 2k
stability pilot, continues to 10k, and evaluates 1,000 samples using the same validation
protocol. Outputs include schedule/SNR plots, losses, metrics, runtime and grids under
`runs/stage3/3D/`. Legacy configs without `noise_schedule` retain the original linear behavior.
This worker does not launch 3E; its final schedule selection still requires visual review.

After reviewing 3D and saving `runs/stage3/best_after_3D.json`, run the bounded 3E capacity study:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u -m histoddpm.capacity_study
```

The selected 64-channel model is reused. The worker measures all three capacities on the same
GPU, then trains base-32 and base-128 models sequentially, each with a 2k stability preview and
10k total updates before 1,000-image evaluation. Channel multipliers remain [1,2,2,4]; sinusoidal
input width 64 and time-MLP output width 256 stay fixed independently of convolutional capacity.
Other settings come from the complete 3D selection. Output is `runs/stage3/3E/`, including
phase status, per-trial configs/preflight/checkpoints/losses/samples, metrics and comparison grids.
No 3F run or test evaluation is launched. Legacy models retain their original embedding shapes.

Checkpoint storage: new saves are synced before publication, and `latest.pt` aliases the
completed checkpoint instead of duplicating its tensors. Capacity training retains 2k/5k/10k
analysis milestones plus the current resume checkpoint; this is an I/O policy, not a changed
model configuration. JSON records are also written atomically. The December 3 quota recovery
is documented in `validation/stage3e_recovery.json`; archived intermediate checkpoints remain
locally under `runs/stage3/checkpoint_archive/`, with SHA256 verification records.

After completing 3E review and storage cleanup, run the selected-configuration dropout study:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u -m histoddpm.dropout_study
```

The worker requires `runs/stage3/best_after_3E.json`, reuses its dropout-0.1 control, and
trains dropout 0 and 0.2 sequentially. Architecture, resolution, diffusion, optimizer, EMA,
batch and training budget are inherited unchanged. Each stable alternative gets a 2k
preview, 10k total updates and 1,000-image validation evaluation. Outputs and phase status
are under `runs/stage3/3F/`, with compact checkpoints. Optional `--include-cosine-03` is
valid only for a selected cosine schedule. The worker stops before 3G/test evaluation.

After completing 3F's metric and native-grid review, run the diffusion-length study:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u -m histoddpm.timesteps_study
```

The worker requires completed `runs/stage3/best_after_3F.json`. It reuses that T=1000
control and trains fresh T=250 and T=500 models sequentially, each through a 2k stability
preview to 10k total updates / 320,000 image presentations. All other selected settings
stay fixed. Schedules rediscretize the finite 1000-step log cumulative-alpha curve;
terminal SNR and common noise levels match. Network time is `(t+1)*1000/T-1`, mapping
T=250 to indices 3,7,...,999 and T=500 to 1,3,...,999. The legacy 1000-step model is exact.
This follows the aggregation principle in the [authors' timestep-respacing code](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/respace.py);
each alternative here is trained separately and uses its own full ancestral chain.

Outputs under `runs/stage3/3G/` include schedule/SNR checks, configs, preflight and GPU
identity, compact checkpoints, losses/curves, 1,000-image validation evaluations,
native grids and quality/cost comparisons. Sample count, seed, batch and real-reference
preprocessing stay fixed; different chain lengths necessarily use different random streams.
The worker stops for visual review before 3H or test evaluation. Offline comparisons
can use `python -m histoddpm.analyze --scores <score-files> --output <folder> --varying-factor timesteps`;
only the full-chain-length equality check is relaxed, with other protocol guards retained.

Compare 2k/5k/10k before adding training. Write the bounded learning-rate and optional resolution configs:

```bash
python -m histoddpm.experiments
```

Screen `configs/experiments/lr_1e-4.json` for 2k updates in a **new** run, holding other settings fixed:

```bash
python -m histoddpm.train --config configs/experiments/lr_1e-4.json \
  --output runs/lr_1e-4 --max-updates 2000
```

The baseline's 2k checkpoint is the `2e-4` reference. A `4e-4` screening run is optional. Promote at
most one promising alternative to 10k by resuming it. For the optional 128-pixel comparison, regenerate
configs with `--resolution-learning-rate <chosen-rate>` in a new config directory if values differ.
`resolution_128.json` retains the same network widths/blocks, batch 32 and update budget; only spatial
resolution and the memory-driven microbatch/accumulation change. Compare to a 64-pixel model at the
same chosen learning rate. Record time/VRAM; equal image exposure does not imply equal compute.

```bash
python -m histoddpm.analyze --run runs/baseline_64 --output report_assets/baseline
python -m histoddpm.analyze --scores runs/baseline_64/scores_002000.json \
  runs/baseline_64/scores_005000.json runs/baseline_64/scores_010000.json \
  --output report_assets/progression
```

Comparison tools reject mismatched reference images, feature protocols, sampling seeds, counts or
sampler settings. They export CSV tables, metric curves and aligned grids; loss figures preserve raw
values and label smoothing. The requested deliverable is these results plus concise analysis notes,
not an automatically written report. Baseline training and optional experiments are never launched
by the plotting/configuration tools.

## Implementation map

`data.py`: split and transform pipeline; `unet.py`: time-conditioned residual model;
`diffusion.py`: noising, epsilon loss and posterior sampler; `train.py` / `checkpoint.py`: training,
EMA and resume; `sample.py` / `evaluate.py`: generation and Ignite metrics;
`preflight.py` / `diagnose.py`: readiness checks; `experiments.py` / `analyze.py`: experiment assets.
See [validation/README.md](validation/README.md) for the recorded local checks and remaining GPU checks.


## Completed experiment overview

Experiments ended after **3G**; **3H and additional training are removed from scope**.
The frozen model is the existing **T=500, 64px, base-64, dropout-0.1, LR-2e-4,
batch-32, 10k-update** checkpoint. [Full overview](validation/experiment_summary.md)
contains every setting/result, selection decisions, figures and limitations.
The lowest observed FID and the selected efficiency configuration are identified separately.
All scores are validation; final test evaluation remains pending.

```bash
python -m histoddpm.summarize
```

This command uses saved CSVs and optional run grids/logs to generate tracked overview
plots/tables under `validation/`, plus `report_assets/experiment_summary/` and its ZIP.
It performs no training or Inception evaluation. See [plan](plan.md) and
[closure record](validation/experiment_closure.json) before running any historical study command.


## Threshold-free follow-up - current work

The user reopened training after the first-round closure. Run `python -m histoddpm.followup_study`
on the DSMLP medium GPU to confirm LR 4e-4 at 10k, then compare capacity 128, dropout 0,
and T=500 sequentially from the lowest observed validation FID. There is **no percentage
promotion threshold**. Reuse exact compatible runs; changed configs train from scratch.
Outputs are `runs/stage3/followup/`, including decisions and fixed-count sample evaluation.
The original 2k LR evidence is preserved before extension. Fresh trials retain only final/current
checkpoints for storage. The worker stops for final grid review; it does not run 3H or test evaluation.
See `validation/followup_authorization.json` and the updated plan; the older overview remains
a first-round snapshot until follow-up results are reviewed.


## Report draft - current deliverable

All GPU work was stopped at the user's request; the follow-up's remaining stages are cancelled.
The two-page draft follows the supplied HW2 NeurIPS 2024 format. Open `report/main.tex`
for editable text and `report/tables/results.tex` for the score table. The compiled PDF is
`output/pdf/hw3_ddpm_histopathology.pdf`; upload `output/pdf/hw3_ddpm_overleaf.zip` as a
new Overleaf project and select `main.tex` with pdfLaTeX. Every compilation input is bundled.

The report includes only 13 completed validation evaluations. The LR4e-4 10k follow-up
has no FID/IS because sampling was cancelled; it is not included as a scored model.
See `validation/followup_stop.json`, `validation/report_checks.json`, and `report/README.md`.
Do not restart historical experiment commands unless the user requests new work.
