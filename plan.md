# DDPM histopathology: experiment roadmap

| Stage | Tasks | Deliverables |
| --- | --- | --- |
| 1. Implement baseline | Build and test the data pipeline, DDPM, U-Net, training, and sampling | Working small-scale run and explicit baseline configuration |
| 2. Train and evaluate | Train the 64 x 64 baseline; log losses, save models, generate images, compute metrics | Checkpoints, loss curves, 1,000 generated images, validation FID/IS |
| 3. Experiment and analyze | Compare checkpoints; conduct limited learning-rate tuning; optionally compare resolutions | Controlled comparisons, result tables, aligned image grids, conclusions |
| 4. Prepare report results | Freeze model choices, compute final test scores, collect figures and experiment notes | Results package ready for a two-page NeurIPS report; no report document required |

**Status:** Stages 1-2 are complete. The 64-pixel baseline trained for 10k updates and generated 1,000 EMA samples; validation FID is 147.13 and aggregate IS is 3.2466 (split IS 3.1375 +/- 0.1315). Stages 3A-3B are now queued as one DSMLP batch study (`xix015-hw3-stage3`), starting with the saved 5k checkpoint and reusing the 10k evaluation. No test-set evaluation or 128-pixel training is scheduled.

**Verified data:** reuse `data/histopathology/`: **5,179 PNG images, all 256 x 256 RGB**, all successfully decoded, with no exact file or decoded-pixel duplicates. The images occupy 527,968,015 bytes (about 504 MiB). Patient/slide identities and diagnostic labels are not established. Existing [audit](data/inspection/dataset_audit.json), [manifest](data/inspection/dataset_manifest.json), and [contact sheet](data/inspection/real_image_contact_sheet.png) document the completed inspection. No further dataset download or repeated inspection is planned. [Dataset source](https://www.kaggle.com/datasets/rushilprajapati/data-final).

## Stage 1 - Baseline implementation

### Build the smallest complete DDPM

- [x] **Dataset:** freeze an image-level train/validation/test split of **4,143 / 518 / 518**, seed 42. Preserve filenames, including names containing `(2)`. Resize whole patches to 64 x 64 with bilinear antialiasing, convert to RGB tensors in `[-1,1]`, and use horizontal/vertical flips only during training. Save split membership; keep test data unused during development.
- [x] **Forward diffusion:** sample an independent uniform timestep and Gaussian noise for each image; construct the noisy image directly.
- [x] **Denoiser:** implement a scratch-trained, time-conditioned residual U-Net with skip connections and an RGB noise-prediction output.
- [x] **Training:** minimize noise-prediction MSE; support EMA weights, loss logging, and checkpoint resume.
- [x] **Reverse sampling:** generate images from Gaussian noise through all 1,000 reverse steps using EMA weights.

Use [Ho et al. (2020)](https://arxiv.org/abs/2006.11239) as the DDPM reference. With `alpha_t = 1-beta_t`, `alpha_bar_t = product(alpha_1,...,alpha_t)`, and mathematical timesteps `t = 1,...,T`:

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,
\qquad L=\mathbb E\left[\operatorname{mean}\left((\epsilon-\epsilon_\theta(x_t,t))^2\right)\right].
\]

For sampling, define `alpha_bar_0 = 1` and use:

\[
\hat x_0=\operatorname{clip}\left(
\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}},-1,1\right),
\quad \tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t},
\]
\[
\mu_t=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}\hat x_0
+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t,
\qquad x_{t-1}=\mu_t+\sqrt{\tilde\beta_t}z.
\]

Use Gaussian `z` for `t > 1` and zero for the final step. Make zero-based code indexing explicit; convert final images back to `[0,1]` for saving.

### Baseline hyperparameters

| Setting | Initial baseline |
| --- | --- |
| Task / resolution | Unconditional pixel-space generation, **64 x 64** |
| U-Net | Four levels at 64/32/16/8 pixels; channels **[64,128,128,256]**; two residual blocks per level; resolution-wise concatenated skips |
| Blocks / time conditioning | GroupNorm, SiLU, 3 x 3 convolutions; 64-D sinusoidal time embedding mapped to 256-D; dropout 0.1; one bottleneck self-attention block |
| Output | Three noise channels, linear output; no pretrained denoiser |
| Diffusion | **T=1,000**, linear beta from **1e-4 to 0.02**, fixed posterior variance |
| Optimizer | Adam, learning rate **2e-4**, betas **(0.9,0.999)**, weight decay 0; constant learning rate; gradient clipping 1.0 |
| Batch | Effective batch **32**; start with microbatch 16 and accumulation 2; preserve effective batch if memory requires smaller microbatches |
| Budget | **10,000 optimizer updates**, with checkpoints for analysis at **2k, 5k, 10k** |
| EMA / precision | EMA decay **0.999**, updated per successful optimizer update; CUDA mixed precision with scaling; stable float32 diffusion calculations |
| Seeds | Split 42; training 2026; comparison sampling 2027; final test sampling 2028 |

Starting at 64 pixels and 10k updates is a smaller first experiment than the previous 128-pixel, 50k-update proposal. It tests the complete research pipeline before spending more compute. At batch 32, 10k updates represent approximately 77 training-set passes; this budget does not guarantee convergence. The compact architecture and EMA setting are practical adaptations to this shorter experiment.

### Essential tests and working milestone

| Component | Essential verification |
| --- | --- |
| Dataset | Correct tensor shape/range; disjoint, reproducible splits; no evaluation augmentation; no dropped evaluation images |
| Forward diffusion | Correct broadcasting and noise statistics; known injected noise reconstructs the original image |
| U-Net | Output matches input shape; timestep conditioning works; loss and gradients are finite |
| Training | Fixed-bank diagnostic loss decreases; save/reload restores model, optimizer, EMA, and update counter |
| Sampling | A complete 1,000-step chain produces finite RGB images; final step adds no noise; fixed random streams reproduce samples |

**Stage 1 acceptance criteria, before full GPU training:**

- [x] All component tests pass locally, including a forward/backward pass at baseline shape.
- [x] A 16-image diagnostic with fixed image/noise/timestep draws runs for 200 updates; the final 50-update mean loss is below the initial 50-update mean (0.49236 to 0.00544; tiny 16-pixel diagnostic configuration).
- [x] That run saves and reloads a checkpoint and generates a four-image grid with all 1,000 reverse steps. Realistic-looking tissue is not required from this diagnostic.
- [x] The 64-pixel baseline configuration is saved in `configs/baseline_64.json`.
- [x] Run `python -m histoddpm.preflight` on DSMLP: the original microbatch 16 / accumulation 2 fits. Measured approximately 0.076 seconds per optimizer update and 1.19 GB peak CUDA allocation; the full four-image sampler took 7.86 seconds. See `validation/dsmlp_preflight.json` for the exact environment and measurements.

## Stage 2 - Baseline training and evaluation

### Run the reference experiment

- [x] Train the baseline to **10k optimizer updates**. Inspect the 2k pilot checkpoint for finite losses, valid samples, and workable throughput before continuing.
- [x] Record per-update training MSE and validation MSE every 1k updates. Use a fixed validation bank of four noise/timestep draws per image, one timestep from each quartile. Label raw-model training loss and EMA validation loss distinctly.
- [x] Save resumable checkpoints every 1k updates, retaining the **2k/5k/10k** models. Use the **10k EMA checkpoint as the fixed baseline reference**; Stage 3 may select another checkpoint using validation results.
- [x] Generate **1,000 RGB PNGs** from that reference, plus a predetermined 4 x 4 example grid. Save the configuration, checkpoint identity, sample indices, and seeds.

### Fixed evaluation protocol

Adapt the [assigned PyTorch-Ignite evaluation code](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/), replacing GAN generation with DDPM outputs.

1. **FID:** supply an explicit **2,048-D pooled-feature** torchvision Inception-v3 extractor to Ignite FID. Do not rely on bare `FID()`, whose default classifier-output representation differs. Label the metric `Ignite FID / torchvision Inception-v3 / 2048-D`.
2. **IS:** use the same pretrained Inception-v3 weights (`IMAGENET1K_V1`) with softmax class probabilities. Report the aggregate score and mean/std across ten fixed groups of 100 generated images.
3. **Preprocessing:** convert generated tensors to `[0,1]`; apply the same pretrained-weight transform to real and fake images: resize to 342, center crop to 299, and ImageNet normalization. Keep the real reference sourced from the unchanged originals and fixed across training resolutions. Avoid duplicate normalization.
4. **Counts:** during development, compute validation FID with **518 real / first 518 generated images**, and IS on **all 1,000 generated images**. Keep image IDs, sample seeds, 1,000 sampling steps, weights, transforms, and counts identical across comparisons. Reuse cached real features. Test images remain untouched until final model choices are frozen.
5. **Checks:** identical feature sets should give approximately zero FID; identical class-probability vectors should give IS approximately one. Retain final partial batches and record numerical warnings. Lower FID and higher IS indicate improvement within this fixed protocol.

**Stage 2 acceptance criteria: baseline complete when all outputs exist:**

- [x] Baseline configuration, split lists, seeds, actual update count, GPU identity, and runtime record.
- [x] Resumable 2k/5k/10k checkpoints and the final EMA weights.
- [x] Raw training/validation loss CSV and a labeled loss-curve figure.
- [x] Exactly 1,000 generated PNGs, their sample manifest, and a 4 x 4 grid.
- [x] Validation FID/IS in machine-readable JSON/CSV, including real/fake counts and feature/preprocessing definitions.

Completion means a measured, reproducible baseline, not a promised quality threshold. More training is justified by the progression analysis rather than assumed in advance.

## Stage 3 - Experiments and analysis

Use validation data for all tuning and model selection. Keep the original baseline results even if a variant performs better. Do not run a broad sweep.

Execution: `python -m histoddpm.study` runs 3A then 3B sequentially. Both optional learning-rate
pilots (`1e-4`, `4e-4`) are scheduled, with at most one promoted to 10k. The predeclared promotion
heuristic requires at least 5% lower screening FID and no more than 5% lower aggregate IS;
this is not a statistical-significance threshold. Final visual review is still required.
Progress is saved in `runs/stage3/status.json`; tables and figures are saved under `runs/stage3/`.

### A. Training progression - planned analysis

**Question:** how do tissue quality and diversity change with training, and does lower denoising loss correspond to better generation?

- [ ] Evaluate the **2k, 5k, and 10k EMA checkpoints** using the Stage 2 protocol; reuse the existing 10k results. Hold architecture, data split, learning rate, batch, sample count, seeds, and sampler fixed; vary only training duration.
- [ ] Compare training/validation MSE, validation FID, IS, and aligned 4 x 4 grids generated from identical initial noise and reverse-process random streams.
- [ ] Deliver `checkpoint_comparison.csv`, metric-versus-update plots, a checkpoint image panel, and a short conclusion about improvement, plateau, or possible overfitting. If improvement continues, estimate the cost of extending the best configuration before committing to extra updates.

### B. Learning-rate tuning - small, bounded experiment

**Question:** can a modest learning-rate change improve quality or stability at the same number of updates?

1. Reuse the baseline **2e-4, 2k-update** checkpoint as the reference. Train **1e-4** from the same initialization seed for 2k updates. Add **4e-4** only if compute remains: at most **two additional screening runs**.
2. Hold resolution, architecture, effective batch, split, data/noise seed sequence, diffusion schedule, dropout, and EMA fixed. Change only learning rate; compare at exactly 2k updates.
3. Evaluate validation MSE, FID, IS, fixed-seed grids, and runtime with the same counts/protocol. Stop non-finite runs and record the failure. Treat noisy differences as inconclusive rather than declaring a winner automatically.
4. Promote **at most one** promising alternative from 2k to **10k total updates**, then compare with the 10k baseline. A short screening result alone does not establish a better final setting. If no alternative improves validation FID without obvious sample degradation, retain the baseline.

- [ ] Deliver a trial table with learning rate, update budget, losses, FID/IS, runtime, and status; document the selected setting and supporting evidence. If compute prevents tuning, mark it skipped rather than substituting unrun results.

### C. 64 x 64 versus 128 x 128 - optional controlled experiment

**Question:** does higher training resolution improve cellular detail enough to justify its cost?

- [ ] Train one **128-pixel** model from scratch and compare with a **64-pixel model at the same chosen learning rate and 10k-update budget**. Keep channel widths, block counts, bottleneck attention placement, initialization seed, data split, augmentations, effective batch 32, diffusion schedule, EMA, and sampling steps fixed. The same four-level network operates at larger spatial sizes; reduce microbatch and increase accumulation if needed.
- [ ] Use identical real reference images and metric preprocessing across resolutions. Compare FID/IS, native-resolution grids, training time, sampling time, and peak GPU memory. Equal updates and batch match image exposure, not wall-clock compute; raw MSE at different resolutions is descriptive rather than a direct quality ranking.
- [ ] Deliver a two-row comparison table, side-by-side images labeled with native resolution, and a quality-versus-cost conclusion. Common Inception preprocessing does not replace inspection of native-resolution cellular detail.

**Stage 3 acceptance criteria:**

- [ ] Checkpoint progression analysis is complete.
- [ ] The bounded tuning trial table is complete, or its compute constraint is recorded; resolution comparison is explicitly completed or skipped.
- [ ] Every comparison identifies the changed variable, matched controls, budget, metrics, and limitations. Final configurations/checkpoints are selected using validation results only.

## Stage 4 - Results ready for a two-page NeurIPS report

**Prepare the evidence package only. Writing, typesetting, or compiling the report is outside this stage's requested scope.**

- [ ] Freeze the baseline and any selected experimental models, then compute **final test FID (518 real / 518 fake)** and IS on 1,000 freshly generated images per model using the unchanged protocol and separate final seeds. Do not tune again from these test scores. Any later changes require explicitly exploratory results.
- [ ] Collect loss curves, checkpoint-quality curves, predetermined generated-image panels, and a small real-image reference panel in `report_assets/`, with readable labels and captions ready for a two-column layout.
- [ ] Export a compact results table containing baseline/variant, resolution, learning rate, updates, FID, IS, sample counts, and measured runtime; distinguish validation from test results and completed from skipped trials.
- [ ] Prepare concise notes covering the method, hyperparameters, baseline behavior, progression analysis, tuning outcome, and any completed resolution comparison. Include a suggested two-page allocation: method/setup, results/figures, and brief discussion/references.
- [ ] Record limitations: 64-pixel detail loss, small 518-image FID reference and rank-deficient feature covariance, ImageNet-to-histology domain mismatch, unknown patient grouping, and single-seed uncertainty. Avoid clinical-validity claims or comparisons with incompatible FID implementations.
- [ ] Include reproducibility essentials: code/config version, split identity, seeds, package/weight versions, GPU, checkpoint selection, update count, sampler settings, metric preprocessing, and commands needed to regenerate outputs. Link Ho et al., the dataset, and the assigned Ignite source.

**Stage 4 acceptance:** all figures, raw curves, scores, configurations, and experiment notes are collected and traceable to saved runs. No report PDF is required.

## Appendix - Minimal DSMLP setup

- Target: `ECE285_FA26_002 - Qi Cao [FA26]`, container `ghcr.io/ucsd-ets/scipy-ml-notebook:2025.1-stable`, **8 CPUs, 16 GB system RAM, one GPU [medium]**. Verified GPU: RTX PRO 6000 Blackwell Max-Q MIG 1g.24gb; microbatch 16 / accumulation 2 fits.
- Local Python/PyTorch are available with CPU-only torch; use local checks where practical. Reuse the DSMLP container's compatible CUDA/PyTorch stack and record resolved versions rather than replacing it blindly.
- Required tools: PyTorch, torchvision, PyTorch-Ignite, NumPy, Pillow, SciPy, Matplotlib, and tqdm. Start with two data-loader workers; choose persistent storage for images, checkpoints, and results.
- The existing Histopathology data and checkpoints are on the persistent ECE285 workspace; no new download is needed for experiments. See `README.md` for commands and `validation/DSMLP.md` for completed baseline results. Use validation data for Stage 3 and reserve test data for Stage 4.
