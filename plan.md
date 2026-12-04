# DDPM histopathology: experiment roadmap

| Stage | Tasks | Deliverables |
| --- | --- | --- |
| 1. Implement baseline - complete | Build and test the data pipeline, DDPM, U-Net, training, and sampling | Working small-scale run and explicit baseline configuration |
| 2. Train and evaluate - complete | Train the 64 x 64 baseline; log losses, save models, generate images, compute metrics | Checkpoints, loss curves, 1,000 generated images, validation FID/IS |
| 3. Tune sequentially - 3A-3G complete; follow-up running | Confirm LR, capacity, dropout and T without a percentage cutoff | Validated configuration after each stage, comparison tables/grids, quality and compute analysis |
| 4. Prepare report results | Freeze model choices, compute final test scores, collect figures and experiment notes | Results package ready for a two-page NeurIPS report; no report document required |

**Status, December 3, 2026:** **3A-3G are complete. The user has now reopened training for a threshold-free follow-up (R1-R4) on the existing DSMLP medium GPU. **It is now running** as `xix015-hw3-followup`; LR 4e-4 was verified at **2,106 updates / 10k** at 21:04 PST. **53 local/server tests**, the synced storage probe and GPU preflight passed.** Confirm the previously promising settings at matched 10k budgets and carry the lowest observed validation FID forward. The old 5% rule is historical, not a convention or a significance test. The prior T=500 efficiency model and dropout-0 nominal FID winner remain references. **3H remains removed.** See [follow-up authorization](validation/followup_authorization.json) and the new checklist below.

| Execution order | Current work / next action |
| --- | --- |
| Complete: 3A progression analysis | Metrics, losses, and grids reviewed; retain 10k. FID **310.05 / 157.24 / 147.13** and IS **1.2197 / 2.9405 / 3.2466** at 2k/5k/10k. Optional 20k extension not run; closed. |
| Complete: 3B, learning rate 1e-4 | At **2,000 updates**, validation **FID 331.16**, aggregate **IS 1.1656**, using all 1,000 generated images for IS. This fails the FID promotion rule against the 2e-4 control at 2k (**FID 310.05, IS 1.2197**). |
| Complete: 3B, learning rate 4e-4 | At **2,000 updates**, validation **FID 295.77**, aggregate **IS 1.2472**; all 1,000 images generated/evaluated. FID improves **4.61%** over the same-budget baseline, below the 5% gate. This short-run result does not establish its performance at 10k. |
| Not triggered: 3B confirmation | Neither alternative met the gate: **FID <= 294.55** and aggregate **IS >= 1.1587** at 2k (unrounded thresholds used in code). Grids reviewed; retain the baseline. This does not establish the optimal learning rate at 10k. |
| Complete: 3C, both resolutions | Both 10k models evaluated on 1,000 generated images. Native grids reviewed; select 64px for lower FID and cost. Full config saved in `best_after_3C.json`. |
| Complete: 3D | Both schedules evaluated at 10k with 1,000 images; retain linear after FID/IS and native-grid review. Full config saved in `best_after_3D.json`. |
| Complete: 3E | All three capacities evaluated at 10k; native grids reviewed. Retain base 64 under the plan's small-difference/cost rule; record large's nominal FID win. |
| Complete: storage cleanup | 30 non-milestone files removed, 4.85 GiB freed; required checkpoints, baseline, dataset and results preserved. |
| Complete: 3F | Dropout 0/0.1/0.2 FID **142.58 / 147.13 / 146.11**, IS **3.3184 / 3.2466 / 3.3093**. Native grids reviewed; retain 0.1 under the small-difference rule, explicitly recording 0 as nominal winner. |
| Complete: 3G | T=250/500/1000 FID **152.60 / 143.84 / 147.13**, IS **3.5391 / 3.2499 / 3.2466**. Select **T=500**: comparable native detail, lowest observed FID, **2.12x** faster sampling than T=1000. |

Raw worker records are preserved; each stage's `post_run_review.json` records the subsequent review. **3G completed at 14:43 PST on December 3**; all grids were reviewed and `best_after_3G.json` selects **T=500**, separate from optimizer-update counts. The first-round worker finished. The separately authorized follow-up is running; batch-size tuning remains removed.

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
4. **Counts:** during development, compute validation FID with **518 real / first 518 generated images**, and IS on **all 1,000 generated images**. Keep image IDs, sample seeds, weights, transforms, and counts identical across comparisons. Use full ancestral sampling: 1,000 steps until 3G intentionally varies the trained diffusion length. Reuse cached real features. Test images remain untouched until final model choices are frozen.
5. **Checks:** identical feature sets should give approximately zero FID; identical class-probability vectors should give IS approximately one. Retain final partial batches and record numerical warnings. Lower FID and higher IS indicate improvement within this fixed protocol.

**Stage 2 acceptance criteria: baseline complete when all outputs exist:**

- [x] Baseline configuration, split lists, seeds, actual update count, GPU identity, and runtime record.
- [x] Resumable 2k/5k/10k checkpoints and the final EMA weights.
- [x] Raw training/validation loss CSV and a labeled loss-curve figure.
- [x] Exactly 1,000 generated PNGs, their sample manifest, and a 4 x 4 grid.
- [x] Validation FID/IS in machine-readable JSON/CSV, including real/fake counts and feature/preprocessing definitions.

Completion means a measured, reproducible baseline, not a promised quality threshold. More training is justified by the progression analysis rather than assumed in advance.

## Stage 3 - Sequential hyperparameter tuning

**First-round scope:** Seven sequential comparisons, **3A-3G**, are complete. Preserve their actual decisions and all original results. The earlier closure is superseded only by the explicitly authorized **R1-R4 follow-up** below. Batch-size tuning remains removed; no 20k extension or repeat-seed sweep is planned. Test data remain unused for selection.

### Shared comparison and selection rules

- **Carry the winner forward:** finish 3A/3B and use the confirmed learning rate/budget for 3C. From **3D onward, start each comparison from the best validated full configuration of the preceding stage**, changing only the named factor. Retain the incumbent if alternatives fail or remain inconclusive. Preserve the original 64-pixel, 10k-update baseline and its results unchanged.
- **Matched training exposure:** 3B used matched **2k-update screens**; 3C-3G used **10k-update confirmation** at effective batch 32 (**320,000 presentations**). 3A deliberately varied duration. Stable alternative models completed 2k previews before confirmation. Follow-up confirmation uses the same 10k total budget; equal exposure does not imply equal GPU time.
- **Confirmation policy used:** changed configurations trained from scratch with the same seed/data-order policy and were compared at matched budgets. Only unchanged configurations resumed to extend the same run. Lower training MSE alone did not establish better generation.
- **Choose for image quality:** validation **FID is primary**, interpreted with aggregate/split IS, predetermined grids (tissue structure, cellular detail, diversity, artifacts), and cost. Log training/validation MSE as diagnostics. For small or conflicting differences, the incumbent was retained unless a clear cost advantage supported selection. No repeat seeds were run; do not claim statistical significance from one run. Record training GPU-hours, sampling time per 1,000 images, peak memory, and parameter count.
- **Freeze evaluation:** use Stage 2's unchanged 518 original validation references, first 518 fake images for FID, all 1,000 for IS, feature implementation/weights/preprocessing, sample indices, and seeds. Keep sampling batch size fixed where feasible; document any deviation. Use aligned random streams where shapes and T permit. Test data remain unused. In 3G, full ancestral sampling intentionally takes the model's own T steps; record this exception and its cost.

### Ordered comparisons

Every comparison below is complete. Only the named factor changed from the incoming selected configuration; reused controls were not retrained.

| Stage | Factor and settings | Research question, task, and deliverable |
| --- | --- | --- |
| [x] **3A** | Training progression: **2k, 5k, 10k** | Complete: metrics, loss curves, aligned grids, and duration analysis saved. Retain **10k**; FID improves a further **6.43%** from 5k, with coarse detail still visible. Improvement slows; convergence is not established. 20k not run; experiments closed. |
| [x] **3B** | Learning rate: **1e-4, 2e-4, 4e-4** | Complete: matched 2k screens, grid/loss review, runtime, and no-promotion decision saved. Retain **2e-4**; 4e-4's **4.61%** FID improvement misses the 5% gate. The alternatives' quality at 10k remains unknown. |
| [x] **3C** | Resolution: **64 x 64, 128 x 128** | Complete: matched 10k comparison, metrics, losses, native-grid review, and cost saved. Select **64px**: FID 147.13 vs 159.72; 128px is about 3.4 times more expensive. IS 3.2466 vs 3.3326 and finer 128px textures do not outweigh FID/cost. |
| [x] **3D** | Noise schedule: **linear, cosine** | Complete: matched 10k metrics, schedule/SNR plots, losses, runtime and native-grid review saved. Retain **linear**, FID/IS **147.13 / 3.2466** versus cosine **184.02 / 3.2198**. Definition follows the [authors' cosine implementation](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py). |
| [x] **3E** | U-Net capacity: base channels **32 / 64 / 128** | Complete at 10k: FID **205.51 / 147.13 / 144.36**. Large is nominally best, but the gain is small and grids similar at higher cost; retain current base 64 per the close-result rule. Full results/selection recorded. |
| [x] **3F** | Dropout: **0, 0.1, 0.2**; optional **0.3 if cosine was selected** | Complete: 10k FID **142.58 / 147.13 / 146.11**. Dropout 0 is nominally best; retain 0.1 under the small-difference rule after similar native grids. Linear is selected, so 0.3 is unused. |
| [x] **3G** | Diffusion length: **T=250, 500, 1000** | Complete: select **T=500**, FID **143.84**, IS **3.2499**, sampling **606.9 s/1,000** versus 1284.8 s for T=1000. Native grids, matched-noise checks, losses, metrics and cost saved. T=250 FID 152.60 despite higher IS; keep FID primary. |

**Completed 3A/3B execution:** `python -m histoddpm.study` ran only these two stages; it does not implement later stages. Its unchanged 3B promotion heuristic required at least **5% lower screening FID** and no more than **5% lower aggregate IS**, with at most one 10k promotion. Neither alternative qualified. This is a screening rule, not significance or evidence that 4e-4 cannot improve with longer training. Saved images have been reviewed: 2k has strong repeating texture artifacts; 5k/10k show more varied tissue-like structure, with fine-detail limitations. Do not rerun completed evaluations.

### 3C - complete: 128-pixel confirmation against the saved 64-pixel control

- [x] Validate/reuse the completed 64-pixel 10k checkpoint and evaluation; save its configuration, identity, and curves under `runs/stage3/3C/resolution_64/`.
- [x] Pass 28 server tests and the 128-pixel memory/throughput check: microbatch 16 / accumulation 2, **0.277 s/update** synthetic timing, **3.56 GiB** peak allocation. See `validation/stage3c_preflight.json`; compute-only 10k estimate is about 46 minutes, excluding validation, saving, and generation.
- [x] Finish 128-pixel training from scratch to **10k updates**, with only resolution changed; training took **2957.2 s**.
- [x] Complete the **2k stability pilot** and retain 5k/10k checkpoints.
- [x] Generate/evaluate **1,000 images** at 10k: **FID 159.72, IS 3.3326**, sampling **4403.7 s**. Both resolutions received **320,000 image presentations**.
- [x] Review native detail, loss curves, FID/IS and cost; retain **64px** and save `best_after_3C.json`. Lower 128px MSE is diagnostic, not evidence of superior generation. Test metrics remain unused.

### 3D - complete: selected configuration plus noise-schedule comparison

- [x] Carry forward the full validated 3C configuration: **64px, LR 2e-4, base channels 64, dropout 0.1, EMA 0.999, batch 32, T=1000, 10k updates**. Preserve/reuse its linear checkpoint and validation scores.
- [x] Implement/test cosine (`s=0.008`, beta cap 0.999) and exact legacy-linear compatibility. Keep epsilon-MSE, posterior variance and network unchanged.
- [x] Pass **32 server tests** and cosine preflight on RTX A5000, node `its-dsmlp-n30.ucsd.edu`: **0.0645 s/update**, **1.11 GiB** peak CUDA allocation. See `validation/stage3d_preflight.json`.
- [x] Complete the fresh cosine model's 2k stability pilot and **10k** training: **753.1 s**; final EMA validation MSE **0.052183**, diagnostic only across schedules.
- [x] Generate/evaluate **1,000 images**: FID **184.02**, IS **3.2198**, sampling **754.6 s**. Schedule/SNR plots, losses, metrics, runtime and native grids are saved under `runs/stage3/3D/`.
- [x] Review FID/IS and native grids; retain **linear** and save `best_after_3D.json`. Cosine FID is **25.07% worse** at this budget. No test evaluation was performed.

Runtime caveat: 3D uses RTX A5000, whereas the reused linear model used Blackwell MIG 1g.24gb. Hyperparameters and image exposure match; report GPU identity and do not attribute runtime differences solely to the schedule.

### 3E - complete after storage repair

- [x] Carry forward **64px, linear T=1000, LR 2e-4, dropout 0.1, EMA 0.999, batch 32, 10k updates**, preserving the selected base-64 checkpoint as the control.
- [x] Implement/test base widths **32 / 64 / 128**, fixed multipliers **[1,2,2,4]**, blocks/attention and time embedding **64 -> 256**. Pin embedding input width independently of convolutional width; legacy checkpoint initialization/layout is preserved exactly. All **35 local tests passed**.
- [x] Pass **35 server tests**. Current/small preflight passes on Blackwell MIG 1g.24gb, node `its-dsmlp-n03.ucsd.edu`: **13.05M / 3.51M parameters**, microbatch 16 / accumulation 2; small peak CUDA allocation **0.51 GiB**.
- [x] Complete paired preflight measurements for all three capacities: **3.51M / 13.05M / 50.44M parameters**. Large preflight passed before its original training; microbatch 16 / accumulation 2 is retained.
- [x] Complete base-32 training/evaluation at **10k**: **FID 205.5095, aggregate IS 2.9146**, EMA validation MSE **0.028315**; 1,000 generated images. Reuse these finished results during recovery.
- [x] Diagnose quota failure, verify/back up 6k and archived 1k/3k/4k intermediates, restore a valid latest alias, and preserve old logs. Replace the old CSV inode with exact saved rows; atomic writes protect checkpoints, JSON and log rewrites. **39 local/server tests passed**.
- [x] Resume base-128 from 6k on the original node, with unchanged optimizer/EMA/scaler/RNG state/config. Retain **2k/5k/10k plus current resume** checkpoints and make latest an alias.
- [x] Finish/evaluate base-128 at **10k**, after validated recovery: **FID 144.3620, IS 3.3341**, training **2024.1 s**, sampling **2494.9 s**. All capacities receive **320,000 presentations**.
- [x] Review native grids, FID/IS and cost; retain base 64 under the close-result rule. Save all measurements and `best_after_3E.json`, including the large model's lower observed FID. Test metrics remain unused.

### 3F - complete after 3E and storage cleanup

- [x] Review 3E and carry forward selected **64px, linear, base 64, LR 2e-4, EMA 0.999, T=1000, batch 32, 10k** configuration. Preserve original baseline and large model as references.
- [x] Complete authorized storage cleanup: remove **30** unneeded intermediate files, free **4.85 GiB**, and verify protected final hashes. Preserve 2k/5k/10k, latest/resume, dataset, configs, scores, curves and grids/manifests. Audit: `validation/stage3f_storage_cleanup.json`.
- [x] Implement dropout-only orchestration and plotting/metric labels; **42 local tests passed**, including selected-capacity preservation and matched-budget control reuse.
- [x] Launch `xix015-hw3-stage3f` on the original Blackwell MIG node; **42 server tests** and workspace sync/preflight passed. Dropout-0 preflight: **0.0716 s/update**, **1.08 GiB** peak CUDA allocation; microbatch 16 / accumulation 2.
- [x] Reuse dropout **0.1** and finish fresh **0 / 0.2** pilots and **10k** confirmations with compact checkpoints. All receive **320,000 presentations**; optional cosine-only 0.3 is unused.
- [x] Evaluate 1,000 images per alternative, verify the unchanged protocol and review native grids/cost. FID **142.58 / 147.13 / 146.11**, IS **3.3184 / 3.2466 / 3.3093**. Retain 0.1 under the small-difference rule; record 0's 3.09% nominal gain. Save `best_after_3F.json`, results and review; see `validation/stage3f_results.md`.

### Diffusion-length controls - completed

**3G - comparable schedules:** use the selected T=1000 schedule's cumulative-noise curve, including its finite terminal noise level. Interpolate **log cumulative alpha** over normalized time `u` (with `alpha_bar(0)=1`) and rediscretize for each T:

\[
\beta_j^{(T)}=1-\frac{\bar\alpha(j/T)}{\bar\alpha((j-1)/T)},\qquad j=1,\ldots,T.
\]

This preserves the T=1000 reference and matches terminal SNR across T. Check positive betas below one, monotone cumulative alpha, near-Gaussian terminal noise, and numerical clipping effects. Do **not** truncate a 1,000-step beta array or reuse unscaled endpoints at smaller T. Map zero-based network time as **`(t+1)*1000/T-1`** to align the same physical noise levels: 3,7,...,999 for T=250; 1,3,...,999 for T=500. Sampling uses each separately trained model's full T-step chain; its random stream necessarily differs across T.

- [x] Implement matched-noise schedules, exact legacy compatibility, time mapping and comparison guards. **48 local tests pass**, including checkpoint-to-sampling integration.
- [x] Finish 3F review and freeze its full selected configuration as the T=1000 control.
- [x] Launch `xix015-hw3-stage3g` on the original Blackwell MIG medium GPU; **48 server tests**, synced write probe and control/T=250 preflight pass. T=250: **0.0736 s/update**, **1.11 GiB** peak allocation, microbatch 16 / accumulation 2. Schedule checks match terminal SNR **4.036e-5** across all T.
- [x] Complete T=500 preflight on the same allocation: **0.0745 s/update**, **1.11 GiB** peak allocation; all measurements saved.
- [x] Train fresh **T=250 then T=500**, each with a 2k stability preview and matched **10k / 320,000-presentation** confirmation. Reuse the completed T=1000 model; retain 2k/5k/10k plus current checkpoints.
- [x] Evaluate 1,000 images per model; save schedules/SNR, configs, losses, native grids, FID/IS and runtime under `runs/stage3/3G/`.
- [x] Review native grids, quality and cost; select **T=500**, record `best_after_3G.json` and update the ledger. FID gain is small/uncertain, but comparable image quality plus **2.12x faster sampling** supports selection. Test data remain unused; see `validation/stage3g_results.md`.

**Removed scope:** batch-size tuning (former 3H) will not be implemented or run. Effective batch remains **32**. This is an explicit omission, not a completed experiment.

### First-round results and selection ledger

- [x] Organize completed 3A/3B configs, checkpoint identities, raw metrics, sample manifests/grids, training/validation curves, runtime, and review notes under **`runs/stage3/3A/`** and **`3B/`**. Save `index.json`, `best_after_3A.json`, and `best_after_3B.json`; preserve original checkpoints and the baseline.
- [x] Record completed selections in `runs/stage3/summary.csv` and the ledger below. **FID gain = reference FID - selected FID** (positive is better); T=500 is the first selected change, and the original baseline remains immutable.
- [x] Complete result bundles, full-config snapshots and ledger updates through 3G. Record 3H as removed and optional extensions as not run.

| After stage | Selected setting / full-config record | Validation FID | Aggregate IS | FID gain vs incoming / original | Decision / cost |
| --- | --- | --- | --- | --- | --- |
| Original baseline | `configs/baseline_64.json`, 10k updates | 147.13 | 3.2466 | -- / 0.00 | Immutable reference |
| 3A | 10k; `best_after_3A.json` | 147.13 | 3.2466 | 0.00 / 0.00 | Complete; 20k not run; closed |
| 3B | Retain 2e-4 at 10k; `best_after_3B.json` | 147.13 | 3.2466 | 0.00 / 0.00 | Complete; 2k FID: 1e-4 = 331.16, 4e-4 = 295.77; neither promoted |
| 3C | Retain 64px; `best_after_3C.json` | 147.13 | 3.2466 | 0.00 / 0.00 | Complete; 128px FID 159.72, ~3.4x cost |
| 3D | Retain linear; `best_after_3D.json` | 147.13 | 3.2466 | 0.00 / 0.00 | Complete; cosine FID 184.02, IS 3.2198 |
| 3E | Retain base 64; `best_after_3E.json` | 147.13 | 3.2466 | 0.00 / 0.00 | Large nominal FID 144.36; small gain/higher cost, similar grids |
| 3F | Retain dropout 0.1; `best_after_3F.json` | 147.13 | 3.2466 | 0.00 / 0.00 | Dropout 0 nominal FID 142.58 / IS 3.3184; small gain, very similar grids |
| 3G | Select T=500; `best_after_3G.json` | 143.84 | 3.2499 | +3.29 / +3.29 | Lowest observed FID, comparable grids, 2.12x faster sampling; small FID gain uncertain |
| First-round efficiency choice | Existing 3G T=500 checkpoint, 10k updates | 143.84 | 3.2499 | +3.29 / +3.29 | 2.12x faster sampling; no additional training |

**Stage 3 acceptance:**

- [x] 3A/3B computation finishes successfully; screening results and the no-promotion decision are saved.
- [x] Complete qualitative review and document 3A/3B results, measured costs, retained configuration, and limitations in `validation/stage3_results.md` and `runs/stage3/post_run_review.json`.
- [x] Complete/analyze 3C, review native grids, record its full validated configuration, and use it as the 3D control.
- [x] All executed stages 3A-3G have matched-budget evidence and recorded selections; batch-size tuning and optional extensions are explicitly not run.
- [x] Preserve the first-round **T=500 / 10k-update** selection as a reference; final selection awaits the new follow-up.
- [x] Compare its validation metrics, native samples and compute with the original **T=1000 / 10k** baseline at equal exposure. Selected FID **143.84** vs **147.13**; IS **3.2499** vs **3.2466**; sampling **606.9** vs **1284.8 s/1,000**.
- [x] Preserve traceable results/ledger under `runs/stage3/`; test data remain unused for metrics.
- [x] Prepare the consolidated results table and overview plots for review: `validation/experiment_summary.md`, `validation/experiment_results.csv`, `validation/figures/` and `report_assets/experiment_summary/`.


## Follow-up - matched-budget confirmation without a percentage cutoff

Only the named factor changes at each step. Use the incoming lowest observed **validation FID**; save IS, fixed native grids and compute alongside it. No 5% gain rule or IS-ratio gate is used. Final selection requires grid review; single-seed score differences are not significance claims.

| Stage | Comparison | Action / deliverable |
| --- | --- | --- |
| [ ] R1 - running | LR **2e-4 vs 4e-4**, both **10k** | Reuse baseline; resume the original 4e-4 checkpoint from 2k with optimizer/EMA/scaler/RNG/config intact. Preserve original 2k evidence. Generate 1,000 images, evaluate, select lowest observed FID. |
| [ ] R2 | Base channels **64 vs 128** | Start with R1's selected LR. Fix time embedding 64 -> 256; reuse the earlier large model only if its full config matches, otherwise train fresh to 10k. |
| [ ] R3 | Dropout **0.1 vs 0** | Start from R2's selected full config. Reuse a compatible saved trial or train fresh to 10k. Carry the lower observed FID. |
| [ ] R4 | **T=1000 vs 500** | Start from R3's selected config. Rediscretize the same finite reference noise curve; train each changed T separately to 10k and compare full-chain generation. |

- [x] Prepare resumable orchestration and tests for threshold-free ranking, exact config reuse and carrying small improvements forward.
- [x] Pass **53 local/server tests**, a 64 MiB write/fsync probe and R1 preflight on the original Blackwell MIG medium GPU; **0.0756 s/update**, **1.11 GiB** peak allocation, microbatch 16 / accumulation 2. Verify exact-resume training at update **2,106**. Original 2k hash is unchanged and evidence archived; see `validation/followup_launch.json`.
- [ ] Keep batch **32**, resolution **64**, linear reference schedule, EMA **0.999**, training seed **2026**, sample seed **2027**, batch **16**, FID **518/518**, IS **1,000** and feature preprocessing fixed.
- [ ] Save configs, checkpoints, loss curves, 2k stability previews, 1,000-image evaluations, comparisons/decisions, runtime and checkpoint identities under `runs/stage3/followup/`.
- [ ] Retain final/current checkpoints for fresh runs; keep the original LR 2k and all earlier completed-stage results. Compare against original baseline, prior dropout-0 FID winner and prior T=500 efficiency model.
- [ ] Review grids and all validation results; freeze final model and update summary/report assets. Do not use test metrics to choose settings.

The follow-up may take several GPU hours if all four candidates require training. Reusing completed trials is preferred when scientifically identical. No new batch-size study is included.

## Stage 4 - Results ready for a two-page NeurIPS report

**Prepare the evidence package only. Writing, typesetting, or compiling the report is outside this stage's requested scope.**

- [ ] After follow-up model selection is frozen, final held-out evaluation remains pending: evaluate the **original baseline and final selected model** on test data: **FID (518 real / 518 fake)** and IS on 1,000 freshly generated images per model, using the fixed protocol, final seed 2028, and each model's full T-step sampler. Both existing models already match 10k updates / 320,000 presentations. Do not tune from these test scores.
- [x] Collect baseline/selected loss curves, progression curves, FID/IS comparison plots, the sampling-cost plot and fixed generated-image panels under `report_assets/experiment_summary/`.
- [ ] Add a clearly identified real-image reference panel and choose the subset of figures for two-column use.
- [x] Export all 19 comparison rows (13 unique evaluations), the cumulative ledger and baseline-versus-selected validation table; distinguish validation from pending test evaluation and completed from unrun trials.
- [x] Prepare concise notes covering the method, training setup, baseline behavior, progression, resolution details, sequential tuning decisions, and limitations. Identify the most useful figures for two NeurIPS pages: method/setup, results/figures, and brief discussion/references.
- [x] Record limitations: 64-pixel detail loss, small 518-image FID reference and rank-deficient feature covariance, ImageNet-to-histology domain mismatch, unknown patient grouping, and single-seed uncertainty. Avoid clinical-validity claims or comparisons with incompatible FID implementations.
- [x] Include reproducibility essentials: code/config version, split identity, seeds, package/weight versions, GPU, checkpoint selection, update count, sampler settings, metric preprocessing, and commands needed to regenerate outputs. Link Ho et al., the dataset, and the assigned Ignite source.

**Stage 4 acceptance:** all figures, raw curves, scores, configurations, and experiment notes are collected and traceable to saved runs. No report PDF is required.

## Appendix - Minimal DSMLP setup

- Target: `ECE285_FA26_002 - Qi Cao [FA26]`, container `ghcr.io/ucsd-ets/scipy-ml-notebook:2025.1-stable`, **8 CPUs, 16 GB system RAM, one GPU [medium]**. Verified GPU: RTX PRO 6000 Blackwell Max-Q MIG 1g.24gb; microbatch 16 / accumulation 2 fits.
- Local Python/PyTorch are available with CPU-only torch; use local checks where practical. Reuse the DSMLP container's compatible CUDA/PyTorch stack and record resolved versions rather than replacing it blindly.
- Required tools: PyTorch, torchvision, PyTorch-Ignite, NumPy, Pillow, SciPy, Matplotlib, and tqdm. Start with two data-loader workers; choose persistent storage for images, checkpoints, and results.
- The existing Histopathology data and checkpoints are on the persistent ECE285 workspace; no new download is needed for experiments. See `README.md` for commands and `validation/DSMLP.md` for completed baseline results. Use validation data for Stage 3 and reserve test data for Stage 4.
