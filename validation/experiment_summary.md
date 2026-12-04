> **Completed-results snapshot.** The follow-up was subsequently stopped by the user during generation. No new scores were computed; the 13 evaluations below remain the report evidence. See [stop record](followup_stop.json) and [report source](../report/main.tex).

# DDPM histopathology: completed experiment overview

Experiments are closed after **3A-3G**. Batch-size tuning (3H), 20k extensions, repeat seeds and further training are not being run. This overview uses saved validation results only; final test scores remain pending.

**11 trained configurations, 13 distinct evaluated checkpoints, seven controlled comparisons.** The 19 comparison rows reuse control results; they are not 19 independent runs.

## Main outcome

The frozen model is **64px, base channels 64, dropout 0.1, LR 2e-4, effective batch 32, EMA 0.999, T=500, 10k updates**. Its cumulative-noise curve is rediscretized from the original linear T=1000 reference. It is not a 500-step truncation.

| Model | Validation FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Generate 1,000 (min) |
| --- | --- | --- | --- | --- | --- |
| Original baseline, T=1000 | 147.1286 | 3.2466 | 3.1375 ± 0.1315 | 14.37 | 21.41 |
| Frozen selected model, T=500 | 143.8374 | 3.2499 | 3.1488 ± 0.2659 | 14.55 | 10.12 |

The selected model has **2.24% lower observed FID** and **2.12× faster sampling** (52.76% less sampling time) than the baseline at equal training exposure. The FID improvement is small and uncertain; the sampling-cost reduction is clear.

**Lowest observed FID across all tested configurations was 142.5845 for dropout 0 with T=1000.** It was not carried forward under the conservative close-result rule. The large model also scored better than the incumbent. These nominal wins remain in the tables. T=500 with dropout 0 was never tested; do not describe the final model as the global optimum or a combination of all individually best settings.

## Shared settings and evaluation

| Setting | Original baseline | Frozen selected model |
| --- | --- | --- |
| Data | 5,179 PNG, 256×256 RGB; split 4,143 / 518 / 518 | Same split and images |
| Task / training input | Unconditional RGB, 64×64, range [-1,1] | Same |
| U-Net | Channels [64,128,128,256], two residual blocks/level, bottleneck attention; 13,045,443 parameters | Same |
| Time conditioning | 64-D sinusoidal embedding → 256-D MLP; time indices 0…999 | Same embedding; mapped times 1,3,…999 |
| Diffusion | T=1000, reference linear beta 1e-4…0.02 | T=500; aggregate pairs of reference intervals, same terminal SNR |
| Objective / sampler | Epsilon-prediction MSE; fixed posterior variance; clipped x0; full ancestral sampling with EMA | Same; 500 reverse steps |
| Optimization | Adam LR 2e-4, betas (0.9,0.999), eps 1e-8, no weight decay; clip norm 1 | Same |
| Batch / budget | Microbatch 16 × accumulation 2 = 32; 10k updates / 320,000 presentations | Same |
| Regularization / precision | Dropout 0.1, EMA 0.999; AMP training, float32 diffusion/sampling | Same |
| Augmentation | Bilinear antialiased resize; random horizontal/vertical flips in training only | Same |
| Seeds | Split 42; training 2026; validation bank 2029; generation 2027 | Same |
| Generation / scoring | 1,000 fake images, sample batch 16; FID 518 real / first 518 fake; IS all 1,000 | Same; random streams diverge with T |
| Features / preprocessing | Ignite FID, torchvision Inception-v3 pooled 2048-D, IMAGENET1K_V1; resize342/crop299/ImageNet normalization | Same, unchanged original real references |
| Hardware | Blackwell MIG 1g.24gb medium GPU, 8 CPU / 16 GiB allocation | Same GPU model/node |

Across individual comparisons, only the named factor changed. Resolution 128 used the same network widths; capacity trials fixed the time embedding at 64→256. Cosine follows s=0.008 with reference beta cap 0.999. T comparisons preserve the finite cumulative-noise curve and terminal SNR. The cosine trial ran on RTX A5000, so its runtime cannot be attributed solely to the schedule.

FID is the primary metric within this fixed protocol; lower is better. IS measures diversity/confidence in ImageNet classes; higher does not establish histological realism. Split-IS standard deviation describes fixed groups of generated images, not uncertainty across training seeds or a significance test.

## All controlled comparisons

The control appears again where reused. Only 3B is a **2k** screening comparison; 3C-3G use **10k**. Compare settings within each stage. Training times for 3A/3B are checkpoint-log clocks; later tables use completed summaries including final save overhead.

### 3A — Training progression

| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 2000 | 2,000 | 310.0504 | 1.2197 | 1.2162 ± 0.0113 | 2.74 | 19.99 |
| 5000 | 5,000 | 157.2439 | 2.9405 | 2.8533 ± 0.1210 | 7.09 | 20.02 |
| 10000 (selected/retained) | 10,000 | 147.1286 | 3.2466 | 3.1375 ± 0.1315 | 14.35 | 21.41 |

10k selected; FID improves strongly by 5k, then more slowly. 20k not run.

### 3B — Learning rate (2k screen)

| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0001 | 2,000 | 331.1613 | 1.1656 | 1.1635 ± 0.0136 | 2.77 | 19.97 |
| 0.0002 (selected/retained) | 2,000 | 310.0504 | 1.2197 | 1.2162 ± 0.0113 | 2.74 | 19.99 |
| 0.0004 | 2,000 | 295.7693 | 1.2472 | 1.2432 ± 0.0135 | 2.79 | 19.95 |

Retain 2e-4. 4e-4 improves screening FID 4.61%, below the prespecified 5% gate; no 10k promotion.

### 3C — Image resolution

| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 64 (selected/retained) | 10,000 | 147.1286 | 3.2466 | 3.1375 ± 0.1315 | 14.37 | 21.41 |
| 128 | 10,000 | 159.7239 | 3.3326 | 3.1940 ± 0.2462 | 49.29 | 73.40 |

Retain 64px: lower FID and about 3.4x lower training/sampling cost; 128px has finer textures and slightly higher IS.

### 3D — Noise schedule

| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |
| --- | --- | --- | --- | --- | --- | --- |
| cosine | 10,000 | 184.0165 | 3.2198 | 3.0916 ± 0.1446 | 12.55 | 12.58 |
| linear (selected/retained) | 10,000 | 147.1286 | 3.2466 | 3.1375 ± 0.1315 | 14.37 | 21.41 |

Retain linear: lower FID and slightly higher IS at 10k. Runtime is confounded by different GPUs.

### 3E — U-Net base channels

| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 10,000 | 205.5095 | 2.9146 | 2.8256 ± 0.1617 | 12.10 | 7.86 |
| 64 (selected/retained) | 10,000 | 147.1286 | 3.2466 | 3.1375 ± 0.1315 | 14.37 | 21.41 |
| 128 | 10,000 | 144.3620 | 3.3341 | 3.2139 ± 0.1180 | 33.73 | 41.58 |

Retain base 64 under the close-result rule. Base 128 has lower observed FID, but only a 1.88% gain at higher cost and similar grids.

### 3F — Dropout

| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 10,000 | 142.5845 | 3.3184 | 3.2002 ± 0.1664 | 14.20 | 20.22 |
| 0.1 (selected/retained) | 10,000 | 147.1286 | 3.2466 | 3.1375 ± 0.1315 | 14.37 | 21.41 |
| 0.2 | 10,000 | 146.1080 | 3.3093 | 3.1969 ± 0.1652 | 14.66 | 20.21 |

Retain dropout 0.1 under the close-result rule. Dropout 0 has lower observed FID (3.09% gain), but very similar grids; its nominal win is preserved.

### 3G — Diffusion timesteps

| Setting | Updates | FID ↓ | Aggregate IS ↑ | Split IS, mean ± std | Train (min) | Sample 1,000 (min) |
| --- | --- | --- | --- | --- | --- | --- |
| 250 | 10,000 | 152.5977 | 3.5391 | 3.4109 ± 0.1897 | 14.45 | 5.08 |
| 500 (selected/retained) | 10,000 | 143.8374 | 3.2499 | 3.1488 ± 0.2659 | 14.55 | 10.12 |
| 1000 | 10,000 | 147.1286 | 3.2466 | 3.1375 ± 0.1315 | 14.37 | 21.41 |

Select T=500: lowest observed FID, comparable native detail and 2.12x faster sampling. The small FID difference remains uncertain.

## How to interpret the study

1. **Training progression had the largest effect:** FID fell from 310.05 at 2k to 157.24 at 5k and 147.13 at 10k. Later improvements slowed; convergence was not established.
2. **More pixels or capacity did not give a decisive gain at this budget:** 128px increased cost and worsened FID; base-128 gave only a small score improvement at higher cost. Its parameter count is 50.44M versus 13.05M for current and 3.51M for small.
3. **Linear beat cosine in this specific 10k comparison.** This does not establish that linear is generally better at longer budgets.
4. **Conservative selection matters:** LR 4e-4 won the short screen numerically but missed its predefined 5% promotion gate; its 10k quality is unknown. Large capacity and dropout 0 had better observed scores but were not retained. None of these decisions proves the retained setting is intrinsically superior.
5. **T=500 offers the clearest efficiency tradeoff:** similar native detail and IS, the lowest observed FID in 3G, and roughly half the sampling cost. T=250 has the highest IS but worse FID.

## Figures ready for review

| Figure | Purpose |
| --- | --- |
| [FID overview](figures/experiment_fid_overview.png) / [PDF](figures/experiment_fid_overview.pdf) | Every stage, retained setting versus nominal lowest FID |
| [IS overview](figures/experiment_is_overview.png) / [PDF](figures/experiment_is_overview.pdf) | Show where IS and FID disagree |
| [Training progression](figures/training_progression.png) / [PDF](figures/training_progression.pdf) | Baseline quality at 2k/5k/10k |
| [Loss curves](figures/baseline_selected_losses.png) / [PDF](figures/baseline_selected_losses.pdf) | Raw/smoothed training MSE and EMA validation MSE, baseline versus selected; diagnostic across T |
| [Timestep quality/cost](figures/timestep_quality_cost.png) / [PDF](figures/timestep_quality_cost.pdf) | FID versus minutes per 1,000 generated images |
| [Generated examples](figures/generated_examples.png) / [PDF](figures/generated_examples.pdf) | Fixed first-16 panels: 2k/5k/10k, 128px, dropout 0, selected T=500 |

For two NeurIPS pages, prioritize a compact setup/results table, the loss/progression figure, generated examples and the timestep tradeoff; keep full tuning tables in the review package. The 128px panel is resized for display; its native grid is included separately. Panels are predetermined, not cherry-picked.

## Limitations and remaining homework step

All reported scores are **validation**, based on one training seed. The 518-image FID reference has rank-deficient 2048-D covariance and can give noisy small differences. ImageNet features are domain-mismatched, patient/slide grouping is unavailable, and 64px generation limits cellular detail. No clinical-validity, novelty or general-optimality claim is supported. These FID values are not interchangeable with clean-FID/TTUR scores.

**No further experiments or training.** Final held-out baseline-versus-selected test evaluation remains pending as a separate reporting step, using seed 2028 after this frozen selection. No test images were used for metric-based selection. No report text is being typeset or compiled.

## Reproducibility and source files

- [All 19 comparison rows](experiment_results.csv), [13 unique evaluations](unique_evaluations.csv), and [source hashes / asset manifest](experiment_summary_manifest.json).
- [Frozen full configuration and checkpoint identity](stage3g_selection.json); original baseline is `configs/baseline_64.json`.
- Source tables: [3A](stage3a_results.csv), [3B](stage3b_results.csv), [3C](stage3c_results.csv), [3D](stage3d_results.csv), [3E](stage3e_results.csv), [3F](stage3f_results.csv), [3G](stage3g_results.csv).
- Split SHA256: `63a6183501f9732d705f5320fbd5c259481c6b552641a767e410f8cc77eb4337`.
- Inception weight SHA256: `0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef`.
- Final-model training code: `aff1350`; DSMLP Python 3.11.9, torch 2.9.1+cu128, torchvision 0.24.1+cu128, Ignite 0.5.5, CUDA 12.8.
- Raw run configs, checkpoints, sample manifests/PNGs, CSV losses and per-stage review remain under `runs/stage3/` and original persistent run paths. The baseline and selected checkpoint hashes are preserved in their selection records.
- Regenerate tables/plots locally: `python -m histoddpm.summarize`. Summary metrics use tracked CSV inputs; sample/loss figures additionally require the saved run grids/logs. The command performs no training or metric computation.
- Evidence package: `report_assets/experiment_summary/` and `report_assets/experiment_summary.zip`; includes PNG/PDF plots, native example grids, baseline/selected loss CSVs, source/result tables and full configs.
