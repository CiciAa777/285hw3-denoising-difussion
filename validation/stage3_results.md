# Completed Stage 3A/3B results

Stages 1, 2, 3A, and 3B are complete. The DSMLP study finished on December 2, 2026,
at 19:03 PST: pod `xix015-hw3-stage3` completed with exit code 0 and zero restarts.
The predetermined generated-image grids and loss curves have now been reviewed.
No new training or test-set metric evaluation was performed for this record.

## Evaluation held constant

All models here use 64 x 64 images, the original U-Net, linear T=1,000 diffusion,
effective batch 32, and EMA decay 0.999. Training seed is 2026; sampling seed is 2027,
sampling batch is 16, and sampling uses the full 1,000-step ancestral chain.
Validation FID uses the same 518 original real images and first 518 generated images;
aggregate IS and ten 100-image split scores use all 1,000 generated images. The metric
is Ignite FID with 2,048-D torchvision Inception-v3 features, IMAGENET1K_V1 weights,
and the fixed resize-342/crop-299/ImageNet-normalization transform. No test metrics exist.

## 3A: training progression - complete

| Updates | Training MSE, previous 1k mean | EMA validation MSE | FID | Aggregate IS | Split IS, mean +/- std |
| --- | --- | --- | --- | --- | --- |
| 2,000 | 0.032757 | 0.045653 | 310.0504 | 1.2197 | 1.2162 +/- 0.0113 |
| 5,000 | 0.029316 | 0.028239 | 157.2439 | 2.9405 | 2.8533 +/- 0.1210 |
| 10,000 | 0.029188 | 0.027425 | 147.1286 | 3.2466 | 3.1375 +/- 0.1315 |

- [x] Evaluate all three saved EMA checkpoints with the same protocol.
- [x] Save metric curves, loss curves, raw results, and aligned first-16-image panels.
- [x] Review the panels: 2k has strong repeating fine texture and weak tissue structure;
  5k/10k show more varied stain colors, cell-like dark regions, pale spaces, and fibrous
  textures. The later samples retain coarse or blurred fine detail. This is a limited
  visual assessment, not evidence of clinical realism, sample novelty, or population diversity.
- [x] Select 10k among evaluated checkpoints. FID improves 49.28% from 2k to 5k and a
  further 6.43% from 5k to 10k. Improvement slows; convergence is not established.
  Defer the optional 20k extension while completing the planned resolution comparison.

## 3B: bounded learning-rate screening - complete

All three entries below are evaluated at exactly 2,000 optimizer updates.

| Learning rate | Training MSE, previous 1k mean | EMA validation MSE | FID | Aggregate IS | Split IS, mean +/- std |
| --- | --- | --- | --- | --- | --- |
| 1e-4 | 0.033491 | 0.049516 | 331.1613 | 1.1656 | 1.1635 +/- 0.0136 |
| 2e-4 control | 0.032757 | 0.045653 | 310.0504 | 1.2197 | 1.2162 +/- 0.0113 |
| 4e-4 | 0.032455 | 0.044353 | 295.7693 | 1.2472 | 1.2432 +/- 0.0135 |

- [x] Train both alternatives to 2k and evaluate 1,000 generated images per trial.
- [x] Review matched grids and loss curves. All 2k grids retain conspicuous repeating
  texture; the 4e-4 panel changes contrast/detail slightly without clearly resolving it.
- [x] Apply the prespecified promotion rule: at least 5% lower FID and no more than
  5% lower aggregate IS versus the 2k control. The exact FID gate is 294.5478817.
  The 4e-4 improvement is 4.61%; neither alternative qualifies. Conditional confirmation
  is closed as **not triggered**, not recorded as an executed 10k experiment.
- [x] Retain the original 2e-4, 10k baseline: FID 147.1286, IS 3.2466. Screening is complete,
  but the best learning rate at 10k remains unproven because the alternatives ran only 2k.

## Measured cost and saved evidence

| Checkpoint / trial | Training clock at logged checkpoint (s) | Generate 1,000 images (s) |
| --- | --- | --- |
| Baseline 2k | 164.2 | 1199.5 |
| Baseline 5k | 425.4 | 1201.0 |
| Baseline 10k | 860.9 | 1284.8 |
| LR 1e-4, 2k | 166.5 | 1198.3 |
| LR 4e-4, 2k | 167.3 | 1197.2 |

Training clocks are cumulative values from `losses.csv`, including validation and earlier
checkpoint I/O; they exclude sampling, metric evaluation, and pauses between phases.
Completed training summaries, including final save overhead, report 862.1 / 167.6 / 168.4
seconds for the baseline / 1e-4 / 4e-4 runs. Sampling dominates these short trials.

Result bundles are under `runs/stage3/3A/` and `runs/stage3/3B/`, locally and on DSMLP.
They contain configs, raw score JSONs, sample grids/manifests, loss CSVs/PNG/PDF curves,
metric curves, runtime records, and checkpoint hashes. Original checkpoints and all individual
generated PNGs remain at their original run paths, indexed in `runs/stage3/index.json`.
`summary.csv`, `best_after_3A.json`, and `best_after_3B.json` record the retained configuration.
`post_run_review.json` records the completed qualitative review; the unmodified worker
`status.json`/`selection.json` retain their earlier automatic pending-review flags.

## Next: 3C resolution comparison

Reuse the completed 64-pixel, 10k, 2e-4 baseline as the control. Train a **128-pixel model
from scratch to 10k updates**, holding channel widths, time embedding, blocks/attention,
learning rate 2e-4, dropout 0.1, linear T=1,000 diffusion, EMA, split, and effective batch 32
fixed. Check memory/throughput first; change only microbatch/accumulation if needed.
Both models then receive 320,000 image presentations. Use a 2k stability pilot and retain
the 5k checkpoint, but do not reject higher resolution based only on noisy 2k images.
Formal quality comparisons must use the full fixed evaluation counts; a small preview
is diagnostic only. Confirm at 10k with 1,000 generated images, native-resolution grids/detail
inspection, validation FID/IS, training/sampling time, and peak memory. Select the resolution
before starting 3D. No 3C or later run was launched while documenting these results.
