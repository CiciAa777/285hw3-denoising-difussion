> Historical record. Current usage is in [README](../README.md); the result index is [validation/README](../validation/README.md). Commands and plain-text paths below may reflect the earlier repository layout. The final edited report is preserved in the root Overleaf ZIP.

# DSMLP baseline run

Baseline training was launched on December 2, 2026, after downloading and hash-verifying all
5,179 Histopathology images, passing all 22 tests, and passing the actual GPU preflight.
Training and Stage 2 validation evaluation are complete. The 10k EMA model generated 1,000 images;
the test split and optional training experiments remain unused.

| Item | Measured / configured value |
| --- | --- |
| Workspace | ECE285_FA26_002 |
| Pod | `xix015-hw3-ddpm`, background mode |
| Requested resources | 8 CPUs, 16 GB system RAM, one medium GPU |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, MIG 1g.24gb |
| Image | `ghcr.io/ucsd-ets/scipy-ml-notebook:2025.1-stable` |
| Runtime | Python 3.11.9; torch 2.9.1+cu128; torchvision 0.24.1+cu128; Ignite 0.5.5 |
| Training code | `c25822d93882e79ef129702c140df4ecf9ea8164` |
| Configuration | Unchanged `configs/baseline_64.json`; effective batch 32 |
| Preflight | 0.0762 seconds/update; 1,194,485,760 bytes peak CUDA allocation |
| Full four-image sampling check | 1,000 steps, 7.86 seconds |
| Completed training | 10,000 updates, uninterrupted; 862.11 seconds (14 min 22 sec) |
| Final train MSE | 0.0291884, averaged over the final 1,000 updates |
| Final EMA validation MSE | 0.0274246, fixed stratified noise/timestep bank |
| Validation FID | 147.1286; 518 original real / first 518 generated images, 2048-D torchvision features |
| Aggregate Inception Score | 3.24662 on all 1,000 generated images |
| Split Inception Score | 3.13755 +/- 0.13153, ten groups of 100; spread is over sample groups, not training seeds |
| Full image generation | 1,000 EMA images, seed 2027, batch 16, all 1,000 DDPM steps; 1284.84 seconds |

Machine-readable results: [primary scores](../validation/baseline/scores.json),
[training summary](../validation/baseline/training_summary.json), and
[checkpoint loss table](../validation/baseline/checkpoint_losses.csv). No numerical warnings were reported.

Validation MSE decreased from 0.04565 at 2k to 0.02824 at 5k and 0.02742 at 10k. The 5k-to-10k
improvement is 2.9%. Fixed-seed 10k samples show substantially clearer tissue/nuclear structures
than the noisy 2k preview, but remain blurry in places; loss alone is not a perceptual quality score.

Supplemental diagnostics, each using 518 images per side and no test data:

- [Real-real reference](../validation/baseline/real_real_reference.json): FID 55.54 between the first 518 training
  originals and all validation originals. This is context for finite-sample/data variation, not a minimum.
- [Resolution diagnostic](../validation/baseline/resolution_diagnostic.json): FID 97.66 when the real reference is
  also resized to 64 before Inception; resizing the same real validation images from 256 to 64 alone
  produces a native-versus-resized FID of 80.18. These are distinct protocols, are not additive, and
  do not replace the primary native-reference score for future resolution comparisons.

The matched 2k/5k/10k checkpoint analysis and bounded learning-rate screening are now complete;
see [Stage 3A/3B results](../validation/stages/3A_3B_results.md). The next required comparison is 64 versus 128 pixels
at learning rate 2e-4 and 10k updates. Do not infer convergence or image novelty from MSE alone.
Native BLAS/LAPACK threads should be bounded along with PyTorch threads; the evaluation command
was rerun with four native threads after detecting oversubscription. The generated images and
metric definition were unchanged.

The synthetic benchmark estimates about 13 minutes of compute for 10k updates; actual duration
also includes data loading, validation, checkpointing, and the pilot preview. Exact measurements
are in [dsmlp_preflight.json](../validation/checks/gpu_preflight.json); the server test transcript is in
[dsmlp_tests.log](../validation/checks/gpu_tests.log). The preflight/checks did not require replacing the container's torch.

The detached job first trains to 2k updates, saves a 16-image pilot preview, then resumes the same
run to 10k updates. `set -e` stops the sequence if a command fails. After training it exports loss
curves. The background pod and detached process continue after the SSH connection closes.

Project directory inside the container:
`/home/xix015/285hw3-denoising-difussion`

Important files, relative to that directory:

- `runs/baseline_console.log`: training/preview/resume console output.
- `runs/baseline_64/losses.csv`: per-update training MSE and periodic EMA validation MSE.
- `runs/baseline_64/checkpoints/`: every-1k checkpoints and `latest.pt`.
- `runs/baseline_64/pilot_samples/`: preview produced after the 2k pilot.
- `runs/baseline_64/generated_010000/`: all 1,000 final-baseline samples, grid, and sample manifest.
- `runs/baseline_64/scores_010000.json`: complete validation metrics and protocol metadata.
- `runs/baseline_64/training_summary.json`: completed phase/update count.
- `report_assets/baseline/`: loss figures produced when the 10k run finishes.

From the DSMLP login shell, inspect progress without starting another training process:

```bash
kubectl get pod xix015-hw3-ddpm
kubectl exec xix015-hw3-ddpm -- tail -n 5 /home/xix015/285hw3-denoising-difussion/runs/baseline_64/losses.csv
kubectl exec xix015-hw3-ddpm -- tail -n 10 /home/xix015/285hw3-denoising-difussion/runs/baseline_console.log
```

The project directory is on the persistent ECE285 workspace filesystem. Dataset files, trained
checkpoints, and generated images are excluded from Git; small result summaries are versioned.
No test-set FID/IS scores or optional model-comparison results are claimed here. The monitoring
commands above apply while the pod exists. After releasing it, launch a new medium GPU into the same
ECE285 workspace and reuse the existing repository, dataset, checkpoints, and feature cache.

## Stage 3A/3B batch study

Launched on December 2, 2026 (Pacific time) as `xix015-hw3-stage3`, using the same ECE285 workspace,
medium-GPU resource request, image, and evaluation protocol. All 24 tests at launch passed on DSMLP.
The worker evaluated the saved 5k checkpoint, then 2k, reusing the completed 10k evaluation.
It then screened `1e-4` and `4e-4` at 2k against the existing `2e-4` reference. The recorded
heuristic allowed at most one alternative to proceed to 10k, followed by visual review.

**Completed December 2 at 19:03 PST:** pod Succeeded/Completed, exit code 0, zero restarts.
The 2k FID/IS results are 310.05/1.2197 for the 2e-4 control, 331.16/1.1656 for 1e-4,
and 295.77/1.2472 for 4e-4. Neither alternative met the 5% FID promotion gate; no 10k
alternative was trained. Saved grids and losses have subsequently been reviewed. Retain
the original 2e-4, 10k model (FID 147.13, IS 3.2466); 3C has not been launched.
Full measurements and interpretation are in [stage3_results.md](../validation/stages/3A_3B_results.md).

- [Study configuration](../validation/stages/3A_3B_config.json): fixed controls, sample counts, and promotion rule.
- [Study environment](../validation/stages/3A_3B_environment.json): actual GPU and package versions at launch.
- `runs/stage3/status.json`: current phase or failure reason.
- `runs/stage3_console.log`: full worker log.
- `runs/stage3/progression/`: 2k/5k/10k tables, metric curves, and aligned grids.
- `runs/stage3/screening.csv`: bounded learning-rate pilot results.
- `runs/stage3/selection.json`: screening/confirmation outcomes and visual-review requirement.
- `runs/stage3/3A/` and `3B/`: organized result bundles, including per-trial loss curves.
- `runs/stage3/summary.csv` and `best_after_3A.json` / `best_after_3B.json`: retained full configuration and cumulative selections.
- `runs/stage3/post_run_review.json`: subsequent completed qualitative review. Raw worker status/selection flags are preserved as generated.

This is one sequential batch job, not parallel training trials. Its primary process exits when the
study finishes (or fails), releasing its GPU allocation. The test split and 128-pixel experiment
are not used by this job. The completed pod record was subsequently removed when launching 3C
because DSMLP's admission quota still counted it. Persistent results/checkpoints were retained.
Read the completed records from the login shell:

```bash
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/status.json
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/post_run_review.json
```

## Stage 3C: both resolutions - complete

Launched December 2, 2026, around 19:42 PST as **`xix015-hw3-stage3c`**, code commit
`e7816b4`, node `its-dsmlp-n03.ucsd.edu`, medium GPU selector `gpu-class=medium`.
Resources/image match the baseline. All **28 tests passed** on the server.
The measured GPU is RTX PRO 6000 Blackwell Max-Q MIG 1g.24gb.

The saved 64px, 10k baseline (FID 147.13, IS 3.2466) is reused as the control. The new
128px model changes only image size, retaining LR 2e-4, channels [64,128,128,256], dropout
0.1, EMA 0.999, linear T=1000, microbatch 16 / accumulation 2, seeds, splits, and 10k updates.
Its preflight passed at 0.277 seconds/update and 3.56 GiB peak CUDA allocation; these are
synthetic measurements, not final runtime. Training was verified past update 100 at 19:43 PST.

The worker trains to 2k, saves a 16-image stability preview, resumes to 10k, generates
1,000 images, computes fixed-protocol validation FID/IS, and exports a comparison table,
loss curves, and native-resolution grids. It exits after completion/failure. It does not
evaluate the test set or launch 3D. See [launch metadata](../validation/stages/3C/launch.json) and
[preflight measurements](../validation/stages/3C/preflight.json).

**Completed at 21:46 PST:** both 10k models evaluated; native grids and losses reviewed.
64px FID/IS = **147.13 / 3.2466**; 128px = **159.72 / 3.3326**. Retain **64px** for
lower FID and about 3.4 times lower training/sampling cost. Full measurements and selection:
[3C results](../validation/stages/3C/results.md), [raw comparison](../validation/stages/3C/results.csv), and
[selected configuration](../validation/stages/3C/selection.json). The runtime copy is
`runs/stage3/best_after_3C.json`, used directly by the 3D worker.

Inside the container, the project is `/home/xix015/285hw3-denoising-difussion`.
Important files under `runs/stage3/3C/`:

- `status.json`, `console.log`, `tests.log`, `study_config.json`, `preflight_128.json`.
- `resolution_64/`: reused-control config, checkpoint identity, scores, and curves.
- `resolution_128/`: new checkpoints, losses, preview, generated images, and scores.
- On completion: `comparison.csv`, `figures/`, and `native_grids/`.

```bash
kubectl get pod xix015-hw3-stage3c
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3C/status.json
tail -n 3 /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3C/resolution_128/losses.csv
```

## Stage 3D: selected configuration plus noise schedule - complete

Launched December 2, 2026, around **22:24 PST** as **`xix015-hw3-stage3d`**, code
`59d9607`, node `its-dsmlp-n30.ucsd.edu`, RTX A5000 medium GPU. All **32 server tests
passed** and preflight passed: **0.0645 s/update**, **1.11 GiB** peak CUDA allocation.
Training was verified at update 203 at 22:25 PST. See [launch metadata](../validation/stages/3D/launch.json)
and [preflight measurements](../validation/stages/3D/preflight.json). The completed 3C pod record was
removed to satisfy DSMLP admission quota; all persistent results remain intact.

The active batch worker is `python -m histoddpm.schedule_study`. It reads the
completed 3C selection, reuses the selected 64px linear control, and trains a fresh cosine
model (offset 0.008, beta cap 0.999). All other settings remain 64px, LR 2e-4, batch 32
(16 x 2), original channels/blocks, dropout 0.1, EMA 0.999, T=1000, and 10k updates.
Legacy configs without a schedule field preserve the original linear calculations exactly.

Use the 2k run/16-image preview for stability, then continue the unchanged cosine run to
10k for quality comparison. Undertrained 2k previews and different-schedule denoising MSE
are not the final selection rule. Evaluate 1,000 samples with the unchanged validation
protocol; test data and 3E remain unused. Local verification passed all 32 tests.
Outputs live under `runs/stage3/3D/`: `status.json`, `console.log`, `study_config.json`,
`preflight_cosine.json`, `noise_schedules.*`, `linear_reference/`, `cosine/`, and on completion
`comparison.csv`, `figures/`, `native_grids/`, and a provisional selection for visual review.

The reused linear control was trained/sampled on Blackwell MIG 1g.24gb. The new cosine
run uses RTX A5000, so annotate GPU identity and do not interpret runtime differences as
solely a schedule effect. Hyperparameters, image exposure and metric protocol are matched.

**Completed December 2 at 22:50 PST:** cosine FID/IS **184.02 / 3.2198**, versus linear
**147.13 / 3.2466**. Native grids reviewed; retain linear at 64px. Full record:
[results](../validation/stages/3D/results.md), [raw metrics](../validation/stages/3D/results.csv),
[selected configuration](../validation/stages/3D/selection.json). Runtime selection is
`runs/stage3/best_after_3D.json`, the required input to 3E.

```bash
kubectl get pod xix015-hw3-stage3d
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3D/status.json
tail -n 3 /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3D/cosine/losses.csv
```

## Stage 3E: U-Net capacity comparison - complete

Launched December 2, 2026, around **22:58 PST** as **`xix015-hw3-stage3e`**, code
`48bafdb`, node `its-dsmlp-n03.ucsd.edu`, Blackwell MIG 1g.24gb medium GPU. All **35
server tests passed**. Current/small preflight passed at microbatch 16 / accumulation 2:
current **13,045,443 parameters**, **0.0753 s/update**; small **3,510,371 parameters**,
**0.0652 s/update**, **0.51 GiB** peak CUDA allocation. Small training was verified at
update 100 at 22:59 PST. Large preflight/training follow automatically after small evaluation.
See [launch metadata](../validation/stages/3E/launch.json), [current preflight](../validation/stages/3E/preflight_current.json),
and [small preflight](../validation/stages/3E/preflight_small.json). The completed 3D pod record was removed
for admission quota; all persistent results/checkpoints remain intact.

The active worker is `python -m histoddpm.capacity_study`. It uses the selected
64px linear configuration, reuses the 64-channel control, and trains base-32 and base-128
alternatives sequentially with multipliers [1,2,2,4]. Time embedding stays 64 -> 256;
other model/training/evaluation settings stay fixed. Each stable alternative receives a
2k stability pilot and 10k total updates, followed by 1,000-image validation evaluation.
All 35 local tests passed, including fixed embedding/control preservation and matched budgets.
Results live in `runs/stage3/3E/`, with `status.json`, `console.log`, `current_64/`,
`small_32/`, `large_128/`, and per-trial configs/preflight/checkpoints/losses/samples/metrics.
Paired preflight measurements of all widths on the same GPU support the cost comparison.
The worker does not launch 3F or evaluate test data.

**December 3 recovery:** the small model completed 10k evaluation (FID **205.5095**, IS
**2.9146**). The large model failed during checkpoint storage at 6k because the persistent
workspace quota was exhausted; the GPU pod exited with code 1. `status.json` was empty and
`latest.pt` was incomplete. The full **step_006000.pt** passed SHA256, ZIP CRC, PyTorch load,
configuration/split and step-counter validation. The local archive contains verified backups
of 1k/3k/4k/6k and the incomplete latest file. Only backed-up redundant 1k/3k/4k server copies
were removed; 2k/5k/6k and the original baseline were preserved. Latest now aliases valid 6k.
Old console/tests logs are preserved with `_before_recovery_20261203` in their names.

The storage fix passes **38 local tests**: fsync before atomic checkpoint/JSON publication,
latest aliasing, and opt-in retention of 2k/5k/10k plus the current resume checkpoint.
Scientific configuration, optimizer/EMA/scaler/RNG state and the 10k budget remain unchanged.
See [recovery metadata](../validation/stages/3E/recovery.json). The loss log ended at 5999 while the verified
checkpoint records 6000; retain that missing row rather than inventing its loss.
The authorized next steps are **complete 3E selection -> check storage/remove unneeded
intermediates -> 3F dropout tuning**. Compare 0/0.1/0.2 at the selected capacity, preserving
the other settings. 3G remains after 3F in the roadmap.

The first recovery pod passed 38 server tests but stopped before new updates while reopening
the old loss CSV (Errno 122). Fresh-file writes/syncs succeeded. Its exact rows were preserved
and published through a fresh inode; resume now rewrites CSV atomically and syncs logs before
checkpoint publication. The expanded suite passes **39 local tests**. The 6k state is unchanged.

**Recovery resumed at 00:22 PST:** `xix015-hw3-stage3e-recovery2` is running on the original
`its-dsmlp-n03.ucsd.edu` medium GPU. All **39 server tests passed**, an 8 MiB workspace write
was synced successfully inside the pod, and training was verified past update **6128**.
The completed small-model score/manifest are reused. The large model retains **50,436,995
parameters**, fixed 64 -> 256 time embedding and its original hyperparameters. A new 7k
checkpoint was subsequently published successfully, latest aliases it, and retention kept
the required 2k/5k plus current checkpoint. Large-model evaluation/selection is still pending;
3F has not started. Preserve required models/results while cleaning storage after 3E.

```bash
kubectl get pod xix015-hw3-stage3e-recovery2
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3E/status.json
tail -n 3 /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3E/large_128/losses.csv
```

**Completed at 01:17 PST on December 3:** small/current/large FID is **205.51 / 147.13 /
144.36**, aggregate IS **2.9146 / 3.2466 / 3.3341**. Native grids reviewed. Large is the
nominal FID winner, but the 1.88% gain, similar grids and 2.35x/1.94x training/sampling cost
favor retaining the current 64-channel model under the predeclared close-result rule.
See [full results](../validation/stages/3E/results.md), [raw metrics](../validation/stages/3E/results.csv), and
[selected configuration](../validation/stages/3E/selection.json), mirrored in `runs/stage3/best_after_3E.json`.

Before 3F, the authorized cleanup removed **30 non-milestone checkpoints**, freeing **4.85 GiB**.
The run tree now occupies about **5.8 GiB**. Required 2k/5k/10k and latest files, original
baseline, data, all metrics/curves/grids/manifests and recovery backups remain. Final baseline
and large checkpoint hashes were checked before/after and are unchanged. Audit:
[stage3f_storage_cleanup.json](../validation/stages/3F/storage_cleanup.json).

## Stage 3F: dropout tuning - running

Launched December 3, 2026, around **12:42 PST** as **`xix015-hw3-stage3f`**, code
`4720f76`, node `its-dsmlp-n03.ucsd.edu`, Blackwell MIG 1g.24gb medium GPU. All **42
server tests passed**, workspace write/sync probe passed, and dropout-0 preflight passed
at **0.0716 s/update**, **1.08 GiB** peak CUDA allocation, microbatch 16 / accumulation 2.
Training was verified at update 145 at 12:43 PST. Dropout 0.2 runs after dropout-0 evaluation.
See [launch metadata](../validation/stages/3F/launch.json) and [preflight](../validation/stages/3F/preflight_dropout0.json).
The completed 3E pod record was removed for admission quota; persistent results remain intact.

The active worker is `python -m histoddpm.dropout_study`. It reads the completed 3E
selection, reuses dropout 0.1, and trains dropout 0/0.2 sequentially from scratch, holding
64px, linear T=1000, base 64, time embedding 64 -> 256, LR 2e-4, batch 32 and EMA 0.999 fixed.
Each stable alternative gets a 2k preview, 10k total updates and 1,000-image validation evaluation.
Compact checkpoints and synced atomic logs/status remain enabled. All **42 local tests passed**.
Outputs are `runs/stage3/3F/`: phase status, per-trial configs/preflight/checkpoints/losses/samples,
comparison CSV/figures/native grids, and a provisional choice requiring final visual review.
No 3G launch or test evaluation is included. The optional dropout 0.3 is not used for linear.

```bash
kubectl get pod xix015-hw3-stage3f
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3F/status.json
tail -n 3 /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3F/dropout_0p0/losses.csv
```

```bash
kubectl get pod xix015-hw3-stage3e
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3E/status.json
tail -n 3 /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3E/small_32/losses.csv
```


**3F completed at 13:54 PST on December 3.** Dropout 0/0.1/0.2 FID is **142.58 / 147.13 / 146.11**, IS **3.3184 / 3.2466 / 3.3093**. All native grids reviewed. Retain 0.1 under the predeclared small-difference rule; explicitly record 0 as nominal winner (3.09% FID gain). See [full results](../validation/stages/3F/results.md), [CSV](../validation/stages/3F/results.csv), and [selection](../validation/stages/3F/selection.json). Both alternatives completed 10k training and 1,000-image validation evaluation; no failed trials or test metrics. Next: 3G with the complete selected configuration.


## Stage 3G: diffusion timesteps - running

Launched December 3, 2026, around **13:57 PST** as `xix015-hw3-stage3g`, code
`aff1350`, original node `its-dsmlp-n03.ucsd.edu`, Blackwell MIG 1g.24gb medium GPU.
All **48 server tests** passed; the 8 MiB write/fsync probe and control/T=250 preflight
passed. T=250 training was verified at **99 updates, 13:58:18 PST**. Preflight measured
**0.0736 s/update**, **1.11 GiB** peak CUDA allocation, microbatch 16 / accumulation 2.
See [launch](../validation/stages/3G/launch.json), [preflight](../validation/stages/3G/preflight_t250.json), and
[schedule checks](../validation/stages/3G/schedule_checks.json). The completed 3F pod record was removed
for admission quota; persistent results/checkpoints remain intact. No further files were deleted.

The worker is `python -m histoddpm.timesteps_study`, reading completed
`runs/stage3/best_after_3F.json`. It reuses T=1000, then trains fresh T=250 and T=500
sequentially: 2k stability preview, 10k confirmation and 1,000-image validation evaluation.
Other settings stay **64px, linear, base 64, dropout 0.1, LR 2e-4, batch 32, EMA 0.999**.
All schedules have terminal alpha-bar **4.03583e-5** and SNR **4.03599e-5**, matching
reference noise levels and preserving exact legacy T=1000 buffers. See [method](../validation/stages/3G/method.md).
All outputs are under `runs/stage3/3G/`, using compact milestone/resume checkpoints.
The worker stops for visual review before 3H; no test evaluation is launched.

```bash
kubectl get pod xix015-hw3-stage3g
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3G/status.json
tail -n 3 /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/3G/timesteps_250/losses.csv
```


**3G completed at 14:43 PST on December 3.** T=250/500/1000 FID is **152.60 / 143.84 / 147.13**, IS **3.5391 / 3.2499 / 3.2466**, sampling **304.5 / 606.9 / 1284.8 s per 1,000 images**. Both fresh candidates completed 10k updates and 1,000-image evaluation with no failures. Native grids and protocol identities reviewed; select **T=500** for the lowest observed FID, comparable detail and 2.12x faster sampling. Small FID differences remain uncertain. See [results](../validation/stages/3G/results.md), [CSV](../validation/stages/3G/results.csv), and [full selection](../validation/stages/3G/selection.json). The pod exited successfully and released its GPU; no 3H job or test evaluation was launched during this status check.


**Experiments closed after 3G at the user's request.** Batch-size tuning (3H), 20k extensions and further training are removed from scope. The existing T=500 10k checkpoint is frozen. No training is running or queued by the completed study worker. See [closure](../validation/history/first_round_closure.json), [consolidated results](../validation/experiment_summary.md), and [all comparison rows](../validation/experiment_results.csv). Final test metrics remain pending; the current summary uses saved validation scores only. Tables/plots regenerate with `python -m histoddpm.summarize`, which does not train or recompute metrics.


## Threshold-free follow-up - running

User explicitly reopened experiments and confirmed the existing DSMLP medium GPU.
Launched December 3 around **21:03 PST** as `xix015-hw3-followup`, code `f3ac9f6`,
original Blackwell MIG node `its-dsmlp-n03.ucsd.edu`. All **53 local/server tests**,
64 MiB write/fsync probe and R1 preflight passed: **0.0756 s/update**, **1.11 GiB**
peak CUDA allocation, microbatch 16 / accumulation 2. R1 training was verified at
**2,106 updates, 21:04:06 PST**, after restoring the exact original LR4e-4 2k state.
Original 2k checkpoint SHA remains `04929c19dd436835cc2e1f9368c65998f142b56115bac1eb9b752c7224850c2f`;
pre-extension config/environment/summary/losses are saved at `followup/R1/resume_source/`.
See [launch](../validation/followup/launch.json), [preflight](../validation/followup/preflight_r1.json), and
[authorization](../validation/followup/authorization.json). The completed 3G pod record was removed
for admission quota; earlier persistent results and milestones remain intact.

Worker: `python -m histoddpm.followup_study`. Ordered comparisons at 10k total updates:
LR2e-4/4e-4 -> base64/128 -> dropout0.1/0 -> T1000/500. Each stage starts from the
lowest observed validation FID of the preceding comparison, without a percentage or
IS-ratio gate. Exact compatible trials are reused. Fixed 1000-image validation evaluation,
FID518/518, IS1000, seed2027, sample batch16; no 3H or test evaluation. Fresh trials
retain final/current checkpoints only; the old LR preserves its original 2k checkpoint.
The worker saves per-stage decisions/grids and a final provisional ranking for visual review.

```bash
kubectl get pod xix015-hw3-followup
cat /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/stage3/followup/status.json
tail -n 2 /dsmlp/workspaces-fs05/ECE285_FA26_002/home/xix015/285hw3-denoising-difussion/runs/lr_4e-4/losses.csv
```


**Follow-up stopped at the user's request, December 3 at 21:21 PST.** The running `xix015-hw3-followup` pod was deleted and its remaining R2-R4 stages cancelled. LR4e-4 training reached 10k, but sampling stopped at 288/1,000; no 10k FID/IS exists. Completed original results and all scientific evidence are preserved. No homework GPU pod remains. The two-page report draft uses only the original 13 completed validation evaluations; full editable source/figures are under `report/`, with PDF and standalone Overleaf ZIP under `output/pdf/`. See [stop record](../validation/followup/stop.json) and [final edited report](../hw3_ddpm_overleaf.zip).
