# Saved experiment results

This directory contains versioned scientific results and verification records, not dataset images.
No experiments are currently running. The final edited report remains in the
[report Overleaf ZIP](../report/hw3_ddpm_overleaf.zip).

## Start here

- [Experiment overview](experiment_summary.md): settings, outcomes, selection decisions and limitations.
- [All comparison rows](experiment_results.csv): 19 rows, including reused controls.
- [Unique evaluations](unique_evaluations.csv): 13 distinct evaluated checkpoints.
- [Figures](figures): loss curves, progression, FID/IS overviews, quality/cost and generated samples.
- [Source manifest](experiment_summary_manifest.json): source-table hashes and metric scope.

## Per-stage records

| Folder | Comparison |
| --- | --- |
| [3A](stages/3A) | Baseline at 2k, 5k and 10k updates |
| [3B](stages/3B) | Learning-rate screening at matched 2k updates |
| [3C](stages/3C) | 64 vs 128 pixel resolution |
| [3D](stages/3D) | Linear vs cosine noise schedule |
| [3E](stages/3E) | U-Net base channels 32 / 64 / 128 |
| [3F](stages/3F) | Dropout 0 / 0.1 / 0.2 |
| [3G](stages/3G) | Diffusion length T=250 / 500 / 1000 |

Stage folders preserve their result CSVs and available analysis, selections, launch and
preflight records. [The shared 3A/3B notes](stages/3A_3B_results.md) explain the original
screening protocol. Metadata describes the runs as executed; historical decisions are not rewritten.

## Other records

- `baseline/`: baseline scores, loss checkpoints, training summary and metric diagnostics.
- `checks/`: local tests, GPU tests and baseline preflight.
- `followup/`: authorization, launch, preflight and user-requested stop. R1 trained to 10k
  but generation stopped at 288/1,000; no new FID/IS was computed. R2-R4 were cancelled.
- `history/`: the first-round closure record, retained as historical evidence.
- `../docs/`: historical DSMLP run log, roadmap and local verification details.

All published scores are single-seed validation estimates. Full raw run artifacts and
checkpoints remain under `runs/` and the original persistent DSMLP workspace; they are not
stored in Git. The dataset and run directories have been left unchanged during repository cleanup.
