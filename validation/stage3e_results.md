# Stage 3E completed: U-Net capacity

Completed December 3, 2026, at 01:17 PST after the documented storage recovery.
All capacities use 64px, linear T=1000, LR 2e-4, batch 32, dropout 0.1, EMA 0.999,
time embedding 64 -> 256, and 10,000 updates / 320,000 image presentations.
Channel multipliers remain [1,2,2,4]. No test-set metrics were computed.

| Base channels | Parameters | Validation FID | Aggregate IS | Split IS, mean +/- std | Training (s) | Sampling 1,000 (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 32, small | 3,510,371 | 205.5095 | 2.9146 | 2.8256 +/- 0.1617 | 725.8 | 471.5 |
| **64, current - retained** | 13,045,443 | 147.1286 | 3.2466 | 3.1375 +/- 0.1315 | 862.1 | 1284.8 |
| 128, large | 50,436,995 | **144.3620** | **3.3341** | 3.2139 +/- 0.1180 | 2024.1 | 2494.9 |

The large model has the **lowest observed FID**, a **1.88%** improvement over current,
and slightly higher IS. Its training/sampling time increases **2.35x / 1.94x**. Native
first-16 grids show very similar structure and stain patterns for current/large, without
a clear visual improvement; the small grid has pronounced color casts and coarser texture.
The plan's predeclared rule retains the incumbent for small differences without clear visual
benefit. Therefore **retain base 64 for 3F**, while explicitly recording base 128's better
nominal score. This single-seed comparison does not establish equivalence or significance.

- [x] Measure all capacities on the same Blackwell MIG allocation, including paired preflight.
- [x] Finish both alternatives' 2k stability pilots and matched 10k training; retain milestones.
- [x] Generate/evaluate 1,000 images per confirmed model with the fixed validation protocol.
- [x] Verify identical real-cache/split/feature/preprocessing identities, counts, seed and sampler.
- [x] Review native grids, preserve all measured results, and save the full 3E selection.
- [x] Clean completed-run storage before 3F: remove **30 non-milestone checkpoints**, freeing
  **4.85 GiB**; retained final baseline/large checkpoint hashes are unchanged. Keep datasets,
  required 2k/5k/10k checkpoints, latest, metrics, logs, curves, grids/manifests and recovery backups.

FID compares the same 518 original validation references with the first 518 generated images;
IS uses all 1,000. Feature implementation/preprocessing, seed 2027, sample batch 16, and full
1,000-step ancestral sampling are unchanged. Raw results: [stage3e_results.csv](stage3e_results.csv).
Full selection: [stage3e_selection.json](stage3e_selection.json), mirrored under
`runs/stage3/best_after_3E.json`. Native grids and the completed review are under `runs/stage3/3E/`.

Large-model training resumed from verified 6k on the same GPU node, preserving model,
optimizer/EMA/scaler/RNG state and configuration. Cumulative training clocks exclude recovery
downtime; checkpoint I/O became compact during recovery. Paired same-GPU preflight measurements
are an additional cost comparison. See [recovery](stage3e_recovery.json) and
[storage cleanup audit](stage3f_storage_cleanup.json).

Next: **3F dropout 0 / 0.1 / 0.2**, using this selected full configuration. Reuse dropout
0.1 and train 0/0.2 from scratch with 2k stability pilots, 10k confirmation and 1,000-image
evaluation. Keep compact checkpoint retention. Do not launch 3G or evaluate test data yet.
