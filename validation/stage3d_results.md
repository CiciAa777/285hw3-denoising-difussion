# Stage 3D completed: linear versus cosine noise schedule

Completed December 2, 2026, at 22:50 PST. Both schedules use the selected 64px configuration,
10,000 updates / 320,000 image presentations, LR 2e-4, effective batch 32, base width 64,
time embedding 64 -> 256, dropout 0.1, EMA 0.999, T=1000, epsilon-MSE and fixed posterior
variance. The linear control was reused; cosine was trained from scratch after a 2k stability pilot.

| Schedule | Validation FID | Aggregate IS | Split IS, mean +/- std | Train (s) | Sample 1,000 (s) |
| --- | --- | --- | --- | --- | --- |
| **Linear - retained** | **147.1286** | **3.2466** | 3.1375 +/- 0.1315 | 862.1 | 1284.8 |
| Cosine (s=0.008, beta cap=0.999) | 184.0165 | 3.2198 | 3.0916 +/- 0.1446 | 753.1 | 754.6 |

The real reference, preprocessing/features, weights, counts (FID 518/518, IS 1,000), seed 2027,
batch-16 sampling and complete 1,000-step ancestral chain match exactly. No test metrics were used.
Raw results: [stage3d_results.csv](stage3d_results.csv).

- [x] Pass 32 server tests and cosine GPU preflight; preserve legacy linear behavior exactly.
- [x] Complete the 2k stability preview and 10k cosine training, saving checkpoints/loss curves.
- [x] Generate/evaluate 1,000 images and export schedule/SNR plots and comparison figures.
- [x] Review predetermined first-16 native grids. The cosine grid has more large nearly uniform
  pale/yellow/green regions alongside textured patches. It provides no clear visual improvement
  sufficient to overturn its worse FID. This is a limited image review, not a clinical assessment.
- [x] Retain **linear**, conditional on this 10k budget: cosine FID is **25.07% worse**, and its
  aggregate IS is slightly lower. Different-schedule MSE is diagnostic, not the selection metric.

Runtime limitation: cosine ran on RTX A5000 and the reused linear model on Blackwell MIG 1g.24gb.
Do not attribute raw runtime differences solely to the schedule. The next capacity comparison
includes paired synthetic measurements of all widths on the same new GPU allocation.

Full selection is saved in `runs/stage3/best_after_3D.json` and mirrored in
[stage3d_selection.json](stage3d_selection.json). Raw worker status remains unmodified;
`runs/stage3/3D/post_run_review.json` completes its pending review. Original checkpoints, scores,
losses, grids and runtime records remain intact.

Next: **3E**, varying only base channels **32 / 64 / 128** with multipliers [1,2,2,4].
Carry forward 64px, linear T=1000, LR 2e-4, batch 32, dropout 0.1 and EMA 0.999.
Pin time embedding at **64 -> 256**, reuse the 64-channel control, and train each stable
32/128-channel alternative from scratch through a 2k stability pilot to 10k total updates.
Evaluate 1,000 images per confirmed model, compare generation quality and cost, and review
before 3F. No 3F or test-set evaluation is included.
