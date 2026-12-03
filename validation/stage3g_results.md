# Stage 3G completed: diffusion timesteps

Completed December 3, 2026, at **14:43 PST**, in 45.25 minutes, without failed trials.
All models use 64px, the matched finite linear cumulative-noise curve, base 64,
dropout 0.1, LR 2e-4, batch 32, EMA 0.999, and 10k updates / 320,000 presentations.
The T=1000 model reuses the selected 3F control. All runs use Blackwell MIG 1g.24gb.

| T | Validation FID | Aggregate IS | Split IS, mean +/- std | Training (s) | Sampling 1,000 (s) |
| --- | --- | --- | --- | --- | --- |
| 250 | 152.5977 | **3.5391** | 3.4109 +/- 0.1897 | 867.3 | **304.5** |
| **500, selected** | **143.8374** | 3.2499 | 3.1488 +/- 0.2659 | 872.7 | 606.9 |
| 1000, reused control | 147.1286 | 3.2466 | 3.1375 +/- 0.1315 | 862.1 | 1284.8 |

Select T=500: lowest observed validation FID 143.8374 (gain 3.2912, 2.24%) with essentially unchanged IS and comparable native-grid detail, while 1000-image sampling falls from 1284.8s to 606.9s (2.12x faster). The clear compute reduction supports selection despite uncertain small single-seed FID differences. T=250 is faster and has higher IS, but worse primary FID. No statistical or clinical superiority claim.

Native first-16 grids were reviewed. T=500 retains similar tissue-like structure and
nuclear detail to T=1000, with blur, stain/color casts and uniform regions still present.
T=250 includes several broad brown/pale areas. Different chain lengths use different
random streams, so these are fixed-index panels rather than pixelwise paired samples.
FID remains primary. IS's ImageNet class diversity is not histological correctness.
Unlike a small score-only gain, the large sampling-cost saving supports selecting T=500
while explicitly acknowledging uncertainty in the observed 2.24% FID improvement.

- [x] Complete both 2k stability previews and matched 10k confirmations.
- [x] Generate 1,000 images per model; evaluate the fixed validation FID/IS protocol.
- [x] Verify reference/feature/split identities, counts, seeds, sample batches and configs.
- [x] Verify both final checkpoint hashes against score/sample manifests.
- [x] Review native grids, schedule/SNR checks, quality and compute; save full selection.
- [x] Update the stage ledger and preserve original baseline and required checkpoints.

Terminal alpha-bar is **4.03583e-5**, SNR **4.03599e-5** for every T. All schedule
checks and 48 local/server tests passed; T=500 preflight also passed on the same allocation
(0.0745 s/update, about 1.11 GiB peak allocation). See [method](stage3g_method.md).
Final EMA validation MSE: T=250 **0.026376**, T=500 **0.026384**, T=1000 **0.027425**;
these diagnose noise prediction and do not determine the quality selection.

FID uses the same 518 original validation references / first 518 fake images; IS uses
all 1,000, with seed 2027, sample batch 16, fixed feature weights and preprocessing.
Sampling uses each model's full own-T chain. Timings exclude queue time; preflight
records paired measurements and GPU identity. No test metrics were computed.

Raw results: [CSV](stage3g_results.csv). Full selection: [JSON](stage3g_selection.json),
mirrored under `runs/stage3/best_after_3G.json`. Runtime configs, curves, scores, manifests,
grids, preflight and final review remain under `runs/stage3/3G/`.

Next planned stage: **3H effective batch 32/64/128**, starting from this selected T=500
configuration. Hold LR fixed; match 320,000 presentations (10k/5k/2.5k updates) and adjust
EMA per image as specified in the plan. No 3H job was launched during this status check.
