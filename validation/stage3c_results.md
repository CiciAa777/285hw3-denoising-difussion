# Stage 3C completed: resolution comparison

Completed December 2, 2026, at 21:46 PST. The GPU pod exited successfully, with zero
restarts. Both models reached 10,000 updates / 320,000 image presentations. All settings
except resolution matched: LR 2e-4, batch 32 (16 x 2), channels [64,128,128,256], dropout
0.1, EMA 0.999, linear T=1000, seeds, data split, and evaluation protocol. The 64px model
and its evaluation were reused. No test-set metrics were computed.

| Resolution | Validation FID | Aggregate IS | Split IS, mean +/- std | EMA validation MSE | Train (s) | Sample 1,000 (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 64 x 64 | **147.1286** | 3.2466 | 3.1375 +/- 0.1315 | 0.027425 | 862.1 | 1284.8 |
| 128 x 128 | 159.7239 | **3.3326** | 3.1940 +/- 0.2462 | 0.019040 | 2957.2 | 4403.7 |

FID uses the same 518 native-original validation images and first 518 generated images.
IS uses all 1,000 generated images. Feature/preprocessing definitions, real-cache and split
identities, seed 2027, sampling batch 16, and full T=1000 sampling match exactly.
Raw measurements and checkpoint identities: [stage3c_results.csv](stage3c_results.csv).

- [x] Complete 128px memory/throughput preflight, 2k stability preview, and 10k training.
- [x] Save 2k/5k/10k checkpoints, training/validation losses, and curves.
- [x] Generate/evaluate 1,000 images and export the two-resolution comparison.
- [x] Inspect predetermined first-16 grids at their native resolutions (256px and 512px
  grid files). 128px adds finer texture and some contours, but also blurred nearly uniform
  regions and strong color variation. The grids do not establish a compelling overall
  improvement over 64px. This is a limited qualitative assessment, not a clinical review.
- [x] Select **64px**: 128px FID is **8.56% worse** and training/sampling cost is about
  **3.4 times higher**. Its slightly higher IS and lower denoising MSE do not outweigh the
  primary FID/cost evidence. MSE across resolutions is diagnostic, not a quality ranking.

Full selection: `runs/stage3/best_after_3C.json`, mirrored in
`validation/stage3c_selection.json`. `runs/stage3/3C/post_run_review.json` completes the
visual review; the raw worker status remains unchanged. Native grids, checkpoints, scores,
losses, runtime and comparison assets remain under `runs/stage3/3C/` on DSMLP.

Next, **3D carries this selected configuration forward**, comparing linear and cosine noise
schedules at 64px. Preserve the original linear model as the control; train cosine from scratch.
Only the schedule changes. Use a finite-loss/16-image 2k stability pilot, then a matched
10k quality comparison with 1,000 samples. Do not infer a schedule winner from MSE or noisy
2k previews. Cosine uses offset 0.008 and maximum beta 0.999 from the
[authors' implementation](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py).
Keep epsilon-MSE, fixed posterior variance, all other settings, and the validation protocol fixed.
