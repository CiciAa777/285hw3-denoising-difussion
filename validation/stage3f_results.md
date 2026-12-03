# Stage 3F completed: dropout

Completed December 3, 2026, at **13:54 PST**, without failed trials. Each model uses
64px, linear T=1000, base 64 (13,045,443 parameters), LR 2e-4, effective batch 32,
EMA 0.999, 10k updates / 320,000 presentations. Dropout 0.1 reuses the original control.

| Dropout | Validation FID | Aggregate IS | Split IS, mean +/- std | Training (s) | Sampling 1,000 (s) |
| --- | --- | --- | --- | --- | --- |
| 0 | **142.5845** | **3.3184** | 3.2002 +/- 0.1664 | 852.0 | 1212.9 |
| **0.1, retained** | 147.1286 | 3.2466 | 3.1375 +/- 0.1315 | 862.1 | 1284.8 |
| 0.2 | 146.1080 | 3.3093 | 3.1969 +/- 0.1652 | 879.9 | 1212.9 |

Retain dropout 0.1 under the predeclared small-difference/incumbent rule. Dropout 0 has the lowest observed FID (142.58 vs 147.13; 3.09% gain) and higher IS at similar cost, but native first-16 grids remain very similar, without a clear visual quality improvement. The single-seed, 518-reference comparison does not establish a reliable gain. Record the nominal winner explicitly; no claim that dropout 0.1 is intrinsically superior.

Native first-16 grids were reviewed: closely aligned tissue-like patterns and similar
fine-detail limitations, color casts and uniform areas. Neither alternative gives a
clear visual gain. Scores favor dropout 0; the retained incumbent is a conservative
carry-forward decision, not a claim of its superior true FID. No new numeric promotion
threshold is introduced, and split-IS standard deviation is not a significance test.

- [x] Reuse control and complete 0/0.2 stability pilots and 10k confirmation.
- [x] Generate and evaluate 1,000 images for each alternative.
- [x] Verify protocol/weights, real-cache/split identities, counts, seeds and sampler.
- [x] Review native grids, cost, FID and IS; save full selected configuration and ledger.
- [x] Preserve milestones, latest aliases, original baseline and result evidence.

FID uses the same 518 original validation references and first 518 fake images; IS uses
all 1,000. Seed 2027, sample batch 16, Inception preprocessing and full 1000-step ancestral
sampling are unchanged. All runs use the same Blackwell MIG GPU model; paired preflight
is saved for all dropout settings. No test evaluation was performed.

Raw results: [CSV](stage3f_results.csv). Selection: [JSON](stage3f_selection.json),
mirrored at `runs/stage3/best_after_3F.json`. Full configs, raw scores, sample manifests,
native grids, losses, figures, runtime and post-run review are under `runs/stage3/3F/`.

Next: **3G, T=250/500/1000**, using the retained full configuration. Reuse T=1000;
train fresh T=250 then 500 at matched budgets with comparable cumulative-noise curves.
See [method and evaluation controls](stage3g_method.md). Keep the test set untouched.
