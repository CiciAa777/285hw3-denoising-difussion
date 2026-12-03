# Stage 3G: diffusion-length comparison

Compare separately trained T=250/500/1000 models using the completed 3F selection.
Reuse its T=1000 checkpoint and validation scores; fresh alternatives receive the same
10,000 optimizer updates / 320,000 image presentations. A 2k preview checks stability;
stable alternatives both receive confirmation, without selecting from early MSE.

The finite selected 1000-step schedule defines a single log cumulative-alpha curve,
including alpha-bar(0)=1. Rediscretize at j/T, using beta_j = 1 - alpha-bar(j/T) /
alpha-bar((j-1)/T). This aggregates complete reference intervals instead of truncating
the schedule. Check matched reference points and terminal SNR, monotonicity, and
betas strictly between zero and one. The original 1000-step buffers remain exact.
For cosine references, do not cap the aggregated betas again: that would alter SNR.

Map network time as `(t+1)*1000/T-1` in both training and sampling, aligning the same
physical noise levels to the original embeddings. T=250 uses 3,7,...,999; T=500 uses
1,3,...,999. Network, optimizer, resolution, batch, dropout, EMA and objective are
inherited. The [authors' respacing implementation](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/respace.py)
uses the same cumulative-alpha aggregation principle; here each model is trained
separately and sampled with its complete own-T ancestral chain.

Evaluation remains 518 original validation references / first 518 fake images for FID,
all 1,000 for IS, seed 2027, sample batch 16, unchanged Inception implementation,
weights and preprocessing. Chain lengths and therefore random streams differ by design.
Report network calls per image (T), total sampling time, GPU identity, training time,
peak memory, native grids and quality metrics. Compare paired preflight on the new
allocation; record hardware differences for the reused historical control if present.
MSE across discretizations is diagnostic. Keep test data untouched and review results
before selecting for 3H.

Validation: **48 local tests passed**, including matched linear/cosine noise curves,
legacy buffers, identical training/sampling time mapping, serialization/sampling,
selected-setting preservation and metric-protocol guards. Server checks precede training.
