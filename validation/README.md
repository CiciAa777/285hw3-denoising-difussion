# Local verification and remaining GPU check

The implementation is ready for the DSMLP preflight. Full baseline training has not run.

Checks completed locally on December 2, 2026:

- Dataset hashes verified; committed split membership is 4,143 / 518 / 518 (seed 42).
- Component tests cover data boundaries, forward moments, oracle reconstruction, posterior math,
  final-step sampling, time conditioning, baseline-size forward/backward, EMA, exact CPU resume,
  saved-EMA PNG generation, and fixed validation RNG behavior.
- Ignite sanity tests use known feature/probability inputs. The real torchvision Inception wiring
  is tested with **untrained weights**, producing 2,048 features and 1,000 normalized probabilities
  without downloading the pretrained model. No real FID/IS quality results are claimed yet.
- The separate 16-image, 16-pixel, 200-update fixed-bank diagnostic reduced mean MSE from
  **0.49236278** (first 50 updates) to **0.00544168** (last 50). Its checkpoint roundtrip was exact,
  and four finite samples completed all 1,000 reverse steps. This is not baseline training.
- Plot tests verify PNG/PDF export and reject comparisons with different real reference images.
- Two additional extraction tests verify the explicit DSMLP download helper rejects changed
  image content and unsafe paths, while extracting only the expected Histopathology collection.

The actual local test interpreter was Python 3.11.7 (`D:\apps\anaconda\python.exe`), with torch
2.5.1+cpu. Additional testing packages were installed into ignored `.localdeps/`, not the global
environment: torchvision 0.20.1+cpu, Ignite 0.5.5, NumPy 1.26.4, SciPy 1.14.1, SymPy 1.13.1 and
mpmath 1.3.0. Isolated numeric wheels avoided an Anaconda OpenMP conflict. The earlier inspection's
Python 3.14 interpreter is not the interpreter used for these tests.

To reproduce these local checks from PowerShell with that interpreter/environment:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) '.localdeps')
& 'D:\apps\anaconda\python.exe' -m unittest discover -s tests -v
```

Diagnostic artifacts remain locally under `runs/diagnostic_local/` and are excluded from Git.
The compact machine-readable verification record is in `local_checks.json`.

Still required on DSMLP: run `python -m histoddpm.preflight` and the test suite using the server's
compatible torch/torchvision environment. Actual CUDA AMP behavior, GPU VRAM, and GPU throughput
have not been measured locally. Select a fitting microbatch while keeping effective batch 32.
Then use the README's 2k pilot command. No 2k/5k/10k baseline checkpoint exists yet.
