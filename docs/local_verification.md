> Historical record. Current usage is in [README](../README.md); the result index is [validation/README](../validation/README.md). Commands and plain-text paths below may reflect the earlier repository layout. The final edited report is preserved in the root Overleaf ZIP.

# Local verification and remaining GPU check

The local checks below are complete. Subsequently, all 22 tests and the GPU preflight passed
on DSMLP. Baseline training and validation FID/IS evaluation are now complete.
See [DSMLP.md](dsmlp_history.md) for the run record and measured quality scores.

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

These local checks do not establish CUDA behavior. The subsequent DSMLP record supplies the actual
CUDA/GPU test results and throughput measurement; the unchanged effective batch size is 32.
