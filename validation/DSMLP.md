# DSMLP baseline run

Baseline training was launched on December 2, 2026, after downloading and hash-verifying all
5,179 Histopathology images, passing all 22 tests, and passing the actual GPU preflight.
This is an ongoing run, not a completed training/evaluation result.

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

The synthetic benchmark estimates about 13 minutes of compute for 10k updates; actual duration
also includes data loading, validation, checkpointing, and the pilot preview. Exact measurements
are in [dsmlp_preflight.json](dsmlp_preflight.json); the server test transcript is in
[dsmlp_tests.log](dsmlp_tests.log). The preflight/checks did not require replacing the container's torch.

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
- `runs/baseline_64/training_summary.json`: completed phase/update count.
- `report_assets/baseline/`: loss figures produced when the 10k run finishes.

From the DSMLP login shell, inspect progress without starting another training process:

```bash
kubectl get pod xix015-hw3-ddpm
kubectl exec xix015-hw3-ddpm -- tail -n 5 /home/xix015/285hw3-denoising-difussion/runs/baseline_64/losses.csv
kubectl exec xix015-hw3-ddpm -- tail -n 10 /home/xix015/285hw3-denoising-difussion/runs/baseline_console.log
```

The project directory is on the persistent ECE285 workspace filesystem. Dataset files, trained
checkpoints, and run outputs are excluded from Git. No final FID/IS scores or optional experimental
results are claimed by this launch record. Release the dedicated pod after the work is finished
using `kubectl delete pod xix015-hw3-ddpm`.
