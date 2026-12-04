# Runnable commands

Run these from the repository root. They load the implementation from `src/histoddpm/`
and forward command-line arguments without changing the training or metric logic.
Use `--help` to inspect options. No command runs automatically.

| Script | Purpose |
| --- | --- |
| `download_data.py` | Download verified dataset images if missing |
| `prepare_data.py` | Verify the dataset and fixed split |
| `preflight.py` | GPU memory and throughput check |
| `train.py` | Train or resume a model |
| `generate.py` | Generate images from an EMA checkpoint |
| `evaluate.py` | Compute FID and Inception Score |
| `analyze.py` | Export curves and controlled comparisons |
| `summarize_results.py` | Summarize saved experiment tables and figures |
| `run_tests.py` | Run the CPU unit tests |
| `prepare_experiments.py` | Write initial experiment configurations |
| `diagnose.py` | Small implementation diagnostic |
| `run_experiment.py` | Select a historical experiment driver |

Examples:

```bash
python scripts/train.py --help
python scripts/generate.py --help
python scripts/run_tests.py
python scripts/run_experiment.py --help
python scripts/run_experiment.py capacity --help
```

The final report is preserved in `report/`; historical results are under `results/`.
Experiments have been stopped. Training commands above are documentation for reproduction.
