# ECE 285 HW3: editable two-page DDPM report

The report follows the supplied HW2 example: NeurIPS 2024 preprint style, ruled title
block, author **Xiyin Xu**, and sections on model/settings, losses, FID/IS, and samples.

## Edit in Overleaf

1. Choose **New Project -> Upload Project** and upload `hw3_ddpm_overleaf.zip`.
2. Set **Main document** to `main.tex` and **Compiler** to **pdfLaTeX**.
3. Recompile. The supplied version is exactly **two pages**, including references.

All compilation inputs are bundled; no external figure downloads, Python execution,
dataset access, model checkpoints, or GPU connection are needed in Overleaf.

## Files to edit

| File | Purpose |
| --- | --- |
| `main.tex` | Complete editable report text, equations, setup table, captions and references |
| `tables/results.tex` | Editable table of all 13 completed checkpoint evaluations |
| `neurips_2024.sty` | Unmodified NeurIPS 2024 style, matching the previous homework |
| `figures/losses.pdf` | Vector training/EMA-validation loss plot |
| `figures/*_grid.png` | Original fixed first-16 generated-image grids |
| `results.csv` | Numerical source data for the result table |
| `data/*_losses.csv` | Saved baseline, dropout-0 and T=500 loss observations |
| `make_figures.py` | Optional local regeneration of the plot/table from bundled data |
| `build.py` | Optional local pdfLaTeX build helper |

To build locally, install a LaTeX distribution with pdfLaTeX and run `python build.py`.
This writes the PDF under `build/`. If editing plot data, run `python make_figures.py`
with NumPy, Matplotlib and Pillow installed, then rebuild. Python is not needed for
normal Overleaf compilation. Text changes can affect the two-page limit.

## Results and scope

- All reported FID/IS values are **single-seed validation estimates**, with fixed
  preprocessing and counts: FID 518 real / 518 fake; IS 1,000 generated images.
- **Lowest observed FID:** dropout 0, T=1000, FID 142.5845 / IS 3.3184.
- **Efficiency alternative:** dropout 0.1, T=500, FID 143.8374 / IS 3.2499, sampling
  1,000 images in 10.12 minutes versus the baseline's 21.41 minutes.
- The later LR4e-4 extension reached 10k updates but its sampling was interrupted at
  the user's request. No 10k FID/IS was computed; it is excluded from the score table.
  The completed 2k LR4e-4 evaluation remains included. Follow-up R2-R4 were cancelled.
- Reserved test images were not scored. No combined best-setting model is claimed.
- All GPU experiments have been stopped. This package performs no training or scoring.

The full repository holds additional verification, experiment tables and provenance
under `validation/`. The report contains citations to Ho et al., the dataset,
the assigned Ignite evaluation tutorial, and the cosine-schedule reference.
