# Bayesian Neural Networks with Kalman Anomaly Flags for Export Forecasting

This repository delivers a reproducible pipeline for annual **merchandise export** panels (2005 through 2024) from ITC Trade Map style data. A Bayesian neural network predicts the next three years from a sliding window. A parallel variant adds **binary flags** from a simple Kalman innovation rule so the network can condition on years that deviate strongly from a random-walk latent level. The code was refactored from a single pasted file into clear modules, with temporal hold-out evaluation against a naive baseline.

## Academic context

This work was completed as part of the **Bayesian Learning and Data Analysis** and **Monte Carlo Methods** courses in the **Master's in Logistics Engineering and Management** at **Tsinghua University**.

- Original course project completion: **June 2025**
- Repository cleanup and public packaging happened later (current push)

## What was done

**Data pipeline.** The primary source is an HTML table saved with an `.xls` extension. `data_io.py` parses it with `read_html`, writes `data.csv` for stable reloads, drops the World aggregate row, and aligns year columns with the model.

**Kalman flags.** `kalman_filter.py` runs a scalar random-walk filter per country, flags large innovations against a configurable threshold, and aligns flags to each supervised row so the fourth BNN input matches the same country and year index as the window start.

**Models.** `bnn_model.py` defines a two-hidden-layer tanh network in PyMC with Gaussian observation noise, trained with ADVI. `run.py` fits plain and Kalman-augmented variants and saves forecast overlay plots. `holdout_eval.py` trains only on early windows, scores recent windows, and writes `results/holdout_metrics.csv` including a **naive flat** persistence baseline.

**Reporting.** `REPORT.md` is the main write-up: data, methods, hold-out table, figure index, limitations. `bnn_kalman_project_review/IMPROVEMENTS_AND_ALGORITHM.md` preserves the design review and an algorithm flow diagram (Mermaid).

**Automation.** `train_local.bat` and `train_local.ps1` run the full train plus hold-out script in one step. Optional CUDA PyTorch path is documented in `requirements-gpu.txt` and `RUN_LOCAL.md` (experimental on Windows).

## Repository layout

| Path | Purpose |
|------|---------|
| `data_io.py` | Trade Map HTML or CSV load |
| `kalman_filter.py` | Filter, flag matrix, row alignment |
| `dataset.py` | Sliding windows for X and Y |
| `bnn_model.py` | PyMC graph (lazy import after device setup) |
| `plots.py` | Actual series and forecast overlays |
| `run.py` | CLI for training modes and device |
| `holdout.py` / `holdout_eval.py` | Temporal split and metrics |
| `compute_cfg.py` | Optional PyTensor PYTORCH plus CUDA |
| `export_data_csv.py` | Regenerate CSV only |
| `train_local.bat` / `train_local.ps1` | One-shot pipeline |
| `bayesian.py` | Entry point delegating to `run.py` |
| `bayesian_legacy_concatenated.py` | Archived monolithic script |
| `REPORT.md` | Full narrative and results |
| `RUN_LOCAL.md` | Environment and command details |
| `bnn_kalman_project_review/` | Review notes and improvement checklist |
| `results/` | PNG figures and `holdout_metrics.csv` |
| `Trade_Map_...xls` | Source grid (HTML) |
| `data.csv` | Derived table (regenerated if missing) |

## Requirements

Python 3.10 or newer. Core stack: `pandas`, `numpy`, `matplotlib`, `pymc`, `pytensor`, `arviz`, `lxml` (for `read_html`).

```bash
pip install -r requirements.txt
```

Optional GPU acceleration on Windows uses a CUDA build of PyTorch; see `requirements-gpu.txt` and `RUN_LOCAL.md`. A C++ compiler for PyTensor (for example conda `cxx-compiler` or `gxx_win-64`) speeds CPU runs.

## How to run

Clone the repository, create a virtual environment, install requirements, then from this directory:

```bash
python run.py --mode both --advi-steps 8000 --device cpu
python holdout_eval.py --holdout-last-years 4 --advi-steps 8000 --device cpu
```

Or use the bundled script (Windows):

```bash
train_local.bat
```

Adjust `advi-steps` upward for tighter variational fits; see `REPORT.md` for guidance on interpreting hold-out metrics.

## Results at a glance

The hold-out file compares BNN, BNN with Kalman flags, and the naive baseline on recent years. In the published run summarized in `REPORT.md`, the naive baseline achieved lower pooled RMSE and MAE than both neural variants, which is reported honestly rather than hidden. Figures under `results/` illustrate per-country mean forecasts versus actuals.

## Documentation map

- This README: overview and commands.  
- `REPORT.md`: methods, metrics, figure list, discussion.  
- `RUN_LOCAL.md`: step-by-step local setup.  
- `bnn_kalman_project_review/IMPROVEMENTS_AND_ALGORITHM.md`: historical review and algorithm figure.

## License and use

Course and research portfolio use. If you publish a derivative, retain attribution to data providers (ITC Trade Map) and document your ADVI step count and software versions.
## Note

This repository is an adapted public version of a course project. It preserves the main idea and learning purpose of the original work, but some details, datasets, methods, and presentation elements have been modified for sharing and educational use.

This work is provided in good faith as a reference only and should not be copied or submitted as academic work by others. Thank you! 
