# Run this project locally (Windows / Python 3.10+)

## 1. Environment

Open PowerShell in the project folder:

```powershell
cd "c:\projects\CLEAN_PROJECT\bayesian_2025"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `read_html` fails on the Trade Map file, ensure `lxml` is installed (`pip install lxml`).

## 2. Data file (`data.csv`)

If `data.csv` is missing, create it from the HTML export:

```powershell
python export_data_csv.py
```

Or it is created automatically the first time you run `run.py` or `holdout_eval.py`.

## 3. Main commands

| Goal | Command |
|------|---------|
| Full pipeline + holdout (**CMD**) | `train_local.bat` — GPU: `train_local.bat 8000 4 cuda` |
| Full pipeline + holdout (**PowerShell**) | `.\train_local.ps1` — GPU: `.\train_local.ps1 -Device cuda` |
| BNN only (faster) | `python run.py --mode bnn --advi-steps 8000` |
| **Recommended insight:** temporal holdout + baseline metrics | `python holdout_eval.py --holdout-last-years 4 --advi-steps 8000` |
| Regenerate CSV from `.xls` | `python run.py --export-only` or `python export_data_csv.py` |

Outputs go to **`results/`** (PNGs and `holdout_metrics.csv`).

## 4. GPU setup (CUDA PyTorch → PyTensor PYTORCH mode)

1. **Install a CUDA-capable PyTorch wheel** matching your driver (see [pytorch.org](https://pytorch.org/get-started/locally/). Example:

   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```

2. Verify:

   ```powershell
   python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
   ```

3. Full train + holdout **on GPU** (experimental):

   **CMD:**

   ```bat
   train_local.bat 8000 4 cuda
   ```

   **PowerShell:**

   ```powershell
   .\train_local.ps1 -Device cuda
   ```

   **JAX GPU** is **not** officially supported on **native Windows**; for JAX+CUDA use **WSL2** instead.

If PyMC errors with obscure PyTorch-compile messages, fall back to **`-Device cpu`** and rely on **`g++`** for speed.

## 5. Performance note

PyMC/PyTensor may warn about missing `g++`. Training still works (Python backend) but is slower. For large `--advi-steps`, consider installing a C compiler (e.g. conda `gxx`) or reducing steps while iterating.

## 6. What `holdout_eval.py` does (best single upgrade)

- **Trains** only on windows whose three-year target lies *before* the last `H` calendar years in the panel.
- **Tests** on windows overlapping those last `H` years (recent / crisis-relevant period).
- Writes **`results/holdout_metrics.csv`** comparing **BNN**, **BNN+Kalman**, and a **naive flat** baseline (repeat current export for all three horizons).

Use this table in your report to show whether the models beat a trivial baseline on **genuine forward** windows.

**Note:** With very small `--advi-steps`, the BNN may look worse than the naive baseline because it is under-fit. Use **at least 8000** (often **50k+**) for a fair comparison in the write-up.
