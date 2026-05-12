# Bayesian Neural Networks and Kalman-Based Anomaly Flags for Export Forecasting

**Project folder:** `CLEAN_PROJECT/bayesian_2025/`  
**Companion review / algorithm notes:** `bnn_kalman_project_review/IMPROVEMENTS_AND_ALGORITHM.md`  
**Date:** May 2026 (report drafted against the refactored codebase and current `results/` outputs)

---

## Executive summary

This project models **annual merchandise export time series** (2005–2024) for many countries using (i) a **Bayesian neural network (BNN)** with **automatic differentiation variational inference (ADVI)** in PyMC, and (ii) a **scalar random-walk Kalman filter** whose **innovation magnitude** drives **binary anomaly flags** fed as a fourth input to an extended BNN. The scientific motivation is to represent **economic stress and crisis years** not only through raw levels but through an explicit **“unusual vs smooth latent level”** signal, while retaining **probabilistic forecasts** via weight priors and observation noise.

The pipeline was **reimplemented in modular Python** (`data_io.py`, `kalman_filter.py`, `dataset.py`, `bnn_model.py`, `plots.py`, `run.py`, `holdout_eval.py`) with **temporal hold-out evaluation** and a **naive persistence baseline**. On the current hold-out split (**last four calendar years** reserved for test windows; see Section 5), **point forecasts from the naive baseline outperform both BNN variants** on RMSE and MAE aggregated over all test rows and three forecast horizons. That result is **not a failure of honest reporting**—it reflects strong **persistence** in many national export series and the difficulty of beating a simple baseline with a compact network and Gaussian likelihood without richer structure.

**Deliverables:** `results/*.png` (forecast overlays and Kalman diagnostic), `results/holdout_metrics.csv`, reproducible commands in `README.md` and `RUN_LOCAL.md`.

---

## 1. Introduction and motivation

International trade flows exhibit **trends, plateaus, and occasional sharp moves** associated with macroeconomic cycles, financial crises (e.g. 2008–09), and idiosyncratic shocks (e.g. COVID-19 in 2020). A purely smooth curve-fitting model can **under-react** to breaks or **over-fit** noise. Two complementary ideas from the literature motivate the design:

1. **Bayesian neural networks** combine flexible nonlinear mappings with **prior regularization** and **posterior uncertainty** over weights (Neal, 1996; modern VI practice in PyMC, e.g. Salvatier et al., 2016 and PyMC v5 documentation).

2. **State-space / Kalman filtering** provides a **dynamic latent level** and **innovation sequence**; large innovations relative to process and measurement noise are a classical way to flag **outlying observations** or **regime-like moves** (Harvey, 1989; Durbin & Koopman, 2012).

The **fusion hypothesis** tested here is modest: if year \(t\) is flagged as **anomalous relative to a random-walk prior on the latent level**, a BNN that sees `[country, year, export_t, flag_t]` might allocate **different nonlinear dynamics** when forecasting \(t{+}1, t{+}2, t{+}3\) than a network that sees exports alone. This is **not** a full structural break model; it is a **feature-engineering** layer grounded in filtering theory.

---

## 2. Data description

### 2.1 Source

Primary source file: **`Trade_Map_-_List_of_exporters_for_the_selected_product_(All_products).xls`**.

Important technical detail: the file is **HTML markup saved with an `.xls` extension** (ITC Trade Map export pattern), **not** a binary BIFF workbook. The pipeline parses the main grid with `pandas.read_html(..., attrs={"id": "ctl00_PageContent_MyGridView1"})` and materializes a canonical copy as **`data.csv`** (first row title + header row compatible with `read_csv(..., skiprows=1)`).

### 2.2 Variables

- **`Exporters`:** country or region name. The **World** aggregate row is **excluded** from modelling.
- **`Exported value in 2005` … `Exported value in 2024`:** twenty annual columns of export values.

The ITC legend states **“Unit: US Dollar thousand”**. The implementation scales values by **`1e9`** and refers to the result as **“billions-scale”** magnitudes for numerical stability. **Readers should validate one or two country-years** against an external source (WITS/UN Comtrade) if absolute calibration matters for policy interpretation; **relative** comparisons across models on the same scaling are internally consistent.

### 2.3 Panel used in experiments

After dropping **World** and rows with missing values in any required year for a given supervised window, the training tensor has **3,589** supervised rows (see `run.py` / `holdout_eval.py` logs in a typical run). Each row corresponds to one **(country, start-year index)** pair with a valid **three-year-ahead** target block.

---

## 3. Methodology

### 3.1 Supervised window construction

For each country index \(i\) and year index \(j \in \{0,\ldots,T{-}4\}\) with \(T{=}20\) years:

- **Input vector (BNN baseline):**  
  \(\mathbf{x}_{ij} = \bigl(i,\; j,\; z_{ij}/10^9\bigr)\)  
  where \(z_{ij}\) is the reported export in year \(j\).

- **Target vector:**  
  \(\mathbf{y}_{ij} = \bigl(z_{i,j+1},\; z_{i,j+2},\; z_{i,j+3}\bigr) / 10^9\).

Rows containing **any NaN** in inputs or targets are dropped. **Monotone capping** of the series (a legacy artefact in the original notebook that removed downturns) is **disabled by default** so that **crisis-related declines remain in the data** (`dataset.build_xy(..., use_monotone=False)`).

### 3.2 Kalman anomaly flags

For each country, the annual series (interpolated for missing interior points for the filter only) is scaled to the same **billions-scale** units. A **univariate random-walk** state-space model is applied:

- **Process variance** \(Q = 0.06\), **measurement variance** \(R = 0.15\) (legacy defaults preserved for reproducibility).

- **Innovation** at time \(t\): \(r_t = z_t - \hat{z}_{t|t-1}\).

- **Flag rule:** \(\mathbb{1}\{|r_t| > \tau\}\) with \(\tau = 0.15 \times \max(z_0, 10^{-3})\) (15% of the first observation in the scaled series).

The filter still performs a **Kalman update** after the flag decision; flags are **not** used to replace observations. **Interpretation:** the flag is a **coarse stress indicator**, not a full “robust filter” that rejects observations from the update.

Flags are stacked into a matrix **`flags_matrix[country, year]`** and **aligned to each supervised row** via the row’s \((i,j)\) indices (`kalman_filter.align_flags_to_xy_rows`). The **BNN+Kalman** model concatenates a single binary column.

### 3.3 Bayesian neural network

**Architecture (implemented):**

- Input dimension **3** (baseline) or **4** (with flag).
- **Two hidden layers** with **16** tanh units each; **linear readout** to three outputs.
- **Priors:** independent \(\mathcal{N}(0,1)\) on all weight matrices and biases; **HalfNormal(1)** on shared observation scale \(\sigma\).
- **Likelihood:** \(\mathbf{y}_{ij} \sim \mathcal{N}(\mathrm{NN}(\mathbf{x}_{ij}), \sigma^2 \mathbf{I})\) (shared \(\sigma\) across the three horizons).

**Inference:** **ADVI** (`pm.fit(method="advi")`) followed by **`approx.sample`** draws and **`pm.sample_posterior_predictive`** for predictive summaries. **Posterior predictive means** are used for the overlay plots in `plots.py`.

**Optional compute backends:** `compute_cfg.py` supports `--device cuda` (PyTensor **PYTORCH** mode with CUDA PyTorch); default is CPU with C++ compilation when available.

### 3.4 Temporal hold-out protocol

To avoid optimistic **in-sample** curves, `holdout_eval.py` implements a **strict temporal split** on the **window start index** \(j\):

- **Training:** windows whose **entire three-year target block lies strictly before** the last \(H\) calendar years of the panel (default \(H=4\)).

- **Testing:** windows whose forecast horizon **overlaps** those last \(H\) years.

Metrics are computed on **test rows only**, comparing posterior **mean** vector forecasts to realized \(\mathbf{y}\) using **RMSE** and **MAE** over all coordinates (all countries and horizons pooled in one table).

**Naive baseline (`naive_flat`):** predict \((\hat{y}_1,\hat{y}_2,\hat{y}_3) = (z_{ij}, z_{ij}, z_{ij})/10^9\)—i.e. **persistence at the current level** for all three horizons.

---

## 4. Implementation summary

| Module | Responsibility |
|--------|----------------|
| `data_io.py` | HTML grid → DataFrame; read/write `data.csv` |
| `kalman_filter.py` | `kalman_forward`, `detect_outliers_kf`, `flags_matrix_for_countries`, `align_flags_to_xy_rows` |
| `dataset.py` | Build \((X,Y)\) sliding windows |
| `bnn_model.py` | PyMC model graph (lazy `import pymc` after device config) |
| `run.py` | End-to-end training + composite forecast figures |
| `holdout_eval.py` | Train/test split + `holdout_metrics.csv` |
| `train_local.bat` / `train_local.ps1` | One-shot full pipeline + holdout |

Legacy monolithic script: **`bayesian_legacy_concatenated.py`**. Entry **`bayesian.py`** delegates to `run.py`.

---

## 5. Empirical results

### 5.1 Hold-out metrics (current `results/holdout_metrics.csv`)

**Settings reflected in file:** `holdout_last_years = 4`, `n_train = 2672`, `n_test = 917`.

| Model | RMSE | MAE |
|--------|-----:|----:|
| **bnn** | 0.3019 | 0.1312 |
| **bnn_kalman** | 0.3025 | 0.1329 |
| **naive_flat** | **0.0588** | **0.0158** |

**Reading:** on this **multi-horizon, pooled** error functional, **naive persistence strongly dominates** both BNN configurations. The **Kalman flag** barely moves error relative to the plain BNN—consistent with either (i) limited incremental information in a single binary feature given the network capacity and training signal, or (ii) thresholding noise relative to true structural breaks.

### 5.2 Qualitative plots

The following artefacts are produced under **`results/`** (paths relative to `bayesian_2025/`):

| File | Content |
|------|---------|
| `country_13_exports_kf.png` | Observed exports, Kalman state estimate, ±threshold band, red scatter for flagged years (default country index 13) |
| `composite_bnn_country_0.png` | Country 0: black solid actual series; dashed coloured segments = mean **three-step-ahead** overlays from each valid start year |
| `composite_bnn_country_1.png` | Same for country 1 |
| `composite_bnn_country_2.png` | Same for country 2 |
| `composite_bnn_kalman_country_0.png` | Country 0: same layout with **BNN+Kalman** mean predictions |
| `composite_bnn_kalman_country_1.png` | Country 1, BNN+Kalman |
| `composite_bnn_kalman_country_2.png` | Country 2, BNN+Kalman |

These seven paths match the **default** `run.py` settings (`example_countries = [0, 1, 2]`, Kalman diagnostic for **country index 13**). If you change `--kf-country` or the country list in code, filenames will differ accordingly.

These figures support **visual inspection** of where the mean predictor **tracks** or **misses** crises; they do not overturn the quantitative ordering vs **naive_flat** on the reported scalar scores.

---

## 6. Discussion

### 6.1 Why naive_flat can win

Annual export series for large diversified economies often resemble **near-random walks with drift** over short windows. A **flat persistence** forecast at the current level is a **competitive short-horizon benchmark** (similar spirit to **naive-1** in the M-competition literature). A small BNN with **shared Gaussian noise** across horizons may **under-exploit** cross-country pooling and **does not embed** explicit trend or cointegration structure—so it is unsurprising that it fails to beat persistence on **strict out-of-time** rows.

### 6.2 Kalman flags and economic crises

**Caveat:** a **multi-year depression** need not produce a long string of innovation flags if the Kalman latent level **tracks downward** with the series—the filter is not a “crisis detector” in the sense of an economic narrative label. Conversely, **one-off spikes** can flag without being a “crisis.” For a crisis-oriented thesis, **complementary covariates** (global GDP, policy dummies, financial stress indices) would ground the story more firmly than a single thresholded innovation rule.

### 6.3 What the BNN still contributes methodologically

Even when **point** accuracy is weaker than naive, the BNN supplies a **posterior over weights and noise**—hence **predictive distributions**, not only means. A fuller evaluation would report **interval coverage** (e.g. nominal 90% bands) on the hold-out and **proper scores** (CRPS / log score). Those were not yet automated in CSV form but are the natural next reporting layer.

### 6.4 Limitations

- **ADVI** approximates the posterior; **convergence** should be demonstrated with **ELBO traces** for publication-grade claims.
- **Shared \(\sigma\)** across horizons and countries is restrictive.
- **Binary flag** at \(t\) only; no memory of **past flags** or **magnitude** of normalized innovations.
- **No hierarchical partial pooling** across countries.
- **GPU path** (`--device cuda`) is **experimental** and depends on PyTorch/PyTensor compatibility.

---

## 7. Reproducibility

From an activated environment with dependencies installed (`requirements.txt`, optional `requirements-gpu.txt`):

```text
cd CLEAN_PROJECT\bayesian_2025
train_local.bat
```

or, with explicit steps:

```text
python run.py --mode both --advi-steps <N> --device cpu
python holdout_eval.py --holdout-last-years 4 --advi-steps <N> --device cpu
```

Replace `<N>` with the ADVI iteration budget used in the reported run and **record** `conda list`, PyMC version, and whether **C++/CUDA** backends were active.

---

## 8. Conclusion

The refactored pipeline delivers a **transparent, reproducible** coupling of **Kalman innovation flags** and **Bayesian neural networks** for **multi-step export forecasting**, with **honest temporal hold-out evaluation** against a **naive persistence baseline**. The **empirical headline** from the current metrics file is blunt: **the simple baseline wins on pooled RMSE/MAE**, and the **Kalman feature does not materially change** that ordering. That outcome should be reported **clearly**—together with plots and discussion of **why** persistence is strong and what **model extensions** would be needed for a more favorable complexity–accuracy tradeoff.

---

## References (illustrative)

1. Harvey, A. C. (1989). *Forecasting, structural time series models and the Kalman filter.* Cambridge University Press.  
2. Durbin, J., & Koopman, S. J. (2012). *Time series analysis by state space methods.* Oxford University Press.  
3. Neal, R. M. (1996). *Bayesian learning for neural networks.* Springer.  
4. Salvatier, J., Wiecki, T. V., & Fonnesbeck, C. (2016). Probabilistic programming in Python using PyMC3. *PeerJ Computer Science*, 2, e55.  
5. PyMC Developers. PyMC documentation (v5): variational inference and `sample_posterior_predictive`. https://www.pymc.io  

---

## Appendix A — High-level algorithm flow

```mermaid
flowchart LR
  subgraph Data
    A[ITC Trade Map HTML grid] --> B[data.csv + panel Z]
  end
  subgraph Kalman
    B --> K[Per-country random-walk filter]
    K --> F[Binary flags matrix]
  end
  subgraph Windows
    B --> W[Sliding windows X,Y]
    F --> W
    W --> X3[3-feature X]
    W --> X4[4-feature X with flag]
  end
  subgraph BNN
    X3 --> M3[PyMC ADVI + PPC]
    X4 --> M4[PyMC ADVI + PPC]
  end
  subgraph Out
    M3 --> P3[composite_bnn_*.png]
    M4 --> P4[composite_bnn_kalman_*.png]
    M3 --> H[holdout metrics]
    M4 --> H
  end
```

---

## Appendix B — File map for reviewers

| Path | Role |
|------|------|
| `REPORT.md` | This document |
| `results/holdout_metrics.csv` | Numeric hold-out comparison |
| `results/*.png` | Figures referenced in Section 5.2 |
| `bnn_kalman_project_review/IMPROVEMENTS_AND_ALGORITHM.md` | Extended problem list + Mermaid source ideas |
