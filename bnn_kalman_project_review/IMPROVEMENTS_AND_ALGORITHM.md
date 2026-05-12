# Bayesian Neural Network (BNN) + Kalman anomaly flags — project review

**Source project folder:** `CLEAN_PROJECT/bayesian_2025/`  
**Review artifact (this folder):** `CLEAN_PROJECT/bayesian_2025/bnn_kalman_project_review/`

### Implementation status (executed)

The corrections described in this document are **implemented** under `CLEAN_PROJECT/bayesian_2025/` (this tree was moved here as the completed deliverable): modular Python (`data_io.py`, `kalman_filter.py`, `dataset.py`, `bnn_model.py`, `plots.py`, `run.py`), regenerated **`data.csv`** from the HTML Trade Map file, **`kalman_filter.py`** with aligned flags, **16 hidden units**, **fixed forecast plots** (nested loops per country), **`README.md`** and **`requirements.txt`**. Original monolithic script is preserved as **`bayesian_legacy_concatenated.py`**; **`bayesian.py`** now launches `run.py`. See that folder’s `README.md` for commands and `results/` for PNG outputs.

---

## 1. What this project is trying to do

The work targets **international export time series** (annual values per country, 2005–2024) and builds:

1. **Bayesian neural network (PyMC):** supervised windows where each training row uses  
   `[country_index, year_index, export_t]` to predict **the next three years** of exports (multi-output regression). Uncertainty is captured via priors on weights and a shared observation noise `sigma`, with **ADVI** variational inference and posterior predictive sampling.

2. **Kalman-style residual screening:** a scalar random-walk Kalman filter runs along each country’s export series; large **innovations** (prediction errors) relative to a threshold flag time points as **anomalies**. The intended fusion is to pass those flags into the BNN as an extra input so the network can **condition** on “this year looked unusual vs the smooth state estimate.”

3. **Narrative link to economic crises:** crises (2008–09, 2020 COVID, etc.) create **level breaks, volatility spikes, and temporary collapses** in trade. The hypothesis is that **explicit anomaly indicators** plus **Bayesian uncertainty** improve robustness when the future distribution shifts after a shock.

~~The implementation currently lives almost entirely in a single file, `bayesian.py`, which concatenates **three different scripts**~~ **(superseded;** see `bayesian_legacy_concatenated.py` **for the old paste).** The runnable pipeline is now modular (`run.py`, etc.).

---

## 2. Data file: what was used vs what the code expects

### 2.1 Your stated data file (correct lineage)

**File:** `Trade_Map_-_List_of_exporters_for_the_selected_product_(All_products).xls`

- **Format:** This is **not** a binary Excel workbook. It is **HTML (XHTML) saved with a `.xls` extension**, a common ITC Trade Map export pattern. Standard `read_excel(engine="xlrd")` / `openpyxl` **fail** unless you parse HTML (e.g. `pandas.read_html`) or save-as real `.xlsx` from Trade Map.
- **Content:** Title rows, legend, then a main grid with:
  - **`Exporters`** (country names; includes a **World** aggregate row).
  - **`Exported value in 2005` … `Exported value in 2024`** — **20 yearly columns**, matching the code’s `years = range(2005, 2025)` and `year_columns = [f"Exported value in {yr}" for yr in years]`.
- **Legend text:** `Unit : US Dollar thousand` (ITC metadata). The numeric magnitudes in the table are **consistent with treating each cell as a large integer** and dividing by `1e9` in the code to obtain a **“billions-scale”** magnitude for modelling. You should **document and verify** the unit in the final report (if values are strictly “thousands USD”, the conversion to billions is `× 1000 / 1e9 = / 1e6`, which differs from `/ 1e9` by a factor of **1000**). A quick sanity check against an official statistic (e.g. China or World total exports for one year) resolves this unambiguously.

### 2.2 Discrepancies / missing artifacts

| Item | Status (after fix) | Notes |
|------|----------------------|--------|
| `data.csv` | **Resolved** | Auto-built from the HTML `.xls` via `pandas.read_html` (`data_io.load_dataframe` / `export_data_csv.py`). |
| `kalman_filter.py` | **Resolved** | New module: `detect_outliers_kf`, `flags_matrix_for_countries`, `align_flags_to_xy_rows`, `kalman_forward`. |
| Single `bayesian.py` | **Resolved** | Logic split across modules; legacy kept as `bayesian_legacy_concatenated.py`. |
| `flags` tensor for BNN | **Resolved** | `align_flags_to_xy_rows(X_base, flags_m)` builds `(N,1)` before `np.concatenate`. |
| Hidden size vs comment | **Resolved** | `n_hidden = 16` in `bnn_model.build_model`. |
| Monotone preprocessing (Kalman branch only) | **Optional** | **Off** by default (`dataset.build_xy(..., use_monotone=False)`); `--monotone` enables legacy behaviour for ablation only. |

---

## 3. How BNN + Kalman filtering is *supposed* to detect and filter anomalies

This section describes the **intended** mechanism as implied by the code and standard practice. It also calls out where the current repository **does not fully implement** the pipeline.

### 3.1 Kalman layer (detection, not “filtering” of the raw series)

The inlined `detect_outliers_kf` implements a **random-walk state** in export space:

- **State:** \(x_t\) = “true” latent level of exports (in the code’s scaled units, billions-scale).
- **Observation:** \(z_t\) = measured export at time \(t\).
- **Predict:** \(x_{t|t-1} = x_{t-1}\), \(P_{t|t-1} = P_{t-1} + Q\) with process variance \(Q\).
- **Innovation (residual):** \(r_t = z_t - x_{t|t-1}\).
- **Innovation variance:** \(S_t = P_{t|t-1} + R\) with measurement variance \(R\).
- **Anomaly rule (current code):** flag when \(|r_t| > \tau\) with \(\tau = 0.15 \times z_0\) by default (15% of the **first** observed level, in the same units as the scaled series). This is an **absolute** threshold, **not** a normalized test using \(S_t\) (e.g. \(|r_t|/\sqrt{S_t} > k\)).
- **Update:** standard Kalman gain \(K_t = P_{t|t-1}/S_t\), then \(x_{t|t} = x_{t|t-1} + K_t r_t\), \(P_{t|t} = (1-K_t)P_{t|t-1}\).

**Interpretation:** large positive innovations ≈ **sharp upward surprise**; large negative ≈ **sharp drop** vs the smooth random-walk expectation. Under a crisis, you often see **clusters** of flagged years.

**Important naming point:** the code **does not replace** \(z_t\) with \(x_{t|t}\) for BNN training. It only computes **binary flags**. So “filtering” here means **signalling** unusual points to the downstream model, not classical Kalman **denoising** of the input series.

### 3.2 BNN layer (probabilistic mapping with optional anomaly context)

The BNN maps:

\[
[\text{country}, \text{year}, \text{export}_t, \text{flag}_t] \;\longrightarrow\; (\widehat{\text{export}}_{t+1}, \widehat{\text{export}}_{t+2}, \widehat{\text{export}}_{t+3})
\]

with tanh hidden layers and Gaussian observation noise shared across the three outputs. **Epistemic** uncertainty comes from weight priors; **aleatoric** from `sigma`.

**Intended role of `flag_t`:** when the Kalman innovation is large, the model can learn different **conditional dynamics** after shocks (e.g. mean reversion vs permanent shift), instead of treating the pre-crisis and post-crisis regimes identically.

### 3.3 Gap in the current codebase

To actually fuse Kalman + BNN you need, for **each training row** with `year_index = j`:

- `flag_row = flags_matrix[country_i, j]` (or a richer vector: continuous normalized innovation, cumulative count of flags in the last \(k\) years, etc.).

The Kalman+BNN snippet never constructs this `flags` array of shape `(N_rows, 1)`, so the fusion step is **incomplete**.

---

## 4. Enhancing capacity to handle economic crises (recommended directions)

Economic crises are often **persistent regime changes** and **heteroskedasticity**, not isolated outliers. Improvements should separate three ideas:

1. **Point anomaly (Kalman residual):** good for **single-year spikes** or reporting glitches; weak for **multi-year depression** where every year is “normal” relative to the previous depressed level.

2. **Structural break / regime indicator:** add explicit covariates (global financial conditions index, year dummies 2009, 2020, EU debt crisis window, etc.) or a **switching** state-space layer.

3. **Avoid distorting the data:** remove or justify **monotone capping**; crises are inherently **downward** moves.

Concrete improvements:

| Direction | Why it helps crises |
|-----------|---------------------|
| **Hierarchical or partial pooling** | Borrow strength across countries; stabilize predictions when a small country has volatile series. |
| **Student-t or skew-t likelihood** | Heavy tails absorb crisis years without forcing all noise into Kalman flags. |
| **Time-varying observation noise** \(\sigma_t\) | Volatility clustering during crises. |
| **Explicit break process** | Two-level dynamic model: “trend + crisis deviation” with AR on deviation. |
| **Use innovation \(r_t/\sqrt{S_t}\)** (or robust Huber) instead of fixed % of \(z_0\) | Threshold scales with uncertainty; first-year scaling is arbitrary for long panels. |
| **Do not threshold-update when flagged** (optional) | Classic “gated Kalman” reduces contamination of \(x_{t|t}\) by obvious outliers; trade-off: slower adaptation to true level shifts. |
| **Train/validate by time** | Walk-forward validation; do not shuffle windows randomly if the claim is about **forecasting** post-crisis. |
| **Separate anomaly feature for targets** | Optionally flag **target years** during loss weighting (e.g. down-weight known global shock years if they are idiosyncratic reporting noise vs real signal). |

---

## 5. Figure — algorithm flow (BNN + Kalman flags)

The diagram below is suitable for inclusion in a report or presentation (Mermaid renders in many Markdown viewers, GitHub, and VS Code).

```mermaid
flowchart TB
  subgraph DATA["Data ingestion"]
    A["Trade Map table\n(Exporters + yearly columns)"]
    A --> B["Parse HTML .xls or use CSV\n+ drop World row"]
    B --> C["Matrix Z[c,t]\nexports per country & year"]
  end

  subgraph KF["Kalman anomaly detector (per country)"]
    C --> K1["For each country c:\nRandom-walk state x_t"]
    K1 --> K2["Predict x_pred, P_pred"]
    K2 --> K3["Observe z_t = Z[c,t]"]
    K3 --> K4["Innovation r_t = z_t - x_pred"]
    K4 --> K5{"|r_t| > τ ?"}
    K5 -->|yes| K6["flag[c,t] = 1"]
    K5 -->|no| K7["flag[c,t] = 0"]
    K6 --> K8["Kalman update\n(x_t, P_t)"]
    K7 --> K8
  end

  subgraph WIN["Supervised window construction"]
    C --> W1["Rolling windows:\nfeatures at year t"]
    K6 --> W2["Attach flag[c,t]"]
    K7 --> W2
    W1 --> W3["X row = [c, t, z_t, flag[c,t]]"]
    W2 --> W3
    W3 --> W4["Y row = [z_{t+1}, z_{t+2}, z_{t+3}]"]
    W4 --> W5["Drop rows with NaNs"]
  end

  subgraph BNN["Bayesian neural network (PyMC)"]
    W5 --> M1["Priors on W,b,σ"]
    M1 --> M2["tanh nets → μ̂(Y|X)"]
    M2 --> M3["ADVI fit + posterior samples"]
    M3 --> M4["Posterior predictive\nfor next 3 years"]
  end

  subgraph OUT["Outputs"]
    M4 --> O1["Point forecasts + uncertainty bands"]
    M4 --> O2["Diagnostics: calibration,\ncountry-wise plots"]
  end
```

**ASCII fallback** (if Mermaid is not rendered):

```
Trade Map → clean table Z[c,t]
                │
                ├─► Kalman per country → flag[c,t] from innovation |r_t|>τ
                │
                └─► Build rows: X=[c,t,Z[c,t],flag[c,t]], Y=next 3 years
                                      │
                                      ▼
                              PyMC BNN (ADVI) → forecasts + uncertainty
```

---

## 6. Code-quality and reproducibility fixes (checklist)

- [x] Split monolithic script into modules (`data_io.py`, `kalman_filter.py`, `dataset.py`, `bnn_model.py`, `plots.py`, `run.py`; naming differs slightly from the original bullet list but same intent).
- [x] Add `requirements.txt` (`pymc`, `pytensor`, `arviz`, `pandas`, `matplotlib`, `lxml` for `read_html`).
- [x] Implement Trade Map load via `read_trade_map_html` (HTML grid); `load_dataframe` writes `data.csv` when needed.
- [x] Add `kalman_filter.py` (single implementation; no duplicate inline block required to run).
- [x] Build `flags` aligned to `X_data` rows; runtime assertion `flags_col.shape[0] == X_base.shape[0]`.
- [x] Fix **plotting**: each `example_countries` entry gets its own figure and inner forecast loop (`plot_country_forecasts`).
- [x] Reconcile `n_hidden` → **16** in `bnn_model.build_model`.
- [x] Monotone capping **optional** via `--monotone` (default off for crisis fidelity).
- [ ] Document unit conversion with an **external numeric check** (still recommended for the written report).
- [ ] Add walk-forward or holdout **last years** evaluation for crisis-relevant claims.

---

## 7. Summary

- The **intended** story is clear: **Kalman innovations** highlight **anomalous years**; **flags** extend the BNN inputs so predictions can **condition** on unusual years; **Bayesian** inference supplies uncertainty.
- **Implemented:** `data.csv` regeneration from the HTML `.xls`, `kalman_filter.py`, **row-aligned** Kalman flags, **16-unit** hidden layers, **non-monotone** default training data, modular **`run.py`** pipeline, and **results** PNGs. Legacy script: `bayesian_legacy_concatenated.py`.
- **Still for the report / optional next sprint:** formal unit validation against an official statistic, and **time-based** holdout evaluation for crisis claims.

This document remains the conceptual spec; the runnable pipeline lives in `bayesian_2025/` as described in the **Implementation status** box above.
