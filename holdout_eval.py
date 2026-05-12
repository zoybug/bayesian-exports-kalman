# fit on early years, score recent windows; writes results/holdout_metrics.csv
#   python holdout_eval.py --holdout-last-years 4 --advi-steps 5000

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from bnn_model import build_model
from compute_cfg import apply_compute_device
from data_io import exports_array_and_frame
from dataset import build_xy
from holdout import mae, naive_flat_baseline, posterior_mean_forward, rmse, split_masks
from kalman_filter import align_flags_to_xy_rows, flags_matrix_for_countries
from plots import ensure_results_dir


def _fit_trace(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    advi_steps: int,
    advi_draws: int,
    progressbar: bool,
):
    import pymc as pm

    model = build_model(X, Y, n_hidden=16)
    with model:
        approx = pm.fit(n=advi_steps, method="advi", progressbar=progressbar)
        trace = approx.sample(advi_draws)
    return trace


def main() -> None:
    p = argparse.ArgumentParser(description="Temporal holdout metrics (BNN vs naive)")
    p.add_argument("--holdout-last-years", type=int, default=4, help="Hold out last H target years")
    p.add_argument("--advi-steps", type=int, default=8000)
    p.add_argument("--advi-draws", type=int, default=100)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--monotone", action="store_true")
    p.add_argument("--regenerate-csv", action="store_true")
    p.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="cuda: PyTensor PYTORCH mode + CUDA (see requirements-gpu.txt)",
    )
    args = p.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    progressbar = not args.no_progress
    apply_compute_device(args.device)

    exports_2d, _ = exports_array_and_frame(base, regenerate_csv=args.regenerate_csv)
    num_years = exports_2d.shape[1]
    X_base, Y = build_xy(exports_2d, use_monotone=args.monotone)
    year_idx = X_base[:, 1]
    train_m, test_m = split_masks(year_idx, num_years, args.holdout_last_years)

    X_tr, Y_tr = X_base[train_m], Y[train_m]
    X_te, Y_te = X_base[test_m], Y[test_m]
    if X_tr.shape[0] < 50:
        raise SystemExit("Too few training rows after split; reduce --holdout-last-years.")
    if X_te.shape[0] < 1:
        raise SystemExit("No test rows.")

    naive_te = naive_flat_baseline(X_te)
    results_dir = ensure_results_dir(base)
    rows = []

    # plain 3-input bnn
    print(f"fitting bnn: train {X_tr.shape[0]} rows, test {X_te.shape[0]} …")
    trace_bnn = _fit_trace(X_tr, Y_tr, advi_steps=args.advi_steps, advi_draws=args.advi_draws, progressbar=progressbar)
    pred_bnn = posterior_mean_forward(X_te, trace_bnn)
    rows.append(
        {
            "model": "bnn",
            "holdout_last_years": args.holdout_last_years,
            "n_train": int(X_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "rmse": rmse(pred_bnn, Y_te),
            "mae": mae(pred_bnn, Y_te),
        }
    )
    rows.append(
        {
            "model": "naive_flat",
            "holdout_last_years": args.holdout_last_years,
            "n_train": int(X_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "rmse": rmse(naive_te, Y_te),
            "mae": mae(naive_te, Y_te),
        }
    )

    # same thing but concat kalman flag as 4th input
    flags_m = flags_matrix_for_countries(exports_2d)
    flags_all = align_flags_to_xy_rows(X_base, flags_m)
    X_k = np.concatenate([X_base, flags_all], axis=1)
    Xk_tr, Yk_tr = X_k[train_m], Y[train_m]
    Xk_te = X_k[test_m]
    print(f"fitting bnn+kalman on {Xk_tr.shape[0]} train rows …")
    trace_kf = _fit_trace(Xk_tr, Yk_tr, advi_steps=args.advi_steps, advi_draws=args.advi_draws, progressbar=progressbar)
    pred_kf = posterior_mean_forward(Xk_te, trace_kf)
    rows.append(
        {
            "model": "bnn_kalman",
            "holdout_last_years": args.holdout_last_years,
            "n_train": int(Xk_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "rmse": rmse(pred_kf, Y_te),
            "mae": mae(pred_kf, Y_te),
        }
    )

    out = os.path.join(results_dir, "holdout_metrics.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nholdout metrics (test windows only):")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
