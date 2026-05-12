# train small bnns on trade map export windows (3 or 4 inputs if you tack on kalman flags)
#   python run.py --mode both --advi-steps 5000
#   python run.py --export-only

from __future__ import annotations

import argparse
import os

import numpy as np

from bnn_model import build_model
from compute_cfg import apply_compute_device
from data_io import exports_array_and_frame
from dataset import build_xy
from kalman_filter import align_flags_to_xy_rows, flags_matrix_for_countries
from plots import ensure_results_dir, plot_country_forecasts, plot_country_kalman


def _pred_dict_from_mean(y_mean: np.ndarray, x_data: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    out: dict[tuple[int, int], np.ndarray] = {}
    for row_idx in range(x_data.shape[0]):
        cidx = int(x_data[row_idx, 0])
        yidx = int(x_data[row_idx, 1])
        out[(cidx, yidx)] = y_mean[row_idx]
    return out


def train_and_predict(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    advi_steps: int,
    advi_draws: int = 100,
    progressbar: bool = True,
) -> np.ndarray:
    import pymc as pm  # import here so apply_compute_device can run first

    model = build_model(X, Y, n_hidden=16)
    with model:
        approx = pm.fit(
            n=advi_steps,
            method="advi",
            progressbar=progressbar,
        )
        trace = approx.sample(advi_draws)
    with model:
        ppc = pm.sample_posterior_predictive(trace, progressbar=progressbar)
    y_pp = ppc.posterior_predictive["y_obs"]
    vals = y_pp.values
    # usually (chain, draw, N, 3); older pymc sometimes drops a dim
    if vals.ndim == 4:
        return vals.mean(axis=(0, 1))
    if vals.ndim == 3:
        return vals.mean(axis=0)
    raise RuntimeError(f"Unexpected posterior predictive shape: {vals.shape}")


def run_mode(
    name: str,
    X: np.ndarray,
    Y: np.ndarray,
    exports_2d: np.ndarray,
    num_years: int,
    results_dir: str,
    *,
    advi_steps: int,
    example_countries: list[int],
    progressbar: bool,
) -> None:
    print(f"\n[train] {name}  X shape {X.shape}")
    y_mean = train_and_predict(X, Y, advi_steps=advi_steps, progressbar=progressbar)
    pred_dict = _pred_dict_from_mean(y_mean, X[:, :3])  # country + year index live in first two cols

    for cidx in example_countries:
        if cidx >= exports_2d.shape[0]:
            continue
        out_png = os.path.join(results_dir, f"composite_{name}_country_{cidx}.png")
        plot_country_forecasts(exports_2d, pred_dict, cidx, num_years, out_png)
        print(f"Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BNN export forecasting (PyMC ADVI)")
    parser.add_argument(
        "--mode",
        choices=("bnn", "bnn_kalman", "both"),
        default="both",
        help="Which model(s) to train",
    )
    parser.add_argument(
        "--advi-steps",
        type=int,
        default=8000,
        help="ADVI iterations (use 50000+ for publication quality)",
    )
    parser.add_argument(
        "--regenerate-csv",
        action="store_true",
        help="Rebuild data.csv from the HTML .xls even if CSV exists",
    )
    parser.add_argument(
        "--monotone",
        action="store_true",
        help="Use legacy monotone capping on exports (not recommended for crises)",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only write data.csv from Trade Map HTML and exit",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars",
    )
    parser.add_argument(
        "--kf-country",
        type=int,
        default=13,
        help="Country index for optional Kalman diagnostic PNG",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="cuda: PyTensor PYTORCH mode + CUDA torch (needs CUDA PyTorch wheel; experimental)",
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    progressbar = not args.no_progress

    if args.export_only:
        from data_io import load_dataframe

        load_dataframe(base_dir, regenerate_csv=True)
        print("wrote data.csv, exiting.")
        return

    apply_compute_device(args.device)

    exports_2d, _df_c = exports_array_and_frame(
        base_dir, regenerate_csv=args.regenerate_csv
    )
    num_years = exports_2d.shape[1]
    X_base, Y = build_xy(exports_2d, use_monotone=args.monotone)

    results_dir = ensure_results_dir(base_dir)
    example_countries = [0, 1, 2]

    flags_m = flags_matrix_for_countries(exports_2d)
    flags_col = align_flags_to_xy_rows(X_base, flags_m)
    assert flags_col.shape[0] == X_base.shape[0], "Flag alignment mismatch"

    kf_plot = os.path.join(results_dir, f"country_{args.kf_country}_exports_kf.png")
    plot_country_kalman(args.kf_country, exports_2d, kf_plot)
    print(f"Saved {kf_plot}")

    if args.mode in ("bnn", "both"):
        run_mode(
            "bnn",
            X_base,
            Y,
            exports_2d,
            num_years,
            results_dir,
            advi_steps=args.advi_steps,
            example_countries=example_countries,
            progressbar=progressbar,
        )

    if args.mode in ("bnn_kalman", "both"):
        X_kf = np.concatenate([X_base, flags_col], axis=1)
        run_mode(
            "bnn_kalman",
            X_kf,
            Y,
            exports_2d,
            num_years,
            results_dir,
            advi_steps=args.advi_steps,
            example_countries=example_countries,
            progressbar=progressbar,
        )

    print(f"\nall done — outputs in {results_dir}")


if __name__ == "__main__":
    main()
