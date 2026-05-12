# matplotlib helpers: actual series vs rolling 3-step forecasts (+ optional kf debug plot)

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kalman_filter import kalman_forward


def plot_country_forecasts(
    exports_2d: np.ndarray,
    pred_dict: dict[tuple[int, int], np.ndarray],
    country_idx: int,
    num_years: int,
    out_path: str,
    *,
    scale: float = 1e9,
) -> None:
    # black line = truth; dashed segments = model's 3-year-ahead from each start year
    actual_series = exports_2d[country_idx, :] / scale
    plt.figure(figsize=(10, 5))
    plt.plot(
        list(range(num_years)),
        actual_series,
        marker="o",
        color="black",
        linewidth=2,
        label=f"Actual (country {country_idx})",
    )
    for j in range(num_years - 3):
        if (country_idx, j) not in pred_dict:
            continue
        p0 = actual_series[j]
        p1, p2, p3 = pred_dict[(country_idx, j)]
        xs = [j, j + 1, j + 2, j + 3]
        ys = [p0, p1, p2, p3]
        plt.plot(
            xs,
            ys,
            linestyle="--",
            linewidth=1,
            alpha=0.6,
            label="_nolegend_",
            color=f"C{j % 10}",
        )
    plt.title(f"Country {country_idx}: actual vs predicted next-3-year trajectories")
    plt.xlabel("Year index (0 = 2005, 1 = 2006, …)")
    plt.ylabel("Exports (billions, raw/1e9)")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_country_kalman(
    country_idx: int,
    exports_2d: np.ndarray,
    out_path: str,
    *,
    process_variance: float = 0.06,
    measurement_variance: float = 0.15,
    scale: float = 1e9,
) -> None:
    # quick sanity plot: raw exports vs kf smooth + threshold band + flagged points
    raw_series = exports_2d[country_idx, :].astype(float)
    ser = pd.Series(raw_series)
    filled = (
        ser.interpolate(method="linear", limit_direction="both")
        .bfill()
        .ffill()
        .to_numpy(dtype=float)
    )
    volumes_bil = filled / scale
    absolute_threshold = 0.15 * max(volumes_bil[0], 1e-3)

    flags, x_est, _ = kalman_forward(
        volumes_bil,
        process_variance=process_variance,
        measurement_variance=measurement_variance,
        absolute_threshold=absolute_threshold,
    )
    t_max = len(volumes_bil)
    years = list(range(t_max))
    band_low = x_est - absolute_threshold
    band_high = x_est + absolute_threshold

    plt.figure(figsize=(12, 6))
    plt.plot(years, volumes_bil, label="Observed exports (billions)", marker="o")
    plt.plot(years, x_est, label="Kalman filter estimate", linestyle="--")
    plt.fill_between(
        years,
        band_low,
        band_high,
        color="gray",
        alpha=0.3,
        label="± threshold band",
    )
    anomalous_years = np.where(flags == 1)[0]
    plt.scatter(
        anomalous_years,
        volumes_bil[anomalous_years],
        color="red",
        s=100,
        label="Flagged anomaly",
    )
    plt.title(f"Country {country_idx}: exports with KF anomaly detection")
    plt.xlabel("Year index (0 = 2005, …)")
    plt.ylabel("Export value (billions)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def ensure_results_dir(base_dir: str) -> str:
    # png/csv land here
    path = os.path.join(base_dir, "results")
    os.makedirs(path, exist_ok=True)
    return path
