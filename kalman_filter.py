# simple random-walk kalman on each country's export series → binary "weird jump" flags for the bnn

from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_forward(
    volumes: np.ndarray,
    process_variance: float = 0.06,
    measurement_variance: float = 0.15,
    absolute_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # flags[t]=1 if innovation bigger than threshold; x_est/p_est are filter state
    volumes = np.asarray(volumes, dtype=float)
    t_max = len(volumes)
    if t_max == 0:
        return (
            np.array([], dtype=int),
            np.array([]),
            np.array([]),
        )

    first_val = volumes[0] if volumes[0] > 0 else 1e-3
    if absolute_threshold is None:
        absolute_threshold = 0.15 * first_val

    flags = np.zeros(t_max, dtype=int)
    x_est = np.zeros(t_max)
    p_est = np.zeros(t_max)

    x_est[0] = volumes[0]
    p_est[0] = measurement_variance
    flags[0] = 0

    for t in range(1, t_max):
        x_pred = x_est[t - 1]
        p_pred = p_est[t - 1] + process_variance

        z_t = volumes[t]
        residual = z_t - x_pred
        s_var = p_pred + measurement_variance

        if abs(residual) > absolute_threshold:
            flags[t] = 1
        else:
            flags[t] = 0

        k_gain = p_pred / s_var
        x_est[t] = x_pred + k_gain * residual
        p_est[t] = (1.0 - k_gain) * p_pred

    return flags, x_est, p_est


def detect_outliers_kf(
    volumes: np.ndarray,
    process_variance: float = 0.06,
    measurement_variance: float = 0.15,
    absolute_threshold: float | None = None,
) -> np.ndarray:
    # thin wrapper: just the 0/1 flags
    flags, _, _ = kalman_forward(
        volumes,
        process_variance=process_variance,
        measurement_variance=measurement_variance,
        absolute_threshold=absolute_threshold,
    )
    return flags


def flags_matrix_for_countries(
    exports_2d: np.ndarray,
    process_variance: float = 0.06,
    measurement_variance: float = 0.15,
    absolute_threshold: float | None = None,
) -> np.ndarray:
    # one flag row per country; fill gaps before running kf (matches old plotting behaviour)
    n_c, n_y = exports_2d.shape
    out = np.zeros((n_c, n_y), dtype=int)
    for c in range(n_c):
        raw = exports_2d[c, :].astype(float)
        ser = pd.Series(raw)
        filled = (
            ser.interpolate(method="linear", limit_direction="both")
            .bfill()
            .ffill()
            .to_numpy(dtype=float)
        )
        vol_b = filled / 1e9
        out[c, :] = detect_outliers_kf(
            vol_b,
            process_variance=process_variance,
            measurement_variance=measurement_variance,
            absolute_threshold=absolute_threshold,
        )
    return out


def align_flags_to_xy_rows(X: np.ndarray, flags_matrix: np.ndarray) -> np.ndarray:
    # pull flag for (country, year) on each supervised row → column you can concat to X
    cidx = X[:, 0].astype(np.int64)
    yidx = X[:, 1].astype(np.int64)
    if np.any(cidx < 0) or np.any(yidx < 0):
        raise ValueError("Negative country or year index in X.")
    if np.max(cidx) >= flags_matrix.shape[0] or np.max(yidx) >= flags_matrix.shape[1]:
        raise ValueError("X indices exceed flags_matrix shape.")
    return flags_matrix[cidx, yidx].astype(np.float64).reshape(-1, 1)
