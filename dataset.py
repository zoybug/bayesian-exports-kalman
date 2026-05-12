# sliding windows over the export panel → supervised rows (optional monotone smoothing)

from __future__ import annotations

import numpy as np


def _monotone_in_place(block: np.ndarray) -> np.ndarray:
    # old notebook forced non-decreasing series — only use if you want that behaviour
    out = block.copy()
    n_c, n_y = out.shape
    for i in range(n_c):
        for j in range(1, n_y):
            if out[i, j] < out[i, j - 1]:
                out[i, j] = out[i, j - 1]
    return out


def build_xy(
    exports_2d: np.ndarray,
    *,
    use_monotone: bool = False,
    scale: float = 1e9,
) -> tuple[np.ndarray, np.ndarray]:
    # X: country id, year index, export at t (scaled); Y: next three years scaled; drops nan rows
    if use_monotone:
        exports_2d = _monotone_in_place(exports_2d)

    n_c, n_y = exports_2d.shape
    rows_x: list[list[float]] = []
    rows_y: list[list[float]] = []

    for i in range(n_c):
        for j in range(n_y - 3):
            v0 = exports_2d[i, j]
            v1 = exports_2d[i, j + 1]
            v2 = exports_2d[i, j + 2]
            v3 = exports_2d[i, j + 3]
            rows_x.append([float(i), float(j), float(v0) / scale])
            rows_y.append([float(v1) / scale, float(v2) / scale, float(v3) / scale])

    x_raw = np.asarray(rows_x, dtype=np.float64)
    y_raw = np.asarray(rows_y, dtype=np.float64)

    mask = np.isfinite(x_raw).all(axis=1) & np.isfinite(y_raw).all(axis=1)
    return x_raw[mask], y_raw[mask]
