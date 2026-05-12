# train/test split in "year index" space + numpy forward pass through posterior weights (no pymc dependency)

from __future__ import annotations

import numpy as np


def split_masks(
    year_idx: np.ndarray,
    num_years: int,
    holdout_last_years: int,
) -> tuple[np.ndarray, np.ndarray]:
    # train rows end before the holdout block; test rows are the ones whose 3-step target touches holdout years
    if holdout_last_years < 1:
        raise ValueError("holdout_last_years must be >= 1")
    t_last = num_years - 1
    j_test_min = t_last - holdout_last_years - 2  # = num_years - holdout_last_years - 3
    j_train_max = j_test_min - 1
    j_test_max = num_years - 4  # last valid start index for a 3-step horizon

    if j_train_max < 0:
        raise ValueError(
            f"holdout_last_years={holdout_last_years} too large for num_years={num_years}"
        )
    if j_test_min > j_test_max:
        raise ValueError("No test windows; reduce holdout_last_years.")

    j = year_idx.astype(np.int64)
    train_m = j <= j_train_max
    test_m = (j >= j_test_min) & (j <= j_test_max)
    return train_m, test_m


def naive_flat_baseline(X_base: np.ndarray) -> np.ndarray:
    # dumb baseline: repeat current-year export for each horizon
    v = X_base[:, 2:3]
    return np.repeat(v, 3, axis=1)


def _stack_posterior_draws(xr_values: np.ndarray) -> np.ndarray:
    # flatten chain x draw into one big stack of weight tensors
    if xr_values.ndim < 2:
        raise ValueError("expected at least chain, draw dims")
    c, d = xr_values.shape[0], xr_values.shape[1]
    rest = xr_values.shape[2:]
    return xr_values.reshape(c * d, *rest)


def posterior_mean_forward(X: np.ndarray, idata) -> np.ndarray:
    # average tanh-mlp outputs over posterior draws (means only, no obs noise)
    post = idata.posterior
    w1 = _stack_posterior_draws(np.asarray(post["w1"].values))
    b1 = _stack_posterior_draws(np.asarray(post["b1"].values))
    w2 = _stack_posterior_draws(np.asarray(post["w2"].values))
    b2 = _stack_posterior_draws(np.asarray(post["b2"].values))
    wo = _stack_posterior_draws(np.asarray(post["w_out"].values))
    bo = _stack_posterior_draws(np.asarray(post["b_out"].values))

    s = w1.shape[0]
    acc = np.zeros((s, X.shape[0], wo.shape[-1]), dtype=np.float64)
    for i in range(s):
        h1 = np.tanh(X @ w1[i] + b1[i])
        h2 = np.tanh(h1 @ w2[i] + b2[i])
        acc[i] = h2 @ wo[i] + bo[i]
    return acc.mean(axis=0)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))
