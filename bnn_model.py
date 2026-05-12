# pymc bnn with tanh mlp; pymc imported inside build_model so you can set pytensor device first

from __future__ import annotations

import numpy as np


def build_model(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    n_hidden: int = 16,
):
    # X is (N, 3) or (N, 4) if you append kalman flags; Y is next three scaled exports
    import pymc as pm  # pylint: disable=import-outside-toplevel
    import pytensor.tensor as pt

    n_features = X.shape[1]
    n_outputs = Y.shape[1]
    if n_features not in (3, 4):
        raise ValueError(f"Expected X with 3 or 4 columns, got {n_features}.")

    with pm.Model() as neural_network:
        w1 = pm.Normal("w1", mu=0.0, sigma=1.0, shape=(n_features, n_hidden))
        b1 = pm.Normal("b1", mu=0.0, sigma=1.0, shape=(n_hidden,))
        w2 = pm.Normal("w2", mu=0.0, sigma=1.0, shape=(n_hidden, n_hidden))
        b2 = pm.Normal("b2", mu=0.0, sigma=1.0, shape=(n_hidden,))
        w_out = pm.Normal("w_out", mu=0.0, sigma=1.0, shape=(n_hidden, n_outputs))
        b_out = pm.Normal("b_out", mu=0.0, sigma=1.0, shape=(n_outputs,))
        sigma = pm.HalfNormal("sigma", sigma=1.0)

        x_input = pt.constant(np.asarray(X, dtype=np.float64))
        h1 = pm.math.tanh(pt.dot(x_input, w1) + b1)
        h2 = pm.math.tanh(pt.dot(h1, w2) + b2)
        output = pt.dot(h2, w_out) + b_out
        pm.Normal(
            "y_obs",
            mu=output,
            sigma=sigma,
            observed=np.asarray(Y, dtype=np.float64),
        )

    return neural_network
