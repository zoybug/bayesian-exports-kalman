# legacy single-file bnn (no kalman) — kept so you can diff against the refactored split
import pandas as pd
import numpy as np
import os
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt

# ---
# (1) Load CSV and Build exports_2d_array
# ---

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "data.csv")

# Read CSV, skipping any top‐row title. Adjust skiprows/encoding if needed.

df = pd.read_csv(INPUT_CSV, encoding="latin1", skiprows=1)

# Filter out any “World” row so only individual countries remain

df_countries = df[df["Exporters"] != "World"].copy()

# Define which columns correspond to yearly export values

years = list(range(2005, 2025))
year_columns = [f"Exported value in {yr}" for yr in years]

# Build a NumPy array of shape (num_countries, num_years)
# (this will contain np.nan for any missing entries in the CSV)

exports_2d_array = df_countries[year_columns].to_numpy().astype(float)
num_countries, num_years = exports_2d_array.shape
if num_years < 4:
    raise ValueError("Need at least 4 years per country to predict next 3 years.")
# ---
# (2) Build X_data and Y_data directly from exports_2d_array
# ---
# For each country i and each year j up to (num_years - 4):
#   X_row = [ i, j, exports_2d_array[i, j] / 1e9 ]
#   Y_row = [ exports_2d_array[i, j+1] / 1e9,
#             exports_2d_array[i, j+2] / 1e9,
#             exports_2d_array[i, j+3] / 1e9 ]


rows_X = []
rows_Y = []
for i in range(num_countries):
    for j in range(num_years - 3):
        val_ij = exports_2d_array[i, j]
        val_j1 = exports_2d_array[i, j + 1]
        val_j2 = exports_2d_array[i, j + 2]
        val_j3 = exports_2d_array[i, j + 3]
        # Convert to “billions” by dividing by 1e9

        rows_X.append([i, j, val_ij / 1e9])
        rows_Y.append([val_j1 / 1e9, val_j2 / 1e9, val_j3 / 1e9])
X_raw = np.array(rows_X, dtype=float)  # shape = (N_total, 3)
Y_raw = np.array(rows_Y, dtype=float)  # shape = (N_total, 3)

print(f"Raw X_data shape (before dropping NaNs): {X_raw.shape}")
print(f"Raw Y_data shape (before dropping NaNs): {Y_raw.shape}")

# ---
# (3) Drop any row with NaN in inputs or targets
# ---

mask_inputs_finite = np.isfinite(X_raw).all(axis=1)
mask_targets_finite = np.isfinite(Y_raw).all(axis=1)
mask_all = mask_inputs_finite & mask_targets_finite

num_dropped = X_raw.shape[0] - mask_all.sum()
X_raw = X_raw[mask_all]
Y_raw = Y_raw[mask_all]

print(f"Dropped {num_dropped} rows containing NaNs.")
print(f"Filtered X_data shape: {X_raw.shape}, Filtered Y_data shape: {Y_raw.shape}")

if X_raw.shape[0] == 0:
    raise RuntimeError("All data was NaN! Check your CSV for missing entries.")
# ---
# (4) (No further normalization on country/year—only inputs 3 and Y are in billions)
# ---
# After step (2), X_raw already has:
#   X_raw[:, 0] = country_idx  (0..num_countries-1)
#   X_raw[:, 1] = year_idx     (0..num_years-1)
#   X_raw[:, 2] = export_value_in_billions

# We only need to set X_data = X_raw, Y_data = Y_raw

X_data = X_raw.copy()  # shape = (N_filtered, 3)
Y_data = Y_raw.copy()  # shape = (N_filtered, 3)

# For logging:

print("Example of X_data (first 5 rows):")
print(X_data[:5])
print("Example of Y_data (first 5 rows):")
print(Y_data[:5])
print("— Note: inputs[2] and targets are already in billions.")

# ---
# (5) Build the Bayesian Neural Network
# ---


def build_model(X: np.ndarray, Y: np.ndarray) -> pm.Model:
    """
    BNN: inputs = 3 dims [country_idx, year_idx, export_in_billions]
         outputs = 3 dims [next1_in_billions, next2_in_billions, next3_in_billions]
         hidden layers = 3 × 16 neurons (tanh)
    """
    n_features = X.shape[1]  # =3
    n_hidden = 4
    n_outputs = Y.shape[1]  # =3

    with pm.Model() as neural_network:
        # Layer 1: 3 → 16

        w1 = pm.Normal("w1", mu=0, sigma=1, shape=(n_features, n_hidden))
        b1 = pm.Normal("b1", mu=0, sigma=1, shape=(n_hidden,))

        # Layer 2: 16 → 16

        w2 = pm.Normal("w2", mu=0, sigma=1, shape=(n_hidden, n_hidden))
        b2 = pm.Normal("b2", mu=0, sigma=1, shape=(n_hidden,))

        # Output: 16 → 3

        w4 = pm.Normal("w4", mu=0, sigma=1, shape=(n_hidden, n_outputs))
        b4 = pm.Normal("b4", mu=0, sigma=1, shape=(n_outputs,))

        # Shared noise scale for all three outputs (in billions)

        sigma = pm.HalfNormal("sigma", sigma=1.0)

        x_input = pt.constant(X)  # (N_filtered, 3)
        h1 = pm.math.tanh(pt.dot(x_input, w1) + b1)  # (N_filtered, 16)
        h2 = pm.math.tanh(pt.dot(h1, w2) + b2)  # (N_filtered, 16)
        output = pt.dot(h2, w4) + b4  # (N_filtered, 3)

        pm.Normal("y_obs", mu=output, sigma=sigma, observed=Y, shape=Y.shape)
    return neural_network


# ---
# (6) Main: Build, Train, and Evaluate
# ---


def main():
    model = build_model(X_data, Y_data)

    # (6.1) Variational Inference (ADVI)

    with model:
        print("Running ADVI for 5000 steps (exports in billions)…")
        approx = pm.fit(n=400000, method="advi", progressbar=True)
        trace = approx.sample(100)
    # (6.2) Posterior Predictive

    with model:
        ppc = pm.sample_posterior_predictive(trace, progressbar=True)
    # ppc["y_obs"].shape = (chains, draws, N_filtered, 3)

    y_pred_post = ppc.posterior_predictive["y_obs"].values
    y_pred_mean = y_pred_post.mean(axis=(0, 1))  # (N_filtered, 3) in billions

    # ---
    # (6.2.5) Print Some Example Predictions
    # ---

    print("\nExample predictions (first 10 rows):")
    for idx in range(min(10, X_data.shape[0])):
        country_i = int(X_data[idx, 0])
        year_j = int(X_data[idx, 1])
        curr_exp = X_data[idx, 2]  # already in billions
        true_next = Y_data[idx]  # shape (3,)
        pred_next = y_pred_mean[idx]  # shape (3,)

        print(
            f"Row {idx:>2}: Country={country_i:>2}, Year={year_j:>2}, "
            f"CurrExp={curr_exp:>7.3f} B → "
            f"TrueNext=[{true_next[0]:>7.3f}, {true_next[1]:>7.3f}, {true_next[2]:>7.3f}] B, "
            f"PredNext=[{pred_next[0]:>7.3f}, {pred_next[1]:>7.3f}, {pred_next[2]:>7.3f}] B"
        )
    pred_dict = {}
    for row_idx in range(X_data.shape[0]):
        cidx = int(X_data[row_idx, 0])  # country index
        yidx = int(X_data[row_idx, 1])  # year index
        pred_next_3 = y_pred_mean[row_idx]  # length‐3 array in billions
        pred_dict[(cidx, yidx)] = pred_next_3
    # Choose which country‐indices to plot

    example_countries = [0, 1, 2]

    for cidx in example_countries:
        # 1) Build the “actual” time series for this country in billions

        actual_series = exports_2d_array[cidx, :] / 1e9  # length = num_years

        plt.figure(figsize=(10, 5))
        plt.plot(
            list(range(num_years)),
            actual_series,
            marker="o",
            color="black",
            linewidth=2,
            label=f"Actual (country {cidx})",
        )
    # 2) For each valid starting year j (0 .. num_years-4), overlay the predicted 3‐year forecast

    for j in range(num_years - 3):
        if (cidx, j) not in pred_dict:
            continue
        # Starting point: (j, actual_series[j])

        p0 = actual_series[j]
        p1, p2, p3 = pred_dict[(cidx, j)]  # predicted exports at j+1,j+2,j+3

        xs = [j, j + 1, j + 2, j + 3]
        ys = [p0, p1, p2, p3]

        # Use a lighter color and dashed line to show it “diverges” from actual

        plt.plot(
            xs,
            ys,
            linestyle="--",
            linewidth=1,
            alpha=0.6,
            label="_nolegend_",
            color=f"C{j % 10}",  # vary color by start‐year modulo 10
        )
    plt.title(f"Country {cidx}: Actual vs. Predicted Next‐3‐Year Trajectories")
    plt.xlabel("Year index (0 → 2005, 1 → 2006, …)")
    plt.ylabel("Exports (billion USD)")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "composite1.png"))
    plt.show()


if __name__ == "__main__":
    main()

##bayesian neural network with Kalman Filter code is this:
import pandas as pd
import numpy as np
import os
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
import kalman_filter as kf

# ---
# (1) Load CSV and Build exports_2d_array
# ---

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "data.csv")

# Read CSV, skipping any top‐row title. Adjust skiprows/encoding if needed.

df = pd.read_csv(INPUT_CSV, encoding="latin1", skiprows=1)

# Filter out any “World” row so only individual countries remain

df_countries = df[df["Exporters"] != "World"].copy()

# Define which columns correspond to yearly export values

years = list(range(2005, 2025))
year_columns = [f"Exported value in {yr}" for yr in years]

# Build a NumPy array of shape (num_countries, num_years)
# (this will contain np.nan for any missing entries in the CSV)

exports_2d_array = df_countries[year_columns].to_numpy().astype(float)
num_countries, num_years = exports_2d_array.shape
if num_years < 4:
    raise ValueError("Need at least 4 years per country to predict next 3 years.")
# ---
# (2) Build X_data and Y_data directly from exports_2d_array
# ---
# For each country i and each year j up to (num_years - 4):
#   X_row = [ i, j, exports_2d_array[i, j] / 1e9 ]
#   Y_row = [ exports_2d_array[i, j+1] / 1e9,
#             exports_2d_array[i, j+2] / 1e9,
#             exports_2d_array[i, j+3] / 1e9 ]

# Create a monotonically non-decreasing copy of exports_2d_array per country

exports_monotone_array = exports_2d_array.copy()

for i in range(num_countries):
    for j in range(1, num_years):
        if exports_monotone_array[i, j] < exports_monotone_array[i, j - 1]:
            exports_monotone_array[i, j] = exports_monotone_array[i, j - 1]
rows_X = []
rows_Y = []
for i in range(num_countries):
    for j in range(num_years - 3):
        val_ij = exports_monotone_array[i, j]
        val_j1 = exports_monotone_array[i, j + 1]
        val_j2 = exports_monotone_array[i, j + 2]
        val_j3 = exports_monotone_array[i, j + 3]
        # Convert to “billions” by dividing by 1e9

        rows_X.append([i, j, val_ij / 1e9])
        rows_Y.append([val_j1 / 1e9, val_j2 / 1e9, val_j3 / 1e9])
X_raw = np.array(rows_X, dtype=float)  # shape = (N_total, 3)
Y_raw = np.array(rows_Y, dtype=float)  # shape = (N_total, 3)

print(f"Raw X_data shape (before dropping NaNs): {X_raw.shape}")
print(f"Raw Y_data shape (before dropping NaNs): {Y_raw.shape}")

# ---
# (3) Drop any row with NaN in inputs or targets
# ---

mask_inputs_finite = np.isfinite(X_raw).all(axis=1)
mask_targets_finite = np.isfinite(Y_raw).all(axis=1)
mask_all = mask_inputs_finite & mask_targets_finite

num_dropped = X_raw.shape[0] - mask_all.sum()
X_raw = X_raw[mask_all]
Y_raw = Y_raw[mask_all]

print(f"Dropped {num_dropped} rows containing NaNs.")
print(f"Filtered X_data shape: {X_raw.shape}, Filtered Y_data shape: {Y_raw.shape}")

if X_raw.shape[0] == 0:
    raise RuntimeError("All data was NaN! Check your CSV for missing entries.")
# ---
# (4) (No further normalization on country/year—only inputs 3 and Y are in billions)
# ---
# After step (2), X_raw already has:
#   X_raw[:, 0] = country_idx  (0..num_countries-1)
#   X_raw[:, 1] = year_idx     (0..num_years-1)
#   X_raw[:, 2] = export_value_in_billions

# We only need to set X_data = X_raw, Y_data = Y_raw

X_data = X_raw.copy()  # shape = (N_filtered, 3)
Y_data = Y_raw.copy()  # shape = (N_filtered, 3)

# For logging:

print("Example of X_data (first 5 rows):")
print(X_data[:5])
print("Example of Y_data (first 5 rows):")
print(Y_data[:5])
print("— Note: inputs[2] and targets are already in billions.")

# Suppose exports_2d_array is loaded (shape = num_countries x num_years)

num_countries, num_years = exports_2d_array.shape

flags_matrix = np.zeros((num_countries, num_years), dtype=int)

for cidx in range(num_countries):
    # Extract and scale series to billions

    volume_series = exports_2d_array[cidx, :] / 1e9

    # Call detector with default None to use dynamic tuning based on first value

    flags = kf.detect_outliers_kf(
        volume_series,
        process_variance=0.06,
        measurement_variance=0.15,
        absolute_threshold=None,
    )

    flags_matrix[cidx, :] = flags
# ---
# (5) Build the Bayesian Neural Network
# ---


def build_model(X: np.ndarray, add: np.ndarray, Y: np.ndarray) -> pm.Model:
    """
    BNN: inputs = 3 dims [country_idx, year_idx, export_in_billions]
         outputs = 3 dims [next1_in_billions, next2_in_billions, next3_in_billions]
         hidden layers = 3 × 16 neurons (tanh)
    """
    n_features = X.shape[1] + 1  # =4
    n_hidden = 4
    n_outputs = Y.shape[1]  # =3

    with pm.Model() as neural_network:
        # Layer 1: 3 → 16

        w1 = pm.Normal("w1", mu=0, sigma=1, shape=(n_features, n_hidden))
        b1 = pm.Normal("b1", mu=0, sigma=1, shape=(n_hidden,))

        # Layer 2: 16 → 16

        w2 = pm.Normal("w2", mu=0, sigma=1, shape=(n_hidden, n_hidden))
        b2 = pm.Normal("b2", mu=0, sigma=1, shape=(n_hidden,))

        # Output: 16 → 3

        w4 = pm.Normal("w4", mu=0, sigma=1, shape=(n_hidden, n_outputs))
        b4 = pm.Normal("b4", mu=0, sigma=1, shape=(n_outputs,))

        # Shared noise scale for all three outputs (in billions)

        sigma = pm.HalfNormal("sigma", sigma=1.0)

        x_input = pt.constant(np.concatenate([X, add], axis=1))
        # (N_filtered, 3)

        h1 = pm.math.tanh(pt.dot(x_input, w1) + b1)  # (N_filtered, 16)
        h2 = pm.math.tanh(pt.dot(h1, w2) + b2)  # (N_filtered, 16)
        output = pt.dot(h2, w4) + b4  # (N_filtered, 3)

        pm.Normal("y_obs", mu=output, sigma=sigma, observed=Y, shape=Y.shape)
    return neural_network


# ---
# (6) Main: Build, Train, and Evaluate
# ---


def main():
    model = build_model(X_data, flags, Y_data)

    # (6.1) Variational Inference (ADVI)

    with model:
        print("Running ADVI for 5000 steps (exports in billions)…")
        approx = pm.fit(n=400000, method="advi", progressbar=True)
        trace = approx.sample(100)
    # (6.2) Posterior Predictive

    with model:
        ppc = pm.sample_posterior_predictive(trace, progressbar=True)
    # ppc["y_obs"].shape = (chains, draws, N_filtered, 3)

    y_pred_post = ppc.posterior_predictive["y_obs"].values
    y_pred_mean = y_pred_post.mean(axis=(0, 1))  # (N_filtered, 3) in billions

    # ---
    # (6.2.5) Print Some Example Predictions
    # ---

    print("\nExample predictions (first 10 rows):")
    for idx in range(min(10, X_data.shape[0])):
        country_i = int(X_data[idx, 0])
        year_j = int(X_data[idx, 1])
        curr_exp = X_data[idx, 2]  # already in billions
        true_next = Y_data[idx]  # shape (3,)
        pred_next = y_pred_mean[idx]  # shape (3,)

        print(
            f"Row {idx:>2}: Country={country_i:>2}, Year={year_j:>2}, "
            f"CurrExp={curr_exp:>7.3f} B → "
            f"TrueNext=[{true_next[0]:>7.3f}, {true_next[1]:>7.3f}, {true_next[2]:>7.3f}] B, "
            f"PredNext=[{pred_next[0]:>7.3f}, {pred_next[1]:>7.3f}, {pred_next[2]:>7.3f}] B"
        )
    pred_dict = {}
    for row_idx in range(X_data.shape[0]):
        cidx = int(X_data[row_idx, 0])  # country index
        yidx = int(X_data[row_idx, 1])  # year index
        pred_next_3 = y_pred_mean[row_idx]  # length‐3 array in billions
        pred_dict[(cidx, yidx)] = pred_next_3
    # Choose which country‐indices to plot

    example_countries = [0, 1, 2]

    for cidx in example_countries:
        # 1) Build the “actual” time series for this country in billions

        actual_series = exports_2d_array[cidx, :] / 1e9  # length = num_years

        plt.figure(figsize=(10, 5))
        plt.plot(
            list(range(num_years)),
            actual_series,
            marker="o",
            color="black",
            linewidth=2,
            label=f"Actual (country {cidx})",
        )
    # 2) For each valid starting year j (0 .. num_years-4), overlay the predicted 3‐year forecast

    for j in range(num_years - 3):
        if (cidx, j) not in pred_dict:
            continue
        # Starting point: (j, actual_series[j])

        p0 = actual_series[j]
        p1, p2, p3 = pred_dict[(cidx, j)]  # predicted exports at j+1,j+2,j+3

        xs = [j, j + 1, j + 2, j + 3]
        ys = [p0, p1, p2, p3]

        # Use a lighter color and dashed line to show it “diverges” from actual

        plt.plot(
            xs,
            ys,
            linestyle="--",
            linewidth=1,
            alpha=0.6,
            label="_nolegend_",
            color=f"C{j % 10}",  # vary color by start‐year modulo 10
        )
    plt.title(f"Country {cidx}: Actual vs. Predicted Next‐3‐Year Trajectories")
    plt.xlabel("Year index (0 → 2005, 1 → 2006, …)")
    plt.ylabel("Exports (billion USD)")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "composite.png"))
    plt.show()


if __name__ == "__main__":
    main()

##kalman header code is as follows:
import pandas as pd
import numpy as np
import os
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt

# ---
# (1) Load CSV and Build exports_2d_array
# ---

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "data.csv")

# Read CSV, skipping any top‐row title. Adjust skiprows/encoding if needed.

df = pd.read_csv(INPUT_CSV, encoding="latin1", skiprows=1)

# Filter out any “World” row so only individual countries remain

df_countries = df[df["Exporters"] != "World"].copy()

# Define which columns correspond to yearly export values

years = list(range(2005, 2025))
year_columns = [f"Exported value in {yr}" for yr in years]

# Build a NumPy array of shape (num_countries, num_years)
# (this will contain np.nan for any missing entries in the CSV)

exports_2d_array = df_countries[year_columns].to_numpy().astype(float)
num_countries, num_years = exports_2d_array.shape
if num_years < 4:
    raise ValueError("Need at least 4 years per country to predict next 3 years.")
# ---
# (2) Build X_data and Y_data directly from exports_2d_array
# ---
# For each country i and each year j up to (num_years - 4):
#   X_row = [ i, j, exports_2d_array[i, j] / 1e9 ]
#   Y_row = [ exports_2d_array[i, j+1] / 1e9,
#             exports_2d_array[i, j+2] / 1e9,
#             exports_2d_array[i, j+3] / 1e9 ]


rows_X = []
rows_Y = []
for i in range(num_countries):
    for j in range(num_years - 3):
        val_ij = exports_2d_array[i, j]
        val_j1 = exports_2d_array[i, j + 1]
        val_j2 = exports_2d_array[i, j + 2]
        val_j3 = exports_2d_array[i, j + 3]
        # Convert to “billions” by dividing by 1e9

        rows_X.append([i, j, val_ij / 1e9])
        rows_Y.append([val_j1 / 1e9, val_j2 / 1e9, val_j3 / 1e9])
X_raw = np.array(rows_X, dtype=float)  # shape = (N_total, 3)
Y_raw = np.array(rows_Y, dtype=float)  # shape = (N_total, 3)

print(f"Raw X_data shape (before dropping NaNs): {X_raw.shape}")
print(f"Raw Y_data shape (before dropping NaNs): {Y_raw.shape}")

# ---
# (3) Drop any row with NaN in inputs or targets
# ---

mask_inputs_finite = np.isfinite(X_raw).all(axis=1)
mask_targets_finite = np.isfinite(Y_raw).all(axis=1)
mask_all = mask_inputs_finite & mask_targets_finite

num_dropped = X_raw.shape[0] - mask_all.sum()
X_raw = X_raw[mask_all]
Y_raw = Y_raw[mask_all]

print(f"Dropped {num_dropped} rows containing NaNs.")
print(f"Filtered X_data shape: {X_raw.shape}, Filtered Y_data shape: {Y_raw.shape}")

if X_raw.shape[0] == 0:
    raise RuntimeError("All data was NaN! Check your CSV for missing entries.")
# ---
# (4) (No further normalization on country/year—only inputs 3 and Y are in billions)
# ---
# After step (2), X_raw already has:
#   X_raw[:, 0] = country_idx  (0..num_countries-1)
#   X_raw[:, 1] = year_idx     (0..num_years-1)
#   X_raw[:, 2] = export_value_in_billions

# We only need to set X_data = X_raw, Y_data = Y_raw

X_data = X_raw.copy()  # shape = (N_filtered, 3)
Y_data = Y_raw.copy()  # shape = (N_filtered, 3)


# -----------
# Example: Call detect_outliers_kf on exports_2d_array
# -----------


def detect_outliers_kf(
    volumes, process_variance=0.06, measurement_variance=0.15, absolute_threshold=None
):
    volumes = np.asarray(volumes, dtype=float)
    T = len(volumes)
    if T == 0:
        return np.array([], dtype=int)
    # Dynamically set variances and absolute_threshold if not provided:

    first_val = volumes[0] if volumes[0] > 0 else 1e-3

    if absolute_threshold is None:
        absolute_threshold = 0.15 * first_val
    flags = np.zeros(T, dtype=int)
    x_est = np.zeros(T)
    P_est = np.zeros(T)

    x_est[0] = volumes[0]
    P_est[0] = measurement_variance
    flags[0] = 0  # convention: first point not flagged

    for t in range(1, T):
        # Predict

        x_pred = x_est[t - 1]
        P_pred = P_est[t - 1] + process_variance

        # Innovation

        z_t = volumes[t]
        residual = z_t - x_pred
        S = P_pred + measurement_variance

        # Check using absolute threshold (instead of sigma multiplier)

        if abs(residual) > absolute_threshold:
            flags[t] = 1
        else:
            flags[t] = 0
        # Update

        K = P_pred / S
        x_est[t] = x_pred + K * residual
        P_est[t] = (1 - K) * P_pred
    return flags


# Suppose exports_2d_array is loaded (shape = num_countries x num_years)

num_countries, num_years = exports_2d_array.shape

flags_matrix = np.zeros((num_countries, num_years), dtype=int)

for cidx in range(num_countries):
    # Extract and scale series to billions

    volume_series = exports_2d_array[cidx, :] / 1e9

    # Call detector with default None to use dynamic tuning based on first value

    flags = detect_outliers_kf(
        volume_series,
        process_variance=0.06,
        measurement_variance=0.15,
        absolute_threshold=None,
    )

    flags_matrix[cidx, :] = flags
print("Country 13 flags:", flags_matrix[13])
anomalous_years_country13 = np.nonzero(flags_matrix[13])[0]
print("Country 13 anomalous years:", anomalous_years_country13)


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Assume exports_2d_array, flags_matrix, and detect_outliers_kf are defined and used as in previous code


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_country_exports_with_kf(
    country_idx, exports_2d_array, process_variance=0.06, measurement_variance=0.15
):
    raw_series = exports_2d_array[country_idx, :]

    # Interpolate/fill missing data

    ser = pd.Series(raw_series)
    ser_interp = ser.interpolate(method="linear", limit_direction="both")
    filled = ser_interp.fillna(method="bfill").fillna(method="ffill").to_numpy()

    # Scale to billions

    volumes_bil = filled / 1e9

    # Threshold as absolute 10% of first export value (in billions)

    absolute_threshold = 0.15 * volumes_bil[0]

    print(
        f"Country {country_idx}: Using absolute threshold = {absolute_threshold:.4f} (10% of first export)"
    )
    print(
        f"Process variance={process_variance:.4f}, Measurement variance={measurement_variance:.4f}"
    )

    # Kalman Filter arrays

    T = len(volumes_bil)
    x_est = np.zeros(T)
    P_est = np.zeros(T)

    x_est[0] = volumes_bil[0]
    P_est[0] = measurement_variance

    flags = np.zeros(T, dtype=int)

    for t in range(1, T):
        # Predict

        x_pred = x_est[t - 1]
        P_pred = P_est[t - 1] + process_variance

        # Observe

        z_t = volumes_bil[t]
        residual = z_t - x_pred

        # Instead of threshold * std dev, use absolute threshold for anomaly detection:

        if abs(residual) > absolute_threshold:
            flags[t] = 1
        else:
            flags[t] = 0
        # Update

        S = P_pred + measurement_variance
        K = P_pred / S
        x_est[t] = x_pred + K * residual
        P_est[t] = (1 - K) * P_pred
    # Plotting

    years = list(range(T))
    band_low = x_est - absolute_threshold
    band_high = x_est + absolute_threshold

    plt.figure(figsize=(12, 6))
    plt.plot(years, volumes_bil, label="Observed exports (billions)", marker="o")
    plt.plot(years, x_est, label="Kalman filter estimate", linestyle="--")
    plt.fill_between(
        years, band_low, band_high, color="gray", alpha=0.3, label=f"±10% absolute band"
    )

    anomalous_years = np.where(flags == 1)[0]
    plt.scatter(
        anomalous_years,
        volumes_bil[anomalous_years],
        color="red",
        s=100,
        label="Flagged anomaly",
    )

    plt.title(
        f"Exports for Country {country_idx} with KF Anomaly Detection (Absolute Threshold)"
    )
    plt.xlabel("Year index (e.g. 0=2005, 1=2006, ...)")
    plt.ylabel("Export value (billions)")
    plt.legend()
    plt.grid(True)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(
        os.path.join(BASE_DIR, f"country_{country_idx}_exports_kf_abs_threshold.png")
    )
    plt.show()


# Example call:

plot_country_exports_with_kf(
    13, exports_2d_array, process_variance=0.06, measurement_variance=0.15
)

##1. libraries used in this project has been installed from github (various sources).