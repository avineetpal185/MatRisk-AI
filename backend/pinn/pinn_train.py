import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =========================================================
# SETTINGS
# =========================================================

DATA_PATH = "data/processed/DS1_matminer_features.csv"

TARGET_COLUMNS = [
    "formation_energy_per_atom_eV",
    "band_gap_eV",
    "bulk_modulus_GPa",
    "shear_modulus_GPa"
]

PHYSICS_COLUMN = "poisson_ratio"

EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001

PHYSICS_WEIGHT = 0.1


# =========================================================
# LOAD DATA
# =========================================================

print("Loading Matminer dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# =========================================================
# SELECT NUMERIC FEATURES
# =========================================================

excluded_columns = (
    TARGET_COLUMNS
    + [PHYSICS_COLUMN]
    + ["material_id"]
)

feature_columns = []

for column in df.columns:

    if column not in excluded_columns:

        if pd.api.types.is_numeric_dtype(df[column]):
            feature_columns.append(column)


X = df[feature_columns].copy()

y = df[TARGET_COLUMNS].copy()

poisson = df[PHYSICS_COLUMN].copy()


# =========================================================
# CLEAN NaN / INFINITE VALUES
# =========================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(
    X.median(numeric_only=True)
)

y = y.replace(
    [np.inf, -np.inf],
    np.nan
)

poisson = poisson.replace(
    [np.inf, -np.inf],
    np.nan
)

valid_rows = (
    y.notna().all(axis=1)
    & poisson.notna()
)

X = X.loc[valid_rows].reset_index(drop=True)

y = y.loc[valid_rows].reset_index(drop=True)

poisson = poisson.loc[valid_rows].reset_index(drop=True)


print("Usable rows:", len(X))
print("Number of input features:", X.shape[1])


# =========================================================
# TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test, p_train, p_test = train_test_split(
    X,
    y,
    poisson,
    test_size=0.2,
    random_state=42
)


# =========================================================
# SCALE INPUT FEATURES
# =========================================================

x_scaler = StandardScaler()

X_train = x_scaler.fit_transform(X_train)

X_test = x_scaler.transform(X_test)


# =========================================================
# SCALE TARGETS
# =========================================================

y_mean = y_train.mean().values

y_std = y_train.std().values

y_std[y_std == 0] = 1.0

y_train_scaled = (
    y_train.values - y_mean
) / y_std

y_test_scaled = (
    y_test.values - y_mean
) / y_std


# =========================================================
# TORCH TENSORS
# =========================================================

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train_scaled,
    dtype=torch.float32
)

y_test = torch.tensor(
    y_test_scaled,
    dtype=torch.float32
)

p_train = torch.tensor(
    p_train.values,
    dtype=torch.float32
)

p_test = torch.tensor(
    p_test.values,
    dtype=torch.float32
)


# =========================================================
# PINN MODEL
# =========================================================

class PINN(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 4)
        )


    def forward(self, x):

        return self.network(x)


# =========================================================
# CREATE MODEL
# =========================================================

model = PINN(
    X_train.shape[1]
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

mse_loss = nn.MSELoss()


# =========================================================
# TRAINING
# =========================================================

print("\nStarting PINN training...\n")


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for start in range(
        0,
        len(X_train),
        BATCH_SIZE
    ):

        end = start + BATCH_SIZE

        xb = X_train[start:end]

        yb = y_train[start:end]

        pb = p_train[start:end]


        optimizer.zero_grad()


        # Model prediction
        prediction = model(xb)


        # ---------------------------------------------
        # DATA LOSS
        # ---------------------------------------------

        data_loss = mse_loss(
            prediction,
            yb
        )


        # ---------------------------------------------
        # GET PREDICTED K AND G
        # ---------------------------------------------

        predicted_K = (
            prediction[:, 2] * y_std[2]
            + y_mean[2]
        )

        predicted_G = (
            prediction[:, 3] * y_std[3]
            + y_mean[3]
        )


        # ---------------------------------------------
        # PHYSICS: BULK MODULUS > 0
        # ---------------------------------------------

        bulk_penalty = torch.mean(
            torch.relu(-predicted_K) ** 2
        )


        # ---------------------------------------------
        # PHYSICS: SHEAR MODULUS > 0
        # ---------------------------------------------

        shear_penalty = torch.mean(
            torch.relu(-predicted_G) ** 2
        )


        # ---------------------------------------------
        # PHYSICS: POISSON RATIO
        #
        # nu = (3K - 2G) / (2(3K + G))
        # ---------------------------------------------

        denominator = (
            2 * (3 * predicted_K + predicted_G)
        )

        predicted_nu = (
            3 * predicted_K - 2 * predicted_G
        ) / (
            denominator + 1e-8
        )


        poisson_loss = mse_loss(
            predicted_nu,
            pb
        )


        # ---------------------------------------------
        # PHYSICS: -1 < nu < 0.5
        # ---------------------------------------------

        poisson_range_penalty = torch.mean(

            torch.relu(-1.0 - predicted_nu) ** 2

            +

            torch.relu(
                predicted_nu - 0.5
            ) ** 2
        )


        # ---------------------------------------------
        # TOTAL PINN LOSS
        # ---------------------------------------------

        physics_loss = (

            bulk_penalty

            + shear_penalty

            + poisson_loss

            + poisson_range_penalty
        )


        total = (
            data_loss
            + PHYSICS_WEIGHT * physics_loss
        )


        total.backward()

        optimizer.step()


        total_loss += total.item()


    average_loss = (
        total_loss
        / ((len(X_train) + BATCH_SIZE - 1) // BATCH_SIZE)
    )


    if (
        epoch == 0
        or (epoch + 1) % 10 == 0
    ):

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- PINN Loss: {average_loss:.6f}"
        )


# =========================================================
# EVALUATION
# =========================================================

print("\nEvaluating PINN...")

model.eval()

with torch.no_grad():

    predictions = model(
        X_test
    )


# Convert predictions back
# to original units

predictions_original = (
    predictions.numpy()
    * y_std
    + y_mean
)

targets_original = (
    y_test.numpy()
    * y_std
    + y_mean
)


# =========================================================
# MAE
# =========================================================

print("\n================================")
print("PINN RESULTS")
print("================================")


for i, column in enumerate(
    TARGET_COLUMNS
):

    mae = np.mean(
        np.abs(
            predictions_original[:, i]
            - targets_original[:, i]
        )
    )

    print(
        f"{column} MAE: {mae:.6f}"
    )


# =========================================================
# PHYSICS AUDIT
# =========================================================

predicted_K = predictions_original[:, 2]

predicted_G = predictions_original[:, 3]


predicted_nu = (
    3 * predicted_K
    - 2 * predicted_G
) / (
    2 * (
        3 * predicted_K
        + predicted_G
    )
    + 1e-8
)


valid_physics = (

    (predicted_K > 0)

    &

    (predicted_G > 0)

    &

    (predicted_nu > -1)

    &

    (predicted_nu < 0.5)
)


physics_percentage = (
    valid_physics.mean()
    * 100
)


print(
    "\nPhysics constraint satisfaction:"
)

print(
    f"{physics_percentage:.2f}%"
)


# =========================================================
# SAVE MODEL
# =========================================================

os.makedirs(
    "models",
    exist_ok=True
)


torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": X_train.shape[1],
        "target_mean": y_mean,
        "target_std": y_std
    },
    "models/pinn_model.pth"
)


print(
    "\nPINN model saved to:"
)

print(
    "models/pinn_model.pth"
)

print(
    "\nPINN training completed successfully!"
)