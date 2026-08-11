import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error
)


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "data/raw/DS3_infrastructure_bridges_5000.csv"

PD_TARGET = "structurally_deficient"

# Exposure = outstanding loan amount
EXPOSURE_COLUMN = "loan_outstanding_M"

# Replacement cost used to estimate recovery/loss
COST_COLUMN = "replacement_cost_M"


# ==========================================
# LOAD DATA
# ==========================================

print("Loading DS-3 infrastructure dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# CREATE LGD TARGET
# ==========================================

# Approximate loss ratio:
#
# LGD = min(replacement cost / exposure, 1)
#
# This gives a bounded 0-1 loss estimate.

df["lgd_target"] = np.where(
    df[EXPOSURE_COLUMN] > 0,
    np.clip(
        df[COST_COLUMN]
        / df[EXPOSURE_COLUMN],
        0,
        1
    ),
    0
)


# ==========================================
# FEATURE COLUMNS
# ==========================================

exclude_columns = [
    "bridge_id",
    "bridge_type",
    "material",
    "location",
    "corrosion_environment",
    "last_inspection_date",

    # Targets / direct financial outputs
    PD_TARGET,
    "lgd_target"
]


feature_columns = []

for column in df.columns:

    if column not in exclude_columns:

        if pd.api.types.is_numeric_dtype(
            df[column]
        ):

            feature_columns.append(column)


X = df[feature_columns].copy()

y_pd = df[PD_TARGET].copy()

y_lgd = df["lgd_target"].copy()


# ==========================================
# CLEAN DATA
# ==========================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(
    X.median(numeric_only=True)
)


valid = (
    y_pd.notna()
    & y_lgd.notna()
)

X = X.loc[valid].reset_index(drop=True)

y_pd = y_pd.loc[valid].reset_index(drop=True)

y_lgd = y_lgd.loc[valid].reset_index(drop=True)


print(
    "Usable rows:",
    len(X)
)

print(
    "Number of features:",
    X.shape[1]
)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_pd_train, y_pd_test, y_lgd_train, y_lgd_test = train_test_split(

    X,
    y_pd,
    y_lgd,

    test_size=0.20,

    random_state=42,

    stratify=y_pd
)


# ==========================================
# SCALE FEATURES
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)


# ==========================================
# PD MODEL
# ==========================================

print("\n================================")
print("TRAINING PD MODEL")
print("================================")


pd_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)


pd_model.fit(
    X_train_scaled,
    y_pd_train
)


# Probability of default

pd_probability = pd_model.predict_proba(
    X_test_scaled
)[:, 1]


pd_prediction = (
    pd_probability >= 0.5
).astype(int)


pd_accuracy = accuracy_score(
    y_pd_test,
    pd_prediction
)


pd_auc = roc_auc_score(
    y_pd_test,
    pd_probability
)


print(
    f"PD Accuracy: {pd_accuracy:.4f}"
)

print(
    f"PD ROC-AUC: {pd_auc:.4f}"
)


# ==========================================
# LGD MODEL
# ==========================================

print("\n================================")
print("TRAINING LGD MODEL")
print("================================")


lgd_model = RandomForestRegressor(

    n_estimators=200,

    max_depth=8,

    min_samples_leaf=5,

    random_state=42,

    n_jobs=-1
)


lgd_model.fit(
    X_train,
    y_lgd_train
)


lgd_prediction = lgd_model.predict(
    X_test
)


# Keep LGD between 0 and 1

lgd_prediction = np.clip(
    lgd_prediction,
    0,
    1
)


lgd_mae = mean_absolute_error(
    y_lgd_test,
    lgd_prediction
)


lgd_rmse = np.sqrt(
    mean_squared_error(
        y_lgd_test,
        lgd_prediction
    )
)


print(
    f"LGD MAE: {lgd_mae:.4f}"
)

print(
    f"LGD RMSE: {lgd_rmse:.4f}"
)


# ==========================================
# EXPECTED LOSS
# ==========================================

print("\n================================")
print("CALCULATING EXPECTED LOSS")
print("================================")


test_exposure = df.loc[
    X_test.index,
    EXPOSURE_COLUMN
].values


# Expected Loss:
#
# EL = PD × LGD × Exposure

expected_loss = (
    pd_probability
    * lgd_prediction
    * test_exposure
)


print(
    "Average PD:",
    f"{pd_probability.mean():.4f}"
)

print(
    "Average LGD:",
    f"{lgd_prediction.mean():.4f}"
)

print(
    "Total Expected Loss:",
    f"{expected_loss.sum():.4f} M"
)

print(
    "Average Expected Loss:",
    f"{expected_loss.mean():.4f} M"
)


# ==========================================
# CREATE RESULTS TABLE
# ==========================================

results = pd.DataFrame({

    "PD":
        pd_probability,

    "LGD":
        lgd_prediction,

    "Exposure_M":
        test_exposure,

    "Expected_Loss_M":
        expected_loss
})


# ==========================================
# SAVE MODELS
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)

os.makedirs(
    "data/processed",
    exist_ok=True
)


joblib.dump(
    pd_model,
    "models/pd_model.pkl"
)


joblib.dump(
    lgd_model,
    "models/lgd_model.pkl"
)


joblib.dump(
    scaler,
    "models/credit_risk_scaler.pkl"
)


results.to_csv(
    "data/processed/credit_risk_results.csv",
    index=False
)


# ==========================================
# FINAL
# ==========================================

print("\n================================")
print("TASK 8 COMPLETED")
print("================================")

print(
    "PD model:"
)

print(
    "models/pd_model.pkl"
)

print(
    "\nLGD model:"
)

print(
    "models/lgd_model.pkl"
)

print(
    "\nResults:"
)

print(
    "data/processed/credit_risk_results.csv"
)