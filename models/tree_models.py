import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "data/processed/DS1_matminer_features.csv"

TARGET = "is_stable"


# ==========================================
# LOAD DATA
# ==========================================

print("Loading DS-1 Matminer dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# PREPARE FEATURES
# ==========================================

exclude_columns = [
    "material_id",
    "formula",
    "crystal_system",
    "category",

    # Target / target-derived information
    "is_stable",
    "formation_energy_per_atom_eV",
    "energy_above_hull_eV"
]

feature_columns = []

for column in df.columns:

    if column not in exclude_columns:

        if pd.api.types.is_numeric_dtype(df[column]):

            feature_columns.append(column)


X = df[feature_columns].copy()

y = df[TARGET].copy()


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

valid = y.notna()

X = X.loc[valid].reset_index(drop=True)

y = y.loc[valid].reset_index(drop=True)


print("Number of features:", X.shape[1])
print("Usable rows:", len(X))


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# ==========================================
# XGBOOST
# ==========================================

print("\n==============================")
print("Training XGBoost...")
print("==============================")


xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)


xgb_model.fit(
    X_train,
    y_train
)


xgb_prediction = xgb_model.predict(
    X_test
)

xgb_probability = xgb_model.predict_proba(
    X_test
)[:, 1]


xgb_accuracy = accuracy_score(
    y_test,
    xgb_prediction
)

xgb_auc = roc_auc_score(
    y_test,
    xgb_probability
)


print(
    f"XGBoost Accuracy: {xgb_accuracy:.4f}"
)

print(
    f"XGBoost ROC-AUC: {xgb_auc:.4f}"
)


# ==========================================
# LIGHTGBM
# ==========================================

print("\n==============================")
print("Training LightGBM...")
print("==============================")


lgb_model = LGBMClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1
)


lgb_model.fit(
    X_train,
    y_train
)


lgb_prediction = lgb_model.predict(
    X_test
)

lgb_probability = lgb_model.predict_proba(
    X_test
)[:, 1]


lgb_accuracy = accuracy_score(
    y_test,
    lgb_prediction
)

lgb_auc = roc_auc_score(
    y_test,
    lgb_probability
)


print(
    f"LightGBM Accuracy: {lgb_accuracy:.4f}"
)

print(
    f"LightGBM ROC-AUC: {lgb_auc:.4f}"
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n==============================")
print("XGBoost Classification Report")
print("==============================")

print(
    classification_report(
        y_test,
        xgb_prediction
    )
)


print("\n==============================")
print("LightGBM Classification Report")
print("==============================")

print(
    classification_report(
        y_test,
        lgb_prediction
    )
)


# ==========================================
# SHAP — XGBOOST
# ==========================================

print("\n==============================")
print("Calculating XGBoost SHAP...")
print("==============================")


explainer = shap.TreeExplainer(
    xgb_model
)

shap_values = explainer.shap_values(
    X_test
)


mean_abs_shap = np.abs(
    shap_values
).mean(axis=0)


shap_importance = pd.DataFrame({

    "feature": X_test.columns,

    "mean_abs_shap":
        mean_abs_shap

})


shap_importance = shap_importance.sort_values(
    "mean_abs_shap",
    ascending=False
)


print("\nTop 10 SHAP Features:")

print(
    shap_importance.head(10)
)


# ==========================================
# SAVE MODELS
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)


joblib.dump(
    xgb_model,
    "models/xgboost_material_model.pkl"
)


joblib.dump(
    lgb_model,
    "models/lightgbm_material_model.pkl"
)


shap_importance.to_csv(
    "data/processed/xgboost_shap_importance.csv",
    index=False
)


# ==========================================
# FINAL
# ==========================================

print("\n================================")
print("TREE MODELS COMPLETED")
print("================================")

print(
    "XGBoost saved:"
)

print(
    "models/xgboost_material_model.pkl"
)

print(
    "\nLightGBM saved:"
)

print(
    "models/lightgbm_material_model.pkl"
)

print(
    "\nSHAP saved:"
)

print(
    "data/processed/xgboost_shap_importance.csv"
)