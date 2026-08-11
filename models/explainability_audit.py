import os
import warnings

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.inspection import PartialDependenceDisplay


warnings.filterwarnings("ignore")


# ==========================================
# PATHS
# ==========================================

DATA_PATH = "data/processed/DS1_matminer_features.csv"

MODEL_PATH = "models/xgboost_material_model.pkl"

OUTPUT_DIR = "data/processed/explainability"

PLOT_DIR = os.path.join(
    OUTPUT_DIR,
    "plots"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    PLOT_DIR,
    exist_ok=True
)


# ==========================================
# LOAD DATA
# ==========================================

print("Loading DS-1 dataset...")

df = pd.read_csv(
    DATA_PATH
)

print(
    "Dataset shape:",
    df.shape
)


# ==========================================
# TARGET
# ==========================================

TARGET = "is_stable"


# Remove target leakage features

exclude_columns = [
    "material_id",
    "formula",
    "crystal_system",
    "category",

    "is_stable",

    "formation_energy_per_atom_eV",
    "energy_above_hull_eV"
]


feature_columns = [

    column

    for column in df.columns

    if column not in exclude_columns

    and pd.api.types.is_numeric_dtype(
        df[column]
    )
]


X = df[
    feature_columns
].copy()




X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(
    X.median()
)

# Convert all numerical features to float
# Required by sklearn PDP
X = X.astype(float)


y = df[
    TARGET
]


print(
    "Number of features:",
    len(feature_columns)
)


# ==========================================
# LOAD XGBOOST
# ==========================================

print(
    "\nLoading XGBoost model..."
)

model = __import__(
    "joblib"
).load(
    MODEL_PATH
)


# ==========================================
# SHAP
# ==========================================

print(
    "\nCalculating SHAP values..."
)

# Use a sample to keep explanation fast

sample_size = min(
    1000,
    len(X)
)

X_sample = X.sample(
    sample_size,
    random_state=42
)


explainer = shap.TreeExplainer(
    model
)

shap_values = explainer.shap_values(
    X_sample
)


# ==========================================
# GLOBAL SHAP IMPORTANCE
# ==========================================

mean_abs_shap = np.abs(
    shap_values
).mean(
    axis=0
)


shap_importance = pd.DataFrame({

    "feature":
        X_sample.columns,

    "mean_abs_shap":
        mean_abs_shap

})


shap_importance = (
    shap_importance
    .sort_values(
        "mean_abs_shap",
        ascending=False
    )
    .reset_index(drop=True)
)


print(
    "\nTop 10 SHAP Features:"
)

print(
    shap_importance.head(10).to_string(
        index=False
    )
)


shap_importance.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "global_shap_importance.csv"
    ),
    index=False
)


# ==========================================
# GLOBAL SHAP PLOT
# ==========================================

plt.figure(
    figsize=(10, 7)
)

shap.summary_plot(
    shap_values,
    X_sample,
    show=False,
    max_display=10
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOT_DIR,
        "global_shap_summary.png"
    ),
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# LOCAL SHAP
# ==========================================

print(
    "\nGenerating local SHAP explanation..."
)

local_index = 0


local_explanation = pd.DataFrame({

    "feature":
        X_sample.columns,

    "shap_value":
        shap_values[local_index],

    "feature_value":
        X_sample.iloc[
            local_index
        ].values

})


local_explanation[
    "abs_shap"
] = np.abs(
    local_explanation[
        "shap_value"
    ]
)


local_explanation = (
    local_explanation
    .sort_values(
        "abs_shap",
        ascending=False
    )
)


local_explanation.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "local_shap_explanation.csv"
    ),
    index=False
)


print(
    local_explanation.head(10)[
        [
            "feature",
            "feature_value",
            "shap_value"
        ]
    ].to_string(
        index=False
    )
)


# ==========================================
# PDP — TOP 10 FEATURES
# ==========================================

print(
    "\nGenerating PDP plots..."
)

top_features = (
    shap_importance
    .head(10)
    ["feature"]
    .tolist()
)


for i, feature in enumerate(
    top_features
):

    print(
        f"PDP {i + 1}/10: {feature}"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    PartialDependenceDisplay.from_estimator(

        model,

        X,

        [feature],

        ax=ax,

        grid_resolution=30
    )

    plt.tight_layout()

    safe_name = (
        feature
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            f"pdp_{i + 1}_{safe_name}.png"
        ),
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# PHYSICS AUDIT
# ==========================================

print(
    "\n================================"
)

print(
    "PHYSICS CONSTRAINT AUDIT"
)

print(
    "================================"
)


# Elastic-modulus consistency:
#
# E = 2G(1 + nu)
# E = 3K(1 - 2nu)
#
# We check whether the two estimates
# agree within a 10% tolerance.


required_columns = [
    "bulk_modulus_GPa",
    "shear_modulus_GPa",
    "poisson_ratio"
]


missing = [
    column

    for column in required_columns

    if column not in df.columns
]


if missing:

    print(
        "Missing physics columns:",
        missing
    )

    physics_satisfaction = 0.0

else:

    K = df[
        "bulk_modulus_GPa"
    ].astype(float)

    G = df[
        "shear_modulus_GPa"
    ].astype(float)

    nu = df[
        "poisson_ratio"
    ].astype(float)


    E_from_G = (
        2 * G * (1 + nu)
    )


    E_from_K = (
        3 * K * (1 - 2 * nu)
    )


    valid = (

        np.isfinite(
            E_from_G
        )

        &

        np.isfinite(
            E_from_K
        )

        &

        (E_from_G > 0)

        &

        (E_from_K > 0)
    )


    relative_difference = (

        np.abs(
            E_from_G
            - E_from_K
        )

        /

        np.maximum(
            np.abs(E_from_G),
            np.abs(E_from_K)
        )
    )


    elastic_consistent = (

        valid

        &

        (
            relative_difference
            <= 0.10
        )
    )


    # Poisson ratio physical bound

    
    
    poisson_valid = (
        (nu > -1)
        &
        (nu < 0.5)
    )


    all_constraints = (

        elastic_consistent

        &

        poisson_valid
    )


    physics_satisfaction = (

        all_constraints.mean()
        * 100
    )


    print(
        f"Elastic consistency: "
        f"{elastic_consistent.mean() * 100:.2f}%"
    )

    print(
        f"Poisson ratio valid: "
        f"{poisson_valid.mean() * 100:.2f}%"
    )

    print(
        f"All physics constraints: "
        f"{physics_satisfaction:.2f}%"
    )


# ==========================================
# SAVE PHYSICS AUDIT
# ==========================================

physics_result = pd.DataFrame({

    "metric": [
        "physics_constraint_satisfaction_percent"
    ],

    "value": [
        physics_satisfaction
    ]

})


physics_result.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "physics_audit.csv"
    ),
    index=False
)


# ==========================================
# FINAL
# ==========================================

print(
    "\n================================"
)

print(
    "TASK 11 COMPLETED"
)

print(
    "================================"
)

print(
    "Global SHAP:"
)

print(
    f"{OUTPUT_DIR}/global_shap_importance.csv"
)

print(
    "\nLocal SHAP:"
)

print(
    f"{OUTPUT_DIR}/local_shap_explanation.csv"
)

print(
    "\nPDP plots:"
)

print(
    f"{PLOT_DIR}/"
)

print(
    "\nPhysics audit:"
)

print(
    f"{OUTPUT_DIR}/physics_audit.csv"
)