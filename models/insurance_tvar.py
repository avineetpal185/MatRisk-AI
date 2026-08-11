import os
import numpy as np
import pandas as pd


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "data/raw/DS3_infrastructure_bridges_5000.csv"

N_SIMULATIONS = 10000

TVAR_CONFIDENCE = 0.995

RANDOM_SEED = 42


# ==========================================
# LOAD DATA
# ==========================================

print("Loading DS-3 insurance data...")

df = pd.read_csv(DATA_PATH)

print(
    "Dataset shape:",
    df.shape
)


# ==========================================
# CLEAN DATA
# ==========================================

numeric_columns = [
    "replacement_cost_M",
    "loan_outstanding_M",
    "insurance_premium_K_yr",
    "condition_rating",
    "corrosion_rate_mm_yr",
    "age_years",
    "structurally_deficient"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


df = df.dropna(
    subset=numeric_columns
).reset_index(drop=True)


print(
    "Usable bridges:",
    len(df)
)


# ==========================================
# BASE LOSS MODEL
# ==========================================

# Structural deficiency increases
# probability of a severe insurance loss.

base_probability = np.where(
    df["structurally_deficient"] == 1,
    0.30,
    0.05
)


# Older bridges have greater risk.

age_factor = np.clip(
    df["age_years"] / 100.0,
    0,
    0.50
)


# Corrosion increases risk.

corrosion_factor = np.clip(
    df["corrosion_rate_mm_yr"] / 0.1,
    0,
    0.50
)


# Poor condition means higher risk.
# Condition rating is assumed to range
# approximately from 1 to 10.

condition_factor = np.clip(
    (10 - df["condition_rating"]) / 10,
    0,
    0.50
)


loss_probability = (
    base_probability
    + 0.20 * age_factor
    + 0.20 * corrosion_factor
    + 0.20 * condition_factor
)


loss_probability = np.clip(
    loss_probability,
    0.001,
    0.95
)


# ==========================================
# LOSS SEVERITY
# ==========================================

# Replacement cost represents the
# maximum approximate exposure.

exposure = (
    df["replacement_cost_M"]
    .values
)


# Loss severity is influenced by:
# - structural condition
# - corrosion
# - age

severity_mean = (

    0.20

    + 0.25 * (
        df["structurally_deficient"]
        .values
    )

    + 0.20 * condition_factor.values

    + 0.15 * corrosion_factor.values

)


severity_mean = np.clip(
    severity_mean,
    0.05,
    0.95
)


# ==========================================
# MONTE CARLO SIMULATION
# ==========================================

print("\nStarting Monte Carlo simulation...")

rng = np.random.default_rng(
    RANDOM_SEED
)


aggregate_losses = np.zeros(
    N_SIMULATIONS
)


for simulation in range(
    N_SIMULATIONS
):

    # --------------------------------------
    # CLAIM OCCURRENCE
    # --------------------------------------

    claims = (
        rng.random(
            len(df)
        )
        < loss_probability
    )


    # --------------------------------------
    # LOSS SEVERITY
    # --------------------------------------

    # Beta distribution keeps severity
    # between 0 and 1.

    alpha = (
        severity_mean * 10
    )

    beta = (
        (1 - severity_mean) * 10
    )


    severity = rng.beta(
        alpha,
        beta
    )


    # --------------------------------------
    # INDIVIDUAL LOSSES
    # --------------------------------------

    losses = (
        claims
        * severity
        * exposure
    )


    # --------------------------------------
    # AGGREGATE PORTFOLIO LOSS
    # --------------------------------------

    aggregate_losses[
        simulation
    ] = losses.sum()


print(
    "Monte Carlo simulation completed."
)


# ==========================================
# LOSS DISTRIBUTION
# ==========================================

expected_loss = (
    aggregate_losses.mean()
)


loss_std = (
    aggregate_losses.std()
)


var_95 = np.percentile(
    aggregate_losses,
    95
)


var_99 = np.percentile(
    aggregate_losses,
    99
)


var_995 = np.percentile(
    aggregate_losses,
    99.5
)


# ==========================================
# TVAR 99.5%
# ==========================================

tail_losses = aggregate_losses[
    aggregate_losses >= var_995
]


tvar_995 = (
    tail_losses.mean()
)


maximum_loss = (
    aggregate_losses.max()
)


# ==========================================
# INSURANCE PREMIUM
# ==========================================

annual_premium_M = (
    df["insurance_premium_K_yr"]
    .sum()
    / 1000
)


loss_ratio = (
    expected_loss
    / annual_premium_M
)


# ==========================================
# RESULTS
# ==========================================

print("\n================================")
print("INSURANCE CATASTROPHE RESULTS")
print("================================")

print(
    f"Expected Aggregate Loss: "
    f"{expected_loss:.4f} M"
)

print(
    f"Loss Std Dev: "
    f"{loss_std:.4f} M"
)

print(
    f"VaR 95%: "
    f"{var_95:.4f} M"
)

print(
    f"VaR 99%: "
    f"{var_99:.4f} M"
)

print(
    f"VaR 99.5%: "
    f"{var_995:.4f} M"
)

print(
    f"TVaR 99.5%: "
    f"{tvar_995:.4f} M"
)

print(
    f"Maximum Loss: "
    f"{maximum_loss:.4f} M"
)

print(
    f"Annual Premium: "
    f"{annual_premium_M:.4f} M"
)

print(
    f"Loss Ratio: "
    f"{loss_ratio:.4f}"
)


# ==========================================
# SAVE SIMULATION
# ==========================================

os.makedirs(
    "data/processed",
    exist_ok=True
)


simulation_results = pd.DataFrame({

    "aggregate_loss_M":
        aggregate_losses

})


simulation_results.to_csv(
    "data/processed/insurance_loss_distribution.csv",
    index=False
)


# ==========================================
# SAVE SUMMARY
# ==========================================

summary = pd.DataFrame({

    "metric": [

        "Expected Loss",

        "Loss Std Dev",

        "VaR 95%",

        "VaR 99%",

        "VaR 99.5%",

        "TVaR 99.5%",

        "Maximum Loss",

        "Annual Premium",

        "Loss Ratio"

    ],

    "value_M": [

        expected_loss,

        loss_std,

        var_95,

        var_99,

        var_995,

        tvar_995,

        maximum_loss,

        annual_premium_M,

        loss_ratio

    ]

})


summary.to_csv(
    "data/processed/insurance_tvar_summary.csv",
    index=False
)


# ==========================================
# FINAL
# ==========================================

print("\n================================")
print("TASK 9 COMPLETED")
print("================================")

print(
    "Loss distribution saved:"
)

print(
    "data/processed/insurance_loss_distribution.csv"
)

print(
    "\nTVaR summary saved:"
)

print(
    "data/processed/insurance_tvar_summary.csv"
)