import os
import re
import numpy as np
import pandas as pd


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "data/processed/DS1_matminer_features.csv"

OUTPUT_PATH = "data/processed/esg_results.csv"


# ==========================================
# MATERIAL CARBON-INTENSITY PROXY
# ==========================================
#
# These are transparent proxy factors for the
# prototype because DS-1 does not contain
# measured lifecycle carbon intensity.
#
# Lower = better ESG profile.
#
# Units: relative carbon-intensity score.


CARBON_FACTORS = {

    "Al": 8.0,
    "Fe": 10.0,
    "Cu": 4.0,
    "Ni": 12.0,
    "Co": 14.0,
    "Li": 6.0,
    "Ti": 9.0,
    "Cr": 11.0,
    "Mn": 7.0,
    "Zn": 5.0,
    "Ag": 3.0,
    "Au": 2.0,
    "Si": 4.0,
    "C": 15.0,
    "W": 13.0,
    "Mo": 12.0,
    "Ta": 16.0,
    "Nb": 11.0,
    "V": 10.0,
    "B": 5.0,
    "P": 4.0,
    "S": 4.0,
    "Sn": 6.0,
    "Pb": 13.0
}


# ==========================================
# EXTRACT ELEMENTS
# ==========================================

def extract_elements(formula):

    if pd.isna(formula):

        return []

    return re.findall(
        r"[A-Z][a-z]?",
        str(formula)
    )


# ==========================================
# CALCULATE CARBON INTENSITY
# ==========================================

def calculate_carbon_intensity(formula):

    elements = extract_elements(
        formula
    )

    if not elements:

        return 10.0

    values = []

    for element in elements:

        values.append(
            CARBON_FACTORS.get(
                element,
                10.0
            )
        )

    return np.mean(values)


# ==========================================
# LOAD DATA
# ==========================================

print(
    "Loading material dataset..."
)

df = pd.read_csv(
    DATA_PATH
)

print(
    "Dataset shape:",
    df.shape
)


# ==========================================
# CARBON INTENSITY
# ==========================================

df["carbon_intensity"] = (

    df["formula"]
    .apply(
        calculate_carbon_intensity
    )
)


# ==========================================
# NORMALIZED CARBON SCORE
# ==========================================

min_carbon = df[
    "carbon_intensity"
].min()

max_carbon = df[
    "carbon_intensity"
].max()


df["carbon_score"] = (

    100
    *
    (
        1
        -
        (
            df["carbon_intensity"]
            - min_carbon
        )
        /
        (
            max_carbon
            - min_carbon
            + 1e-8
        )
    )

)


# ==========================================
# GREEN PREMIUM PROXY
# ==========================================
#
# The specification defines:
#
# Green Premium =
# (Price_recycled - Price_virgin)
# /
# (Carbon_virgin - Carbon_recycled)
#
# DS-1 does not contain recycled/virgin
# price pairs, so we create a normalized
# sustainability premium proxy.


df["green_premium"] = (

    df["carbon_score"]
    / 100.0

)


# ==========================================
# ESG SCORE
# ==========================================
#
# Main components:
#
# 60% carbon score
# 40% green-premium score


df["green_premium_score"] = (

    df["green_premium"]
    * 100
)


df["esg_score"] = (

    0.60
    * df["carbon_score"]

    +

    0.40
    * df["green_premium_score"]

)


df["esg_score"] = np.clip(
    df["esg_score"],
    0,
    100
)


# ==========================================
# GREEN BOND ELIGIBILITY
# ==========================================
#
# Prototype threshold:
#
# ESG score >= 70
# Carbon score >= 60


df["green_bond_eligible"] = (

    (df["esg_score"] >= 70)

    &

    (df["carbon_score"] >= 60)

).astype(int)


# ==========================================
# ESG RATING
# ==========================================

def get_rating(score):

    if score >= 80:

        return "A"

    elif score >= 70:

        return "B"

    elif score >= 60:

        return "C"

    elif score >= 50:

        return "D"

    else:

        return "E"


df["esg_rating"] = (

    df["esg_score"]
    .apply(get_rating)

)


# ==========================================
# SUMMARY
# ==========================================

print("\n================================")
print("ESG RESULTS")
print("================================")

print(
    "Average Carbon Intensity:",
    f"{df['carbon_intensity'].mean():.4f}"
)

print(
    "Average Carbon Score:",
    f"{df['carbon_score'].mean():.4f}"
)

print(
    "Average ESG Score:",
    f"{df['esg_score'].mean():.4f}"
)

print(
    "Green Bond Eligible:",
    f"{df['green_bond_eligible'].mean():.2%}"
)


print(
    "\nESG Rating Distribution:"
)

print(
    df["esg_rating"]
    .value_counts()
    .sort_index()
)


# ==========================================
# TOP MATERIALS
# ==========================================

print(
    "\nTop 10 ESG Materials:"
)

top_esg = df[
    [
        "formula",
        "carbon_intensity",
        "esg_score",
        "esg_rating",
        "green_bond_eligible"
    ]
].sort_values(
    "esg_score",
    ascending=False
).head(10)


print(
    top_esg.to_string(
        index=False
    )
)


# ==========================================
# SAVE RESULTS
# ==========================================

os.makedirs(
    "data/processed",
    exist_ok=True
)


result_columns = [

    "material_id",
    "formula",

    "carbon_intensity",

    "carbon_score",

    "green_premium",

    "green_premium_score",

    "esg_score",

    "esg_rating",

    "green_bond_eligible"
]


df[
    result_columns
].to_csv(
    OUTPUT_PATH,
    index=False
)


print(
    "\n================================"
)

print(
    "TASK 10 COMPLETED"
)

print(
    "================================"
)

print(
    "ESG results saved to:"
)

print(
    OUTPUT_PATH
)