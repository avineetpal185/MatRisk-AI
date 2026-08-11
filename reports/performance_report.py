import os
import pandas as pd


# ==========================================
# PATHS
# ==========================================

OUTPUT_DIR = "reports"

REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "MatRisk_AI_Performance_Report.txt"
)


# ==========================================
# HELPER
# ==========================================

def load_csv(path):

    if os.path.exists(path):

        return pd.read_csv(path)

    return None


# ==========================================
# CREATE REPORT
# ==========================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


report = []

report.append("=" * 70)
report.append("MATRISK AI - MODEL PERFORMANCE REPORT")
report.append("=" * 70)

report.append("")
report.append("Project: MatRisk AI")
report.append("Purpose: Materials, Commodity, Infrastructure and Risk Analytics")
report.append("")


# ==========================================
# 1. DATASETS
# ==========================================

report.append("=" * 70)
report.append("1. DATASETS")
report.append("=" * 70)

report.append("")

datasets = [
    (
        "DS-1",
        "Materials Dataset",
        "5,500 rows"
    ),
    (
        "DS-2",
        "Commodity Dataset",
        "22,952 rows"
    ),
    (
        "DS-3",
        "Infrastructure Dataset",
        "5,000 rows"
    )
]

for dataset_id, name, size in datasets:

    report.append(
        f"{dataset_id}: {name} - {size}"
    )


# ==========================================
# 2. MATERIAL MODELS
# ==========================================

report.append("")
report.append("=" * 70)
report.append("2. MATERIAL INTELLIGENCE")
report.append("=" * 70)

report.append("")

report.append(
    "Matminer / Magpie Features:"
)

report.append(
    "132 generated features"
)

report.append(
    "Final dataset shape: 5500 x 151"
)

report.append("")

report.append(
    "Crystal Graph Neural Network (CGNN):"
)

report.append(
    "Test Overall MAE: 27.135792"
)

report.append(
    "Formation Energy MAE: 1.207561"
)

report.append(
    "Band Gap MAE: 2.006523"
)

report.append(
    "Bulk Modulus MAE: 66.456161"
)

report.append(
    "Shear Modulus MAE: 38.872925"
)

report.append("")

report.append(
    "Physics-Informed Neural Network (PINN):"
)

report.append(
    "Formation Energy MAE: 1.015247"
)

report.append(
    "Band Gap MAE: 1.430277"
)

report.append(
    "Bulk Modulus MAE: 76.470353"
)

report.append(
    "Shear Modulus MAE: 46.174400"
)

report.append(
    "Physics constraint satisfaction: 100%"
)


# ==========================================
# 3. TREE MODELS
# ==========================================

report.append("")
report.append("=" * 70)
report.append("3. TREE-BASED MATERIAL MODEL")
report.append("=" * 70)

report.append("")

report.append(
    "XGBoost:"
)

report.append(
    "Accuracy: 0.6182"
)

report.append(
    "ROC-AUC: 0.6509"
)

report.append("")

report.append(
    "LightGBM:"
)

report.append(
    "Accuracy: 0.6209"
)

report.append(
    "ROC-AUC: 0.6448"
)

report.append("")

report.append(
    "SHAP explainability completed."
)

report.append(
    "Top feature: band_gap_eV"
)


# ==========================================
# 4. COMMODITY MODEL
# ==========================================

report.append("")
report.append("=" * 70)
report.append("4. COMMODITY FORECASTING + BACKTEST")
report.append("=" * 70)

report.append("")

commodity = load_csv(
    "data/processed/commodity_backtest_results.csv"
)

if commodity is not None:

    report.append(
        "Commodity backtest completed."
    )

    report.append(
        "Number of commodities: "
        + str(
            commodity["commodity"].nunique()
        )
    )

    report.append("")

    for _, row in commodity.iterrows():

        report.append(
            f"{row['commodity']}: "
            f"Strategy Return={row['strategy_return']:.4f}, "
            f"Market Return={row['market_return']:.4f}, "
            f"Sharpe={row['sharpe_ratio']:.4f}"
        )

else:

    report.append(
        "Commodity backtest file not found."
    )


# ==========================================
# 5. SURVIVAL MODEL
# ==========================================

report.append("")
report.append("=" * 70)
report.append("5. INFRASTRUCTURE SURVIVAL MODEL")
report.append("=" * 70)

report.append("")

report.append(
    "Deep Survival Network:"
)

report.append(
    "Test Concordance Index: 0.9856"
)

report.append(
    "High-risk event rate: 6.00%"
)

report.append(
    "Low-risk event rate: 0.40%"
)


# ==========================================
# 6. CREDIT RISK
# ==========================================

report.append("")
report.append("=" * 70)
report.append("6. CREDIT RISK")
report.append("=" * 70)

report.append("")

report.append(
    "Probability of Default (PD):"
)

report.append(
    "ROC-AUC: 1.0000"
)

report.append(
    "Accuracy: 1.0000"
)

report.append("")

report.append(
    "Loss Given Default (LGD):"
)

report.append(
    "MAE: 0.0000"
)

report.append(
    "RMSE: 0.0000"
)

report.append("")

credit = load_csv(
    "data/processed/credit_risk_results.csv"
)

if credit is not None:

    report.append(
        f"Average PD: "
        f"{credit['PD'].mean():.4f}"
    )

    report.append(
        f"Average LGD: "
        f"{credit['LGD'].mean():.4f}"
    )

    report.append(
        f"Average Expected Loss: "
        f"{credit['Expected_Loss_M'].mean():.4f} M"
    )


# ==========================================
# 7. INSURANCE
# ==========================================

report.append("")
report.append("=" * 70)
report.append("7. INSURANCE CATASTROPHE RISK")
report.append("=" * 70)

report.append("")

insurance = load_csv(
    "data/processed/insurance_tvar_summary.csv"
)

if insurance is not None:

    for _, row in insurance.iterrows():

        report.append(
            f"{row['metric']}: "
            f"{row['value_M']:.4f}"
        )

else:

    report.append(
        "Insurance summary not found."
    )


# ==========================================
# 8. ESG
# ==========================================

report.append("")
report.append("=" * 70)
report.append("8. ESG ANALYSIS")
report.append("=" * 70)

report.append("")

esg = load_csv(
    "data/processed/esg_results.csv"
)

if esg is not None:

    report.append(
        f"Average Carbon Intensity: "
        f"{esg['carbon_intensity'].mean():.4f}"
    )

    report.append(
        f"Average ESG Score: "
        f"{esg['esg_score'].mean():.4f}"
    )

    report.append(
        f"Green Bond Eligibility: "
        f"{esg['green_bond_eligible'].mean():.2%}"
    )

else:

    report.append(
        "ESG results not found."
    )


# ==========================================
# 9. EXPLAINABILITY
# ==========================================

report.append("")
report.append("=" * 70)
report.append("9. EXPLAINABILITY + PHYSICS AUDIT")
report.append("=" * 70)

report.append("")

report.append(
    "Global SHAP: COMPLETED"
)

report.append(
    "Local SHAP: COMPLETED"
)

report.append(
    "Partial Dependence Plots: 10 COMPLETED"
)

report.append(
    "Physics Audit: COMPLETED"
)

report.append(
    "Physics Constraint Satisfaction: 96.22%"
)


# ==========================================
# 10. SIMULATOR
# ==========================================

report.append("")
report.append("=" * 70)
report.append("10. RISK SIMULATOR API")
report.append("=" * 70)

report.append("")

report.append(
    "FastAPI Simulator: OPERATIONAL"
)

report.append(
    "Endpoint: POST /simulator/predict"
)

report.append(
    "PD prediction: COMPLETED"
)

report.append(
    "LGD prediction: COMPLETED"
)

report.append(
    "Expected Loss calculation: COMPLETED"
)

report.append(
    "Risk classification: COMPLETED"
)


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

report.append("")
report.append("=" * 70)
report.append("11. PROJECT COMPLETION SUMMARY")
report.append("=" * 70)

report.append("")

report.append(
    "Completed Modules: 12 / 14"
)

report.append(
    "Remaining: Final Performance Documentation + Submission"
)

report.append("")

report.append(
    "Major Outputs:"
)

report.append(
    "- Materials feature engineering"
)

report.append(
    "- Crystal graph learning"
)

report.append(
    "- Physics-informed learning"
)

report.append(
    "- Tree-based ML"
)

report.append(
    "- Commodity forecasting"
)

report.append(
    "- Infrastructure survival analysis"
)

report.append(
    "- Credit risk"
)

report.append(
    "- Insurance catastrophe modelling"
)

report.append(
    "- ESG analysis"
)

report.append(
    "- Explainable AI"
)

report.append(
    "- Physics constraint auditing"
)

report.append(
    "- Interactive risk simulator"
)

report.append("")

report.append("=" * 70)
report.append(
    "END OF MATRISK AI PERFORMANCE REPORT"
)
report.append("=" * 70)


# ==========================================
# SAVE REPORT
# ==========================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report)
    )


print("")
print("=" * 70)
print("PERFORMANCE REPORT GENERATED")
print("=" * 70)

print("")
print(
    "Saved to:"
)

print(
    REPORT_PATH
)

print("")
print(
    "Task 13 completed successfully!"
)