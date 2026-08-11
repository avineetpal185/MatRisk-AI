import streamlit as st
import joblib

st.set_page_config(
    page_title="Historical Failure Prediction",
    page_icon="⚠️",
    layout="wide"
)

st.title("⚠️ Historical Failure Prediction")
st.write("Predict whether a historical infrastructure failure is likely.")

model = joblib.load("models/historical_failure_model.pkl")

st.header("Failure Risk Features")

col1, col2 = st.columns(2)

with col1:
    age_at_event_years = st.number_input(
        "Age at Event (years)",
        min_value=0.0,
        value=20.0
    )

    corrosion_rate_mm_yr = st.number_input(
        "Corrosion Rate (mm/year)",
        min_value=0.0,
        value=0.5
    )

    replacement_value_USD = st.number_input(
        "Replacement Value (USD)",
        min_value=0.0,
        value=1000000.0
    )

with col2:
    repair_cost_USD = st.number_input(
        "Repair Cost (USD)",
        min_value=0.0,
        value=100000.0
    )

    loss_ratio = st.number_input(
        "Loss Ratio",
        min_value=0.0,
        value=0.10
    )

    warning_lead_months = st.number_input(
        "Warning Lead (months)",
        min_value=0.0,
        value=6.0
    )


if st.button("🔍 Predict Failure Risk", type="primary"):

    features = [[
        age_at_event_years,
        corrosion_rate_mm_yr,
        replacement_value_USD,
        repair_cost_USD,
        loss_ratio,
        warning_lead_months
    ]]

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("⚠️ Failure Was Predicted")
    else:
        st.success("✅ Failure Was Not Predicted")