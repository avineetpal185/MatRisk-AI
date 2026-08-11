import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Infrastructure Risk",
    page_icon="🏗️",
    layout="wide"
)

st.title("🏗️ Infrastructure Risk Explorer")
st.write("Predict whether an infrastructure asset is structurally safe or deficient.")

# Load model
model = joblib.load("models/infrastructure_risk_model.pkl")

st.header("Infrastructure Properties")

col1, col2, col3 = st.columns(3)

with col1:
    age_years = st.number_input("Age (years)", min_value=0.0, value=20.0)
    design_life_years = st.number_input("Design Life (years)", min_value=1.0, value=50.0)
    corrosion_rate = st.number_input(
        "Corrosion Rate (mm/year)",
        min_value=0.0,
        value=0.5
    )
    condition_rating = st.number_input(
        "Condition Rating",
        min_value=0.0,
        max_value=10.0,
        value=7.0
    )

with col2:
    adt = st.number_input("ADT", min_value=0.0, value=10000.0)
    deck_area = st.number_input(
        "Deck Area (sqft)",
        min_value=0.0,
        value=50000.0
    )
    tensile_strength = st.number_input(
        "Tensile Strength (MPa)",
        min_value=0.0,
        value=400.0
    )
    yield_strength = st.number_input(
        "Yield Strength (MPa)",
        min_value=0.0,
        value=250.0
    )

with col3:
    original_thickness = st.number_input(
        "Original Thickness (mm)",
        min_value=0.0,
        value=20.0
    )
    remaining_thickness = st.number_input(
        "Remaining Thickness (mm)",
        min_value=0.0,
        value=18.0
    )
    fatigue_cycles = st.number_input(
        "Fatigue Cycles (millions)",
        min_value=0.0,
        value=2.0
    )
    replacement_cost = st.number_input(
        "Replacement Cost (M)",
        min_value=0.0,
        value=10.0
    )

loan_outstanding = st.number_input(
    "Loan Outstanding (M)",
    min_value=0.0,
    value=5.0
)

insurance_premium = st.number_input(
    "Insurance Premium (K/year)",
    min_value=0.0,
    value=100.0
)

if st.button("🔍 Predict Infrastructure Risk", type="primary"):

    features = [[
        age_years,
        design_life_years,
        corrosion_rate,
        condition_rating,
        adt,
        deck_area,
        tensile_strength,
        yield_strength,
        original_thickness,
        remaining_thickness,
        fatigue_cycles,
        replacement_cost,
        loan_outstanding,
        insurance_premium
    ]]

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("⚠️ Structurally Deficient")
    else:
        st.success("✅ Structurally Safe")