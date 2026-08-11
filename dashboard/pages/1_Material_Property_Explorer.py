import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

st.set_page_config(
    page_title="Material Property Explorer",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Material Property Explorer")
st.write("Explore material properties and predict material stability.")

# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------

MODEL_PATH = "models/random_forest_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.warning(f"Model could not be loaded: {e}")

# ---------------------------------------------------------
# Input section
# ---------------------------------------------------------

st.header("Material Properties")

col1, col2, col3 = st.columns(3)

with col1:
    band_gap = st.number_input(
        "Band Gap (eV)",
        min_value=0.0,
        value=1.5
    )

with col2:
    density = st.number_input(
        "Density (g/cm³)",
        min_value=0.0,
        value=5.0
    )

with col3:
    bulk_modulus = st.number_input(
        "Bulk Modulus (GPa)",
        min_value=0.0,
        value=100.0
    )

# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------

if st.button("🔮 Predict Material Stability", type="primary"):

    if model_loaded:

        features = [[
            band_gap,
            density,
            bulk_modulus
        ]]

        try:
            prediction = model.predict(features)

            if prediction[0] == 1:
                result = "Stable"
                st.success("✅ Material predicted as STABLE")
            else:
                result = "Not Stable"
                st.error("⚠️ Material predicted as NOT STABLE")

            st.metric(
                "Prediction",
                result
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    else:
        st.error("Model could not be loaded.")

# ---------------------------------------------------------
# SHAP / Explainability
# ---------------------------------------------------------

st.header("📊 Explainability")

shap_path = (
    "data/processed/explainability/"
    "global_shap_importance.csv"
)

if os.path.exists(shap_path):

    try:
        shap_data = pd.read_csv(shap_path)

        st.subheader("Global SHAP Feature Importance")

        st.dataframe(
            shap_data.head(20),
            use_container_width=True
        )

        # Try to automatically identify columns
        numeric_columns = shap_data.select_dtypes(
            include="number"
        ).columns.tolist()

        if len(numeric_columns) >= 1:

            value_column = numeric_columns[-1]

            st.subheader("Feature Importance")

            fig = px.bar(
                shap_data.head(10),
                x=value_column,
                y=shap_data.columns[0],
                orientation="h",
                title="Top SHAP Features"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    except Exception as e:
        st.warning(
            f"SHAP results could not be displayed: {e}"
        )

else:

    st.info(
        "SHAP results file was not found."
    )

# ---------------------------------------------------------
# Dataset preview
# ---------------------------------------------------------

st.header("📁 Materials Dataset")

dataset_path = (
    "data/raw/DS1_material_properties_5500.csv"
)

if os.path.exists(dataset_path):

    try:

        df = pd.read_csv(dataset_path)

        st.write(
            f"Dataset contains **{len(df):,} material records**."
        )

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    except Exception as e:

        st.warning(
            f"Dataset could not be loaded: {e}"
        )