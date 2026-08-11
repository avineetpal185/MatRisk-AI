import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Element Price Prediction",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Element Price Prediction")
st.write("Predict whether the selected element price is expected to increase or decrease.")

# Load trained model
model = joblib.load("models/element_price_model.pkl")

st.header("Element Market Features")

col1, col2 = st.columns(2)

with col1:
    element = st.selectbox(
        "Select Element",
        [
            "Al",
            "Fe",
            "Cu",
            "Ni",
            "Co",
            "Li",
            "Zn",
            "Mg",
            "Ti",
            "Cr",
            "Mn",
            "Mo",
            "W",
            "Sn",
            "Pb"
        ]
    )

    price_usd_per_kg = st.number_input(
        "Price (USD/kg)",
        min_value=0.0,
        value=10.0
    )

    base_price = st.number_input(
        "Base Price",
        min_value=0.0,
        value=10.0
    )

    monthly_return = st.number_input(
        "Monthly Return",
        value=0.01
    )

with col2:
    return_lag_1 = st.number_input(
        "Return Lag 1",
        value=0.01
    )

    return_lag_3 = st.number_input(
        "Return Lag 3",
        value=0.02
    )

    return_lag_6 = st.number_input(
        "Return Lag 6",
        value=0.03
    )

    return_mean_3 = st.number_input(
        "Return Mean 3",
        value=0.01
    )

    return_mean_6 = st.number_input(
        "Return Mean 6",
        value=0.02
    )


if st.button("📊 Predict Element Price", type="primary"):

    # Create dataframe with the basic DS-5 values
    input_data = pd.DataFrame([{
        "price_usd_per_kg": price_usd_per_kg,
        "base_price": base_price,
        "monthly_return": monthly_return,
        "return_lag_1": return_lag_1,
        "return_lag_3": return_lag_3,
        "return_lag_6": return_lag_6,
        "return_mean_3": return_mean_3,
        "return_mean_6": return_mean_6
    }])

    # Get exact columns used during model training
    model_columns = model.feature_names_in_

    # Create element one-hot columns
    for column in model_columns:
        if column.startswith("element_"):
            input_data[column] = 0

    # Select the chosen element
    element_column = "element_" + element

    if element_column in input_data.columns:
        input_data[element_column] = 1

    # Make sure columns are in exactly the same order
    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Prediction
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("📈 Price Increase Expected")
    else:
        st.error("📉 Price Decrease Expected")