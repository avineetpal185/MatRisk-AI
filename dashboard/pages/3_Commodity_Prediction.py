import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Commodity Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Commodity Price Prediction")
st.write("Predict whether commodity prices are expected to increase or decrease.")

# Load trained model
model = joblib.load("models/commodity_prediction_model.pkl")

st.header("Market & Commodity Features")

col1, col2, col3 = st.columns(3)

# ============================================================
# COLUMN 1
# ============================================================

with col1:
    open_price = st.number_input("Open", value=100.0)
    high = st.number_input("High", value=105.0)
    low = st.number_input("Low", value=95.0)
    close = st.number_input("Close", value=102.0)
    volume = st.number_input("Volume", value=100000.0)

    daily_return = st.number_input("Daily Return", value=0.01)
    return_5d = st.number_input("Return 5D", value=0.02)
    return_21d = st.number_input("Return 21D", value=0.05)

    volatility_5d = st.number_input(
        "Volatility 5D Annualized",
        value=0.20
    )

    volatility_21d = st.number_input(
        "Volatility 21D Annualized",
        value=0.25
    )


# ============================================================
# COLUMN 2
# ============================================================

with col2:
    volatility_63d = st.number_input(
        "Volatility 63D Annualized",
        value=0.30
    )

    sma_21 = st.number_input(
        "SMA 21",
        value=100.0
    )

    sma_63 = st.number_input(
        "SMA 63",
        value=98.0
    )

    bollinger_upper = st.number_input(
        "Bollinger Upper",
        value=110.0
    )

    bollinger_lower = st.number_input(
        "Bollinger Lower",
        value=90.0
    )

    bollinger_z = st.number_input(
        "Bollinger Z",
        value=0.5
    )

    rsi_14 = st.number_input(
        "RSI 14",
        value=55.0
    )

    macd = st.number_input(
        "MACD",
        value=1.0
    )

    macd_signal = st.number_input(
        "MACD Signal",
        value=0.8
    )

    momentum_10d = st.number_input(
        "Momentum 10D",
        value=0.02
    )


# ============================================================
# COLUMN 3
# ============================================================

with col3:
    momentum_21d = st.number_input(
        "Momentum 21D",
        value=0.04
    )

    term_spread = st.number_input(
        "Term Spread",
        value=0.01
    )

    mqi = st.number_input(
        "MQI",
        value=0.5
    )

    supply_disruption_prob = st.number_input(
        "Supply Disruption Probability",
        min_value=0.0,
        max_value=1.0,
        value=0.10
    )

    substitution_elasticity = st.number_input(
        "Substitution Elasticity",
        value=0.5
    )

    green_premium = st.number_input(
        "Green Premium per kg",
        value=1.0
    )

    carbon_virgin = st.number_input(
        "Carbon Intensity Virgin",
        value=10.0
    )

    carbon_recycled = st.number_input(
        "Carbon Intensity Recycled",
        value=5.0
    )

    herfindahl_index = st.number_input(
        "Herfindahl Index",
        value=0.30
    )

    mqi_5d_trend = st.number_input(
        "MQI 5D Trend",
        value=0.01
    )

    mqi_21d_trend = st.number_input(
        "MQI 21D Trend",
        value=0.02
    )

    mqi_63d_trend = st.number_input(
        "MQI 63D Trend",
        value=0.03
    )


# ============================================================
# PREDICTION
# ============================================================

if st.button("📊 Predict Commodity Price", type="primary"):

    # Create input using the SAME feature names used during training
    feature_data = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,

        "daily_return": daily_return,
        "return_5d": return_5d,
        "return_21d": return_21d,

        "volatility_5d_ann": volatility_5d,
        "volatility_21d_ann": volatility_21d,
        "volatility_63d_ann": volatility_63d,

        "sma_21": sma_21,
        "sma_63": sma_63,

        "bollinger_upper": bollinger_upper,
        "bollinger_lower": bollinger_lower,
        "bollinger_z": bollinger_z,

        "rsi_14": rsi_14,

        "macd": macd,
        "macd_signal": macd_signal,

        "momentum_10d": momentum_10d,
        "momentum_21d": momentum_21d,

        "term_spread": term_spread,
        "mqi": mqi,

        "supply_disruption_prob": supply_disruption_prob,
        "substitution_elasticity": substitution_elasticity,

        "green_premium_per_kg": green_premium,

        "carbon_intensity_virgin": carbon_virgin,
        "carbon_intensity_recycled": carbon_recycled,

        "herfindahl_index": herfindahl_index,

        "mqi_5d_trend": mqi_5d_trend,
        "mqi_21d_trend": mqi_21d_trend,
        "mqi_63d_trend": mqi_63d_trend,
    }

    # Convert input into DataFrame
    input_data = pd.DataFrame([feature_data])

    # ========================================================
    # IMPORTANT:
    # Use EXACTLY the features expected by the trained model.
    # The model expects 29 features, while the dashboard
    # provides 32 possible features.
    # ========================================================

    if hasattr(model, "feature_names_in_"):

        model_features = list(model.feature_names_in_)

        input_data = input_data.reindex(
            columns=model_features,
            fill_value=0
        )

    else:
        st.error(
            "The trained model does not contain feature names. "
            "Cannot safely align input features."
        )
        st.stop()

    # Prediction
    prediction = model.predict(input_data)

    # Result
    if prediction[0] == 1:
        st.success("📈 Price Increase Expected")
    else:
        st.error("📉 Price Decrease Expected")

    # Optional debug information
    with st.expander("🔍 Model Input Details"):
        st.write(
            f"Model expects **{len(model.feature_names_in_)} features**."
        )
        st.write("Features actually sent to the model:")
        st.write(list(input_data.columns))