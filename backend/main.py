from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.api.simulator import router as simulator_router
import joblib
import pandas as pd


# Create FastAPI application
app = FastAPI()
app.include_router(
    simulator_router
)


# Allow React frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# LOAD TRAINED MODELS
# =========================================================

# DS-1: Material Stability
model = joblib.load(
    "models/random_forest_model.pkl"
)

# DS-2 + DS-4: Commodity + Cross-Domain
commodity_model = joblib.load(
    "models/commodity_crossdomain_model.pkl"
)

# DS-3: Infrastructure Risk
infrastructure_model = joblib.load(
    "models/infrastructure_risk_model.pkl"
)

# DS-5: Element Price
element_price_model = joblib.load(
    "models/element_price_model.pkl"
)

# DS-6: Historical Failure
historical_failure_model = joblib.load(
    "models/historical_failure_model.pkl"
)

print("All trained models loaded successfully!")


# =========================================================
# DS-1 INPUT
# =========================================================

class MaterialInput(BaseModel):
    band_gap_eV: float
    density_g_cm3: float
    bulk_modulus_GPa: float


# =========================================================
# DS-6 INPUT
# =========================================================

class HistoricalFailureInput(BaseModel):
    age_at_event_years: float
    corrosion_rate_mm_yr: float
    replacement_value_USD: float
    repair_cost_USD: float
    loss_ratio: float
    warning_lead_months: float
    
class InfrastructureInput(BaseModel):
    age_years: float
    design_life_years: float
    corrosion_rate_mm_yr: float
    condition_rating: float
    adt: float
    deck_area_sqft: float
    tensile_strength_MPa: float
    yield_strength_MPa: float
    original_thickness_mm: float
    remaining_thickness_mm: float
    fatigue_cycles_millions: float
    replacement_cost_M: float
    loan_outstanding_M: float
    insurance_premium_K_yr: float
    
class CommodityInput(BaseModel):
    open: float
    high: float
    low: float
    close: float
    volume: float
    daily_return: float
    return_5d: float
    return_21d: float
    volatility_5d_ann: float
    volatility_21d_ann: float
    volatility_63d_ann: float
    sma_21: float
    sma_63: float
    bollinger_upper: float
    bollinger_lower: float
    bollinger_z: float
    rsi_14: float
    macd: float
    macd_signal: float
    momentum_10d: float
    momentum_21d: float
    term_spread: float
    mqi: float
    supply_disruption_prob: float
    substitution_elasticity: float
    green_premium_per_kg: float
    carbon_intensity_virgin: float
    carbon_intensity_recycled: float
    herfindahl_index: float
    mqi_5d_trend: float
    mqi_21d_trend: float
    mqi_63d_trend: float
    
class ElementPriceInput(BaseModel):
    element: str
    price_usd_per_kg: float
    base_price: float
    monthly_return: float
    return_lag_1: float
    return_lag_3: float
    return_lag_6: float
    return_mean_3: float
    return_mean_6: float


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():
    return {
        "message": "Welcome to MatRisk AI"
    }


# =========================================================
# DS-1: MATERIAL STABILITY PREDICTION
# =========================================================

@app.post("/predict")
def predict(data: MaterialInput):

    features = [[
        data.band_gap_eV,
        data.density_g_cm3,
        data.bulk_modulus_GPa
    ]]

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "Stable"
    else:
        result = "Not Stable"

    return {
        "prediction": result
    }


# =========================================================
# DS-6: HISTORICAL FAILURE PREDICTION
# =========================================================

@app.post("/predict-failure")
def predict_failure(data: HistoricalFailureInput):

    features = [[
        data.age_at_event_years,
        data.corrosion_rate_mm_yr,
        data.replacement_value_USD,
        data.repair_cost_USD,
        data.loss_ratio,
        data.warning_lead_months
    ]]

    prediction = historical_failure_model.predict(features)

    if prediction[0] == 1:
        result = "Failure was predicted"
    else:
        result = "Failure was not predicted"

    return {
        "prediction": result
    }
    
@app.post("/predict-infrastructure")
def predict_infrastructure(data: InfrastructureInput):

    features = [[
        data.age_years,
        data.design_life_years,
        data.corrosion_rate_mm_yr,
        data.condition_rating,
        data.adt,
        data.deck_area_sqft,
        data.tensile_strength_MPa,
        data.yield_strength_MPa,
        data.original_thickness_mm,
        data.remaining_thickness_mm,
        data.fatigue_cycles_millions,
        data.replacement_cost_M,
        data.loan_outstanding_M,
        data.insurance_premium_K_yr
    ]]

    prediction = infrastructure_model.predict(features)

    if prediction[0] == 1:
        result = "Structurally Deficient"
    else:
        result = "Structurally Safe"

    return {
        "prediction": result
    }
    
@app.post("/predict-commodity")
def predict_commodity(data: CommodityInput):

    features = [[
        data.open,
        data.high,
        data.low,
        data.close,
        data.volume,
        data.daily_return,
        data.return_5d,
        data.return_21d,
        data.volatility_5d_ann,
        data.volatility_21d_ann,
        data.volatility_63d_ann,
        data.sma_21,
        data.sma_63,
        data.bollinger_upper,
        data.bollinger_lower,
        data.bollinger_z,
        data.rsi_14,
        data.macd,
        data.macd_signal,
        data.momentum_10d,
        data.momentum_21d,
        data.term_spread,
        data.mqi,
        data.supply_disruption_prob,
        data.substitution_elasticity,
        data.green_premium_per_kg,
        data.carbon_intensity_virgin,
        data.carbon_intensity_recycled,
        data.herfindahl_index,
        data.mqi_5d_trend,
        data.mqi_21d_trend,
        data.mqi_63d_trend
    ]]

    prediction = commodity_model.predict(features)

    if prediction[0] == 1:
        result = "Price Increase Expected"
    else:
        result = "Price Decrease Expected"

    return {
        "prediction": result
    }
    
@app.post("/predict-element-price")
def predict_element_price(data: ElementPriceInput):

    # Create dataframe with the basic DS-5 values
    input_data = pd.DataFrame([{
        "price_usd_per_kg": data.price_usd_per_kg,
        "base_price": data.base_price,
        "monthly_return": data.monthly_return,
        "return_lag_1": data.return_lag_1,
        "return_lag_3": data.return_lag_3,
        "return_lag_6": data.return_lag_6,
        "return_mean_3": data.return_mean_3,
        "return_mean_6": data.return_mean_6
    }])

    # Add all element columns expected by the trained model
    model_columns = element_price_model.feature_names_in_

    for column in model_columns:
        if column.startswith("element_"):
            input_data[column] = 0

    # Set the selected element to 1
    element_column = "element_" + data.element

    if element_column in input_data.columns:
        input_data[element_column] = 1

    # Make sure columns are in exactly the same order
    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    prediction = element_price_model.predict(input_data)

    if prediction[0] == 1:
        result = "Price Increase Expected"
    else:
        result = "Price Decrease Expected"

    return {
        "prediction": result
    }