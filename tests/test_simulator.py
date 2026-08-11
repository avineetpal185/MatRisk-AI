from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def valid_payload():
    return {
        "age_years": 30,
        "design_life_years": 75,
        "condition_rating": 6.5,
        "corrosion_rate_mm_yr": 0.08,
        "adt": 25000,
        "deck_area_sqft": 50000,
        "tensile_strength_MPa": 500,
        "yield_strength_MPa": 350,
        "paris_C": 0.00001,
        "paris_m": 3.0,
        "original_thickness_mm": 20,
        "remaining_thickness_mm": 17,
        "fatigue_cycles_millions": 2.5,
        "replacement_cost_M": 1.5,
        "loan_outstanding_M": 0.6,
        "insurance_premium_K_yr": 25,
        "year_built": 1996
    }


def test_docs():
    response = client.get("/docs")
    assert response.status_code == 200


def test_openapi():
    response = client.get("/openapi.json")
    assert response.status_code == 200


def test_simulator_endpoint():
    response = client.post(
        "/simulator/predict",
        json=valid_payload()
    )

    assert response.status_code == 200

    result = response.json()

    assert "probability_of_default" in result
    assert "loss_given_default" in result
    assert "exposure_M" in result
    assert "expected_loss_M" in result
    assert "risk_level" in result


def test_simulator_values():
    response = client.post(
        "/simulator/predict",
        json=valid_payload()
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["probability_of_default"] <= 1
    assert 0 <= result["loss_given_default"] <= 1
    assert result["exposure_M"] >= 0
    assert result["expected_loss_M"] >= 0


def test_simulator_risk_level():
    response = client.post(
        "/simulator/predict",
        json=valid_payload()
    )

    assert response.status_code == 200

    result = response.json()

    assert result["risk_level"] in [
        "Low",
        "Medium",
        "High"
    ]


def test_invalid_request():
    response = client.post(
        "/simulator/predict",
        json={}
    )

    assert response.status_code == 422
    
def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Welcome to MatRisk AI"
def test_material_prediction():
    payload = {
        "band_gap_eV": 1.5,
        "density_g_cm3": 5.0,
        "bulk_modulus_GPa": 100.0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "prediction" in response.json()
    
def test_infrastructure_prediction():
    payload = {
        "age_years": 25,
        "design_life_years": 75,
        "corrosion_rate_mm_yr": 0.05,
        "condition_rating": 3.5,
        "adt": 10000,
        "deck_area_sqft": 50000,
        "tensile_strength_MPa": 400,
        "yield_strength_MPa": 250,
        "original_thickness_mm": 20,
        "remaining_thickness_mm": 18,
        "fatigue_cycles_millions": 2,
        "replacement_cost_M": 5,
        "loan_outstanding_M": 2,
        "insurance_premium_K_yr": 50
    }

    response = client.post("/predict-infrastructure", json=payload)

    assert response.status_code == 200
    assert "prediction" in response.json()
    
def test_commodity_prediction():
    payload = {
        "open": 100,
        "high": 105,
        "low": 98,
        "close": 103,
        "volume": 100000,
        "daily_return": 0.01,
        "return_5d": 0.03,
        "return_21d": 0.05,
        "volatility_5d_ann": 0.20,
        "volatility_21d_ann": 0.25,
        "volatility_63d_ann": 0.30,
        "sma_21": 101,
        "sma_63": 99,
        "bollinger_upper": 110,
        "bollinger_lower": 90,
        "bollinger_z": 0.5,
        "rsi_14": 55,
        "macd": 1.2,
        "macd_signal": 1.0,
        "momentum_10d": 0.02,
        "momentum_21d": 0.04,
        "term_spread": 2,
        "mqi": 0.5,
        "supply_disruption_prob": 0.1,
        "substitution_elasticity": 0.5,
        "green_premium_per_kg": 0.2,
        "carbon_intensity_virgin": 10,
        "carbon_intensity_recycled": 5,
        "herfindahl_index": 0.3,
        "mqi_5d_trend": 0.01,
        "mqi_21d_trend": 0.02,
        "mqi_63d_trend": 0.03
    }

    response = client.post("/predict-commodity", json=payload)

    assert response.status_code == 200
    assert "prediction" in response.json()
    
def test_element_price_prediction():
    payload = {
        "price_usd_per_kg": 100,
        "base_price": 95,
        "monthly_return": 0.02,
        "return_lag_1": 0.01,
        "return_lag_3": 0.02,
        "return_lag_6": 0.03,
        "return_mean_3": 0.02,
        "return_mean_6": 0.025,
        "element": "Cu"
    }

    response = client.post("/predict-element-price", json=payload)

    assert response.status_code == 200
    assert "prediction" in response.json()