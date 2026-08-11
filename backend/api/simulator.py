import os
import joblib
import numpy as np
import pandas as pd

from fastapi import APIRouter
from pydantic import BaseModel


router = APIRouter(
    prefix="/simulator",
    tags=["Simulator"]
)


# ==========================================
# MODEL PATHS
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)


# ==========================================
# LOAD MODELS
# ==========================================

pd_model = None
lgd_model = None
credit_scaler = None


def load_models():

    global pd_model
    global lgd_model
    global credit_scaler

    pd_path = os.path.join(
        MODELS_DIR,
        "pd_model.pkl"
    )

    lgd_path = os.path.join(
        MODELS_DIR,
        "lgd_model.pkl"
    )

    scaler_path = os.path.join(
        MODELS_DIR,
        "credit_risk_scaler.pkl"
    )

    if os.path.exists(pd_path):

        pd_model = joblib.load(
            pd_path
        )

    if os.path.exists(lgd_path):

        lgd_model = joblib.load(
            lgd_path
        )

    if os.path.exists(scaler_path):

        credit_scaler = joblib.load(
            scaler_path
        )


load_models()


# ==========================================
# INPUT
# ==========================================

class CreditInput(BaseModel):

    age_years: float
    design_life_years: float

    condition_rating: float

    corrosion_rate_mm_yr: float

    adt: float

    deck_area_sqft: float

    tensile_strength_MPa: float

    yield_strength_MPa: float

    paris_C: float

    paris_m: float

    original_thickness_mm: float

    remaining_thickness_mm: float

    fatigue_cycles_millions: float

    replacement_cost_M: float

    loan_outstanding_M: float

    insurance_premium_K_yr: float

    year_built: float


# ==========================================
# SIMULATOR
# ==========================================

@router.post("/predict")
def predict_credit_risk(
    data: CreditInput
):

    if (
        pd_model is None
        or lgd_model is None
        or credit_scaler is None
    ):

        return {
            "error":
            "Credit risk models not loaded"
        }


    # --------------------------------------
    # BUILD INPUT
    # --------------------------------------

    input_data = pd.DataFrame([{

        "year_built":
            data.year_built,

        "age_years":
            data.age_years,
            
        "design_life_years":
            data.design_life_years,

        "corrosion_rate_mm_yr":
            data.corrosion_rate_mm_yr,

        "condition_rating":
            data.condition_rating,

        "adt":
            data.adt,

        "deck_area_sqft":
            data.deck_area_sqft,

        "tensile_strength_MPa":
            data.tensile_strength_MPa,

        "yield_strength_MPa":
            data.yield_strength_MPa,

        "paris_C":
            data.paris_C,

        "paris_m":
            data.paris_m,

        "original_thickness_mm":
            data.original_thickness_mm,

        "remaining_thickness_mm":
            data.remaining_thickness_mm,

        "fatigue_cycles_millions":
            data.fatigue_cycles_millions,

        "replacement_cost_M":
            data.replacement_cost_M,

        "loan_outstanding_M":
            data.loan_outstanding_M,

        "insurance_premium_K_yr":
            data.insurance_premium_K_yr

    }])


    # --------------------------------------
    # CLEAN
    # --------------------------------------

    input_data = input_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    input_data = input_data.fillna(0)


    # --------------------------------------
    # PD
    # --------------------------------------

    scaled_input = credit_scaler.transform(
        input_data
    )

    pd_probability = float(
        pd_model.predict_proba(
            scaled_input
        )[0][1]
    )


    # --------------------------------------
    # LGD
    # --------------------------------------

    lgd_prediction = float(
        lgd_model.predict(
            input_data
        )[0]
    )

    lgd_prediction = float(
        np.clip(
            lgd_prediction,
            0,
            1
        )
    )


    # --------------------------------------
    # EXPECTED LOSS
    # --------------------------------------

    exposure = (
        data.loan_outstanding_M
    )

    expected_loss = (
        pd_probability
        * lgd_prediction
        * exposure
    )


    # --------------------------------------
    # RISK LEVEL
    # --------------------------------------

    if pd_probability >= 0.70:

        risk_level = "High"

    elif pd_probability >= 0.30:

        risk_level = "Medium"

    else:

        risk_level = "Low"


    # --------------------------------------
    # RESPONSE
    # --------------------------------------

    return {

        "probability_of_default":
            round(
                pd_probability,
                4
            ),

        "loss_given_default":
            round(
                lgd_prediction,
                4
            ),

        "exposure_M":
            round(
                exposure,
                4
            ),

        "expected_loss_M":
            round(
                expected_loss,
                4
            ),

        "risk_level":
            risk_level
    }