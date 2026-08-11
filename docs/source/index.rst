MatRisk AI Documentation
========================

MatRisk AI is an AI-driven risk analytics platform for materials,
commodities, and infrastructure risk analysis.

Overview
--------

The project combines machine learning, deep learning,
physics-informed modelling, financial risk analysis,
insurance risk, ESG analysis, and explainable AI.

Main Modules
------------

* Matminer feature engineering
* Crystal Graph Neural Network (CGNN)
* Physics-Informed Neural Network (PINN)
* XGBoost and LightGBM
* Commodity forecasting and backtesting
* Deep Survival Network
* Credit risk modelling
* Insurance catastrophe risk
* ESG analysis
* SHAP and PDP explainability
* Physics auditing
* FastAPI risk simulator

API
---

The simulator provides the following endpoint::

    POST /simulator/predict

The endpoint returns:

* Probability of Default
* Loss Given Default
* Exposure
* Expected Loss
* Risk Level

Datasets
--------

DS-1 contains 5,500 materials records.

DS-2 contains historical commodity market records.

DS-3 contains 5,000 infrastructure records.

Model Results
-------------

CGNN
~~~~

Overall test MAE: 27.135792

PINN
~~~~

Physics constraint satisfaction: 100%.

Deep Survival
~~~~~~~~~~~~~

Test Concordance Index: 0.9856.

Physics Audit
~~~~~~~~~~~~~

Physics constraint satisfaction: 96.22%.

Running the API
---------------

From the project root::

    venv\Scripts\activate
    uvicorn backend.main:app --reload

The API documentation is available at::

    http://127.0.0.1:8000/docs