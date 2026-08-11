# MatRisk AI

MatRisk AI is an AI-driven risk analytics platform for materials, commodities, and infrastructure.

The project combines machine learning, deep learning, physics-informed modelling, financial risk analysis, insurance risk, ESG analysis, explainable AI, and an interactive risk simulator.

---

## Project Overview

MatRisk AI works across three major datasets:

- **DS-1:** Materials
- **DS-2:** Commodity markets
- **DS-3:** Infrastructure / bridges

The system produces predictions and risk analytics using multiple machine learning and deep learning approaches.

---

## Main Components

### 1. Materials Intelligence

- Matminer / Magpie feature engineering
- Crystal Graph Neural Network (CGNN)
- Physics-Informed Neural Network (PINN)
- XGBoost
- LightGBM
- SHAP explainability
- Partial Dependence Plots
- Physics constraint auditing
- ESG analysis

### 2. Commodity Intelligence

- Commodity price feature engineering
- XGBoost forecasting
- LightGBM forecasting
- Historical backtesting
- Strategy return analysis
- Sharpe ratio analysis

### 3. Infrastructure Risk

- Deep Survival Network
- Probability of Default (PD)
- Loss Given Default (LGD)
- Expected Loss calculation
- Insurance catastrophe modelling
- VaR and TVaR analysis

### 4. Risk Simulator

FastAPI-based simulator for infrastructure credit-risk prediction.

Endpoint:

```text
POST /simulator/predict

---

## Project Structure

```text
MatRisk-AI/
│
├── backend/
│   ├── api/
│   ├── graph/
│   ├── feature_engineering/
│   └── pinn/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── tree/
│   ├── commodity/
│   ├── cgnn/
│   └── ...
│
├── reports/
│
├── README.md
└── ...