import os
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "data/raw/DS2_commodity_prices_10yr.csv"

TARGET = "next_day_return"

TEST_SIZE = 0.20

TRANSACTION_COST = 0.001


# ==========================================
# LOAD DATA
# ==========================================

print("Loading DS-2 commodity dataset...")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["commodity", "date"]
).reset_index(drop=True)

print("Dataset shape:", df.shape)

print(
    "Commodities:",
    df["commodity"].unique()
)


# ==========================================
# CREATE NEXT-DAY TARGET
# ==========================================

df[TARGET] = (
    df.groupby("commodity")["daily_return"]
    .shift(-1)
)


# ==========================================
# FEATURE COLUMNS
# ==========================================

exclude_columns = [
    "date",
    "commodity",
    TARGET,

    # Current/future price values are excluded
    # to avoid directly predicting from the target.
    "open",
    "high",
    "low",
    "close"
]


feature_columns = [

    column

    for column in df.columns

    if column not in exclude_columns

    and pd.api.types.is_numeric_dtype(
        df[column]
    )
]


print(
    "\nNumber of features:",
    len(feature_columns)
)

print(
    "Features:",
    feature_columns
)


# ==========================================
# CLEAN DATA
# ==========================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=[TARGET]
).reset_index(drop=True)

for column in feature_columns:

    df[column] = df[column].fillna(
        df[column].median()
    )


# ==========================================
# WALK-FORWARD SPLIT
# ==========================================

split_date = df["date"].quantile(
    1 - TEST_SIZE
)

train_df = df[
    df["date"] < split_date
].copy()

test_df = df[
    df["date"] >= split_date
].copy()


print("\n==============================")
print("WALK-FORWARD SPLIT")
print("==============================")

print(
    "Train rows:",
    len(train_df)
)

print(
    "Test rows:",
    len(test_df)
)

print(
    "Train end:",
    train_df["date"].max()
)

print(
    "Test start:",
    test_df["date"].min()
)


X_train = train_df[
    feature_columns
]

y_train = train_df[
    TARGET
]

X_test = test_df[
    feature_columns
]

y_test = test_df[
    TARGET
]


# ==========================================
# XGBOOST
# ==========================================

print("\nTraining XGBoost...")

xgb_model = XGBRegressor(

    n_estimators=300,

    max_depth=6,

    learning_rate=0.03,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)


xgb_model.fit(
    X_train,
    y_train
)


xgb_prediction = xgb_model.predict(
    X_test
)


# ==========================================
# LIGHTGBM
# ==========================================

print("Training LightGBM...")

lgb_model = LGBMRegressor(

    n_estimators=300,

    max_depth=6,

    learning_rate=0.03,

    num_leaves=31,

    subsample=0.8,

    colsample_bytree=0.8,

    random_state=42,

    verbosity=-1
)


lgb_model.fit(
    X_train,
    y_train
)


lgb_prediction = lgb_model.predict(
    X_test
)


# ==========================================
# MODEL EVALUATION
# ==========================================

xgb_mae = mean_absolute_error(
    y_test,
    xgb_prediction
)

xgb_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        xgb_prediction
    )
)


lgb_mae = mean_absolute_error(
    y_test,
    lgb_prediction
)

lgb_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        lgb_prediction
    )
)


print("\n==============================")
print("MODEL RESULTS")
print("==============================")

print(
    f"XGBoost MAE : {xgb_mae:.6f}"
)

print(
    f"XGBoost RMSE: {xgb_rmse:.6f}"
)

print(
    f"LightGBM MAE : {lgb_mae:.6f}"
)

print(
    f"LightGBM RMSE: {lgb_rmse:.6f}"
)


# ==========================================
# BACKTEST USING XGBOOST
# ==========================================

backtest = test_df[
    [
        "date",
        "commodity",
        TARGET
    ]
].copy()

backtest["prediction"] = xgb_prediction


# Long when predicted return > 0
backtest["signal"] = (
    backtest["prediction"] > 0
).astype(int)


# ==========================================
# TRANSACTION COST
# ==========================================

backtest["position_change"] = (

    backtest
    .groupby("commodity")["signal"]
    .diff()
    .abs()
    .fillna(0)
)


backtest["strategy_return"] = (

    backtest["signal"]
    * backtest[TARGET]

    - TRANSACTION_COST
    * backtest["position_change"]
)


# ==========================================
# PERFORMANCE BY COMMODITY
# ==========================================

print("\n==============================")
print("WALK-FORWARD BACKTEST")
print("==============================")


results = []


for commodity, group in backtest.groupby(
    "commodity"
):

    group = group.sort_values("date")

    strategy_returns = group[
        "strategy_return"
    ]

    market_returns = group[
        TARGET
    ]


    cumulative_strategy = (
        1 + strategy_returns
    ).prod() - 1


    cumulative_market = (
        1 + market_returns
    ).prod() - 1


    volatility = (
        strategy_returns.std()
        * np.sqrt(252)
    )


    if volatility > 0:

        sharpe = (
            strategy_returns.mean()
            / strategy_returns.std()
            * np.sqrt(252)
        )

    else:

        sharpe = 0.0


    results.append({

        "commodity": commodity,

        "strategy_return":
            cumulative_strategy,

        "market_return":
            cumulative_market,

        "annualized_volatility":
            volatility,

        "sharpe_ratio":
            sharpe
    })


results_df = pd.DataFrame(
    results
)


print(
    results_df.to_string(
        index=False
    )
)


# ==========================================
# OVERALL BACKTEST
# ==========================================

overall_strategy = (
    1 + backtest["strategy_return"]
).prod() - 1


overall_market = (
    1 + backtest[TARGET]
).prod() - 1


print("\n==============================")

print(
    f"Overall Strategy Return: "
    f"{overall_strategy:.4%}"
)

print(
    f"Overall Market Return: "
    f"{overall_market:.4%}"
)

print("==============================")


# ==========================================
# SAVE MODELS
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)

os.makedirs(
    "data/processed",
    exist_ok=True
)


joblib.dump(
    xgb_model,
    "models/commodity_xgboost_model.pkl"
)


joblib.dump(
    lgb_model,
    "models/commodity_lightgbm_model.pkl"
)


results_df.to_csv(
    "data/processed/commodity_backtest_results.csv",
    index=False
)


backtest.to_csv(
    "data/processed/commodity_walk_forward_predictions.csv",
    index=False
)


print("\n================================")
print("TASK 6 COMPLETED")
print("================================")

print(
    "XGBoost saved:"
)

print(
    "models/commodity_xgboost_model.pkl"
)

print(
    "\nLightGBM saved:"
)

print(
    "models/commodity_lightgbm_model.pkl"
)

print(
    "\nBacktest saved:"
)

print(
    "data/processed/commodity_backtest_results.csv"
)