import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "data/raw/DS3_infrastructure_bridges_5000.csv"

DURATION_COLUMN = "age_years"
EVENT_COLUMN = "structurally_deficient"

EPOCHS = 100
LEARNING_RATE = 0.001


# ==========================================
# LOAD DATA
# ==========================================

print("Loading DS-3 infrastructure dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# NUMERIC FEATURES
# ==========================================

exclude_columns = [
    "bridge_id",
    "bridge_type",
    "material",
    "location",
    "corrosion_environment",
    "last_inspection_date",
    DURATION_COLUMN,
    EVENT_COLUMN
]


feature_columns = []

for column in df.columns:

    if column not in exclude_columns:

        if pd.api.types.is_numeric_dtype(df[column]):

            feature_columns.append(column)


X = df[feature_columns].copy()

duration = df[DURATION_COLUMN].copy()

event = df[EVENT_COLUMN].copy()


# ==========================================
# CLEAN DATA
# ==========================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(
    X.median(numeric_only=True)
)

valid = (
    duration.notna()
    & event.notna()
)

X = X.loc[valid].reset_index(drop=True)

duration = duration.loc[valid].reset_index(drop=True)

event = event.loc[valid].reset_index(drop=True)


print("Usable rows:", len(X))
print("Number of features:", X.shape[1])


# ==========================================
# TRAIN / TEST
# ==========================================

X_train, X_test, time_train, time_test, event_train, event_test = train_test_split(

    X,
    duration,
    event,

    test_size=0.2,

    random_state=42,

    stratify=event
)


# ==========================================
# SCALE FEATURES
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

time_train = torch.tensor(
    time_train.values,
    dtype=torch.float32
)

time_test = torch.tensor(
    time_test.values,
    dtype=torch.float32
)

event_train = torch.tensor(
    event_train.values,
    dtype=torch.float32
)

event_test = torch.tensor(
    event_test.values,
    dtype=torch.float32
)


# ==========================================
# DEEP SURVIVAL NETWORK
# ==========================================

class SurvivalNetwork(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )


    def forward(self, x):

        return self.network(x).squeeze(-1)


# ==========================================
# COX PH LOSS
# ==========================================

def cox_ph_loss(
    risk,
    time,
    event
):

    order = torch.argsort(
        time,
        descending=True
    )

    risk = risk[order]

    event = event[order]

    log_cumulative_hazard = torch.logcumsumexp(
        risk,
        dim=0
    )

    partial_likelihood = (
        risk - log_cumulative_hazard
    )

    event_count = event.sum()

    if event_count == 0:

        return torch.tensor(
            0.0,
            requires_grad=True
        )

    return -(
        partial_likelihood * event
    ).sum() / event_count


# ==========================================
# MODEL
# ==========================================

model = SurvivalNetwork(
    X_train.shape[1]
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# TRAINING
# ==========================================

print("\nStarting Deep Survival training...\n")


for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    risk = model(
        X_train
    )

    loss = cox_ph_loss(
        risk,
        time_train,
        event_train
    )

    loss.backward()

    optimizer.step()


    if (
        epoch == 0
        or (epoch + 1) % 10 == 0
    ):

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Cox Loss: {loss.item():.6f}"
        )


# ==========================================
# EVALUATION
# ==========================================

print("\nEvaluating survival model...")

model.eval()

with torch.no_grad():

    train_risk = model(
        X_train
    )

    test_risk = model(
        X_test
    )


# ==========================================
# CONCORDANCE INDEX
# ==========================================

def concordance_index(
    time,
    risk,
    event
):

    time = time.numpy()

    risk = risk.numpy()

    event = event.numpy()

    concordant = 0.0

    comparable = 0.0

    n = len(time)

    for i in range(n):

        for j in range(n):

            if i == j:
                continue

            if event[i] == 1 and time[i] < time[j]:

                comparable += 1

                if risk[i] > risk[j]:

                    concordant += 1

                elif risk[i] == risk[j]:

                    concordant += 0.5


    if comparable == 0:

        return 0.0

    return concordant / comparable


c_index = concordance_index(
    time_test,
    test_risk,
    event_test
)


print("\n================================")
print("DEEP SURVIVAL RESULTS")
print("================================")

print(
    f"Test Concordance Index: {c_index:.4f}"
)


# ==========================================
# RISK GROUPS
# ==========================================

risk_values = test_risk.numpy()

median_risk = np.median(
    risk_values
)

high_risk = (
    risk_values >= median_risk
)

low_risk = (
    risk_values < median_risk
)


high_event_rate = (
    event_test.numpy()[high_risk].mean()
)

low_event_rate = (
    event_test.numpy()[low_risk].mean()
)


print(
    f"High-risk event rate: "
    f"{high_event_rate:.4f}"
)

print(
    f"Low-risk event rate: "
    f"{low_event_rate:.4f}"
)


# ==========================================
# SAVE MODEL
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": X_train.shape[1],
        "feature_columns": feature_columns
    },
    "models/deep_survival_model.pth"
)


print(
    "\nModel saved to:"
)

print(
    "models/deep_survival_model.pth"
)

print(
    "\nDeep Survival training completed successfully!"
)