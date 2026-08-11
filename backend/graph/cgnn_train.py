import pandas as pd
import torch
import torch.nn as nn

from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from sklearn.metrics import mean_absolute_error

from crystal_graph import formula_to_graph


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "data/raw/DS1_material_properties_5500.csv"

TARGET_COLUMNS = [
    "formation_energy_per_atom_eV",
    "band_gap_eV",
    "bulk_modulus_GPa",
    "shear_modulus_GPa"
]

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001


# ==========================================
# LOAD DATA
# ==========================================

print("Loading DS-1 dataset...")

df = pd.read_csv(DATA_PATH)

df = df.dropna(
    subset=TARGET_COLUMNS
).reset_index(drop=True)

print("Dataset shape:", df.shape)


# ==========================================
# TARGET NORMALIZATION VALUES
# ==========================================

target_values = df[TARGET_COLUMNS].values.astype(float)

target_mean = torch.tensor(
    target_values.mean(axis=0),
    dtype=torch.float
)

target_std = torch.tensor(
    target_values.std(axis=0),
    dtype=torch.float
)

# Prevent division by zero
target_std[target_std == 0] = 1.0


print("\nTarget means:")
print(target_mean)

print("\nTarget standard deviations:")
print(target_std)


# ==========================================
# CREATE GRAPHS
# ==========================================

print("\nCreating crystal graphs...")

graphs = []

for _, row in df.iterrows():

    try:

        graph = formula_to_graph(
            row["formula"]
        )

        target = torch.tensor(
            row[TARGET_COLUMNS].values.astype(float),
            dtype=torch.float
        )

        # Normalize target
        target = (
            target - target_mean
        ) / target_std

        graph.y = target.unsqueeze(0)

        graphs.append(graph)

    except Exception as e:

        print(
            "Skipping:",
            row["formula"],
            "Error:",
            e
        )


print(
    "Graphs created:",
    len(graphs)
)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

split_index = int(
    0.8 * len(graphs)
)

train_graphs = graphs[:split_index]
test_graphs = graphs[split_index:]

print(
    "Training graphs:",
    len(train_graphs)
)

print(
    "Testing graphs:",
    len(test_graphs)
)


train_loader = DataLoader(
    train_graphs,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# CGNN MODEL
# ==========================================

class CGNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = GCNConv(
            5,
            64
        )

        self.conv2 = GCNConv(
            64,
            64
        )

        self.conv3 = GCNConv(
            64,
            32
        )

        self.fc1 = nn.Linear(
            32,
            32
        )

        self.fc2 = nn.Linear(
            32,
            4
        )

        self.relu = nn.ReLU()


    def forward(
        self,
        x,
        edge_index,
        batch
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = self.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        x = self.relu(x)

        x = self.conv3(
            x,
            edge_index
        )

        x = self.relu(x)

        x = global_mean_pool(
            x,
            batch
        )

        x = self.fc1(x)

        x = self.relu(x)

        x = self.fc2(x)

        return x


# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "\nUsing device:",
    device
)


# ==========================================
# MODEL
# ==========================================

model = CGNN().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.MSELoss()


# ==========================================
# TRAIN
# ==========================================

print("\nStarting CGNN training...\n")


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for batch in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        prediction = model(
            batch.x,
            batch.edge_index,
            batch.batch
        )

        loss = criterion(
            prediction,
            batch.y
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()


    average_loss = (
        total_loss /
        len(train_loader)
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {average_loss:.6f}"
    )


# ==========================================
# EVALUATION
# ==========================================

print("\nEvaluating CGNN...")

model.eval()

all_predictions = []
all_targets = []

with torch.no_grad():

    for batch in test_loader:

        batch = batch.to(device)

        prediction = model(
            batch.x,
            batch.edge_index,
            batch.batch
        )

        all_predictions.append(
            prediction.cpu()
        )

        all_targets.append(
            batch.y.cpu()
        )


predictions = torch.cat(
    all_predictions,
    dim=0
)

targets = torch.cat(
    all_targets,
    dim=0
)


# ==========================================
# CONVERT BACK TO ORIGINAL SCALE
# ==========================================

predictions_original = (
    predictions * target_std
) + target_mean

targets_original = (
    targets * target_std
) + target_mean


# ==========================================
# MAE FOR EACH PROPERTY
# ==========================================

print("\n================================")
print("CGNN RESULTS")
print("================================")


for i, column in enumerate(
    TARGET_COLUMNS
):

    mae = mean_absolute_error(
        targets_original[:, i].numpy(),
        predictions_original[:, i].numpy()
    )

    print(
        f"{column} MAE: {mae:.6f}"
    )


overall_mae = mean_absolute_error(
    targets_original.numpy(),
    predictions_original.numpy()
)

print(
    f"\nOverall MAE: {overall_mae:.6f}"
)


# ==========================================
# SAVE MODEL
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "target_mean": target_mean,
        "target_std": target_std
    },
    "models/cgnn_model.pth"
)

print(
    "\nCGNN model saved to:"
)

print(
    "models/cgnn_model.pth"
)

print(
    "\nCGNN evaluation completed successfully!"
)   