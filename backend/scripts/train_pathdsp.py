import json
import copy
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path("data/processed")
ARTIFACTS = Path("artifacts/pathdsp_model")
ARTIFACTS.mkdir(parents=True, exist_ok=True)

DATA = BASE / "PathDSP_training_matrix.csv"
print("Loading training dataset...", flush=True)
df = pd.read_csv(DATA)

feature_cols = [
    c for c in df.columns
    if c not in ["drug", "cell", "LN_IC50"]
]
X = df[feature_cols].to_numpy(dtype=np.float32)
y = df["LN_IC50"].to_numpy(dtype=np.float32)

if X.shape[1] != 1031:
    raise ValueError(f"Expected 1031 features, found {X.shape[1]}")
if not np.isfinite(X).all() or not np.isfinite(y).all():
    raise ValueError("Non-finite values found in training data.")

# Random pair split; shared drugs/cells can occur across splits.
indices = np.arange(len(y))
train_idx, test_idx = train_test_split(
    indices, test_size=0.20, random_state=SEED
)
train_idx, val_idx = train_test_split(
    train_idx, test_size=0.125, random_state=SEED
)

# Fit preprocessing on training data only.
scaler = StandardScaler()
X_train = scaler.fit_transform(X[train_idx]).astype(np.float32)
X_val = scaler.transform(X[val_idx]).astype(np.float32)
X_test = scaler.transform(X[test_idx]).astype(np.float32)

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print("Training device:", device, flush=True)
print(
    f"Rows: train={len(train_idx):,}, "
    f"validation={len(val_idx):,}, test={len(test_idx):,}",
    flush=True
)

class PathDSPNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 1000),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(1000, 800),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(800, 500),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(500, 100),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(100, 1)
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)

def make_loader(features, targets, shuffle):
    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(targets)
    )
    return DataLoader(
        dataset, batch_size=128, shuffle=shuffle, num_workers=0
    )

train_loader = make_loader(X_train, y_train, True)
val_loader = make_loader(X_val, y_val, False)

model = PathDSPNet(X.shape[1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0004)
loss_fn = nn.MSELoss()

best_val = float("inf")
best_state = None
patience = 12
wait = 0
max_epochs = 150

def evaluate_loss(loader):
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            total_loss += loss.item() * len(yb)
            total_count += len(yb)
    return total_loss / total_count

print("\nStarting neural-network training...", flush=True)

for epoch in range(1, max_epochs + 1):
    model.train()
    running_loss = 0.0
    count = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * len(yb)
        count += len(yb)

    train_loss = running_loss / count
    val_loss = evaluate_loss(val_loader)

    print(
        f"Epoch {epoch:03d}/{max_epochs} | "
        f"train MSE={train_loss:.5f} | val MSE={val_loss:.5f}",
        flush=True
    )

    if val_loss < best_val:
        best_val = val_loss
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if wait >= patience:
        print("Early stopping: validation loss did not improve.", flush=True)
        break

if best_state is None:
    raise RuntimeError("Training did not produce a model.")

model.load_state_dict(best_state)
model.eval()

def predict(features):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(features), 512):
            batch = torch.from_numpy(
                features[start:start + 512]
            ).to(device)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs)

predictions = predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
r2 = r2_score(y_test, predictions)
pearson = float(np.corrcoef(y_test, predictions)[0, 1])

torch.save(
    {
        "model_state_dict": model.cpu().state_dict(),
        "input_features": feature_cols,
        "architecture": [1000, 800, 500, 100],
        "dropout": 0.1
    },
    ARTIFACTS / "pathdsp_model.pt"
)
joblib.dump(scaler, ARTIFACTS / "feature_scaler.joblib")

metrics = {
    "seed": SEED,
    "device": str(device),
    "rows_total": int(len(df)),
    "train_rows": int(len(train_idx)),
    "validation_rows": int(len(val_idx)),
    "test_rows": int(len(test_idx)),
    "drug_count": int(df["drug"].nunique()),
    "cell_line_count": int(df["cell"].nunique()),
    "feature_count": int(len(feature_cols)),
    "epochs_completed": int(epoch),
    "best_validation_mse": float(best_val),
    "test_MAE": float(mae),
    "test_RMSE": float(rmse),
    "test_R2": float(r2),
    "test_Pearson_correlation": pearson,
    "split_method": "random drug-cell pair split",
    "scaling": "StandardScaler fitted on training split only"
}

with open(ARTIFACTS / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

pd.DataFrame({
    "actual_LN_IC50": y_test,
    "predicted_LN_IC50": predictions
}).to_csv(ARTIFACTS / "test_predictions.csv", index=False)

print("\n===== TRAINING COMPLETE =====")
for name, value in metrics.items():
    print(f"{name}: {value}")
print("\nSaved model and evaluation files in:", ARTIFACTS)
