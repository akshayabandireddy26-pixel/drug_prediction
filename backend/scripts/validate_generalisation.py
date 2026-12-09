from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path.cwd()
DATA = ROOT / "data/processed/PathDSP_training_matrix.csv"
OUT = ROOT / "artifacts/generalisation_validation"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

df = pd.read_csv(DATA)
target_col = "LN_IC50"
drug_col = next(
    (c for c in ["DRUG_NAME", "drug", "drug_name"] if c in df.columns),
    None
)
cell_col = next(
    (c for c in ["SANGER_MODEL_ID", "cell", "cell_line", "cell_line_name"] if c in df.columns),
    None
)
if drug_col is None or cell_col is None:
    raise ValueError(f"Could not identify drug/cell columns. Available columns: {df.columns.tolist()}")

group_columns = {
    "unseen_drugs": drug_col,
    "unseen_cell_lines": cell_col
}

feature_cols = [
    c for c in df.select_dtypes(include=[np.number]).columns
    if c != target_col
]
if not feature_cols:
    raise ValueError("No numeric feature columns found.")

X = df[feature_cols].to_numpy(dtype=np.float32)
y = df[target_col].to_numpy(dtype=np.float32)

class PathDSPNet(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 1000), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(1000, 800), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(800, 500), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(500, 100), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(100, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

def split_groups(indices, groups, test_size):
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=SEED
    )
    a, b = next(splitter.split(indices, groups=groups))
    return indices[a], indices[b]

def run_validation(label, group_column):
    print(f"\n===== {label.upper()} =====")
    groups = df[group_column].astype(str).to_numpy()
    all_idx = np.arange(len(df))

    trainval_idx, test_idx = split_groups(
        all_idx, groups, 0.20
    )
    train_idx, val_idx = split_groups(
        trainval_idx, groups[trainval_idx], 0.15
    )

    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])
    test_groups = set(groups[test_idx])

    assert not train_groups.intersection(val_groups)
    assert not train_groups.intersection(test_groups)
    assert not val_groups.intersection(test_groups)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx]).astype(np.float32)
    X_val = scaler.transform(X[val_idx]).astype(np.float32)
    X_test = scaler.transform(X[test_idx]).astype(np.float32)

    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    train_ds = TensorDataset(
        torch.tensor(X_train), torch.tensor(y_train)
    )
    train_loader = DataLoader(
        train_ds, batch_size=128, shuffle=True
    )

    model = PathDSPNet(len(feature_cols)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0004)
    loss_fn = nn.MSELoss()

    val_tensor = torch.tensor(X_val, device=device)
    val_y_tensor = torch.tensor(y_val, device=device)

    best_loss = float("inf")
    best_state = None
    patience = 12
    waiting = 0
    best_epoch = 0

    for epoch in range(1, 151):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(
                model(val_tensor), val_y_tensor
            ).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            best_epoch = epoch
            waiting = 0
        else:
            waiting += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | validation MSE: {val_loss:.5f}")

        if waiting >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        predictions = model(
            torch.tensor(X_test, device=device)
        ).cpu().numpy()

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    pearson = float(np.corrcoef(y_test, predictions)[0, 1])

    result = {
        "validation": label,
        "group_column": group_column,
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(val_idx)),
        "test_rows": int(len(test_idx)),
        "train_groups": len(train_groups),
        "validation_groups": len(val_groups),
        "test_groups": len(test_groups),
        "best_epoch": best_epoch,
        "test_MAE": float(mae),
        "test_RMSE": float(rmse),
        "test_R2": float(r2),
        "test_Pearson": pearson
    }

    print("\nTest results:")
    print(json.dumps(result, indent=2))

    pd.DataFrame({
        "actual_LN_IC50": y_test,
        "predicted_LN_IC50": predictions,
        group_column: groups[test_idx]
    }).to_csv(OUT / f"{label}_predictions.csv", index=False)

    return result

results = []
for label, column in group_columns.items():
    results.append(run_validation(label, column))

with open(OUT / "metrics.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n===== VALIDATION COMPLETED =====")
print("Results saved in:", OUT)
