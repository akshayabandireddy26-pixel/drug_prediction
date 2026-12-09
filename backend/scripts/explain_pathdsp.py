import joblib
import numpy as np
import pandas as pd
import torch
import shap
from pathlib import Path
from torch import nn

BASE = Path("data/processed")
ART = Path("artifacts/pathdsp_model")
OUT = Path("artifacts/pathdsp_explanations")
OUT.mkdir(parents=True, exist_ok=True)

class PathDSPNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 1000), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(1000, 800), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(800, 500), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(500, 100), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(100, 1)
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)

# SHAP wrapper: return [batch, 1], not [batch].
class SHAPWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        return self.base_model(x).unsqueeze(1)

print("Loading model and data...", flush=True)

df = pd.read_csv(BASE / "PathDSP_training_matrix.csv")
checkpoint = torch.load(
    ART / "pathdsp_model.pt",
    map_location="cpu",
    weights_only=False
)
scaler = joblib.load(ART / "feature_scaler.joblib")
feature_cols = checkpoint["input_features"]

model = PathDSPNet(len(feature_cols))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

wrapped_model = SHAPWrapper(model)
wrapped_model.eval()

X = df[feature_cols].to_numpy(dtype=np.float32)
X = scaler.transform(X).astype(np.float32)

rng = np.random.default_rng(42)
background_idx = rng.choice(len(X), size=40, replace=False)
explain_idx = rng.choice(len(X), size=100, replace=False)

background = torch.tensor(X[background_idx], dtype=torch.float32)
explain = torch.tensor(X[explain_idx], dtype=torch.float32)

print("Calculating SHAP values...", flush=True)
explainer = shap.DeepExplainer(wrapped_model, background)
values = explainer.shap_values(explain)

if isinstance(values, list):
    values = values[0]

values = np.asarray(values)
if values.ndim == 3:
    values = values[:, :, 0]

if values.shape != (len(explain_idx), len(feature_cols)):
    raise ValueError(f"Unexpected SHAP shape: {values.shape}")

importance = np.abs(values).mean(axis=0)
summary = pd.DataFrame({
    "feature": feature_cols,
    "mean_absolute_shap": importance
}).sort_values("mean_absolute_shap", ascending=False)

summary.to_csv(OUT / "global_feature_importance.csv", index=False)
pd.DataFrame(values, columns=feature_cols).to_csv(
    OUT / "shap_values_sample.csv", index=False
)
pd.DataFrame(X[explain_idx], columns=feature_cols).to_csv(
    OUT / "explained_feature_values.csv", index=False
)

print("\n===== TOP 20 SHAP FEATURES =====")
print(summary.head(20).to_string(index=False))
print("\nExplained samples:", len(explain_idx))
print("Background samples:", len(background_idx))
print("SHAP output shape:", values.shape)
print("Saved results to:", OUT)
