from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
import duckdb

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .model import PathDSPFNN
from .history import initialise_history, save_prediction, list_predictions, get_prediction
from .auth import initialise_auth, create_user, authenticate_user, issue_token, verify_token

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "artifacts/pathdsp_model"
MODEL_FILE = MODEL_DIR / "pathdsp_model.pt"
SCALER_FILE = MODEL_DIR / "feature_scaler.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"
PARQUET_FILE = ROOT / "data/processed/PathDSP_deployment.parquet"
SHAP_FILE = ROOT / "artifacts/pathdsp_explanations/global_feature_importance.csv"
VALIDATION_FILE = ROOT / "artifacts/generalisation_validation/metrics.json"

app = FastAPI(
    title="PathDSP Drug Sensitivity API",
    version="1.0.0",
    description="Research prototype. Not for clinical decisions."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

model = None
scaler = None
feature_cols = []
db = None
record_count = 0
drug_count = 0
cell_line_count = 0
metrics = {}
validation = []
shap_data = []

@app.on_event("startup")
def load_artifacts():
    initialise_history()
    initialise_auth()
    global model, scaler, feature_cols, db, record_count, drug_count, cell_line_count
    global metrics, validation, shap_data

    required = [MODEL_FILE, SCALER_FILE, PARQUET_FILE, METRICS_FILE, SHAP_FILE]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise RuntimeError("Missing project artifacts: " + ", ".join(missing))

    checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)
    feature_cols = checkpoint["input_features"]

    model = PathDSPFNN(len(feature_cols))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = joblib.load(SCALER_FILE)
    db = duckdb.connect(database=":memory:")
    columns = [
        row[0] for row in db.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [str(PARQUET_FILE)]
        ).fetchall()
    ]
    if not set(["drug", "cell", "LN_IC50"]).issubset(columns):
        raise RuntimeError("Deployment dataset is missing required columns.")

    record_count = db.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(PARQUET_FILE)]
    ).fetchone()[0]
    drug_count = db.execute(
        "SELECT COUNT(DISTINCT drug) FROM read_parquet(?)",
        [str(PARQUET_FILE)]
    ).fetchone()[0]
    cell_line_count = db.execute(
        "SELECT COUNT(DISTINCT cell) FROM read_parquet(?)",
        [str(PARQUET_FILE)]
    ).fetchone()[0]

    metrics = json.loads(METRICS_FILE.read_text())
    if VALIDATION_FILE.exists():
        validation = json.loads(VALIDATION_FILE.read_text())

    shap_df = pd.read_csv(SHAP_FILE)
    shap_data = shap_df.sort_values(
        "mean_absolute_shap", ascending=False
    ).head(20).to_dict(orient="records")

    if len(feature_cols) != 1031 or scaler.n_features_in_ != len(feature_cols):
        raise RuntimeError("Model/scaler feature count mismatch.")
    if not db:
        raise RuntimeError("Deployment database failed to initialise.")

class PredictionRequest(BaseModel):
    drug: str
    cell_line: str



# ---------------- AUTHENTICATION ----------------

security = HTTPBearer(auto_error=False)

class RegisterRequest(BaseModel):
    full_name: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

def require_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    if credentials is None:
        raise HTTPException(status_code=401, detail="Please log in.")
    user = verify_token(credentials.credentials)
    if user is None:
        raise HTTPException(status_code=401, detail="Session expired or invalid. Please log in again.")
    return user

@app.post("/api/auth/register")
def register(req: RegisterRequest):
    try:
        user = create_user(req.full_name, req.email, req.password)
        return {
            "message": "Account created successfully.",
            "user": user,
            "access_token": issue_token(user),
            "token_type": "bearer"
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/api/auth/login")
def login(req: LoginRequest):
    user = authenticate_user(req.email, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    return {
        "message": "Login successful.",
        "user": user,
        "access_token": issue_token(user),
        "token_type": "bearer"
    }

@app.get("/api/auth/me")
def current_user(user=Depends(require_user)):
    return {"user": user}

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "feature_count": len(feature_cols),
        "records": record_count if db is not None else 0
    }

@app.get("/api/dashboard")
def dashboard(user=Depends(require_user)):
    return {
        "model": "PathDSP FNN",
        "paper": "Tang & Gottlieb (2021)",
        "trained": model is not None,
        "feature_count": len(feature_cols),
        "drug_count": int(drug_count),
        "cell_line_count": int(cell_line_count),
        "records": int(record_count),
        "metrics": metrics,
        "validation": validation,
        "shap": shap_data,
        "note": "Research prototype; not for clinical decisions."
    }

@app.get("/api/options")
def options(user=Depends(require_user)):
    return {
        "drugs": [r[0] for r in db.execute(
            "SELECT DISTINCT drug FROM read_parquet(?) WHERE drug IS NOT NULL ORDER BY drug",
            [str(PARQUET_FILE)]
        ).fetchall()],
        "cell_lines": [r[0] for r in db.execute(
            "SELECT DISTINCT cell FROM read_parquet(?) WHERE cell IS NOT NULL ORDER BY cell",
            [str(PARQUET_FILE)]
        ).fetchall()]
    }

@app.get("/api/compare")
def compare_drugs(cell_line: str, user=Depends(require_user)):
    rows = db.execute(
        "SELECT * FROM read_parquet(?) WHERE CAST(cell AS VARCHAR) = ?",
        [str(PARQUET_FILE), cell_line]
    ).fetchdf()

    if rows.empty:
        raise HTTPException(
            status_code=404,
            detail="Cell line not found in the prepared research dataset."
        )

    rows = rows.drop_duplicates(subset=["drug"]).copy()

    try:
        x = rows[feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite feature values.")
        scaled = scaler.transform(x)

        with torch.no_grad():
            predictions = model(
                torch.tensor(scaled, dtype=torch.float32)
            ).cpu().numpy().reshape(-1)

        rows["predicted_ln_ic50"] = predictions

        results = [
            {
                "rank": rank,
                "drug": str(row["drug"]),
                "predicted_ln_ic50": float(row["predicted_ln_ic50"]),
                "measured_ln_ic50": float(row["LN_IC50"])
            }
            for rank, (_, row) in enumerate(
                rows.sort_values("predicted_ln_ic50", ascending=True).iterrows(),
                start=1
            )
        ]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}")

    return {
        "cell_line": cell_line,
        "count": len(results),
        "ranking_basis": "Predicted LN_IC50, ascending",
        "interpretation": "Lower predicted LN_IC50 suggests greater predicted sensitivity within this research model.",
        "warning": "Research-only ranking. These drug–cell-line pairs may have been included in model training. This is not a clinical treatment recommendation.",
        "results": results
    }


@app.post("/api/predict")
def predict(req: PredictionRequest, user=Depends(require_user)):
    matches = db.execute(
        "SELECT * FROM read_parquet(?) WHERE CAST(drug AS VARCHAR) = ? AND CAST(cell AS VARCHAR) = ? LIMIT 1",
        [str(PARQUET_FILE), req.drug, req.cell_line]
    ).fetchdf()

    if matches.empty:
        raise HTTPException(
            status_code=404,
            detail="This drug–cell-line pair is not present in the prepared research dataset."
        )

    row = matches.iloc[0]
    try:
        x = row[feature_cols].to_numpy(dtype=np.float32).reshape(1, -1)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite feature values.")
        scaled = scaler.transform(x)
        with torch.no_grad():
            value = float(model(torch.tensor(scaled, dtype=torch.float32)).item())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    history_record = save_prediction(
        user["id"], req.drug, req.cell_line, value, float(row["LN_IC50"])
    )

    return {
        "history_id": history_record["id"],
        "drug": req.drug,
        "cell_line": req.cell_line,
        "predicted_log_ic50": value,
        "actual_log_ic50": float(row["LN_IC50"]),
        "interpretation": "Prediction is on the trained LN_IC50 scale. This pair belongs to the prepared research cohort; it may have been included in model training."
    }

@app.get("/api/shap")
def shap(user=Depends(require_user)):
    return {"features": shap_data}


@app.get("/api/history")
def prediction_history(search: str = "", user=Depends(require_user)):
    records = list_predictions(user["id"], search)
    return {"count": len(records), "history": records}


@app.get("/api/history/{record_id}")
def prediction_history_detail(record_id: str, user=Depends(require_user)):
    record = get_prediction(record_id, user["id"])
    if record is None:
        raise HTTPException(status_code=404, detail="History record not found.")
    return record


@app.get("/api/history/export.csv")
def export_prediction_history(user=Depends(require_user)):
    import csv
    import io

    records = list_predictions(user["id"])
    output = io.StringIO()
    columns = [
        "id", "created_at", "drug", "cell_line",
        "predicted_ln_ic50", "actual_ln_ic50", "model_name", "note"
    ]
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(records)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pathdsp_prediction_history.csv"}
    )


# Serve the React frontend from the same Render service.
FRONTEND_DIST = ROOT / "frontend" / "dist"

if FRONTEND_DIST.exists():
    app.mount(
        "/",
        StaticFiles(directory=FRONTEND_DIST, html=True),
        name="frontend"
    )
