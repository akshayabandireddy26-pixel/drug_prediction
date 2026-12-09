import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
import joblib
from .model import PathDSPFNN

TARGET = "drug_response"
ID_COLS = ["drug", "cell"]

def metrics(y, p):
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
        "PCC": float(pearsonr(y, p).statistic) if len(y) > 1 else None
    }

def fit_one(Xtr, ytr, Xva, yva, epochs=500, batch_size=8, lr=0.0004, patience=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PathDSPFNN(Xtr.shape[1]).to(device)
    opt = torch.optim.Adamax(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    train_dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                        torch.tensor(ytr.reshape(-1,1), dtype=torch.float32)),
                          batch_size=batch_size, shuffle=True)
    xv = torch.tensor(Xva, dtype=torch.float32, device=device)
    yv = torch.tensor(yva.reshape(-1,1), dtype=torch.float32, device=device)
    best, best_state, wait = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = torch.sqrt(loss_fn(model(xb), yb) + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 5)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = torch.sqrt(loss_fn(model(xv), yv) + 1e-6).item()
        if val < best:
            best, wait = val, 0
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    if best_state: model.load_state_dict(best_state)
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="../artifacts")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=500)
    args = ap.parse_args()
    df = pd.read_csv(args.input)
    missing = [c for c in ID_COLS+[TARGET] if c not in df.columns]
    if missing: raise ValueError(f"Missing required columns: {missing}")
    feature_cols = [c for c in df.columns if c not in ID_COLS+[TARGET]]
    if not feature_cols: raise ValueError("No model feature columns found.")
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf], np.nan)
    y = pd.to_numeric(df[TARGET], errors="coerce")
    keep = y.notna() & X.notna().all(axis=1)
    X, y = X.loc[keep].to_numpy(dtype=np.float32), y.loc[keep].to_numpy(dtype=np.float32)
    if len(y) < 10: raise ValueError("Need at least 10 complete drug-cell samples.")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    all_scores=[]
    for rep in range(args.repeats):
        kf=KFold(n_splits=10, shuffle=True, random_state=42+rep)
        fold_scores=[]
        for fold,(tr,va) in enumerate(kf.split(X),1):
            scaler=StandardScaler().fit(X[tr])
            xs_tr=scaler.transform(X[tr]); xs_va=scaler.transform(X[va])
            model=fit_one(xs_tr,y[tr],xs_va,y[va],epochs=args.epochs)
            model.eval()
            with torch.no_grad():
                pred=model(torch.tensor(xs_va,dtype=torch.float32)).cpu().numpy().ravel()
            fold_scores.append(metrics(y[va],pred))
        all_scores.extend(fold_scores)
    # Fit deployment model on all rows with scaler; reserve last 10% as early-stop validation
    rng=np.random.default_rng(42); idx=rng.permutation(len(y)); cut=max(1,int(.9*len(y)))
    tr,va=idx[:cut],idx[cut:]
    if len(va)==0: va=tr[-1:]; tr=tr[:-1]
    scaler=StandardScaler().fit(X[tr])
    model=fit_one(scaler.transform(X[tr]),y[tr],scaler.transform(X[va]),y[va],epochs=args.epochs)
    torch.save({"state_dict":model.state_dict(),"input_dim":len(feature_cols),"feature_cols":feature_cols},out/"pathdsp_fnn.pt")
    joblib.dump(scaler,out/"scaler.joblib")
    report={"n_samples":len(y),"n_features":len(feature_cols),"cv_repeats":args.repeats,
            "fold_metrics":all_scores,
            "mean_metrics":{k:float(np.mean([m[k] for m in all_scores if m[k] is not None])) for k in ["MAE","RMSE","R2","PCC"]}}
    (out/"evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report["mean_metrics"],indent=2))
if __name__=="__main__": main()
