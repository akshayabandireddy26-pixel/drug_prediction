import pandas as pd
from pathlib import Path

P = Path("data/processed")

files = {
    "CHEM": (P / "drug_fingerprints_by_id.csv", ","),
    "DG-Net": (P / "netpea/DG_PID.NetPEA.zscore.txt", "\t"),
    "EXP": (P / "EXP_PID_NES_scores.csv", ","),
    "MUT-Net": (P / "netpea/MUT_PID.NetPEA.zscore.txt", "\t"),
    "CNV-Net": (P / "netpea/CNV_PID.NetPEA.zscore.txt", "\t"),
}

for name, (path, sep) in files.items():
    df = pd.read_csv(path, sep=sep, low_memory=False)
    feature_cols = [
        c for c in df.columns
        if c.startswith(("CHEM_mBit_", "PID_", "DG_", "EXP_", "MUT_", "CNV_"))
    ]
    if not feature_cols:
        feature_cols = [c for c in df.columns if c != df.columns[0]]

    missing = df[feature_cols].isna()
    print(f"\n===== {name} =====")
    print("Rows:", len(df), "| Features:", len(feature_cols))
    print("Missing values:", int(missing.sum().sum()))
    print("Rows with missing:", int(missing.any(axis=1).sum()))
    print("Columns with missing:", int(missing.any(axis=0).sum()))

    if missing.any().any():
        print("Most affected features:")
        print(missing.sum().sort_values(ascending=False).head(10).to_string())
        print("Example affected rows:")
        print(df.loc[missing.any(axis=1)].head(8).iloc[:, :8].to_string(index=False))

print("\nDiagnostic finished.")
