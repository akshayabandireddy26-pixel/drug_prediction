from pathlib import Path
import pandas as pd
import numpy as np

DATA = Path("data/processed")
NETPEA = DATA / "netpea"

def key(values):
    return values.astype(str).str.strip().str.casefold()

def load_netpea(prefix, key_name, feature_prefix):
    files = list(NETPEA.glob(prefix + "*.txt"))
    files = [f for f in files if "zscore" in f.name.lower()]

    if not files:
        raise FileNotFoundError(f"NetPEA output not found: {prefix}")

    df = pd.read_csv(files[0], sep="\t", index_col=0)
    df.index = key(pd.Series(df.index, index=df.index))
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[~df.index.duplicated(keep="first")]
    df.index.name = key_name
    df.columns = [feature_prefix + str(c).strip() for c in df.columns]
    return df

# 1. Response labels
response = pd.read_csv(DATA / "gdsc2_response_matched.csv")

response["drug_key"] = key(response["DRUG_NAME"])
response["cell_key"] = key(response["SANGER_MODEL_ID"])
response["LN_IC50"] = pd.to_numeric(response["LN_IC50"], errors="coerce")
response = response.dropna(subset=["LN_IC50"])

if response.duplicated(["drug_key", "cell_key"]).any():
    raise ValueError("Duplicate response drug-cell pairs detected.")

print("Response records:", len(response))

# 2. CHEM: use valid fingerprints across duplicate drug IDs
raw = pd.read_csv(DATA / "drug_fingerprints_by_id.csv")

chem_cols = [c for c in raw.columns if c.startswith("CHEM_mBit_")]
if len(chem_cols) != 256:
    raise ValueError(f"Expected 256 fingerprint columns; found {len(chem_cols)}")

raw["drug_key"] = key(raw["DRUG_NAME"])
raw[chem_cols] = raw[chem_cols].apply(pd.to_numeric, errors="coerce")

# Detect conflicting valid fingerprints for the same drug name
distinct = raw.groupby("drug_key")[chem_cols].nunique()
conflicts = distinct.gt(1).any(axis=1)

if conflicts.any():
    conflicts[conflicts].to_csv(DATA / "CHEM_fingerprint_conflicts.csv")
    raise ValueError(
        f"{int(conflicts.sum())} drugs have conflicting fingerprints. "
        "See CHEM_fingerprint_conflicts.csv"
    )

# Groupby first() selects the first non-null value in each column
chem = raw.groupby("drug_key")[chem_cols].first()
chem.columns = ["CHEM_" + c for c in chem.columns]

chem = chem.dropna()
print("Drugs with complete chemical fingerprints:", len(chem))

# 3. DG-Net
dg = load_netpea("DG_PID", "drug_key", "DG_")

# 4. EXP
exp = pd.read_csv(DATA / "EXP_PID_scores.csv").set_index("CELL_LINE")
exp.index = key(pd.Series(exp.index, index=exp.index))
exp = exp.apply(pd.to_numeric, errors="coerce")
exp.index.name = "cell_key"
exp.columns = ["EXP_" + str(c) for c in exp.columns]

# 5. MUT-Net and CNV-Net
mut = load_netpea("MUT_PID", "cell_key", "MUT_")
cnv = load_netpea("CNV_PID", "cell_key", "CNV_")

# 6. Verify expected feature dimensions
expected = {
    "CHEM": 256,
    "DG": 196,
    "EXP": 187,
    "MUT": 196,
    "CNV": 196,
}

actual = {
    "CHEM": len([c for c in chem.columns if c.startswith("CHEM_")]),
    "DG": len([c for c in dg.columns if c.startswith("DG_")]),
    "EXP": len([c for c in exp.columns if c.startswith("EXP_")]),
    "MUT": len([c for c in mut.columns if c.startswith("MUT_")]),
    "CNV": len([c for c in cnv.columns if c.startswith("CNV_")]),
}

if actual != expected:
    raise ValueError(f"Feature dimension mismatch: {actual}")

# 7. Integrate all groups using verified matches
matrix = response.merge(
    chem.reset_index(), on="drug_key", how="inner",
    validate="many_to_one"
)

matrix = matrix.merge(
    dg.reset_index(), on="drug_key", how="inner",
    validate="many_to_one"
)

for frame in [exp, mut, cnv]:
    matrix = matrix.merge(
        frame.reset_index(), on="cell_key", how="inner",
        validate="many_to_one"
    )

feature_cols = [
    c for c in matrix.columns
    if c.startswith(("CHEM_", "DG_", "EXP_", "MUT_", "CNV_"))
]

if matrix.duplicated(["drug_key", "cell_key"]).any():
    raise ValueError("Duplicate drug-cell pairs after integration.")

values = matrix[feature_cols].to_numpy(dtype=float)

if not np.isfinite(values).all():
    missing = matrix[feature_cols].isna().sum()
    missing = missing[missing > 0]
    missing.to_csv(DATA / "feature_matrix_missing_values.csv")
    raise ValueError("Missing or infinite values remain. Matrix not saved.")

# 8. Save final matrix
final = matrix[
    ["DRUG_NAME", "SANGER_MODEL_ID"] + feature_cols + ["LN_IC50"]
].copy()

output = DATA / "PathDSP_feature_matrix.csv"
final.to_csv(output, index=False)

report = {
    "rows": len(final),
    "unique_drugs": final["DRUG_NAME"].nunique(),
    "unique_cell_lines": final["SANGER_MODEL_ID"].nunique(),
    "CHEM_features": actual["CHEM"],
    "DG_features": actual["DG"],
    "EXP_features": actual["EXP"],
    "MUT_features": actual["MUT"],
    "CNV_features": actual["CNV"],
    "total_features": len(feature_cols),
    "missing_feature_values": int(final[feature_cols].isna().sum().sum()),
    "duplicate_drug_cell_pairs": int(
        final.duplicated(["DRUG_NAME", "SANGER_MODEL_ID"]).sum()
    ),
    "response_label": "LN_IC50",
}

pd.Series(report, name="value").to_csv(
    DATA / "feature_matrix_validation_report.csv"
)

print("\n========== FEATURE MATRIX COMPLETE ==========")
for name, value in report.items():
    print(f"{name}: {value}")

print("\nSaved:", output)
print("Validation report:", DATA / "feature_matrix_validation_report.csv")
