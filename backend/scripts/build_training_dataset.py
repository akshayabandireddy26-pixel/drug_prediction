import pandas as pd
from pathlib import Path

P = Path("data/processed")
OUT = P / "PathDSP_training_matrix.csv"

def load(path, sep=","):
    return pd.read_csv(path, sep=sep, low_memory=False)

def norm(series):
    return series.astype(str).str.strip().str.upper()

print("Loading datasets...", flush=True)

response = load(P / "gdsc2_response_matched.csv")
chem = load(P / "drug_fingerprints_by_id.csv")
dg = load(P / "netpea/DG_PID.NetPEA.zscore.txt", "\t")
exp = load(P / "EXP_PID_NES_scores.csv")
mut = load(P / "netpea/MUT_PID.NetPEA.zscore.txt", "\t")
cnv = load(P / "netpea/CNV_PID.NetPEA.zscore.txt", "\t")

# Keep only drugs with all 256 verified chemical fingerprint bits.
chem_cols = [c for c in chem.columns if c.startswith("CHEM_mBit_")]
if len(chem_cols) != 256:
    raise ValueError(f"Expected 256 CHEM features; found {len(chem_cols)}")

chem["drug_key"] = norm(chem["DRUG_NAME"])
chem[chem_cols] = chem[chem_cols].apply(pd.to_numeric, errors="coerce")
valid_chem = chem.dropna(subset=chem_cols).copy()

# Confirm duplicate drug-name records have identical fingerprints.
for name, group in valid_chem.groupby("drug_key"):
    if len(group[chem_cols].drop_duplicates()) > 1:
        raise ValueError(f"Conflicting fingerprints for {name}")

chem_features = valid_chem[["drug_key"] + chem_cols].drop_duplicates("drug_key")
print("Drugs with verified CHEM fingerprints:", len(chem_features))

def pathway_matrix(df, id_col, prefix, expected):
    if id_col not in df.columns:
        raise ValueError(f"Identifier column {id_col} not found")

    features = [c for c in df.columns if c != id_col]
    if len(features) != expected:
        raise ValueError(f"{prefix}: expected {expected} features, found {len(features)}")

    result = df[[id_col] + features].copy()
    result["join_key"] = norm(result[id_col])
    result = result.drop(columns=[id_col])
    result = result.rename(columns={c: f"{prefix}_{c}" for c in features})

    if result["join_key"].duplicated().any():
        raise ValueError(f"Duplicate identifiers in {prefix}")

    cols = [c for c in result.columns if c != "join_key"]
    result[cols] = result[cols].apply(pd.to_numeric, errors="coerce")
    if result[cols].isna().any().any():
        raise ValueError(f"Missing/non-numeric values in {prefix}")
    return result

dg = pathway_matrix(dg, dg.columns[0], "DG", 196)
exp = pathway_matrix(exp, "CELL_LINE", "EXP", 187)
mut = pathway_matrix(mut, mut.columns[0], "MUT", 196)
cnv = pathway_matrix(cnv, cnv.columns[0], "CNV", 196)

dg = dg.rename(columns={"join_key": "drug_key"})
exp = exp.rename(columns={"join_key": "cell_key"})
mut = mut.rename(columns={"join_key": "cell_key"})
cnv = cnv.rename(columns={"join_key": "cell_key"})

response = response[["DRUG_NAME", "SANGER_MODEL_ID", "LN_IC50"]].copy()
response["drug_key"] = norm(response["DRUG_NAME"])
response["cell_key"] = norm(response["SANGER_MODEL_ID"])
response["LN_IC50"] = pd.to_numeric(response["LN_IC50"], errors="raise")

print("Joining verified feature groups...", flush=True)

data = response.merge(chem_features, on="drug_key", how="inner", validate="many_to_one")
data = data.merge(dg, on="drug_key", how="inner", validate="many_to_one")
data = data.merge(exp, on="cell_key", how="inner", validate="many_to_one")
data = data.merge(mut, on="cell_key", how="inner", validate="many_to_one")
data = data.merge(cnv, on="cell_key", how="inner", validate="many_to_one")

feature_cols = (
    chem_cols
    + [c for c in data.columns if c.startswith("DG_")]
    + [c for c in data.columns if c.startswith("EXP_")]
    + [c for c in data.columns if c.startswith("MUT_")]
    + [c for c in data.columns if c.startswith("CNV_")]
)

if len(feature_cols) != 1031:
    raise ValueError(f"Expected 1,031 features, found {len(feature_cols)}")

if data[feature_cols + ["LN_IC50"]].isna().any().any():
    raise ValueError("Missing values remain; dataset not saved.")

if data.duplicated(["drug_key", "cell_key"]).any():
    raise ValueError("Duplicate drug-cell pairs after joins.")

final = data[["DRUG_NAME", "SANGER_MODEL_ID"] + feature_cols + ["LN_IC50"]].copy()
final = final.rename(columns={"DRUG_NAME": "drug", "SANGER_MODEL_ID": "cell"})
final.to_csv(OUT, index=False)

print("\n===== FINAL DATASET CREATED =====")
print("Rows:", f"{len(final):,}")
print("Unique drugs:", final["drug"].nunique())
print("Unique cell lines:", final["cell"].nunique())
print("Feature columns:", len(feature_cols))
print("Target: LN_IC50")
print("Missing values:", int(final.isna().sum().sum()))
print("Saved:", OUT)
