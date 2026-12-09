from pathlib import Path
import pandas as pd
import numpy as np

data = Path("data/processed")

missing_file = data / "feature_matrix_missing_values.csv"
matrix_file = data / "PathDSP_feature_matrix.csv"

if not missing_file.exists():
    raise FileNotFoundError("Missing-value report not found.")

missing = pd.read_csv(missing_file)

print("\n========== MISSING VALUE REPORT ==========")
print(missing.to_string(index=False))

# Reconstruct the integrated rows for diagnosis
response = pd.read_csv(data / "gdsc2_response_matched.csv")
dg = pd.read_csv(data / "netpea/DG_PID.NetPEA.zscore.txt", sep="\t", index_col=0)
exp = pd.read_csv(data / "EXP_PID_scores.csv")
mut = pd.read_csv(data / "netpea/MUT_PID.NetPEA.zscore.txt", sep="\t", index_col=0)
cnv = pd.read_csv(data / "netpea/CNV_PID.NetPEA.zscore.txt", sep="\t", index_col=0)

def key(x):
    return x.astype(str).str.strip().str.casefold()

response["drug_key"] = key(response["DRUG_NAME"])
response["cell_key"] = key(response["SANGER_MODEL_ID"])

exp = exp.set_index("CELL_LINE")

for frame in [dg, exp, mut, cnv]:
    frame.index = key(pd.Series(frame.index, index=frame.index))

print("\n========== SOURCE MATRIX CHECK ==========")

for name, frame in [
    ("DG-Net", dg),
    ("EXP", exp),
    ("MUT-Net", mut),
    ("CNV-Net", cnv),
]:
    values = frame.apply(pd.to_numeric, errors="coerce")
    missing_count = int(values.isna().sum().sum())
    infinite_count = int(
        np.isinf(values.to_numpy(dtype=float)).sum()
    )

    print(f"\n{name}")
    print("Rows:", len(values))
    print("Columns:", len(values.columns))
    print("Missing values:", missing_count)
    print("Infinite values:", infinite_count)

    bad = values.isna().sum()
    bad = bad[bad > 0].sort_values(ascending=False)

    if len(bad):
        print("Columns with missing values:")
        print(bad.head(20).to_string())

print("\n========== CNV CELL LINE CHECK ==========")
response_cells = set(response["cell_key"])
cnv_cells = set(cnv.index)

print("Response cell lines:", len(response_cells))
print("CNV cell lines:", len(cnv_cells))
print("Response cell lines without CNV scores:",
      len(response_cells - cnv_cells))

print("\n========== DIAGNOSTIC COMPLETE ==========")
