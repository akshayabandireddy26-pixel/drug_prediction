import pandas as pd
from pathlib import Path

P = Path("data/processed")

def read(path, sep=","):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep=sep, low_memory=False)

def norm(x):
    return str(x).strip().upper()

print("Loading project datasets...", flush=True)

response = read(P / "gdsc2_response_matched.csv")
drugs = read(P / "drug_list.csv")
chem = read(P / "drug_fingerprints_by_id.csv")
dg = read(P / "netpea/DG_PID.NetPEA.zscore.txt", "\t")
exp = read(P / "EXP_PID_NES_scores.csv")
mut = read(P / "netpea/MUT_PID.NetPEA.zscore.txt", "\t")
cnv = read(P / "netpea/CNV_PID.NetPEA.zscore.txt", "\t")

# Drug ID-to-name mapping
drug_map = drugs[["DRUG_ID", "DRUG_NAME"]].drop_duplicates()
drug_map["DRUG_ID"] = drug_map["DRUG_ID"].astype(str)
drug_map["DRUG_NAME_KEY"] = drug_map["DRUG_NAME"].map(norm)

chem["DRUG_ID"] = chem["DRUG_ID"].astype(str)
chem_ids = set(chem["DRUG_ID"])
chem_names = set(
    drug_map[drug_map["DRUG_ID"].isin(chem_ids)]["DRUG_NAME_KEY"]
)

# Response identifiers
response["DRUG_NAME_KEY"] = response["DRUG_NAME"].map(norm)
response["CELL_KEY"] = response["SANGER_MODEL_ID"].map(norm)

# First column of each NetPEA / pathway matrix is its sample identifier
def sample_keys(df):
    first = df.columns[0]
    return set(df[first].dropna().map(norm)) - {"GROUP", "NAN", ""}

dg_drugs = sample_keys(dg)
exp_cells = sample_keys(exp)
mut_cells = sample_keys(mut)
cnv_cells = sample_keys(cnv)

response_drugs = set(response["DRUG_NAME_KEY"])
response_cells = set(response["CELL_KEY"])

print("\n===== DATASET DIMENSIONS =====")
for name, df in [
    ("Response", response), ("Drug list", drugs), ("CHEM", chem),
    ("DG-Net", dg), ("EXP", exp), ("MUT-Net", mut), ("CNV-Net", cnv)
]:
    print(f"{name:12s}: {df.shape}")

print("\n===== IDENTIFIER COLUMNS =====")
print("Response:", response.columns.tolist())
print("Drug list:", drugs.columns.tolist())
print("CHEM:", chem.columns.tolist()[:8])
print("DG-Net first column:", dg.columns[0])
print("EXP first column:", exp.columns[0])
print("MUT-Net first column:", mut.columns[0])
print("CNV-Net first column:", cnv.columns[0])

print("\n===== COVERAGE AGAINST RESPONSE DATA =====")
print("Unique response drug names:", len(response_drugs))
print("Unique response cell lines:", len(response_cells))
print("Response records:", len(response))

checks = {
    "CHEM drugs": response_drugs & chem_names,
    "DG-Net drugs": response_drugs & dg_drugs,
    "EXP cell lines": response_cells & exp_cells,
    "MUT-Net cell lines": response_cells & mut_cells,
    "CNV-Net cell lines": response_cells & cnv_cells,
}

for label, matched in checks.items():
    total = len(response_drugs) if "drugs" in label else len(response_cells)
    print(f"{label:20s}: {len(matched):4d} / {total}")

# Calculate exact response-pair coverage without merging features yet.
coverage = response[["DRUG_NAME", "SANGER_MODEL_ID"]].drop_duplicates().copy()
coverage["drug_key"] = coverage["DRUG_NAME"].map(norm)
coverage["cell_key"] = coverage["SANGER_MODEL_ID"].map(norm)

coverage["CHEM"] = coverage["drug_key"].isin(chem_names)
coverage["DG"] = coverage["drug_key"].isin(dg_drugs)
coverage["EXP"] = coverage["cell_key"].isin(exp_cells)
coverage["MUT"] = coverage["cell_key"].isin(mut_cells)
coverage["CNV"] = coverage["cell_key"].isin(cnv_cells)

coverage["all_five"] = coverage[
    ["CHEM", "DG", "EXP", "MUT", "CNV"]
].all(axis=1)

print("\n===== UNIQUE DRUG-CELL PAIR COVERAGE =====")
print("Response pairs:", len(coverage))
for col in ["CHEM", "DG", "EXP", "MUT", "CNV", "all_five"]:
    print(f"{col:12s}: {int(coverage[col].sum()):,}")

out = P / "matching_coverage_audit.csv"
coverage.to_csv(out, index=False)
print("\nSaved detailed audit:", out)
print("\nAudit complete. No source datasets were modified.")
