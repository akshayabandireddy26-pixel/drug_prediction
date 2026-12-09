from pathlib import Path
import pandas as pd

root = Path("data/processed")

drugs = pd.read_csv(root / "drug_list.csv")
dgidb = pd.read_csv(root / "DGIdb_v5_interactions.csv")

def normalize(value):
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()

gdsc_names = set(drugs["DRUG_NAME"].dropna().map(normalize))
dgidb_names = set(dgidb["DGIDB_DRUG_NAME"].dropna().map(normalize))

exact_names = gdsc_names & dgidb_names
unmatched_names = gdsc_names - dgidb_names
extra_names = dgidb_names - gdsc_names

filtered = dgidb[
    dgidb["DGIDB_DRUG_NAME"].map(normalize).isin(exact_names)
].copy()

filtered = filtered[
    filtered["GENE_SYMBOL"].notna()
    & filtered["GENE_SYMBOL"].astype(str).str.strip().ne("")
]

filtered.to_csv(root / "DGIdb_exact_name_interactions.csv", index=False)

pd.DataFrame({
    "unmatched_GDSC_drug": sorted(unmatched_names)
}).to_csv(root / "DGIdb_unmatched_GDSC_drugs.csv", index=False)

pd.DataFrame({
    "additional_DGIdb_name": sorted(extra_names)
}).to_csv(root / "DGIdb_additional_names.csv", index=False)

print("\n========== DGIDB AUDIT ==========")
print("GDSC drug names:", len(gdsc_names))
print("DGIdb returned names:", len(dgidb_names))
print("Exact name matches:", len(exact_names))
print("Unmatched GDSC names:", len(unmatched_names))
print("Additional DGIdb names:", len(extra_names))
print("Exact-match interaction records:", len(filtered))
print("Unique target genes:", filtered["GENE_SYMBOL"].nunique())
print("\nThree audit files saved in data/processed/")
