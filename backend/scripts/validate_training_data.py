from pathlib import Path
import pandas as pd
import numpy as np

folder = Path("data/processed")
file = folder / "PathDSP_feature_matrix.csv"

df = pd.read_csv(file)

groups = {
    "CHEM": 256,
    "DG": 196,
    "EXP": 187,
    "MUT": 196,
    "CNV": 196,
}

feature_cols = [
    c for c in df.columns
    if c.startswith(("CHEM_", "DG_", "EXP_", "MUT_", "CNV_"))
]

print("\n========== DATASET VALIDATION ==========")
print("Shape:", df.shape)
print("Drugs:", df["DRUG_NAME"].nunique())
print("Cell lines:", df["SANGER_MODEL_ID"].nunique())
print("Features:", len(feature_cols))

print("\nFeature group dimensions:")
for group, expected in groups.items():
    count = sum(c.startswith(group + "_") for c in feature_cols)
    print(f"{group}: {count} / {expected}")

X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(df["LN_IC50"], errors="coerce")

print("\nMissing feature values:", int(X.isna().sum().sum()))
print("Infinite feature values:", int(np.isinf(X.to_numpy()).sum()))
print("Missing labels:", int(y.isna().sum()))

print("\nLN_IC50 distribution:")
print(y.describe().round(4).to_string())

print("\nFeature range summary:")
print("Minimum:", round(float(X.min().min()), 5))
print("Maximum:", round(float(X.max().max()), 5))
print("Mean:", round(float(X.mean().mean()), 5))

constant = X.columns[X.nunique(dropna=False) <= 1].tolist()
print("\nConstant features:", len(constant))

drug_counts = df.groupby("DRUG_NAME").size()
cell_counts = df.groupby("SANGER_MODEL_ID").size()

print("\nRecords per drug:")
print(drug_counts.describe().round(2).to_string())

print("\nRecords per cell line:")
print(cell_counts.describe().round(2).to_string())

print("\nSmallest 10 drug groups:")
print(drug_counts.sort_values().head(10).to_string())

# Save detailed diagnostics
pd.DataFrame({
    "feature": feature_cols,
    "minimum": X.min().values,
    "maximum": X.max().values,
    "mean": X.mean().values,
    "std": X.std().values,
    "unique_values": X.nunique().values,
}).to_csv(folder / "feature_quality_report.csv", index=False)

print("\nSaved:", folder / "feature_quality_report.csv")
print("\n========== VALIDATION FINISHED ==========")
