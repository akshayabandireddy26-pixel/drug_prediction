import pandas as pd
import numpy as np
from pathlib import Path

file = Path("data/processed/PathDSP_feature_matrix.csv")
df = pd.read_csv(file)

groups = {
    "CHEM": [c for c in df if c.startswith("CHEM_")],
    "DG": [c for c in df if c.startswith("DG_")],
    "EXP": [c for c in df if c.startswith("EXP_")],
    "MUT": [c for c in df if c.startswith("MUT_")],
    "CNV": [c for c in df if c.startswith("CNV_")],
}

print("\n========== FEATURE GROUP SCALE CHECK ==========")

for name, cols in groups.items():
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    a = x.to_numpy(dtype=float)

    print(f"\n{name} ({len(cols)} features)")
    print("Minimum:", np.nanmin(a))
    print("Maximum:", np.nanmax(a))
    print("Mean:", np.nanmean(a))
    print("Std:", np.nanstd(a))
    print("Absolute values above 100:", int((np.abs(a) > 100).sum()))
    print("Constant features:", int((x.nunique() <= 1).sum()))

    print("Largest absolute feature values:")
    largest = x.abs().max().sort_values(ascending=False).head(5)
    print(largest.to_string())

print("\n========== CONSTANT FEATURES ==========")
features = sum(groups.values(), [])
constant = [c for c in features if df[c].nunique() <= 1]

for c in constant:
    print(c, "=", df[c].iloc[0])

print("\n========== CHECK COMPLETE ==========")
