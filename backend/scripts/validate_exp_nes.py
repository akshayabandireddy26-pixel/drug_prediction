import pandas as pd
import numpy as np
from pathlib import Path

out = Path("data/processed/EXP_PID_NES_scores.csv")
expr_file = Path("data/processed/rnaseq_log2.csv")
example_file = Path("data/raw/input.zip")

scores = pd.read_csv(out, index_col=0)
expr = pd.read_csv(expr_file, usecols=["gene_symbol"])

# Expected cell-line IDs from the expression matrix
expr_header = pd.read_csv(expr_file, nrows=0)
expected_cells = list(expr_header.columns[3:])

print("EXP NES shape:", scores.shape)
print("Expected cell lines:", len(expected_cells))
print("Unique cell lines:", scores.index.nunique())
print("Missing values:", int(scores.isna().sum().sum()))
print("Infinite values:", int(np.isinf(scores.select_dtypes(include=[np.number])).sum().sum()))

missing_cells = sorted(set(expected_cells) - set(scores.index))
extra_cells = sorted(set(scores.index) - set(expected_cells))

print("Missing cell lines:", len(missing_cells))
print("Extra cell lines:", len(extra_cells))
print("Duplicate cell-line IDs:", int(scores.index.duplicated().sum()))
print("Duplicate pathway names:", int(scores.columns.duplicated().sum()))

test = pd.read_csv("data/processed/EXP_PID_NES_test.csv", index_col=0)
common = test.index.intersection(scores.index)
difference = (test.loc[common] - scores.loc[common]).abs().to_numpy()

print("First-batch comparison maximum difference:",
      float(np.nanmax(difference)))

print("\nPathway count:", len(scores.columns))
print("NES minimum:", float(scores.min().min()))
print("NES maximum:", float(scores.max().max()))

if (
    scores.shape == (394, 187)
    and scores.index.nunique() == 394
    and scores.columns.nunique() == 187
    and not scores.isna().any().any()
    and np.isfinite(scores.to_numpy(dtype=float)).all()
    and not missing_cells
    and not extra_cells
    and scores.index.duplicated().sum() == 0
    and scores.columns.duplicated().sum() == 0
):
    print("\nPASS: EXP NES matrix passes structural validation.")
else:
    print("\nCHECK REQUIRED: One or more validation checks failed.")
