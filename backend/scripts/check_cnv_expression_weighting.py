import pandas as pd
import numpy as np
from pathlib import Path

base = Path("data/processed/netpea")

rwr_path = base / "CNV_PID.RWR.txt"
exp_path = base / "expression.tsv"

rwr = pd.read_csv(rwr_path, sep="\t", index_col=0)
expr = pd.read_csv(exp_path, sep="\t", index_col=0)

rwr.index = rwr.index.astype(str)
expr.index = expr.index.astype(str)

common_cells = sorted(set(rwr.index) & set(expr.index))
common_genes = sorted(set(rwr.columns) & set(expr.columns))

rwr = rwr.loc[common_cells, common_genes]
expr = expr.loc[common_cells, common_genes]

print("CNV RWR shape:", rwr.shape)
print("Expression shape:", expr.shape)
print("Expression minimum:", expr.min().min())
print("Expression maximum:", expr.max().max())
print("Expression missing values:", int(expr.isna().sum().sum()))

rwr_sums = rwr.sum(axis=1)
expression_means = expr.mean(axis=1)
expression_sums = expr.sum(axis=1)

print("\nCNV RWR row-sum summary:")
print(rwr_sums.describe().to_string())

print("\nExpression mean per cell-line summary:")
print(expression_means.describe().to_string())

print("\nExpression sum per cell-line summary:")
print(expression_sums.describe().to_string())

print("\nCorrelation checks:")
print("RWR row sum vs expression mean:",
      rwr_sums.corr(expression_means))
print("RWR row sum vs expression sum:",
      rwr_sums.corr(expression_sums))

print("\nHighest CNV RWR row sums:")
print(rwr_sums.sort_values(ascending=False).head(10).to_string())

print("\nEXPRESSION WEIGHTING CHECK COMPLETE")
