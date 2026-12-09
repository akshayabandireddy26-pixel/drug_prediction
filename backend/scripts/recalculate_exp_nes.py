import pandas as pd
import numpy as np
import gseapy as gp
from pathlib import Path

expression_file = Path("data/processed/rnaseq_log2.csv")
gmt_file = Path("data/processed/PID_196_pathways.gmt")
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading expression data...")
df = pd.read_csv(expression_file)

expr = df.set_index("gene_symbol")
expr = expr.drop(columns=["ensembl_gene_id", "gene_id"], errors="ignore")
expr = expr.apply(pd.to_numeric, errors="coerce")

print("Expression matrix:", expr.shape)
print("Cell lines:", expr.shape[1])
print("Genes:", expr.shape[0])
print("Missing values:", int(expr.isna().sum().sum()))

if expr.isna().any().any():
    raise ValueError("Expression data contains missing values.")

print("\nRunning ssGSEA with 1,000 permutations...")
result = gp.ssgsea(
    data=expr,
    gene_sets=str(gmt_file),
    outdir=None,
    sample_norm_method="rank",
    min_size=15,
    max_size=500,
    permutation_num=1000,
    threads=4,
    no_plot=True,
    seed=42,
    verbose=True
)

res = result.res2d.copy()

raw_path = output_dir / "EXP_PID_ssgsea_1000permutations_results.csv"
res.to_csv(raw_path, index=False)

print("\nGSEApy result columns:")
print(res.columns.tolist())

nes_col = next(
    (c for c in res.columns if str(c).strip().upper() == "NES"),
    None
)

if nes_col is None:
    raise ValueError(
        "NES column was not produced. Raw results were saved to "
        + str(raw_path)
    )

scores = res.pivot(
    index="Name",
    columns="Term",
    values=nes_col
)

scores.index.name = "CELL_LINE"
scores = scores.reset_index()

nes_path = output_dir / "EXP_PID_NES_scores.csv"
scores.to_csv(nes_path, index=False)

values = scores.drop(columns="CELL_LINE").to_numpy(dtype=float)

print("\nEXP NES RESULTS")
print("Saved:", nes_path)
print("Shape:", scores.shape)
print("Cell lines:", scores["CELL_LINE"].nunique())
print("Pathways:", len(scores.columns) - 1)
print("Missing values:", int(np.isnan(values).sum()))
print("Infinite values:", int(np.isinf(values).sum()))
print("Minimum:", float(np.nanmin(values)))
print("Maximum:", float(np.nanmax(values)))
print("Mean:", float(np.nanmean(values)))
print("Standard deviation:", float(np.nanstd(values)))

print("\nEXP NES GENERATION COMPLETE")
