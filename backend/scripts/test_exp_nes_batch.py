import pandas as pd
import numpy as np
import gseapy as gp
from pathlib import Path

expr_file = Path("data/processed/rnaseq_log2.csv")
gmt_file = Path("data/processed/PID_196_pathways.gmt")

print("Loading expression data...", flush=True)

df = pd.read_csv(expr_file)
expr = df.set_index("gene_symbol")
expr = expr.drop(columns=["ensembl_gene_id", "gene_id"], errors="ignore")
expr = expr.apply(pd.to_numeric, errors="coerce")

# Test only five cell lines.
expr = expr.iloc[:, :5]

print("Test matrix:", expr.shape, flush=True)

result = gp.ssgsea(
    data=expr,
    gene_sets=str(gmt_file),
    outdir=None,
    sample_norm_method="rank",
    min_size=15,
    max_size=500,
    permutation_num=1000,
    threads=2,
    no_plot=True,
    seed=42,
    verbose=True
)

res = result.res2d.copy()
print("\nResult columns:", res.columns.tolist(), flush=True)

nes_col = next(
    (c for c in res.columns if str(c).strip().upper() == "NES"),
    None
)

if nes_col is None:
    raise ValueError("NES column not found.")

scores = res.pivot(index="Name", columns="Term", values=nes_col)
scores.index.name = "CELL_LINE"

out = Path("data/processed/EXP_PID_NES_test.csv")
scores.to_csv(out)

values = scores.to_numpy(dtype=float)

print("\nTEST COMPLETED", flush=True)
print("Saved:", out, flush=True)
print("Shape:", scores.shape, flush=True)
print("Missing:", int(np.isnan(values).sum()), flush=True)
print("Minimum:", float(np.nanmin(values)), flush=True)
print("Maximum:", float(np.nanmax(values)), flush=True)
print("Mean:", float(np.nanmean(values)), flush=True)
