import pandas as pd
import numpy as np
import gseapy as gp
from pathlib import Path

expr_file = Path("data/processed/rnaseq_log2.csv")
gmt_file = Path("data/processed/PID_196_pathways.gmt")
test_file = Path("data/processed/EXP_PID_NES_test.csv")
out_file = Path("data/processed/EXP_PID_NES_scores.csv")

BATCH_SIZE = 5
PERMUTATIONS = 1000

print("Loading expression data...", flush=True)

df = pd.read_csv(expr_file)
expr = df.set_index("gene_symbol")
expr = expr.drop(columns=["ensembl_gene_id", "gene_id"], errors="ignore")
expr = expr.apply(pd.to_numeric, errors="coerce")

if expr.isna().any().any():
    raise ValueError("Expression data contains missing values.")

all_cells = list(expr.columns)

# Reuse the successful five-cell test as the first checkpoint.
if not test_file.exists():
    raise FileNotFoundError("Successful NES test file not found.")

scores = pd.read_csv(test_file, index_col=0)

if list(scores.index) != all_cells[:BATCH_SIZE]:
    raise ValueError("Test file does not match the first five expression samples.")

if scores.shape[1] != 187 or scores.isna().any().any():
    raise ValueError("Test NES file failed validation.")

scores.to_csv(out_file)
print(f"Starting from validated first batch: {len(scores)} cell lines", flush=True)

for start in range(BATCH_SIZE, len(all_cells), BATCH_SIZE):
    batch_cells = all_cells[start:start + BATCH_SIZE]
    batch_expr = expr[batch_cells]

    print(
        f"\nProcessing cell lines {start + 1}–{start + len(batch_cells)} "
        f"of {len(all_cells)}",
        flush=True
    )

    result = gp.ssgsea(
        data=batch_expr,
        gene_sets=str(gmt_file),
        outdir=None,
        sample_norm_method="rank",
        min_size=15,
        max_size=500,
        permutation_num=PERMUTATIONS,
        threads=2,
        no_plot=True,
        seed=42,
        verbose=False
    )

    res = result.res2d
    nes_col = next(
        (c for c in res.columns if str(c).strip().upper() == "NES"),
        None
    )
    if nes_col is None:
        raise ValueError("NES column missing in batch result.")

    batch_scores = res.pivot(
        index="Name", columns="Term", values=nes_col
    )
    batch_scores.index.name = "CELL_LINE"

    if batch_scores.shape != (len(batch_cells), 187):
        raise ValueError(f"Unexpected batch shape: {batch_scores.shape}")

    if batch_scores.isna().any().any():
        raise ValueError("Missing NES values detected.")

    scores = pd.concat([scores, batch_scores])
    scores.to_csv(out_file)

    print(
        f"Saved checkpoint: {len(scores)}/{len(all_cells)} cell lines",
        flush=True
    )

values = scores.to_numpy(dtype=float)

print("\nALL BATCHES COMPLETED", flush=True)
print("Output:", out_file, flush=True)
print("Shape:", scores.shape, flush=True)
print("Missing:", int(np.isnan(values).sum()), flush=True)
print("Minimum NES:", float(np.min(values)), flush=True)
print("Maximum NES:", float(np.max(values)), flush=True)
print("Mean NES:", float(np.mean(values)), flush=True)
