from pathlib import Path
import pandas as pd
import numpy as np

D = Path("data/processed")
N = D / "netpea"

sources = {
    "DG": N / "DG_PID.NetPEA.zscore.txt",
    "EXP": D / "EXP_PID_scores.csv",
    "MUT": N / "MUT_PID.NetPEA.zscore.txt",
    "CNV": N / "CNV_PID.NetPEA.zscore.txt",
}

def inspect(name, path, sep="\t", index_col=0):
    print(f"\n========== {name} ==========")
    df = pd.read_csv(path, sep=sep, index_col=index_col)
    df = df.apply(pd.to_numeric, errors="coerce")
    a = df.to_numpy(dtype=float)

    print("Shape:", df.shape)
    print("Min:", np.nanmin(a))
    print("Max:", np.nanmax(a))
    print("Mean:", np.nanmean(a))
    print("Std:", np.nanstd(a))
    print("Quantiles:")
    print(df.stack().quantile(
        [0, .01, .25, .50, .75, .95, .99, 1]
    ).to_string())

    print("\nFive largest absolute scores:")
    long = df.stack().rename("score").reset_index()
    long.columns = ["sample", "pathway", "score"]
    long["abs_score"] = long["score"].abs()
    print(
        long.nlargest(5, "abs_score")[
            ["sample", "pathway", "score"]
        ].to_string(index=False)
    )

for name, path in sources.items():
    if not path.exists():
        print("MISSING:", path)
        continue

    if name == "EXP":
        inspect(name, path, sep=",", index_col=0)
    else:
        inspect(name, path)

# Check the expression input used for ssGSEA
print("\n========== EXPRESSION INPUT ==========")
expr_file = D / "rnaseq_log2.csv"
expr = pd.read_csv(expr_file)

gene_cols = [
    c for c in expr.columns
    if c not in ["gene_symbol", "ensembl_gene_id", "gene_id"]
]
x = expr[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy()

print("Expression shape:", x.shape)
print("Expression min:", np.nanmin(x))
print("Expression max:", np.nanmax(x))
print("Expression mean:", np.nanmean(x))
print("Expression missing:", int(np.isnan(x).sum()))

# Check the two constant fingerprint bits at source
print("\n========== CONSTANT CHEMICAL BITS ==========")
chem_file = D / "drug_fingerprints_by_id.csv"
chem = pd.read_csv(chem_file)

for col in ["CHEM_mBit_81", "CHEM_mBit_100"]:
    if col in chem.columns:
        print(f"\n{col}")
        print(chem[col].value_counts(dropna=False).to_string())
        print("Unique values:", chem[col].nunique(dropna=False))

print("\n========== TRACE COMPLETE ==========")
