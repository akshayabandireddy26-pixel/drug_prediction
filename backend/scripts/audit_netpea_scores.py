import pandas as pd
import numpy as np
from pathlib import Path

base = Path("data/processed/netpea")

checks = [
    ("DG-Net", base / "DG_PID.NetPEA.zscore.txt",
     base / "DG_restart.tsv"),
    ("CNV-Net", base / "CNV_PID.NetPEA.zscore.txt",
     base / "CNV_restart.tsv"),
]

for name, score_file, restart_file in checks:
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    if not score_file.exists():
        print("Score file not found:", score_file)
        continue

    scores = pd.read_csv(score_file, sep="\t", index_col=0)
    scores = scores.apply(pd.to_numeric, errors="coerce")

    values = scores.to_numpy()
    finite = values[np.isfinite(values)]

    print("\nSCORE MATRIX")
    print("Shape:", scores.shape)
    print("Missing:", int(scores.isna().sum().sum()))
    print("Infinite:", int(np.isinf(values).sum()))
    print("Minimum:", float(np.min(finite)))
    print("Maximum:", float(np.max(finite)))
    print("Mean:", float(np.mean(finite)))
    print("Median:", float(np.median(finite)))
    print("99th percentile:", float(np.percentile(finite, 99)))
    print("Values above 10:", int((finite > 10).sum()))
    print("Values above 100:", int((finite > 100).sum()))

    print("\nTOP 10 EXTREME SCORES")
    top = scores.stack().sort_values(ascending=False).head(10)
    for (sample, pathway), value in top.items():
        print(f"{sample} | {pathway} | {value:.6f}")

    print("\nSEED GENE COUNTS")
    if restart_file.exists():
        seeds = pd.read_csv(restart_file, sep="\t", header=None)
        if seeds.shape[1] >= 2:
            first = seeds.iloc[:, 0].astype(str)
            second = seeds.iloc[:, 1].astype(str)

            if first.iloc[0].lower() in ("cell", "drug", "sample"):
                seeds = seeds.iloc[1:]
                first = seeds.iloc[:, 0].astype(str)
                second = seeds.iloc[:, 1].astype(str)

            counts = seeds.groupby(first).size()

            print("Samples with seeds:", len(counts))
            print("Total seed records:", len(seeds))
            print("Minimum seeds per sample:", int(counts.min()))
            print("Median seeds per sample:", float(counts.median()))
            print("Maximum seeds per sample:", int(counts.max()))
            print("\nSamples with most seeds:")
            print(counts.sort_values(ascending=False).head(10).to_string())
        else:
            print("Unexpected restart file format:", seeds.shape)
    else:
        print("Restart file not found:", restart_file)

print("\nNETPEA SCORE AUDIT COMPLETE")
