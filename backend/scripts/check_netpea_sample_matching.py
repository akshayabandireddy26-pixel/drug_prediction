import pandas as pd
from pathlib import Path

base = Path("data/processed/netpea")

checks = [
    ("DG-Net", "DG_restart.tsv", "DG_PID.RWR.txt",
     "DG_PID.NetPEA.zscore.txt"),
    ("CNV-Net", "CNV_restart.tsv", "CNV_PID.RWR.txt",
     "CNV_PID.NetPEA.zscore.txt"),
]

for name, restart_file, rwr_file, score_file in checks:
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    restart_path = base / restart_file
    rwr_path = base / rwr_file
    score_path = base / score_file

    restart = pd.read_csv(restart_path, sep="\t", header=None,
                          dtype=str)
    rwr = pd.read_csv(rwr_path, sep="\t", index_col=0)
    scores = pd.read_csv(score_path, sep="\t", index_col=0)

    # Remove a header row if one exists.
    if restart.iloc[0, 0].lower() in ("cell", "drug", "sample"):
        restart = restart.iloc[1:]

    seed_samples = set(restart.iloc[:, 0].astype(str))
    rwr_samples = set(rwr.index.astype(str))
    score_samples = set(scores.index.astype(str))

    print("Restart samples:", len(seed_samples))
    print("RWR samples:", len(rwr_samples))
    print("Score samples:", len(score_samples))

    print("\nIn restart but not in RWR:",
          sorted(seed_samples - rwr_samples)[:20])
    print("In RWR but not in score:",
          sorted(rwr_samples - score_samples)[:20])
    print("In score but not in RWR:",
          sorted(score_samples - rwr_samples)[:20])

    print("\nRWR row-sum summary:")
    row_sums = rwr.sum(axis=1)
    print(row_sums.describe().to_string())

    print("\nLargest RWR row sums:")
    print(row_sums.sort_values(ascending=False).head(5).to_string())

print("\nSAMPLE MATCHING CHECK COMPLETE")
