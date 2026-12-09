import pandas as pd
from pathlib import Path

files = {
    "CHEM": ("data/processed/drug_fingerprints_by_id.csv", ","),
    "DG-Net": ("data/processed/netpea/DG_PID.NetPEA.zscore.txt", "\t"),
    "EXP": ("data/processed/EXP_PID_NES_scores.csv", ","),
    "MUT-Net": ("data/processed/netpea/MUT_PID.NetPEA.zscore.txt", "\t"),
    "CNV-Net": ("data/processed/netpea/CNV_PID.NetPEA.zscore.txt", "\t"),
    "Response": ("data/processed/gdsc2_response_matched.csv", ","),
}

for name, (filename, sep) in files.items():
    path = Path(filename)
    print("\n" + "=" * 65)
    print(name, "-", filename)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    try:
        df = pd.read_csv(path, sep=sep, nrows=5)
        full = pd.read_csv(path, sep=sep)
        print("Shape:", full.shape)
        print("Columns:", full.columns.tolist()[:12])
        print("First records:")
        print(df.head(2).to_string(index=False))
    except Exception as e:
        print("READ ERROR:", str(e))

print("\nFeature-group audit finished.")
