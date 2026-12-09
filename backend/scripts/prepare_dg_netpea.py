from pathlib import Path
import pandas as pd
import pickle
import subprocess
import sys

root = Path(".")
processed = root / "data/processed"
netpea_dir = processed / "netpea"
netpea_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load exact-name DGIdb interactions
# --------------------------------------------------

dgidb_file = processed / "DGIdb_exact_name_interactions.csv"
drug_file = processed / "drug_list.csv"
network_file = netpea_dir / "STRING_gene_network.pkl"
primary_file = processed / "DG_primary_targets_exact.csv"
pathway_file = processed / "PID_196_pathways.gmt"

for file in [dgidb_file, drug_file, network_file, pathway_file]:
    if not file.exists():
        raise FileNotFoundError(f"Required file missing: {file}")

dgidb = pd.read_csv(dgidb_file)
drugs = pd.read_csv(drug_file)

# --------------------------------------------------
# 2. Load STRING gene network
# --------------------------------------------------

with open(network_file, "rb") as f:
    network = pickle.load(f)

network_genes = set(network["source"].astype(str))
network_genes.update(network["target"].astype(str))

print("STRING network genes:", len(network_genes))

# --------------------------------------------------
# 3. Prepare DGIdb target genes
# --------------------------------------------------

dgidb["DRUG_NAME"] = (
    dgidb["DGIDB_DRUG_NAME"].astype(str).str.strip()
)

dgidb["GENE_SYMBOL"] = (
    dgidb["GENE_SYMBOL"].astype(str).str.strip()
)

dgidb_seeds = dgidb[
    ["DRUG_NAME", "GENE_SYMBOL"]
].drop_duplicates()

dgidb_seeds = dgidb_seeds.rename(
    columns={"GENE_SYMBOL": "gene"}
)

dgidb_seeds["source"] = "DGIdb"

# --------------------------------------------------
# 4. Add GDSC primary target genes, if available
# --------------------------------------------------

primary_seeds = pd.DataFrame(
    columns=["DRUG_NAME", "gene", "source"]
)

if primary_file.exists():

    primary = pd.read_csv(primary_file)

    print("Primary target file columns:", list(primary.columns))

    drug_col = next(
        (c for c in primary.columns
         if c.upper() in ["DRUG_NAME", "DRUG"]),
        None
    )

    gene_col = next(
        (c for c in primary.columns
         if c.upper() in [
             "GENE_SYMBOL", "GENE", "TARGET_GENE",
             "TARGET", "SYMBOL"
         ]),
        None
    )

    if drug_col and gene_col:

        primary_seeds = primary[
            [drug_col, gene_col]
        ].copy()

        primary_seeds.columns = ["DRUG_NAME", "gene"]

        primary_seeds["DRUG_NAME"] = (
            primary_seeds["DRUG_NAME"].astype(str).str.strip()
        )

        primary_seeds["gene"] = (
            primary_seeds["gene"].astype(str).str.strip()
        )

        primary_seeds["source"] = "GDSC_primary"

        primary_seeds = primary_seeds.drop_duplicates()

        print("GDSC primary target records:", len(primary_seeds))

    else:
        print(
            "WARNING: Could not identify drug and gene columns "
            "in the primary target file."
        )
        print("DGIdb targets will be used for this preliminary run.")

else:
    print("GDSC primary target file not found; using DGIdb targets.")

# --------------------------------------------------
# 5. Combine and filter target genes
# --------------------------------------------------

all_seeds = pd.concat(
    [dgidb_seeds, primary_seeds],
    ignore_index=True
)

all_seeds["gene"] = all_seeds["gene"].astype(str).str.strip()

all_seeds = all_seeds[
    all_seeds["gene"].isin(network_genes)
]

all_seeds = all_seeds[
    all_seeds["DRUG_NAME"].isin(
        drugs["DRUG_NAME"].dropna().astype(str).str.strip()
    )
]

all_seeds = all_seeds.drop_duplicates(
    subset=["DRUG_NAME", "gene"]
)

if all_seeds.empty:
    raise ValueError(
        "No drug target genes matched the STRING network. "
        "DG-Net cannot run."
    )

# --------------------------------------------------
# 6. Save target audit and NetPEA restart file
# --------------------------------------------------

audit_file = processed / "DG_NET_target_audit.csv"

all_seeds.to_csv(audit_file, index=False)

restart = all_seeds[["DRUG_NAME", "gene"]].copy()
restart.columns = ["group", "gene"]

restart_file = netpea_dir / "DG_restart.tsv"

restart.to_csv(
    restart_file,
    sep="\t",
    index=False
)

print("\nDG-Net target preparation:")
print("Drug-target records:", len(all_seeds))
print("Unique drugs:", all_seeds["DRUG_NAME"].nunique())
print("Unique target genes:", all_seeds["gene"].nunique())
print("DGIdb records:", (all_seeds["source"] == "DGIdb").sum())
print("GDSC primary records:", (all_seeds["source"] == "GDSC_primary").sum())

# --------------------------------------------------
# 7. Run original NetPEA without expression weighting
# --------------------------------------------------

netpea_script = (
    root / "artifacts/original_netpea/NetPEA/NetPEA/run_netpea.py"
)

output_prefix = netpea_dir / "DG_PID"

command = [
    sys.executable,
    str(netpea_script),
    "-r", str(restart_file),
    "-ppi", str(network_file),
    "-p", str(pathway_file),
    "-n", "1000",
    "-c", "4",
    "-o", str(output_prefix)
]

print("\nStarting DG-Net pathway enrichment...")
print("Expression weighting is intentionally omitted.")

subprocess.run(command, check=True)

print("\nDG-Net NetPEA run completed.")
print("Target audit:", audit_file)
print("Restart file:", restart_file)
print("Output prefix:", output_prefix)
