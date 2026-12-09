import pandas as pd
from pathlib import Path

base = Path(".")
out = base / "data/processed/netpea"
out.mkdir(parents=True, exist_ok=True)

print("1. Loading STRING gene mapping...")
mapping = pd.read_csv("data/processed/string_gene_mapping.csv")
mapping = mapping[["string_protein_id", "gene_symbol"]].dropna().drop_duplicates()

# Keep only protein IDs with one unambiguous gene-symbol mapping
counts = mapping.groupby("string_protein_id")["gene_symbol"].nunique()
valid = counts[counts == 1].index
mapping = mapping[mapping["string_protein_id"].isin(valid)]
protein_to_gene = mapping.drop_duplicates("string_protein_id").set_index(
    "string_protein_id"
)["gene_symbol"].to_dict()

print("Mapped STRING proteins:", len(protein_to_gene))

print("2. Converting STRING network to gene symbols...")
edges = pd.read_csv("data/processed/string_network_700.csv")
edges["source"] = edges["protein1"].map(protein_to_gene)
edges["target"] = edges["protein2"].map(protein_to_gene)
edges["weight"] = edges["combined_score"]

edges = edges.dropna(subset=["source", "target"])
edges = edges[edges["source"] != edges["target"]]
edges = edges[["source", "target", "weight"]]
edges = edges.groupby(["source", "target"], as_index=False)["weight"].max()

network_nodes = set(edges["source"]) | set(edges["target"])
edges.to_pickle(out / "STRING_gene_network.pkl")

print("Network edges:", len(edges))
print("Network genes:", len(network_nodes))

print("3. Preparing mutation restart seeds...")
mut = pd.read_csv("data/processed/MUT_STRING_network_seeds.csv")
mut = mut[["model_id", "gene_symbol"]].dropna().drop_duplicates()
mut = mut[mut["gene_symbol"].isin(network_nodes)]
mut.columns = ["group", "gene"]
mut.to_csv(out / "MUT_restart.tsv", sep="\t", index=False)

print("Mutation seed records:", len(mut))
print("Cell lines with seeds:", mut["group"].nunique())

print("4. Preparing expression matrix...")
expr = pd.read_csv("data/processed/rnaseq_log2.csv")
expr = expr.set_index("gene_symbol")
expr = expr.iloc[:, 2:].T
expr.index.name = "cell_line"
expr = expr.groupby(level=0).first()
expr.to_csv(out / "expression.tsv", sep="\t")

print("Expression matrix:", expr.shape)

print("5. Checking PID pathways...")
gmt = Path("data/processed/PID_196_pathways.gmt")
pathways = [line.split("\t")[0] for line in gmt.read_text().splitlines() if line.strip()]
print("PID pathways:", len(pathways))

print("\nMUT-Net input preparation complete.")
print("Output folder:", out)
