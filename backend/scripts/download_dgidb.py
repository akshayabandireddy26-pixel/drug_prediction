
import json
import time
import ssl
import certifi
import urllib.request
import urllib.error
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. Load GDSC drug list
# --------------------------------------------------

drug_file = Path("data/processed/drug_list.csv")

if not drug_file.exists():
    raise FileNotFoundError(f"Drug list not found: {drug_file}")

drugs = pd.read_csv(drug_file)

names = sorted(
    drugs["DRUG_NAME"]
    .dropna()
    .astype(str)
    .str.strip()
    .unique()
)

print("Total unique GDSC drugs:", len(names))

# --------------------------------------------------
# 2. DGIdb GraphQL API
# --------------------------------------------------

url = "https://dgidb.org/api/graphql"

ssl_context = ssl.create_default_context(
    cafile=certifi.where()
)

records = []
errors = []
returned_drugs = set()

# --------------------------------------------------
# 3. Retrieve drugs in batches of 10
# --------------------------------------------------

for start in range(0, len(names), 10):

    batch = names[start:start + 10]

    query = """
    {
      drugs(names: %s) {
        nodes {
          name
          conceptId
          interactions {
            gene {
              name
              conceptId
              longName
            }
            interactionScore
            interactionTypes {
              type
              directionality
            }
            sources {
              sourceDbName
            }
            publications {
              pmid
            }
          }
        }
      }
    }
    """ % json.dumps(batch)

    payload = json.dumps({
        "query": query
    }).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json"
        },
        method="POST"
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=90,
            context=ssl_context
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        if result.get("errors"):
            errors.append({
                "batch": ", ".join(batch),
                "error": json.dumps(result["errors"])
            })
            print("API warning:", batch)

        data = result.get("data") or {}

        drug_data = data.get("drugs") or {}

        nodes = drug_data.get("nodes") or []

        for drug in nodes:

            drug_name = drug.get("name")

            if not drug_name:
                continue

            returned_drugs.add(drug_name)

            interactions = drug.get("interactions") or []

            for interaction in interactions:

                gene = interaction.get("gene") or {}

                interaction_types = (
                    interaction.get("interactionTypes") or []
                )

                sources = (
                    interaction.get("sources") or []
                )

                publications = (
                    interaction.get("publications") or []
                )

                records.append({

                    "DGIDB_DRUG_NAME": drug_name,

                    "DRUG_CONCEPT_ID":
                        drug.get("conceptId"),

                    "GENE_SYMBOL":
                        gene.get("name"),

                    "GENE_CONCEPT_ID":
                        gene.get("conceptId"),

                    "GENE_LONG_NAME":
                        gene.get("longName"),

                    "INTERACTION_SCORE":
                        interaction.get("interactionScore"),

                    "INTERACTION_TYPES": "; ".join(
                        str(x.get("type") or "")
                        for x in interaction_types
                        if x.get("type")
                    ),

                    "DIRECTIONALITY": "; ".join(
                        str(x.get("directionality") or "")
                        for x in interaction_types
                        if x.get("directionality")
                    ),

                    "SOURCES": "; ".join(
                        str(x.get("sourceDbName") or "")
                        for x in sources
                        if x.get("sourceDbName")
                    ),

                    "PMIDS": "; ".join(
                        str(x.get("pmid"))
                        for x in publications
                        if x.get("pmid") is not None
                    )
                })

        processed = min(start + len(batch), len(names))

        print(
            f"Processed {processed}/{len(names)} "
            f"| Interactions: {len(records)}"
        )

    except Exception as e:

        errors.append({
            "batch": ", ".join(batch),
            "error": str(e)
        })

        print("Batch error:", batch, str(e))

    time.sleep(0.5)

# --------------------------------------------------
# 4. Save output files
# --------------------------------------------------

output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

interaction_file = (
    output / "DGIdb_v5_interactions.csv"
)

error_file = (
    output / "DGIdb_v5_query_errors.csv"
)

pd.DataFrame(records).to_csv(
    interaction_file,
    index=False
)

pd.DataFrame(errors).to_csv(
    error_file,
    index=False
)

# --------------------------------------------------
# 5. Final summary
# --------------------------------------------------

print("\n======================================")
print("       DGIDB RETRIEVAL SUMMARY")
print("======================================")

print("GDSC drug names queried:", len(names))

print("DGIdb drug names returned:",
      len(returned_drugs))

print("Interaction records:", len(records))

print("Unique target genes:",
      pd.DataFrame(records)["GENE_SYMBOL"].nunique()
      if records else 0)

print("Failed batches:", len(errors))

print("\nSaved files:")

print(interaction_file)

print(error_file)

print("\nDGIdb retrieval completed.")
