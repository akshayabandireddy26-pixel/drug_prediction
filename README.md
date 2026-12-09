# PathDSP Research Workspace

## Current status
- The pastel lavender / pink / mint / sky-blue React dashboard is implemented.
- The FastAPI backend scaffold is retained.
- Your uploaded GDSC2, RNA-seq, mutation, CNV, model annotation and GMT files have been inspected.
- **The PathDSP neural network has NOT yet been trained on a valid five-feature matrix.** The dashboard deliberately shows no fabricated metrics.

## Why training is not started yet
The official PathDSP repository README states that the input table must contain drug, cell, pathway-enrichment/chemical-fingerprint features and `drug_response`. It describes NetPEA for categorical mutation, CNV and drug-target features, and ssGSEA for gene expression.

The currently available data include:
- GDSC2 fitted dose response (LN_IC50)
- RNA-seq expression matrix
- Mutation archive
- CNV summary archive
- Model annotation
- Hallmark and C2 GMT files

Still to verify/construct:
1. The exact 196 PID pathway gene sets used by the paper (Hallmark/C2 are not a substitute).
2. ssGSEA scores for EXP using the correct PID pathways.
3. NetPEA pathway scores for MUT-Net, CNV-Net and DG-Net, including the required network inputs.
4. Verified drug SMILES and 256-bit Morgan fingerprints for CHEM.
5. Exact sample matching and preprocessing, then model training and SHAP.

A preliminary baseline using only a subset of these data would be a different experiment, not a faithful PathDSP reproduction. Do not label its scores as paper-reproduction results.

## Run locally
Backend (activate your `.venv` first):
```bash
cd backend
python -m uvicorn app.main:app --reload
```
Frontend in a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

The local login is demo-only and is not real authentication.

## Training input contract
The existing training script expects `pathdsp_features.csv` with:
- `drug`
- `cell`
- `drug_response` (GDSC LN_IC50, after confirming paper-consistent preprocessing)
- numeric engineered features in the exact intended column order

Do not include LN_IC50 as an input feature. Keep GDSC training/CV and CCLE independent validation separate.
