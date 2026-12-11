from pathlib import Path
import json, sys, html
import numpy as np
import pandas as pd
import streamlit as st
import extra_streamlit_components as stx
from datetime import datetime, timedelta
import torch, duckdb, joblib
from backend.app.auth import (
    initialise_auth,
    create_user,
    authenticate_user,
    issue_token,
    verify_token
)

from backend.app.history import (
    initialise_history,
    save_prediction,
    list_predictions
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "artifacts" / "pathdsp_model"
MODEL_FILE = MODEL_DIR / "pathdsp_model.pt"
SCALER_FILE = MODEL_DIR / "feature_scaler.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"
PARQUET_FILE = ROOT / "data" / "processed" / "PathDSP_deployment.parquet"
SHAP_FILE = ROOT / "artifacts" / "pathdsp_explanations" / "global_feature_importance.csv"
VALIDATION_FILE = ROOT / "artifacts" / "generalisation_validation" / "metrics.json"
DRUG_FILE = ROOT / "frontend" / "src" / "data" / "drugDatabase.json"
CELL_FILE = ROOT / "frontend" / "src" / "data" / "cellLineDatabase.json"

sys.path.insert(0, str(ROOT))
from backend.app.model import PathDSPFNN
from backend.app.auth import initialise_auth, create_user, authenticate_user
from backend.app.auth import (
    initialise_auth,
    create_user,
    authenticate_user,
    issue_token,
    verify_token
)
st.set_page_config(page_title="PathDSP | Drug Sensitivity", page_icon="🧬", layout="wide")
cookie_manager = stx.CookieManager(key="pathdsp_cookie_manager")
st.markdown('''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp{background:#f8f7fb;color:#38324b;font-family:'DM Sans',sans-serif}
h1,h2,h3,h4{font-family:Manrope,sans-serif!important;color:#403750}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #eeeaf4}
/* PathDSP interactive workspace navigation */
[data-testid="stSidebar"] [data-testid="stButton"] > button {
    width: 100%;
    min-height: 43px;
    margin: 3px 0;
    padding: 0.62rem 0.85rem;
    border: 1px solid transparent !important;
    border-radius: 12px !important;
    background: transparent !important;
    color: #746b86 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    text-align: left !important;
    justify-content: flex-start !important;
    box-shadow: none !important;
    transition: background .22s ease, color .22s ease, border-color .22s ease,
                transform .22s ease, box-shadow .22s ease !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
    background: linear-gradient(105deg, #eee7ff 0%, #fbe8f3 100%) !important;
    color: #674a9b !important;
    border-color: #e9dcf8 !important;
    transform: translateX(3px);
    box-shadow: 0 4px 14px rgba(133, 101, 183, .10) !important;
}
/* The currently selected section uses Streamlit's primary button state. */
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stButton"] > button[data-testid="baseButton-primary"] {
    background: linear-gradient(105deg, #8068bd 0%, #b47db8 100%) !important;
    color: #fff !important;
    border-color: transparent !important;
    box-shadow: 0 5px 15px rgba(128, 104, 189, .22) !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"]:hover,
[data-testid="stSidebar"] [data-testid="stButton"] > button[data-testid="baseButton-primary"]:hover {
    background: linear-gradient(105deg, #7359b2 0%, #a96eae 100%) !important;
    color: #fff !important;
    transform: translateX(3px);
}

.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{border:0;border-radius:10px;background:#8069b5;color:#fff;font-weight:700;padding:.65rem 1rem}
.stButton>button:hover,.stFormSubmitButton>button:hover,.stDownloadButton>button:hover{background:#6f579f;color:#fff}
div[data-testid="stMetric"]{background:#fff;border:1px solid #eeeaf3;border-radius:15px;padding:17px;box-shadow:0 4px 18px #46335d08}
div[data-testid="stMetric"] label{color:#898296!important;font-size:12px}
div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#65518f;font-family:Manrope,sans-serif;font-weight:800}
.stTextInput input,.stSelectbox div[data-baseweb="select"]>div{border-radius:10px!important;border-color:#e7e1ef!important;background:#fcfbff!important}
div[data-testid="stDataFrame"]{border:1px solid #eeeaf3;border-radius:12px;overflow:hidden}
.pd-eyebrow{font-size:10px;letter-spacing:1.8px;color:#8c75bb;font-weight:800}
.pd-hero{padding:34px 4%;border-radius:22px;background:linear-gradient(115deg,#eee9fc,#f9eaf3 58%,#e5f5ef);border:1px solid #fff;margin:8px 0 20px}
.pd-hero h1{font-size:clamp(28px,4vw,42px);line-height:1.12;margin:10px 0;color:#413653}
.pd-hero p,.pd-head p{color:#81798f;line-height:1.7;font-size:13px}
.pd-tags span{display:inline-block;font-size:10px;background:#ffffffb8;padding:7px 11px;border-radius:20px;color:#6d5c8b;margin:4px 5px 0 0}
.pd-head{margin:10px 0 22px}.pd-head h2{font-size:28px;margin:6px 0;color:#413750}
.pd-panel{background:white;border:1px solid #eeeaf3;border-radius:15px;padding:20px;margin:12px 0}
.pd-about{padding:26px;border-radius:17px;background:linear-gradient(110deg,#eee8fb,#f9eaf3);margin-bottom:16px}
.pd-entity{background:#fbf9ff;border:1px solid #e8e2f2;border-radius:14px;padding:17px;margin-top:12px}
.pd-note{font-size:11px;color:#9992a3;line-height:1.6}
.pd-footer{text-align:center;color:#aaa3b1;font-size:10px;padding:28px 0 10px}
.pd-art{padding:30px;border-radius:22px;background:linear-gradient(145deg,#eee7ff,#f9e8f4 48%,#e4f8f3);min-height:400px;display:flex;flex-direction:column;justify-content:center}
.pd-art h2{font-size:38px;line-height:1.12;color:#3a3268}
</style>''', unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading PathDSP model and research data...")
def load_resources():
    initialise_auth(); initialise_history()
    checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)
    feature_cols = checkpoint["input_features"]
    model = PathDSPFNN(len(feature_cols))
    model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    scaler = joblib.load(SCALER_FILE)
    if len(feature_cols) != 1031 or len(feature_cols) != scaler.n_features_in_:
        raise ValueError("Model/scaler feature count check failed; expected 1,031 features.")
    con = duckdb.connect(database=":memory:")
    parquet = str(PARQUET_FILE).replace("'", "''")
    con.execute(f"CREATE VIEW research_data AS SELECT * FROM read_parquet('{parquet}')")
    drugs = con.execute("SELECT DISTINCT CAST(drug AS VARCHAR) drug FROM research_data ORDER BY drug").fetchdf().drug.tolist()
    cells = con.execute("SELECT DISTINCT CAST(cell AS VARCHAR) cell FROM research_data ORDER BY cell").fetchdf().cell.tolist()
    metrics = json.loads(METRICS_FILE.read_text())
    validation = json.loads(VALIDATION_FILE.read_text())
    shap = pd.read_csv(SHAP_FILE)
    drug_catalog = json.loads(DRUG_FILE.read_text()) if DRUG_FILE.exists() else []
    cell_catalog = json.loads(CELL_FILE.read_text()) if CELL_FILE.exists() else []
    drug_lookup = {str(x.get("drug_name","")).strip(): x for x in drug_catalog}
    cell_lookup = {}
    for x in cell_catalog:
        cell_lookup[str(x.get("cell_line_id","")).strip()] = x
        cell_lookup[str(x.get("cell_line_name","")).strip()] = x
    return model, scaler, feature_cols, con, drugs, cells, metrics, validation, shap, drug_catalog, cell_catalog, drug_lookup, cell_lookup

def heading(kicker, title, desc):
    st.markdown(f'<div class="pd-head"><span class="pd-eyebrow">{html.escape(kicker)}</span><h2>{html.escape(title)}</h2><p>{html.escape(desc)}</p></div>', unsafe_allow_html=True)

def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value, note) in zip(cols, items):
        col.metric(label, value, help=note)

def predict_value(drug, cell, resources):
    model, scaler, feature_cols, con = resources[:4]
    row = con.execute("SELECT * FROM research_data WHERE CAST(drug AS VARCHAR)=? AND CAST(cell AS VARCHAR)=? LIMIT 1", [drug, cell]).fetchdf()
    if row.empty: raise ValueError("This drug and cell-line pair is not in the prepared dataset.")
    actual = float(row.iloc[0]["LN_IC50"])
    x = row[feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all(): raise ValueError("Feature data contains invalid values.")
    with torch.no_grad():
        predicted = float(model(torch.tensor(scaler.transform(x), dtype=torch.float32)).item())
    return predicted, actual


def login_screen():
    left, right = st.columns([.95, 1.05], gap="large")

    with left:
        st.markdown('<div class="pd-panel">', unsafe_allow_html=True)
        st.markdown("## 🧬 PathDSP")
        st.markdown(
            '<span class="pd-eyebrow">RESEARCH WORKSPACE ACCESS</span>',
            unsafe_allow_html=True
        )

        login_tab, register_tab = st.tabs(["Sign in", "Create account"])

        with login_tab:
            with st.form("login_form"):
                email = st.text_input(
                    "Email address",
                    placeholder="you@example.com"
                )
                password = st.text_input(
                    "Password",
                    type="password"
                )
                remember_me = st.checkbox(
                    "Remember me on this device"
                )
                submit = st.form_submit_button(
                    "Sign in to PathDSP",
                    use_container_width=True
                )

            
                
            if submit:
                try:
                    user = authenticate_user(email.strip(), password)

                    if user:
                        st.session_state.user = user
                        st.session_state.remember_me = remember_me

                        if remember_me:
                            token = issue_token(user, remember=True)

                            cookie_manager.set(
                                "pathdsp_token",
                                token,
                                expires_at=datetime.now() + timedelta(days=30)
                            )
                        else:
                            cookie_manager.delete("pathdsp_token")

                        st.success("Login successful!")
                        st.rerun()

                    else:
                        st.error("Incorrect email or password.")

                except Exception as e:
                    st.error(str(e))


        with register_tab:
            with st.form("register_form"):
                name = st.text_input("Full name")
                new_email = st.text_input("Email address")
                pw = st.text_input(
                    "Password (minimum 10 characters)",
                    type="password"
                )
                confirm = st.text_input(
                    "Confirm password",
                    type="password"
                )

                create = st.form_submit_button(
                    "Create account",
                    use_container_width=True
                )

            if create:
                if len(name.strip()) < 2:
                    st.error("Please enter your full name.")

                elif len(pw) < 10:
                    st.error(
                        "For a new account, password must contain "
                        "at least 10 characters."
                    )

                elif pw != confirm:
                    st.error("Passwords do not match.")

                else:
                    try:
                        create_user(
                            name.strip(),
                            new_email.strip(),
                            pw
                        )
                        st.success(
                            "Account created. Please sign in."
                        )

                    except Exception as e:
                        st.error(str(e))

        st.markdown(
            '<p class="pd-note">'
            '🛡 Secure account access · Research use only'
            '</p>',
            unsafe_allow_html=True
        )

    with right:
        st.markdown(
            '<div class="pd-art">'
            '<span class="pd-eyebrow">CANCER PHARMACOGENOMICS</span>'
            '<h2>Understand the<br>pathways behind<br>drug response.</h2>'
            '<p>Explore multi-omics data, deep learning predictions '
            'and explainable AI in one research workspace.</p>'
            '<div class="pd-tags">'
            '<span>CHEM</span><span>DG-Net</span><span>EXP</span>'
            '<span>MUT-Net</span><span>CNV-Net</span>'
            '</div>'
            '<small>⚗ PathDSP · Research prototype</small>'
            '</div>',
            unsafe_allow_html=True
        )



if "user" not in st.session_state:
    st.session_state.user = None

# Restore login from a previously saved browser cookie.
if not st.session_state.user:
    try:
        saved_cookies = cookie_manager.get_all()

        if saved_cookies:
            saved_token = saved_cookies.get("pathdsp_token")

            if saved_token:
                restored_user = verify_token(saved_token)

                if restored_user:
                    st.session_state.user = restored_user

    except Exception:
        pass

if not st.session_state.user:
    try:
        initialise_auth()
        initialise_history()
    except Exception as e:
        st.error(f"Authentication database could not initialise: {e}")
        st.stop()

    login_screen()
    st.stop()


try: R = load_resources()
except Exception as e:
    st.error(f"PathDSP could not load: {e}")
    st.info("Check the model, scaler, deployment Parquet, metrics, validation and catalogue JSON files.")
    st.stop()

(model, scaler, feature_cols, con, drugs, cells, model_metrics, validation, shap_data,
 drug_catalog, cell_catalog, drug_lookup, cell_lookup) = R
user = st.session_state.user
NAV = ["Dashboard", "Drug Prediction", "Drug Database", "Cancer Cell Lines", "Drug–Cancer Comparison",
       "Pathway Analysis", "SHAP Explainability", "Prediction History", "Model Performance",
       "Dataset Management", "About PathDSP"]
if "page" not in st.session_state: st.session_state.page = "Dashboard"
with st.sidebar:
    st.markdown("## 🧬 PathDSP"); st.caption("RESEARCH PLATFORM"); st.markdown("---"); st.caption("WORKSPACE")
    for item in NAV:
        if st.button(item, key="nav_"+item, use_container_width=True,
                     type="primary" if st.session_state.page == item else "secondary"):
            st.session_state.page = item; st.rerun()
    st.markdown("---")
    
    st.caption(f"Signed in: {user.get('full_name', user.get('email', 'Researcher'))}")

    if st.button("↪ Logout", use_container_width=True):
        try:
            cookie_manager.delete("pathdsp_token")
        except Exception:
            pass

        st.session_state.user = None
        st.session_state.page = "Dashboard"
        st.rerun()

    st.caption("PathDSP Research Prototype")

page = st.session_state.page



# DASHBOARD
if page == "Dashboard":
    st.markdown("""
    <div class="pd-hero"><span class="pd-eyebrow">PATHWAY-BASED DEEP LEARNING</span>
    <h1>Research the biology<br>behind drug response.</h1>
    <p>Explore cancer drug sensitivity through multi-omics features and explainable AI.</p>
    <div class="pd-tags"><span>CHEM</span><span>DG-Net</span><span>EXP</span><span>MUT-Net</span><span>CNV-Net</span></div></div>
    """, unsafe_allow_html=True)
    metric_row([
        ("Training records", f"{model_metrics.get('rows_total', 52120):,}", "Drug–cell pairs"),
        ("Drugs", model_metrics.get("drug_count", len(drugs)), "Prepared cohort"),
        ("Cell lines", model_metrics.get("cell_line_count", len(cells)), "Prepared cohort"),
        ("Model features", model_metrics.get("feature_count", len(feature_cols)), "Five feature groups"),
    ])
    st.markdown("### Research workspace")
    cols = st.columns(3)
    for i, item in enumerate(NAV[1:]):
        with cols[i % 3]:
            if st.button("↗ " + item, key="quick_" + item, use_container_width=True):
                st.session_state.page = item; st.rerun()

# DRUG PREDICTION
elif page == "Drug Prediction":
    heading("MODEL INFERENCE", "Drug sensitivity prediction",
            "Choose a drug and cell line from the prepared research cohort.")
    with st.container(border=True):
        a, b = st.columns(2)
        drug = a.selectbox("Drug", drugs, key="prediction_drug")
        cell = b.selectbox("Cancer cell line", cells, key="prediction_cell")
        if st.button("Predict drug response", type="primary", use_container_width=True):
            try:
                predicted, actual = predict_value(drug, cell, R)
                record = save_prediction(user["id"], drug, cell, predicted, actual)
                st.session_state.last_prediction = {
                    "drug": drug, "cell": cell, "predicted": predicted,
                    "actual": actual, "id": record.get("id")
                }
            except Exception as e: st.error(str(e))
        result = st.session_state.get("last_prediction")
        if result:
            st.markdown("---")
            a, b = st.columns(2)
            a.metric("Predicted LN_IC50", f"{result['predicted']:.4f}")
            b.metric("Observed dataset LN_IC50", f"{result['actual']:.4f}")
            st.caption(f"History ID: {result.get('id', 'Saved')}")
            st.info("Lower predicted LN_IC50 indicates greater predicted sensitivity within this research model.")
            di = drug_lookup.get(result["drug"], {})
            ci = cell_lookup.get(result["cell"], {})
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="pd-entity"><span class="pd-eyebrow">DRUG INFORMATION</span>', unsafe_allow_html=True)
                st.markdown(f"### {di.get('drug_name', result['drug'])}")
                for label, key, fallback in [
                    ("Drug ID", "drug_id", "Not available"),
                    ("Category", "category", "Research compound"),
                    ("Molecular targets", "putative_target", "Not specified in catalogue"),
                    ("Associated pathway", "pathway", "Not specified in catalogue"),
                ]:
                    st.write(f"**{label}:** {di.get(key) or fallback}")
                st.caption("Research catalogue entry. Catalogue annotations are not proof of clinical efficacy or a complete mechanism.")
                st.write(f"**Interview explanation:** {result['drug']} is the compound code used in this study. Detailed information is shown where verified.")
            with c2:
                st.markdown('<div class="pd-entity"><span class="pd-eyebrow">CANCER CELL-LINE INFORMATION</span>', unsafe_allow_html=True)
                st.markdown(f"### {ci.get('cell_line_name', result['cell'])}")
                fields = [
                    ("Dataset ID", "cell_line_id"), ("Other names", "synonyms"),
                    ("Tissue", "tissue"), ("Cancer type", "cancer_type"),
                    ("Detailed type", "cancer_detail"), ("Sample site", "sample_site"),
                    ("COSMIC ID", "cosmic_id"), ("CCLE ID", "ccle_id"),
                    ("RRID", "rrid"), ("Species", "species"), ("MSI status", "msi_status")
                ]
                for label, key in fields:
                    if ci.get(key): st.write(f"**{label}:** {ci[key]}")
                st.write(f"**Interview explanation:** {ci.get('cell_line_name', result['cell'])} is the cell-line name; {result['cell']} is its unique dataset identifier.")
            st.warning("Research use only. Selected pairs may have been included in model training. Not for clinical treatment decisions.")

# DRUG DATABASE
elif page == "Drug Database":
    heading("VERIFIED GDSC2 CATALOGUE", "Drug Database",
            "Explore 152 drugs represented in the PathDSP training cohort; metadata from the GDSC2 dose-response dataset.")
    metric_row([
        ("Drugs in model", "152", "Represented in training cohort"),
        ("GDSC2 catalogue", "286", "Catalogue size"),
        ("Target coverage", "249 / 286", "Catalogue target annotation coverage"),
        ("Pathway coverage", "286 / 286", "Catalogue pathway annotation coverage"),
    ])
    q = st.text_input("Search drug name, ID, target or pathway", key="drug_search")
    matches = [x for x in drug_catalog if q.lower() in " ".join(
        str(x.get(k, "")) for k in ["drug_id", "drug_name", "putative_target", "pathway"]
    ).lower()]
    if matches:
        st.dataframe(pd.DataFrame([{
            "Drug ID": x.get("drug_id"), "Drug name": x.get("drug_name"),
            "Putative target": x.get("putative_target") or "Not specified",
            "Pathway": x.get("pathway") or "Not specified"
        } for x in matches]), use_container_width=True, hide_index=True)
        selected = st.selectbox("View drug details", [str(x.get("drug_name")) for x in matches])
        item = next(x for x in matches if str(x.get("drug_name")) == selected)
        with st.container(border=True):
            st.markdown(f"### {item.get('drug_name')}")
            st.write(f"**Drug ID:** {item.get('drug_id')}")
            st.write(f"**Putative target:** {item.get('putative_target') or 'Not specified in catalogue'}")
            st.write(f"**Associated pathway:** {item.get('pathway') or 'Not specified in catalogue'}")
            st.caption("Catalogue annotations are not proof of clinical efficacy or a complete mechanism of action.")
    else: st.info("No matching drug records found.")

# CANCER CELL LINES
elif page == "Cancer Cell Lines":
    heading("SANGER MODEL METADATA", "Cancer Cell Lines",
            "Explore 390 cell lines matched to the prepared PathDSP training matrix.")
    metric_row([
        ("Matched cell lines", "390", "Matched cohort"), ("Species", "Human", "Homo sapiens"),
        ("Metadata source", "Sanger", "Model list release"), ("Identifiers", "SIDM", "Sanger model identifiers")
    ])
    q = st.text_input("Search cell-line ID, name, synonyms, cancer type, COSMIC or CCLE ID", key="cell_search")
    tissues = sorted({str(x.get("tissue")) for x in cell_catalog if x.get("tissue")})
    tissue = st.selectbox("Tissue filter", ["All tissues"] + tissues)
    matches = [x for x in cell_catalog if q.lower() in " ".join(
        str(x.get(k, "")) for k in ["cell_line_id", "cell_line_name", "synonyms", "cancer_type",
                                     "cancer_detail", "cosmic_id", "ccle_id"]
    ).lower() and (tissue == "All tissues" or x.get("tissue") == tissue)]
    if matches:
        st.dataframe(pd.DataFrame([{
            "SIDM ID": x.get("cell_line_id"), "Cell line": x.get("cell_line_name"),
            "Tissue": x.get("tissue"), "Cancer type": x.get("cancer_type")
        } for x in matches]), use_container_width=True, hide_index=True)
        sid = st.selectbox("View cell-line details", [str(x.get("cell_line_id")) for x in matches])
        item = next(x for x in matches if str(x.get("cell_line_id")) == sid)
        with st.container(border=True):
            st.markdown(f"### {item.get('cell_line_name')}")
            for label, key in [
                ("SIDM ID", "cell_line_id"), ("Synonyms", "synonyms"), ("Tissue", "tissue"),
                ("Cancer type", "cancer_type"), ("Detailed type", "cancer_detail"),
                ("Sample site", "sample_site"), ("COSMIC ID", "cosmic_id"),
                ("CCLE ID", "ccle_id"), ("RRID", "rrid"), ("MSI status", "msi_status"),
                ("Species", "species")
            ]:
                if item.get(key) not in (None, "", "Not available"):
                    st.write(f"**{label}:** {item.get(key)}")
            st.caption("Metadata availability varies. Catalogue identifiers are cell-line references, not patient identifiers.")
    else: st.info("No matching cell-line records found.")

# DRUG–CANCER COMPARISON
elif page == "Drug–Cancer Comparison":
    heading("RESEARCH DRUG RANKING", "Drug–Cancer Comparison",
            "Compare the model's predicted drug responses for one prepared cancer cell line.")
    cell = st.selectbox("Cancer cell line", cells, key="comparison_cell")
    if st.button("Compare drugs", type="primary"):
        try:
            df = con.execute("SELECT * FROM research_data WHERE CAST(cell AS VARCHAR)=?", [cell]).fetchdf()
            df = df.drop_duplicates(subset=["drug"]).copy()
            x = df[feature_cols].to_numpy(dtype=np.float32)
            if not np.isfinite(x).all(): raise ValueError("Invalid feature values in comparison data.")
            with torch.no_grad():
                pred = model(torch.tensor(scaler.transform(x), dtype=torch.float32)).numpy().reshape(-1)
            df["Predicted LN_IC50"] = pred
            df["Measured LN_IC50"] = df["LN_IC50"]
            out = df[["drug", "Predicted LN_IC50", "Measured LN_IC50"]].sort_values("Predicted LN_IC50").reset_index(drop=True)
            out.insert(0, "Rank", np.arange(1, len(out) + 1))
            st.session_state.comparison_result = out.rename(columns={"drug": "Drug ID"})
            st.session_state.comparison_cell_name = cell
        except Exception as e: st.error(str(e))
    if st.session_state.get("comparison_result") is not None:
        st.markdown(f"### Ranked drug results for {st.session_state.get('comparison_cell_name', cell)}")
        st.dataframe(st.session_state.comparison_result, use_container_width=True, hide_index=True)
        st.caption("Lower predicted LN_IC50 indicates greater predicted sensitivity within this research model.")
        st.warning("Research comparison only. Results are not clinical advice.")

# PATHWAY ANALYSIS
elif page == "Pathway Analysis":
    heading("MULTI-OMICS PATHWAY FEATURES", "Pathway Analysis",
            "Explore the five feature groups and pathway annotations represented in the PathDSP model.")
    metric_row([
        ("Total model features", "1,031", "Input features"), ("Pathway feature groups", "4", "DG, EXP, MUT and CNV"),
        ("Expression pathways", "187", "EXP group"), ("Network pathway features", "196", "DG, MUT and CNV groups")
    ])
    groups = [
        ("CHEM", "Chemical fingerprints", "256 Morgan fingerprint features representing chemical structure."),
        ("DG-Net", "Drug–Gene Network", "196 pathway features representing drug target and off-target network enrichment."),
        ("EXP", "Expression pathways", "187 pathway features derived from gene-expression enrichment scores."),
        ("MUT-Net", "Mutation network", "196 pathway features derived from mutation network enrichment."),
        ("CNV-Net", "Copy-number network", "196 pathway features derived from copy-number network enrichment.")
    ]
    for start in range(0, len(groups), 2):
        cols = st.columns(2)
        for col, group in zip(cols, groups[start:start+2]):
            with col:
                with st.container(border=True):
                    st.markdown(f"### {group[0]}"); st.write(f"**{group[1]}**"); st.write(group[2])
    st.markdown("### Drug-associated pathway annotations")
    q = st.text_input("Search pathway, drug or target", key="pathway_search")
    pdf = pd.DataFrame([{"Drug": x.get("drug_name"), "Putative target": x.get("putative_target") or "Not specified",
                         "Pathway": x.get("pathway") or "Not specified"} for x in drug_catalog])
    if q: pdf = pdf[pdf.astype(str).apply(lambda c: c.str.contains(q, case=False, na=False)).any(axis=1)]
    st.dataframe(pdf.head(100), use_container_width=True, hide_index=True)
    st.caption("Annotations and feature-group descriptions do not claim pathway activation, inhibition or causality. Full pathway-level enrichment scores are not displayed.")


# SHAP EXPLAINABILITY
elif page == "SHAP Explainability":
    heading("EXPLAINABLE ARTIFICIAL INTELLIGENCE", "SHAP explainability",
            "Actual feature importance calculated from 100 explained samples.")
    st.markdown("### Top 20 influential features")
    top = shap_data.sort_values("mean_absolute_shap", ascending=False).head(20)
    st.bar_chart(top.set_index("feature")["mean_absolute_shap"], horizontal=True, height=560)
    st.dataframe(top, use_container_width=True, hide_index=True)
    st.caption("Mean absolute SHAP indicates model influence, not biological causation.")

# PREDICTION HISTORY
elif page == "Prediction History":
    heading("SAVED RESEARCH RESULTS", "Prediction History",
            "Your saved drug–cell-line predictions, retained in the project database.")
    q = st.text_input("Search drug or cell line", key="history_search")
    c1, c2 = st.columns([1, 5])
    with c1:
        if st.button("Search history"): st.session_state.history_term = q
    with c2:
        if st.button("Clear search"):
            st.session_state.history_term = ""; st.rerun()
    try:
        records = list_predictions(user["id"], st.session_state.get("history_term", q))
        df = pd.DataFrame(records)
        st.markdown(f"### Saved predictions ({len(df)})")
        if not df.empty:
            cols = [x for x in ["created_at", "drug", "cell_line", "predicted_ln_ic50", "actual_ln_ic50", "id"] if x in df.columns]
            display = df[cols].rename(columns={
                "created_at": "Date & time", "drug": "Drug", "cell_line": "Cell line",
                "predicted_ln_ic50": "Predicted LN_IC50", "actual_ln_ic50": "Observed LN_IC50",
                "id": "History ID"
            })
            st.dataframe(display, use_container_width=True, hide_index=True)
            st.download_button("Export CSV ↓", df.to_csv(index=False).encode("utf-8"),
                               file_name="pathdsp_prediction_history.csv", mime="text/csv")
        else: st.info("No saved predictions found.")
    except Exception as e: st.error(f"Could not load prediction history: {e}")
    st.markdown('<p class="pd-note">These are research predictions, not clinical treatment recommendations. Observed values come from the prepared research dataset; selected pairs may have been used during training.</p>', unsafe_allow_html=True)

# MODEL PERFORMANCE
elif page == "Model Performance":
    heading("MODEL EVALUATION", "Model performance",
            "Measured results from your trained model and group-held-out validation.")
    st.markdown("### Random drug–cell pair test")
    metric_row([
        ("MAE", f"{model_metrics.get('test_MAE', float('nan')):.3f}", "Mean absolute error"),
        ("RMSE", f"{model_metrics.get('test_RMSE', float('nan')):.3f}", "Root mean squared error"),
        ("R²", f"{model_metrics.get('test_R2', float('nan')):.3f}", "Coefficient of determination"),
        ("Pearson", f"{model_metrics.get('test_Pearson_correlation', float('nan')):.3f}", "Correlation")
    ])
    st.markdown("### Independent group validation")
    rows = []
    for v in validation:
        rows.append({
            "Validation": "Unseen drugs" if v.get("validation") == "unseen_drugs" else "Unseen cell lines",
            "MAE": v.get("test_MAE"), "RMSE": v.get("test_RMSE"),
            "R²": v.get("test_R2"), "Pearson": v.get("test_Pearson")
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.warning("Unseen-drug performance is weak. Unseen-cell-line performance is stronger. Random pair-split performance does not establish performance on entirely new drugs.")

# DATASET MANAGEMENT
elif page == "Dataset Management":
    heading("DATA OVERVIEW", "Dataset management",
            "Summary of the prepared model input cohort.")
    metric_row([
        ("Drug–cell records", f"{model_metrics.get('rows_total', 52120):,}", "Complete training matrix"),
        ("Drugs", model_metrics.get("drug_count", len(drugs)), "Prepared cohort"),
        ("Cell lines", model_metrics.get("cell_line_count", len(cells)), "Matched cohort"),
        ("Features", model_metrics.get("feature_count", len(feature_cols)), "Numerical model inputs")
    ])
    st.markdown("### Feature groups")
    for code, description, count in [
        ("CHEM", "Chemical fingerprints", "256"),
        ("DG-Net", "Drug target pathway network", "196"),
        ("EXP", "Gene expression pathways", "187"),
        ("MUT-Net", "Mutation pathway network", "196"),
        ("CNV-Net", "Copy-number pathway network", "196")
    ]:
        a, b, c = st.columns([1, 3, 2])
        a.markdown(f"**{code}**"); b.write(description); c.caption(f"{count} features · Included in training matrix")
    st.caption("The deployment matrix contains prepared model inputs. Raw research files are not required at prediction time.")

# ABOUT PATHDSP
elif page == "About PathDSP":
    heading("PROJECT INFORMATION", "About PathDSP",
            "A pathway-informed deep learning research platform for cancer drug sensitivity prediction.")
    st.markdown('<div class="pd-about"><h2>🧬 PathDSP</h2><p>Pathway-based Drug Sensitivity Prediction</p></div>', unsafe_allow_html=True)
    cards = [
        ("🧠 Research objective", "Explore relationships between drug molecular properties, cancer pathways and drug response using a neural network."),
        ("🕸 Five feature groups", "CHEM, DG-Net, EXP, MUT-Net and CNV-Net combine chemical fingerprints and pathway-level molecular information."),
        ("⚗ Research dataset", "Prepared research cohort: 152 drugs, 390 cell lines and 52,120 drug–cell-line records with 1,031 input features."),
        ("🛡 Scientific limitations", "This is a research prototype. Unseen-drug generalisation is currently weak. Predictions must not be used for patient treatment decisions.")
    ]
    cols = st.columns(2)
    for i, (title, description) in enumerate(cards):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"### {title}"); st.write(description)
    with st.container(border=True):
        st.markdown('<span class="pd-eyebrow">SCIENTIFIC REFERENCE</span>', unsafe_allow_html=True)
        st.markdown("### Research foundation")
        st.write("Tang & Gottlieb (2021), Explainable drug sensitivity prediction through cancer pathway enrichment, Scientific Reports.")
        st.caption("This project is an implementation inspired by the published methodology. Dataset and processing differences mean it should not be described as an exact reproduction.")

st.markdown('<div class="pd-footer">PathDSP · Tang & Gottlieb (2021) inspired · Research prototype · Not for clinical use</div>', unsafe_allow_html=True)