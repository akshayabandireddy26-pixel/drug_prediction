from pathlib import Path
import json, sys, html
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta
import torch, duckdb, joblib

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
st.set_page_config(page_title="PathDSP | Drug Sensitivity", page_icon="🧬", layout="wide")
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


/* ===== PATHDSP PREMIUM PASTEL LOGIN ===== */

@keyframes loginReveal {
    from { opacity:0; transform:translateY(16px); }
    to { opacity:1; transform:translateY(0); }
}

@keyframes cellBreathe {
    0%,100% { transform:scale(1); }
    50% { transform:scale(1.035); }
}

@keyframes pathwayPulse {
    0%,100% { opacity:.4; }
    50% { opacity:1; }
}

@keyframes dnaDrift {
    0%,100% { transform:translateY(0); }
    50% { transform:translateY(-7px); }
}

/* All special backgrounds are restricted to the login screen. */
.stApp:has(.pd-login-screen) {
    background:
        radial-gradient(ellipse at 12% 15%, #e8ddff 0%, transparent 38%),
        radial-gradient(ellipse at 85% 80%, #f9e1f0 0%, transparent 40%),
        radial-gradient(ellipse at 55% 50%, #e1f5ef 0%, transparent 48%),
        #f8f7fc !important;
}

.stApp:has(.pd-login-screen) [data-testid="stSidebar"] {
    display:none;
}

.stApp:has(.pd-login-screen) [data-testid="stMain"] {
    background:transparent !important;
}

.pd-login-screen {
    display:none;
}

.pd-login-visual {
    min-height:570px;
    padding:20px;
    border-radius:28px;
    background:linear-gradient(145deg,#e9e0ff,#f8e7f3 55%,#e2f5ef);
    display:flex;
    flex-direction:column;
    justify-content:center;
    overflow:hidden;
    animation:loginReveal .8s ease both;
}

.pd-login-visual svg {
    width:100%;
    max-height:350px;
}

.pd-login-visual .cell-core {
    transform-origin:250px 170px;
    animation:cellBreathe 5s ease-in-out infinite;
}

.pd-login-visual .path-node {
    animation:pathwayPulse 3s ease-in-out infinite;
}

.pd-login-visual .dna-art {
    animation:dnaDrift 5s ease-in-out infinite;
}

.pd-login-visual h2 {
    font-size:29px;
    line-height:1.25;
    color:#403750;
    margin:12px 0;
}

.pd-login-visual p {
    color:#766c89;
    line-height:1.7;
    font-size:13px;
}

.pd-login-visual .science-tag {
    display:inline-block;
    padding:7px 12px;
    margin:4px;
    border-radius:20px;
    background:#ffffffbb;
    color:#715c99;
    font-size:10px;
    font-weight:700;
}

.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] {
    background:#ffffffed;
    border:1px solid #ffffff;
    border-radius:25px;
    padding:20px;
    box-shadow:0 16px 45px rgba(105,78,145,.11);
    animation:loginReveal .8s ease both;
}

.stApp:has(.pd-login-screen) h1,
.stApp:has(.pd-login-screen) h2,
.stApp:has(.pd-login-screen) h3 {
    color:#403750 !important;
}

.stApp:has(.pd-login-screen) .stTextInput input {
    min-height:46px;
    border-radius:12px !important;
    background:#fbfaff !important;
    border:1px solid #e7def5 !important;
}

.stApp:has(.pd-login-screen) .stTextInput input:focus {
    border-color:#a88bd8 !important;
    box-shadow:0 0 0 3px #8768dc19 !important;
}

.stApp:has(.pd-login-screen) .stFormSubmitButton button {
    min-height:47px;
    border-radius:12px !important;
    background:linear-gradient(100deg,#8768dc,#b17bc8) !important;
    color:white !important;
    box-shadow:0 7px 18px #8768dc30;
    transition:transform .25s ease,box-shadow .25s ease;
}

.stApp:has(.pd-login-screen) .stFormSubmitButton button:hover {
    transform:translateY(-2px);
    box-shadow:0 10px 23px #8768dc40;
}

.stApp:has(.pd-login-screen) [data-baseweb="tab-list"] {
    gap:10px;
}

.stApp:has(.pd-login-screen) [data-baseweb="tab"] {
    border-radius:10px;
}

@media(max-width:800px) {
    .pd-login-visual {
        min-height:350px;
    }
}

@media(prefers-reduced-motion:reduce) {
    .pd-login-visual *,
    .stApp:has(.pd-login-screen) * {
        animation:none !important;
        transition:none !important;
    }
}


/* PATHDSP SAFE BACKGROUND ANIMATIONS */

@keyframes pdFloat {
    0%, 100% { transform: translate3d(0, 0, 0) rotate(0deg); }
    50% { transform: translate3d(12px, -22px, 0) rotate(8deg); }
}
@keyframes pdDrift {
    0%, 100% { transform: translateY(0) rotate(-8deg); }
    50% { transform: translateY(-25px) rotate(8deg); }
}
@keyframes pdGlow {
    0%, 100% { opacity: .18; }
    50% { opacity: .48; }
}

.pd-drug-atmosphere {
    position: fixed;
    inset: 0;
    overflow: hidden;
    pointer-events: none;
    z-index: 0;
}

.pd-drug-atmosphere > div {
    position: absolute;
    pointer-events: none;
    animation: pdFloat 12s ease-in-out infinite;
}

.pd-capsule {
    width: 58px;
    height: 23px;
    border-radius: 30px;
    border: 1px solid #c6a9e8;
    background: linear-gradient(90deg, #e7d9ff 50%, #f7dced 50%);
    opacity: .34;
}
.pd-capsule.one { top: 17%; left: 3%; }
.pd-capsule.two { bottom: 14%; right: 5%; animation-delay: -5s; }

.pd-cell {
    width: 95px;
    height: 95px;
    border-radius: 48% 52% 60% 40%;
    border: 2px solid #c9b5e9;
    background: radial-gradient(circle, #f3dff2 0 18%, #e9ddfa 19% 42%, #eee6fa55 43%);
    opacity: .22;
    animation: pdGlow 7s ease-in-out infinite;
}
.pd-cell.one { top: 34%; right: 3%; }
.pd-cell.two { bottom: 9%; left: 8%; animation-delay: -3s; }

.pd-molecule {
    width: 65px;
    height: 65px;
    border: 1px solid #a9d8ca;
    border-radius: 50%;
    opacity: .28;
}
.pd-molecule::before,
.pd-molecule::after {
    content: "";
    position: absolute;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #c5a9e8;
    box-shadow: 28px 8px 0 #e9b9d8, 14px 35px 0 #a9d8ca;
}
.pd-molecule.one { top: 12%; right: 19%; }
.pd-molecule.two { bottom: 20%; left: 28%; animation-delay: -6s; }

.pd-dna {
    width: 28px;
    height: 125px;
    right: 11%;
    top: 48%;
    opacity: .22;
    background: repeating-linear-gradient(
        0deg,
        transparent 0 9px,
        #b69adf 10px 12px,
        transparent 13px 19px
    );
    border-left: 3px solid #c6a9e8;
    border-right: 3px solid #e8b8d8;
    border-radius: 50%;
    animation: pdDrift 14s ease-in-out infinite;
}
.pd-orb {
    width: 13px;
    height: 13px;
    border-radius: 50%;
    background: #d9c7f2;
    box-shadow: 0 0 22px #d9c7f2;
    opacity: .35;
}
.pd-orb.one { top: 25%; left: 22%; }
.pd-orb.two { bottom: 27%; right: 24%; animation-delay: -4s; }

/* Keep all application content above the decorative layer. */
.stApp [data-testid="stAppViewContainer"] {
    position: relative;
    z-index: 1;
    background: transparent;
}
.stApp [data-testid="stMain"],
.stApp [data-testid="stSidebar"] {
    position: relative;
    z-index: 1;
}
.stApp [data-testid="stVerticalBlockBorderWrapper"],
.stApp div[data-testid="stMetric"],
.stApp .pd-panel,
.stApp .pd-entity,
.stApp .pd-about {
    background-color: #ffffff !important;
}

/* Keep the existing Design 2 illustration intact and readable. */
.pd-login-visual {
    position: relative;
    isolation: isolate;
}
.pd-login-visual > * {
    position: relative;
    z-index: 1;
}
.pd-login-visual::before,
.pd-login-visual::after {
    content: "";
    position: absolute;
    width: 100px;
    height: 100px;
    border-radius: 50%;
    pointer-events: none;
    z-index: 0;
    background: radial-gradient(circle, #ffffff88, #d9c7f222 65%, transparent 70%);
    animation: pdFloat 9s ease-in-out infinite;
}
.pd-login-visual::before { top: 5%; right: 4%; }
.pd-login-visual::after { bottom: 5%; left: 3%; animation-delay: -4s; }

@media (prefers-reduced-motion: reduce) {
    .pd-drug-atmosphere *,
    .pd-login-visual::before,
    .pd-login-visual::after {
        animation: none !important;
    }
}
\n
/* PATHDSP VISIBLE PASTEL SCIENTIFIC MOTION */

@keyframes pdBackgroundFloat {
    0%, 100% { transform: translate(0, 0) scale(1); }
    50% { transform: translate(35px, -28px) scale(1.12); }
}
@keyframes pdBackgroundDrift {
    0%, 100% { transform: translateY(0) rotate(0deg); }
    50% { transform: translateY(-32px) rotate(12deg); }
}
@keyframes pdBackgroundPulse {
    0%, 100% { opacity: .45; }
    50% { opacity: .9; }
}

/* Visible animated decoration behind the complete application. */
.stApp {
    position: relative;
    isolation: isolate;
}
.stApp::before,
.stApp::after {
    content: "";
    position: fixed;
    display: block;
    pointer-events: none;
    z-index: 0;
    border-radius: 50%;
}
.stApp::before {
    width: 230px;
    height: 230px;
    top: 12%;
                                               irc                                               irc                             tion: pdBackgroundFloat 11s ease-in-out infinite;
}
.stApp::after {
    width: 260px;
    height: 260px;
    bottom: 5%;
    right: 1%;
    background: radial-gradient(circle, #f0bddd 0%, #f8e1f0 45%, transparent 72%);
    filter: blur(6px);
    animation: pdBackgroundFloat 13s ease-in-out infinite reverse;
}

/* Keep the application content above the animated background. */
.stApp [data-testid="stAppViewContainer"] {
    position: relative;
    z-index: 1;
    background: transparent !important;
}
.stApp [data-testid="stMain"],
.stApp [data-testid="stSidebar"] {
    background: transparent;
}

/* Make existing decorative scientific objects easier to see. */
.pd-drug-atmosphere {
    z-index: 0 !important;
}
.pd-capsule {
    opacity: .72 !important;
    border-width: 2px !important;
}
.pd-cell {
    opacity: .62 !important;
    border-width: 2px !important;
}
.pd-molecule {
    opacity: .65 !important;
    border-width: 2px !important;
}
.pd-dna {
    opacity: .58 !important;
    border-left-width: 4px !important;
    border-right-width: 4px !important;
}

/* Extra motion around the illustration, never over the login form. */
.pd-login-visual {
    position: relative;
    overflow: hidden;
}
.pd-login-visual .cell-core {
    animation: cellBreathe 3.5s ease-in-out infinite !important;
}
.pd-login-visual .path-node {
    animation: pathwayPulse 1.8s ease-in-out infinite !important;
}
.pd-login-visual .dna-art {
    animation: dnaDrift 3.5s ease-in-out infinite !important;
}

@media (prefers-reduced-motion: reduce) {
    .stApp::before,
    .stApp::after {
        animation: none !important;
    }
}


/* PATHDSP CANCER RESEARCH ANIMATION PACK */

@keyframes pdCapsuleTravel {
    0%,100% { transform: translate(0,0) rotate(-18deg); }
    50% { transform: translate(18px,-30px) rotate(18deg); }
}
@keyframes pdCancerPulse {
    0%,100% { transform: scale(.94) rotate(0deg); }
    50% { transform: scale(1.08) rotate(8deg); }
}
@keyframes pdDnaMotion {
    0%,100% { transform: translateY(0) rotate(-8deg); }
    50% { transform: translateY(-35px) rotate(8deg); }
}
@keyframes pdMolecularGlow {
    0%,100% { opacity:.45; filter:brightness(1); }
    50% { opacity:1; filter:brightness(1.5); }
}
@keyframes pdParticleTravel {
    0% { transform:translate(0,0); opacity:.2; }
    50% { opacity:.9; }
    100% { transform:translate(24px,-45px); opacity:.2; }
}

/* Keep decorations behind all content. */
.pd-drug-atmosphere {
    position:fixed !important;
    inset:0 !important;
    z-index:0 !important;
    pointer-events:none !important;
    overflow:hidden !important;
}
.stApp [data-testid="stAppViewContainer"],
.stApp [data-testid="stMain"],
.stApp [data-testid="stSidebar"] {
    position:relative;
    z-index:1;
}

/* AI research nodes with a visible two-part design. */
.pd-drug-atmosphere .pd-capsule {
    width:76px !important;
    height:29px !important;
    border:2px solid #a98bd3 !important;
    border-radius:30px !important;
    background:linear-gradient(90deg,#c9b1f2 0 49%,#f5c6e1 50% 100%) !important;
    box-shadow:0 5px 20px #a98bd344;
    animation:pdCapsuleTravel 8s ease-in-out infinite !important;
}
.pd-drug-atmosphere .pd-capsule::after {
    content:"";
    position:absolute;
    left:49%;
    top:0;
    height:100%;
    border-left:2px solid #ffffffbb;
}
.pd-drug-atmosphere .pd-capsule.one {
    top:17%;
    left:3%;
}
.pd-drug-atmosphere .pd-capsule.two {
    top:72%;
    right:4%;
    left:auto;
    animation-delay:-4s !important;
}

/* Cancer cells with nucleus and membrane detail. */
.pd-drug-atmosphere .pd-cell {
    width:100px !important;
    height:100px !important;
    border:3px solid #bd91d8 !important;
    border-radius:46% 54% 58% 42% !important;
    background:radial-gradient(circle at 48% 48%,
        #b58bd7 0 13%,
        #e8b9df 14% 27%,
        #f6d8ed 28% 55%,
        #d9c4f2 56% 100%) !important;
    box-shadow:0 0 25px #d3a8e966,inset 0 0 18px #ffffffaa;
    animation:pdCancerPulse 5s ease-in-out infinite !important;
}
.pd-drug-atmosphere .pd-cell::before {
    content:"";
    position:absolute;
    inset:-9px;
    border:2px dotted #b88ad5;
    border-radius:48%;
}
.pd-drug-atmosphere .pd-cell::after {
    content:"";
    position:absolute;
    width:11px;
    height:11px;
    left:18%;
    top:23%;
    border-radius:50%;
    background:#ffffffcc;
    box-shadow:48px 5px 0 #ffffff99,35px 62px 0 #ffffffaa;
}
.pd-drug-atmosphere .pd-cell.one {
    top:36%;
    right:3%;
    left:auto;
}
.pd-drug-atmosphere .pd-cell.two {
    bottom:8%;
    left:7%;
    top:auto;
    animation-delay:-2.5s !important;
}

/* DNA ladder with moving strands. */
.pd-drug-atmosphere .pd-dna {
    width:42px !important;
    height:150px !important;
    top:48%;
    right:13%;
    left:auto;
    border:0 !important;
    border-radius:0 !important;
    background:
      repeating-linear-gradient(
        0deg,
        transparent 0 8px,
        #a987d5 9px 12px,
        transparent 13px 19px
      ) !important;
    opacity:.8 !important;
    animation:pdDnaMotion 7s ease-in-out infinite !important;
}
.pd-drug-atmosphere .pd-dna::before,
.pd-drug-atmosphere .pd-dna::after {
    content:"";
    position:absolute;
    top:0;
    width:12px;
    height:100%;
    border:3px solid transparent;
    border-radius:50%;
}
.pd-drug-atmosphere .pd-dna::before {
    left:0;
    border-left-color:#9b7acb;
}
.pd-drug-atmosphere .pd-dna::after {
    right:0;
    border-right-color:#dc9ec9;
}

/* Molecular networks and pathway nodes. */
.pd-drug-atmosphere .pd-molecule {
    width:72px !important;
    height:72px !important;
    border:2px solid #9bcdbf !important;
    border-radius:50%;
    background:
      radial-gradient(circle at 50% 0%,#b69add 0 7px,transparent 8px),
      radial-gradient(circle at 100% 50%,#e6a9d0 0 7px,transparent 8px),
      radial-gradient(circle at 50% 100%,#a3d8c7 0 7px,transparent 8px),
      radial-gradient(circle at 0% 50%,#b69add 0 7px,transparent 8px);
    animation:pdMolecularGlow 3s ease-in-out infinite !important;
}
.pd-drug-atmosphere .pd-molecule.one {
    top:12%;
    right:20%;
    left:auto;
}
.pd-drug-atmosphere .pd-molecule.two {
    bottom:18%;
    left:27%;
    top:auto;
    animation-delay:-1.5s !important;
}

/* Glowing particles. */
.pd-drug-atmosphere .pd-orb {
    width:13px !important;
    height:13px !important;
    border-radius:50%;
    background:#a98bd8 !important;
    box-shadow:0 0 12px 5px #c9b2ee88 !important;
    animation:pdParticleTravel 6s ease-in-out infinite !important;
}
.pd-drug-atmosphere .pd-orb.two {
    animation-delay:-3s !important;
}

/* Keep login card and dashboard panels opaque and readable. */
.stApp [data-testid="stVerticalBlockBorderWrapper"],
.stApp [data-testid="stMetric"],
.stApp .pd-panel,
.stApp .pd-entity,
.stApp .pd-about {
    background-color:#ffffff !important;
    position:relative;
    z-index:2;
}

/* Avoid visual clutter on narrow screens. */
@media(max-width:700px) {
    .pd-drug-atmosphere .pd-cell,
    .pd-drug-atmosphere .pd-molecule {
        transform:scale(.7);
    }
}
@media(prefers-reduced-motion:reduce) {
    .pd-drug-atmosphere *,
    .pd-drug-atmosphere *::before,
    .pd-drug-atmosphere *::after {
        animation:none !important;
    }
}


/* PATHDSP SIDEBAR: NO ANIMATIONS */
.stApp [data-testid="stSidebar"] {
    background: #ffffff !important;
    z-index: 100 !important;
    isolation: isolate !important;
    opacity: 1 !important;
}
.stApp [data-testid="stSidebar"] > div {
    background: #ffffff !important;
    position: relative !important;
    z-index: 2 !important;
}
.stApp [data-testid="stSidebar"] * {
    animation: none !important;
    transition: none !important;
    text-shadow: none !important;
}
.stApp [data-testid="stSidebar"] [data-testid="stVerticalBlock"],
.stApp [data-testid="stSidebar"] [data-testid="stButton"] {
    position: relative !important;
    z-index: 3 !important;
}
.stApp [data-testid="stSidebar"] [data-testid="stButton"] > button {
    background: transparent !important;
}
.stApp [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"],
.stApp [data-testid="stSidebar"] [data-testid="stButton"] > button[data-testid="baseButton-primary"] {
    background: linear-gradient(105deg,#8068bd,#b47db8) !important;
    color: #ffffff !important;
}

/* Keep scientific animations in the main dashboard only. */
.stApp [data-testid="stMain"] {
    position: relative !important;
    z-index: 2 !important;
}


/* PATHDSP LOGIN FORM: STATIC AND CLEAR */

/* Remove full-page moving decorations while login is visible. */
.stApp:has(.pd-login-screen) .pd-drug-atmosphere {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
}
.stApp:has(.pd-login-screen)::before,
.stApp:has(.pd-login-screen)::after {
    animation: none !important;
}

/* Keep the login form panel clean and fully opaque. */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    opacity: 1 !important;
    animation: none !important;
    box-shadow: 0 16px 45px rgba(105,78,145,.11) !important;
}

/* No moving effects anywhere inside the login form. */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] * {
    animation: none !important;
    transition: none !important;
    text-shadow: none !important;
}

/* Keep fields, tabs and buttons clearly visible. */
.stApp:has(.pd-login-screen) .stTextInput,
.stApp:has(.pd-login-screen) .stTextInput input,
.stApp:has(.pd-login-screen) .stForm,
.stApp:has(.pd-login-screen) [data-baseweb="tab-list"],
.stApp:has(.pd-login-screen) [data-baseweb="tab"],
.stApp:has(.pd-login-screen) .stFormSubmitButton {
    position: relative !important;
    z-index: 5 !important;
    opacity: 1 !important;
}

.stApp:has(.pd-login-screen) .stTextInput input {
    background: #fbfaff !important;
    color: #403750 !important;
}

/* Preserve animations inside the left scientific illustration only. */
.stApp:has(.pd-login-screen) .pd-login-visual {
    animation: loginReveal .8s ease both;
}
.stApp:has(.pd-login-screen) .pd-login-visual .cell-core {
    animation: cellBreathe 5s ease-in-out infinite !important;
}
.stApp:has(.pd-login-screen) .pd-login-visual .path-node {
    animation: pathwayPulse 3s ease-in-out infinite !important;
}
.stApp:has(.pd-login-screen) .pd-login-visual .dna-art {
    animation: dnaDrift 5s ease-in-out infinite !important;
}


/* MALCL LOGIN: animated research illustration only */
@keyframes malclCellPulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.055); }
}
@keyframes malclNodePulse {
    0%, 100% { opacity: .55; }
    50% { opacity: 1; }
}
@keyframes malclDnaFloat {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-9px); }
}
.stApp:has(.pd-login-screen) .pd-login-visual .cell-core {
    transform-box: fill-box !important;
    transform-origin: center !important;
    animation: malclCellPulse 3.5s ease-in-out infinite !important;
}
.stApp:has(.pd-login-screen) .pd-login-visual .path-node {
    animation: malclNodePulse 1.8s ease-in-out infinite !important;
}
.stApp:has(.pd-login-screen) .pd-login-visual .dna-art {
    animation: malclDnaFloat 3.5s ease-in-out infinite !important;
}
.stApp:has(.pd-login-screen) .pd-login-visual {
    animation: loginReveal .8s ease both !important;
}
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"],
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] *,
.stApp:has(.pd-login-screen) .stTextInput,
.stApp:has(.pd-login-screen) .stTextInput *,
.stApp:has(.pd-login-screen) .stForm,
.stApp:has(.pd-login-screen) .stFormSubmitButton {
    animation: none !important;
}



/* PATHDSP FULL-SCREEN AMBIENT BACKGROUND */

.stApp:has(.pd-login-screen) {
    background:
        radial-gradient(ellipse at 12% 18%, rgba(75,190,220,.22), transparent 32%),
        radial-gradient(ellipse at 88% 16%, rgba(174,105,230,.24), transparent 34%),
        radial-gradient(ellipse at 78% 82%, rgba(75,190,220,.16), transparent 35%),
        radial-gradient(ellipse at 18% 88%, rgba(207,105,204,.18), transparent 35%),
        linear-gradient(135deg,#101a3b 0%,#202451 48%,#111b3b 100%) !important;
    background-attachment: fixed !important;
}

.stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"],
.stApp:has(.pd-login-screen) [data-testid="stMain"],
.stApp:has(.pd-login-screen) [data-testid="stMainBlockContainer"] {
    background: transparent !important;
}

.stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"] {
    position: relative;
    isolation: isolate;
}

.stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: -15%;
    z-index: -1;
    pointer-events: none;
    background:
        radial-gradient(circle at 15% 25%, rgba(91,224,245,.30) 0 2px, transparent 4px),
        radial-gradient(circle at 32% 72%, rgba(211,132,255,.38) 0 3px, transparent 6px),
        radial-gradient(circle at 72% 22%, rgba(103,210,255,.34) 0 2px, transparent 5px),
        radial-gradient(circle at 85% 68%, rgba(239,139,226,.32) 0 3px, transparent 6px),
        radial-gradient(circle at 52% 48%, rgba(129,143,255,.22) 0 2px, transparent 5px),
        radial-gradient(ellipse at 50% 50%, rgba(87,113,210,.10), transparent 65%);
    background-size: 420px 360px, 520px 440px, 460px 390px, 540px 460px, 380px 420px, 100% 100%;
    animation: pdAmbientFloat 24s ease-in-out infinite alternate;
}

.stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    opacity: .48;
    background-image:
        radial-gradient(circle, rgba(120,224,255,.75) 0 1px, transparent 2px),
        radial-gradient(circle, rgba(220,153,255,.65) 0 1px, transparent 2px),
        linear-gradient(115deg, transparent 46%, rgba(94,198,235,.10) 49%, transparent 52%),
        linear-gradient(25deg, transparent 46%, rgba(191,126,236,.09) 49%, transparent 52%);
    background-size: 95px 95px, 137px 137px, 520px 520px, 640px 640px;
    background-position: 0 0, 45px 30px, 0 0, 100px 50px;
    animation: pdParticleDrift 38s linear infinite;
}

@keyframes pdAmbientFloat {
    0% {
        transform: translate3d(-1.5%, -1%, 0) scale(1);
        filter: hue-rotate(0deg);
    }
    50% {
        transform: translate3d(1%, 1.5%, 0) scale(1.04);
    }
    100% {
        transform: translate3d(1.5%, -1%, 0) scale(1.02);
        filter: hue-rotate(14deg);
    }
}

@keyframes pdParticleDrift {
    from { background-position: 0 0, 45px 30px, 0 0, 100px 50px; }
    to { background-position: 95px 190px, -92px 167px, 260px 260px, -220px 320px; }
}

.stApp:has(.pd-login-screen) [data-testid="stHeader"] {
    background: transparent !important;
}

@media (prefers-reduced-motion: reduce) {
    .stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"]::before,
    .stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"]::after {
        animation: none !important;
    }
}



/* PATHDSP SCIENTIFIC SYMBOL BACKGROUND */
.stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"] {
    background-image: url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20width%3D%221600%22%20height%3D%22900%22%20viewBox%3D%220%200%201600%20900%22%3E%0A%20%20%20%20%3Cdefs%3E%0A%20%20%20%20%20%20%3ClinearGradient%20id%3D%22glow%22%20x2%3D%221%22%20y2%3D%221%22%3E%3Cstop%20stop-color%3D%22%2355e5ff%22/%3E%3Cstop%20offset%3D%221%22%20stop-color%3D%22%23c17bff%22/%3E%3C/linearGradient%3E%0A%20%20%20%20%20%20%3CradialGradient%20id%3D%22cell%22%3E%3Cstop%20stop-color%3D%22%23ed9aff%22%20stop-opacity%3D%22.8%22/%3E%3Cstop%20offset%3D%221%22%20stop-color%3D%22%238c55df%22%20stop-opacity%3D%22.15%22/%3E%3C/radialGradient%3E%0A%20%20%20%20%20%20%3Cfilter%20id%3D%22blur%22%3E%3CfeGaussianBlur%20stdDeviation%3D%225%22/%3E%3C/filter%3E%0A%20%20%20%20%3C/defs%3E%0A%20%20%20%20%3Cg%20fill%3D%22none%22%20stroke%3D%22url%28%23glow%29%22%20stroke-width%3D%224%22%20opacity%3D%22.68%22%3E%0A%20%20%20%20%20%20%3C%21--%20DNA%20helix%2C%20left%20edge%20--%3E%0A%20%20%20%20%20%20%3Cpath%20d%3D%22M-20%2040%20C180%20120%2010%20220%20180%20310%20S10%20500%20170%20610%20S20%20790%20160%20920%22/%3E%0A%20%20%20%20%20%20%3Cpath%20d%3D%22M160%2040%20C-20%20120%20150%20220%20-20%20310%20S150%20500%20-10%20610%20S140%20790%20-20%20920%22/%3E%0A%20%20%20%20%20%20%3Cg%20stroke-width%3D%223%22%3E%3Cpath%20d%3D%22M30%2085L110%2085%20M18%20150L125%20150%20M35%20220L100%20220%20M30%20285L115%20285%20M35%20360L105%20360%20M30%20435L115%20435%20M35%20510L105%20510%20M25%20585L120%20585%20M30%20660L110%20660%20M25%20735L120%20735%20M25%20810L110%20810%22/%3E%3C/g%3E%0A%20%20%20%20%20%20%3C%21--%20molecular%20network%20top%20right%20--%3E%0A%20%20%20%20%20%20%3Cg%20stroke-width%3D%223%22%3E%3Cpath%20d%3D%22M1120%2070L1200%2035L1280%2090L1360%2045L1440%20105L1520%2060%20M1200%2035L1220%20150L1300%20190L1360%2045%20M1280%2090L1350%20145L1440%20105L1510%20180%22/%3E%3C/g%3E%0A%20%20%20%20%20%20%3Cg%20fill%3D%22%237beaff%22%20stroke%3D%22none%22%3E%3Ccircle%20cx%3D%221120%22%20cy%3D%2270%22%20r%3D%2213%22/%3E%3Ccircle%20cx%3D%221200%22%20cy%3D%2235%22%20r%3D%2216%22/%3E%3Ccircle%20cx%3D%221280%22%20cy%3D%2290%22%20r%3D%2212%22/%3E%3Ccircle%20cx%3D%221360%22%20cy%3D%2245%22%20r%3D%2215%22/%3E%3Ccircle%20cx%3D%221440%22%20cy%3D%22105%22%20r%3D%2213%22/%3E%3Ccircle%20cx%3D%221520%22%20cy%3D%2260%22%20r%3D%2211%22/%3E%3Ccircle%20cx%3D%221220%22%20cy%3D%22150%22%20r%3D%2210%22/%3E%3Ccircle%20cx%3D%221300%22%20cy%3D%22190%22%20r%3D%2214%22/%3E%3Ccircle%20cx%3D%221350%22%20cy%3D%22145%22%20r%3D%229%22/%3E%3C/g%3E%0A%20%20%20%20%20%20%3C%21--%20molecular%20structure%20upper%20left%20--%3E%0A%20%20%20%20%20%20%3Cg%20stroke-width%3D%223%22%3E%3Cpath%20d%3D%22M250%20100L300%2070L350%20100L400%2070L450%20100L500%2070%20M300%2070L300%2020%20M350%20100L350%20150%20M450%20100L450%20150%22/%3E%3C/g%3E%0A%20%20%20%20%20%20%3Cg%20fill%3D%22%23d59aff%22%20stroke%3D%22none%22%3E%3Ccircle%20cx%3D%22250%22%20cy%3D%22100%22%20r%3D%2210%22/%3E%3Ccircle%20cx%3D%22300%22%20cy%3D%2270%22%20r%3D%2212%22/%3E%3Ccircle%20cx%3D%22350%22%20cy%3D%22100%22%20r%3D%2210%22/%3E%3Ccircle%20cx%3D%22400%22%20cy%3D%2270%22%20r%3D%2212%22/%3E%3Ccircle%20cx%3D%22450%22%20cy%3D%22100%22%20r%3D%2210%22/%3E%3Ccircle%20cx%3D%22500%22%20cy%3D%2270%22%20r%3D%2212%22/%3E%3C/g%3E%0A%20%20%20%20%20%20%3C%21--%20cancer%20cell%20lower%20left%20--%3E%0A%20%20%20%20%20%20%3Cg%20transform%3D%22translate%28170%20700%29%22%3E%0A%20%20%20%20%20%20%20%20%3Ccircle%20r%3D%22105%22%20fill%3D%22url%28%23cell%29%22%20stroke%3D%22%23c17bff%22%20stroke-width%3D%225%22/%3E%0A%20%20%20%20%20%20%20%20%3Ccircle%20r%3D%2242%22%20fill%3D%22%23bd83f3%22%20fill-opacity%3D%22.45%22%20stroke%3D%22%23e2a5ff%22%20stroke-width%3D%223%22/%3E%0A%20%20%20%20%20%20%20%20%3Cg%20stroke%3D%22%23d69aff%22%20stroke-width%3D%228%22%20stroke-linecap%3D%22round%22%3E%0A%20%20%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M0%20-105L-8%20-150%20M70%20-75L105%20-110%20M105%200L150%205%20M70%2075L105%20110%20M0%20105L5%20150%20M-75%2070L-115%20105%20M-105%200L-150%20-5%20M-70%20-75L-110%20-110%22/%3E%0A%20%20%20%20%20%20%20%20%3C/g%3E%0A%20%20%20%20%20%20%20%20%3Cg%20fill%3D%22%23f0b4ff%22%3E%3Ccircle%20cx%3D%22-35%22%20cy%3D%22-30%22%20r%3D%228%22/%3E%3Ccircle%20cx%3D%2238%22%20cy%3D%2230%22%20r%3D%229%22/%3E%3Ccircle%20cx%3D%2230%22%20cy%3D%22-45%22%20r%3D%226%22/%3E%3Ccircle%20cx%3D%22-42%22%20cy%3D%2240%22%20r%3D%227%22/%3E%3C/g%3E%0A%20%20%20%20%20%20%3C/g%3E%0A%20%20%20%20%20%20%3C%21--%20drug%20capsule%20--%3E%0A%20%20%20%20%20%20%3Cg%20transform%3D%22translate%28570%20180%29%20rotate%28-28%29%22%3E%0A%20%20%20%20%20%20%20%20%3Crect%20x%3D%22-68%22%20y%3D%22-27%22%20width%3D%22136%22%20height%3D%2254%22%20rx%3D%2227%22%20fill%3D%22%239c79ef%22%20fill-opacity%3D%22.3%22%20stroke%3D%22%23d6a2ff%22%20stroke-width%3D%224%22/%3E%0A%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M0%20-26V26%22%20stroke%3D%22%2365e5ff%22%20stroke-width%3D%224%22/%3E%0A%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M-66%200A27%2027%200%200%201%20-39%20-27H0V27H-39A27%2027%200%200%201%20-66%200%22%20fill%3D%22%236adcf4%22%20fill-opacity%3D%22.45%22/%3E%0A%20%20%20%20%20%20%3C/g%3E%0A%20%20%20%20%20%20%3C%21--%20data%20panels%20right%20--%3E%0A%20%20%20%20%20%20%3Cg%20transform%3D%22translate%281320%20390%29%22%20stroke%3D%22%2371e7ff%22%20stroke-width%3D%223%22%3E%0A%20%20%20%20%20%20%20%20%3Crect%20x%3D%22-5%22%20y%3D%22-5%22%20width%3D%22245%22%20height%3D%22190%22%20rx%3D%2218%22%20fill%3D%22%23253d79%22%20fill-opacity%3D%22.25%22/%3E%0A%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M20%2035H205%20M20%2065H170%20M20%2095H190%20M20%20125H130%22%20opacity%3D%22.65%22/%3E%0A%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M20%20155L55%20130L85%20145L120%20100L150%20115L185%2065L215%2080%22%20stroke%3D%22%23dc91ff%22%20stroke-width%3D%225%22/%3E%0A%20%20%20%20%20%20%3C/g%3E%0A%20%20%20%20%20%20%3C%21--%20protein%20ribbon%20lower%20right%20--%3E%0A%20%20%20%20%20%20%3Cg%20transform%3D%22translate%281120%20760%29%22%20stroke%3D%22%23b99aff%22%20stroke-width%3D%2212%22%20stroke-linecap%3D%22round%22%3E%0A%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M-130%2020C-90%20-110%20-30%20120%2020%20-20S100%20-100%20145%2010%22%20/%3E%0A%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M-100%2075C-40%20-45%2020%20130%2075%2025S130%20-25%20180%2065%22%20stroke%3D%22%2363dff5%22%20stroke-width%3D%227%22/%3E%0A%20%20%20%20%20%20%3C/g%3E%0A%20%20%20%20%20%20%3C%21--%20floating%20pathway%20nodes%20--%3E%0A%20%20%20%20%20%20%3Cg%20stroke%3D%22%237deaff%22%20stroke-width%3D%222%22%20opacity%3D%22.65%22%3E%0A%20%20%20%20%20%20%20%20%3Cpath%20d%3D%22M700%20650L770%20610L840%20655L910%20610L980%20650%22/%3E%0A%20%20%20%20%20%20%20%20%3Cg%20fill%3D%22%2375e8ff%22%3E%3Ccircle%20cx%3D%22700%22%20cy%3D%22650%22%20r%3D%229%22/%3E%3Ccircle%20cx%3D%22770%22%20cy%3D%22610%22%20r%3D%2211%22/%3E%3Ccircle%20cx%3D%22840%22%20cy%3D%22655%22%20r%3D%229%22/%3E%3Ccircle%20cx%3D%22910%22%20cy%3D%22610%22%20r%3D%2211%22/%3E%3Ccircle%20cx%3D%22980%22%20cy%3D%22650%22%20r%3D%229%22/%3E%3C/g%3E%0A%20%20%20%20%20%20%3C/g%3E%0A%20%20%20%20%3C/g%3E%0A%20%20%20%20%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: center center !important;
    background-size: cover !important;
    background-attachment: fixed !important;
    animation: pdScientificBackground 32s ease-in-out infinite alternate;
}
@keyframes pdScientificBackground {
    0% { background-position: 48% 48%; }
    100% { background-position: 52% 52%; }
}
.stApp:has(.pd-login-screen) [data-testid="stMain"],
.stApp:has(.pd-login-screen) [data-testid="stMainBlockContainer"] {
    background: transparent !important;
}
@media (prefers-reduced-motion: reduce) {
    .stApp:has(.pd-login-screen) [data-testid="stAppViewContainer"] {
        animation: none !important;
    }
}


/* PATHDSP LOGIN TEXT VISIBILITY FIX */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.97) !important;
    color: #38324b !important;
    border: 1px solid rgba(255,255,255,0.95) !important;
    box-shadow: 0 18px 55px rgba(5,12,35,0.28) !important;
}

.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h1,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h2,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h3 {
    color: #34294d !important;
    opacity: 1 !important;
}

.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] p,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"],
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] label {
    color: #514666 !important;
    opacity: 1 !important;
}

.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] .pd-eyebrow {
    color: #8763bd !important;
    font-weight: 800 !important;
    letter-spacing: 2px !important;
    opacity: 1 !important;
}

.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] .pd-note {
    color: #817493 !important;
}


/* PATHDSP CREAM-WHITE LOGIN HEADING */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h2,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h2 *,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] .pd-eyebrow,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] p {
    color: #FFF4E2 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #FFF4E2 !important;
    text-shadow: 0 1px 8px rgba(0,0,0,.35) !important;
}


/* PATHDSP FINAL LOGIN CONTRAST FIX */

/* Dark translucent login card */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17, 25, 65, 0.88) !important;
    border: 1px solid rgba(220, 210, 255, 0.35) !important;
    border-radius: 25px !important;
    box-shadow: 0 18px 55px rgba(0,0,0,0.30) !important;
}

/* Cream-white headings and welcome text */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h1,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h2,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h3,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] p,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] span,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] label,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"],
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] * {
    color: #FFF4E2 !important;
    -webkit-text-fill-color: #FFF4E2 !important;
    opacity: 1 !important;
    text-shadow: 0 1px 5px rgba(0,0,0,0.25) !important;
}

/* Email and password labels */
.stApp:has(.pd-login-screen) .stTextInput label,
.stApp:has(.pd-login-screen) .stTextInput label p,
.stApp:has(.pd-login-screen) .stTextInput label span {
    color: #FFF4E2 !important;
    -webkit-text-fill-color: #FFF4E2 !important;
    opacity: 1 !important;
}

/* Keep input fields light and readable */
.stApp:has(.pd-login-screen) .stTextInput input {
    background: #FFF9EE !important;
    color: #302747 !important;
    -webkit-text-fill-color: #302747 !important;
    border: 1px solid #E7D9F4 !important;
}

/* Placeholder text */
.stApp:has(.pd-login-screen) .stTextInput input::placeholder {
    color: #81758C !important;
    -webkit-text-fill-color: #81758C !important;
    opacity: 1 !important;
}

/* Keep sign-in button purple */
.stApp:has(.pd-login-screen) .stFormSubmitButton button {
    background: linear-gradient(100deg,#8768dc,#b17bc8) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}


/* MATCH LOGIN HEADING AND WELCOME TEXT TO INPUT LABEL */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] h2,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] .pd-eyebrow,
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] p {
    color: #FFF4E2 !important;
    -webkit-text-fill-color: #FFF4E2 !important;
    opacity: 1 !important;
    text-shadow: none !important;
}


/* EXACT LOGIN HEADING COLOUR MATCH */
.stApp:has(.pd-login-screen) .pd-login-title,
.stApp:has(.pd-login-screen) .pd-login-title *,
.stApp:has(.pd-login-screen) .pd-login-welcome,
.stApp:has(.pd-login-screen) .pd-eyebrow {
    color: #FFF4E2 !important;
    -webkit-text-fill-color: #FFF4E2 !important;
    opacity: 1 !important;
    text-shadow: 0 1px 5px rgba(0,0,0,.25) !important;
}

.stApp:has(.pd-login-screen) .pd-login-title {
    font-size: 30px !important;
    font-weight: 800 !important;
    margin-bottom: 12px !important;
}

.stApp:has(.pd-login-screen) .pd-login-welcome {
    font-size: 14px !important;
    font-weight: 500 !important;
    margin: 12px 0 20px !important;
}


/* PATHDSP COMPACT LOGIN SPACING FIX */

/* Reduce gaps inside the login card */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

/* PathDSP heading */
.stApp:has(.pd-login-screen) .pd-login-title {
    margin: 0 0 5px 0 !important;
    line-height: 1.15 !important;
}

/* Research workspace access */
.stApp:has(.pd-login-screen) .pd-eyebrow {
    display: block !important;
    margin: 0 0 5px 0 !important;
    line-height: 1.3 !important;
}

/* Welcome message */
.stApp:has(.pd-login-screen) .pd-login-welcome {
    margin: 5px 0 8px 0 !important;
    line-height: 1.4 !important;
}

/* Reduce space before the form */
.stApp:has(.pd-login-screen) [data-testid="stForm"] {
    margin-top: 0 !important;
    padding-top: 0 !important;
}

/* Reduce space between form fields */
.stApp:has(.pd-login-screen) [data-testid="stForm"] [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

/* Compact labels and input fields */
.stApp:has(.pd-login-screen) .stTextInput {
    margin-bottom: 0 !important;
}

.stApp:has(.pd-login-screen) .stTextInput label {
    margin-bottom: 3px !important;
}

/* Compact login card padding */
.stApp:has(.pd-login-screen) [data-testid="stVerticalBlockBorderWrapper"] {
    padding-top: 14px !important;
    padding-bottom: 14px !important;
}


/* REMOVE DISTRACTING LARGE GLOWING ORBS ON LOGIN */
.stApp:has(.pd-login-screen) .pd-drug-atmosphere .pd-orb {
    display: none !important;
    opacity: 0 !important;
    animation: none !important;
    filter: none !important;
}



/* REMOVE OVERSIZED GLOWING DOTS - KEEP SCIENTIFIC ANIMATIONS */

.stApp:has(.pd-login-screen)::before,
.stApp:has(.pd-login-screen)::after {
    display: none !important;
    content: none !important;
    background: none !important;
    box-shadow: none !important;
    filter: none !important;
}

.stApp:has(.pd-login-screen) .pd-login-visual::before,
.stApp:has(.pd-login-screen) .pd-login-visual::after {
    display: none !important;
    content: none !important;
    background: none !important;
    box-shadow: none !important;
    filter: none !important;
}

.stApp:has(.pd-login-screen) .pd-drug-atmosphere .pd-cell {
    box-shadow: none !important;
}

.stApp:has(.pd-login-screen) .pd-drug-atmosphere .pd-cell::after {
    display: none !important;
    content: none !important;
    box-shadow: none !important;
}

/* Keep capsules, DNA and molecular animations visible */
.stApp:has(.pd-login-screen) .pd-drug-atmosphere {
    display: block !important;
    visibility: visible !important;
}



/* =====================================================
   PATHDSP WORKSPACE LAYOUT — CONSISTENT PAGE ALIGNMENT
   Login screen is intentionally excluded.
   ===================================================== */

@media (min-width: 769px) {

    /* Independent scrolling: fixed sidebar and separate main workspace. */
    .stApp:not(:has(.pd-login-screen)) [data-testid="stSidebar"] {
        position: fixed !important;
        top: 0 !important;
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
        z-index: 100 !important;
        background: #ffffff !important;
        border-right: 1px solid #eeeaf4 !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stSidebar"] > div {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        overscroll-behavior: contain !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stMain"] {
        height: 100vh !important;
        min-height: 100vh !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        overscroll-behavior: contain !important;
        align-self: stretch !important;
        box-sizing: border-box !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stMain"] > div {
        min-height: 100% !important;
        box-sizing: border-box !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stMainBlockContainer"] {
        min-height: calc(100vh - 1px) !important;
        box-sizing: border-box !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stMain"] {
        min-width: 0 !important;
        width: 100% !important;
        position: relative !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stMainBlockContainer"] {
        width: 100% !important;
        max-width: 1440px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding: 2rem clamp(1.5rem, 3vw, 3rem) 3rem !important;
        box-sizing: border-box !important;
    }
}

/* Keep content readable on smaller screens. */
@media (max-width: 768px) {
    .stApp:not(:has(.pd-login-screen)) [data-testid="stMainBlockContainer"] {
        width: 100% !important;
        max-width: 100% !important;
        padding: 1.25rem 1rem 2rem !important;
        box-sizing: border-box !important;
    }
}

/* Prevent horizontal layout shifts between pages. */
.stApp:not(:has(.pd-login-screen)) [data-testid="stMain"] {
    min-width: 0 !important;
}

.stApp:not(:has(.pd-login-screen)) [data-testid="stMainBlockContainer"] {
    box-sizing: border-box !important;
}





/* ==========================================
   FINAL PATHDSP DESKTOP INDEPENDENT SCROLL
========================================== */

@media (min-width: 769px) {

    html, body, .stApp {
        height: 100% !important;
        overflow: hidden !important;
    }

    .stApp [data-testid="stAppViewContainer"] {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
    }

    /* Left sidebar: fixed position, independent scrolling */
    .stApp:not(:has(.pd-login-screen)) [data-testid="stSidebar"] {
        position: fixed !important;
        top: 0 !important;
        bottom: 0 !important;
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
        z-index: 100 !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stSidebar"] > div {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        overscroll-behavior: contain !important;
    }

    /* Right workspace: full-height independent scrolling */
    .stApp:not(:has(.pd-login-screen)) [data-testid="stMain"] {
        height: 100vh !important;
        max-height: 100vh !important;
        min-height: 0 !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        overscroll-behavior: contain !important;
        position: relative !important;
        z-index: 2 !important;
    }

    .stApp:not(:has(.pd-login-screen)) [data-testid="stMainBlockContainer"] {
        min-height: 100% !important;
        box-sizing: border-box !important;
    }
}


/* ==========================================
   PATHDSP COLLAPSIBLE SIDEBAR
========================================== */

/* Smooth sidebar width transition */
.stApp [data-testid="stSidebar"] {
    transition: width .28s ease, min-width .28s ease;
    background: #ffffff !important;
}

/* Collapsed state: icons remain visible */
.stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed) {
    width: 82px !important;
    min-width: 82px !important;
    max-width: 82px !important;
}

.stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed)
[data-testid="stButton"] > button {
    justify-content: center !important;
    padding: .65rem .35rem !important;
    text-align: center !important;
    font-size: 0 !important;
}

.stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed)
[data-testid="stButton"] > button [data-testid="stIconMaterial"],
.stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed)
[data-testid="stButton"] > button svg {
    font-size: 21px !important;
    width: 21px !important;
    height: 21px !important;
}

/* Keep toggle button usable */
.stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed)
[data-testid="stButton"]:has(button[key="pd_sidebar_toggle"]) {
    width: 100%;
}

/* Expanded state */
.stApp [data-testid="stSidebar"]:has(.pd-sidebar-expanded) {
    width: 260px !important;
    min-width: 260px !important;
    max-width: 260px !important;
}

/* Mobile: compact sidebar when collapsed */
@media (max-width: 768px) {
    .stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed) {
        width: 76px !important;
        min-width: 76px !important;
        max-width: 76px !important;
    }

    .stApp [data-testid="stSidebar"]:has(.pd-sidebar-expanded) {
        width: 250px !important;
        min-width: 250px !important;
        max-width: 250px !important;
    }
}



/* Keep expand/collapse arrow visible in icon-only mode */
.stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed)
.st-key-pd_sidebar_toggle_wrap [data-testid="stButton"] > button {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    font-size: 20px !important;
    min-height: 42px !important;
    color: #674a9b !important;
}

.stApp [data-testid="stSidebar"]:has(.pd-sidebar-collapsed)
.st-key-pd_sidebar_toggle_wrap [data-testid="stIconMaterial"] {
    display: inline-flex !important;
    visibility: visible !important;
}



/* PATHDSP FINAL SIDEBAR AND SCROLL FIX */

/* Hide Streamlit's duplicate native sidebar arrow.
   Keep the custom PathDSP expand/collapse button. */
.stApp [data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

/* Lock the application to the viewport. */
@media (min-width: 769px) {
    html, body, .stApp {
        height: 100vh !important;
        overflow: hidden !important;
    }

    .stApp [data-testid="stAppViewContainer"] {
        height: 100vh !important;
        overflow: hidden !important;
    }

    /* Sidebar outer frame */
    .stApp:not(:has(.pd-login-screen)) [data-testid="stSidebar"] {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
    }

    /* Actual sidebar content scroll area */
    .stApp:not(:has(.pd-login-screen))
    [data-testid="stSidebarContent"] {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        overscroll-behavior-y: contain !important;
    }

    /* Main workspace gets its own full-height scroll area */
    .stApp:not(:has(.pd-login-screen)) [data-testid="stMain"] {
        height: 100vh !important;
        min-height: 0 !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        overscroll-behavior-y: contain !important;
    }
}




/* Keep dashboard content clear of the fixed sidebar */
@media (min-width: 769px) {

    .stApp [data-testid="stAppViewContainer"]:has(.pd-sidebar-collapsed)
    [data-testid="stMain"] {
        margin-left: 82px !important;
        width: calc(100% - 82px) !important;
        max-width: calc(100% - 82px) !important;
    }

    .stApp [data-testid="stAppViewContainer"]:has(.pd-sidebar-expanded)
    [data-testid="stMain"] {
        margin-left: 260px !important;
        width: calc(100% - 260px) !important;
        max-width: calc(100% - 260px) !important;
    }
}


</style>''', unsafe_allow_html=True)
st.markdown('\n<div class="pd-drug-atmosphere" aria-hidden="true">\n    <div class="pd-capsule one"></div>\n    <div class="pd-capsule two"></div>\n    <div class="pd-cell one"></div>\n    <div class="pd-cell two"></div>\n    <div class="pd-molecule one"></div>\n    <div class="pd-molecule two"></div>\n    <div class="pd-dna"></div>\n    <div class="pd-orb one"></div>\n    <div class="pd-orb two"></div>\n</div>\n', unsafe_allow_html=True)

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
    st.markdown('<div class="pd-login-screen"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        illustration = """
        <div class="pd-login-visual">
        <svg viewBox="0 0 500 340" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <radialGradient id="tumor" cx="45%" cy="40%">
              <stop offset="0%" stop-color="#f9b9df"/>
              <stop offset="65%" stop-color="#c59ce9"/>
              <stop offset="100%" stop-color="#9879cf"/>
            </radialGradient>
            <linearGradient id="dna" x1="0" x2="1">
              <stop stop-color="#9877dc"/>
              <stop offset="1" stop-color="#65cbb5"/>
            </linearGradient>
            <filter id="glow">
              <feGaussianBlur stdDeviation="4"/>
            </filter>
          </defs>

          <!-- Pathway connections -->
          <g fill="none" stroke="#9d80d6" stroke-width="2" opacity=".7">
            <path d="M250 170 L115 70 L45 125"/>
            <path d="M250 170 L380 70 L450 125"/>
            <path d="M250 170 L120 270 L50 235"/>
            <path d="M250 170 L380 270 L455 235"/>
          </g>
          <g class="path-node">
            <circle cx="115" cy="70" r="10" fill="#ee8fc7"/>
            <circle cx="380" cy="70" r="10" fill="#65cbb5"/>
            <circle cx="120" cy="270" r="10" fill="#77a9ed"/>
            <circle cx="380" cy="270" r="10" fill="#b18cde"/>
          </g>

          <!-- Central AI malware-analysis core -->
          <g class="cell-core">
            <circle cx="250" cy="170" r="83" fill="#d7b4ef" opacity=".3" filter="url(#glow)"/>
            <path d="M250 88 C290 78 329 116 330 160 C347 201 305 248 266 250 C218 267 172 229 170 187 C155 143 195 99 250 88Z"
                  fill="url(#tumor)" stroke="#fff" stroke-width="3"/>
            <circle cx="250" cy="170" r="31" fill="#9875c9" opacity=".8"/>
            <circle cx="239" cy="158" r="9" fill="#f8d5ed"/>
            <circle cx="270" cy="185" r="7" fill="#e5c8fa"/>
            <g fill="#e8b5e4">
              <circle cx="190" cy="130" r="9"/>
              <circle cx="310" cy="120" r="8"/>
              <circle cx="316" cy="205" r="10"/>
              <circle cx="205" cy="220" r="8"/>
              <circle cx="250" cy="82" r="8"/>
            </g>
          </g>

          <!-- DNA helix -->
          <g class="dna-art" fill="none" stroke="url(#dna)" stroke-width="4" stroke-linecap="round">
            <path d="M42 20 C110 65 42 110 110 155 C178 200 110 245 178 290"/>
            <path d="M110 20 C42 65 110 110 42 155 C-26 200 42 245 -26 290"/>
            <path d="M58 39 L94 39 M49 76 L103 76 M49 113 L103 113 M58 150 L94 150"/>
          </g>

          <!-- AI research nodes -->
          <g transform="translate(370 155) rotate(-32)">
            <rect x="0" y="0" width="76" height="28" rx="14" fill="#fff" stroke="#b38cdb" stroke-width="2"/>
            <path d="M38 1 V27" stroke="#b38cdb" stroke-width="2"/>
            <path d="M38 1 H62 A14 14 0 0 1 62 27 H38Z" fill="#ee9bc9"/>
          </g>
          <g transform="translate(65 205) rotate(25)">
            <rect x="0" y="0" width="64" height="25" rx="13" fill="#fff" stroke="#a88bd8" stroke-width="2"/>
            <path d="M32 1 V24" stroke="#a88bd8" stroke-width="2"/>
            <path d="M32 1 H51 A12 12 0 0 1 51 24 H32Z" fill="#65cbb5"/>
          </g>

          <!-- Molecular structure -->
          <g stroke="#8e79c5" stroke-width="2" fill="#f7d8ec">
            <path d="M400 35 L430 55 L460 35 L460 75 L430 95"/>
            <circle cx="400" cy="35" r="7"/>
            <circle cx="430" cy="55" r="7"/>
            <circle cx="460" cy="35" r="7"/>
            <circle cx="460" cy="75" r="7"/>
            <circle cx="430" cy="95" r="7"/>
          </g>
        </svg>
        <div style="text-align:center">
          <span class="pd-eyebrow">PATHDSP RESEARCH PROJECT</span>
          <h2>Explainable drug sensitivity prediction through cancer pathway enrichment.</h2>
          <p>Explore cancer pathways, drug response and explainable AI for improved drug sensitivity prediction.</p>
          <span class="science-tag">DRUG SENSITIVITY</span>
          <span class="science-tag">CANCER PATHWAYS</span>
          <span class="science-tag">EXPLAINABLE AI</span>
        </div>
        </div>
        """
        st.markdown(illustration, unsafe_allow_html=True)

    with right:
        with st.container(border=True):
            st.markdown('<h2 class="pd-login-title">🧬 PathDSP</h2>', unsafe_allow_html=True)
            st.markdown(
                '<span class="pd-eyebrow">RESEARCH WORKSPACE ACCESS</span>',
                unsafe_allow_html=True
            )
            st.markdown('<p class="pd-login-welcome">Welcome back. Sign in to continue your research.</p>', unsafe_allow_html=True)

            with st.form("login_form"):
                email = st.text_input(
                    "Email or username",
                    placeholder="Enter any email or username"
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter any password"
                )
                submit = st.form_submit_button(
                    "Sign in to PathDSP",
                    use_container_width=True
                )

            if submit:
                clean_email = (email or "").strip()
                clean_password = (password or "").strip()

                if clean_email and clean_password:
                    st.session_state.user = {
                        "id": clean_email.lower(),
                        "full_name": clean_email.split("@")[0],
                        "email": clean_email
                    }
                    st.success("Login successful!")
                    st.rerun()
                else:
                    st.error("Enter both username and password.")

            st.markdown(
                '<p class="pd-note">PathDSP Research Workspace</p>',
                unsafe_allow_html=True
            )


if "user" not in st.session_state:
    st.session_state.user = None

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
NAV_ITEMS = [
    ("Dashboard", ":material/dashboard:"),
    ("Drug Prediction", ":material/medication:"),
    ("Drug Database", ":material/database:"),
    ("Cancer Cell Lines", ":material/biotech:"),
    ("Drug–Cancer Comparison", ":material/compare_arrows:"),
    ("Pathway Analysis", ":material/hub:"),
    ("SHAP Explainability", ":material/psychology:"),
    ("Prediction History", ":material/history:"),
    ("Model Performance", ":material/analytics:"),
    ("Dataset Management", ":material/folder_open:"),
    ("About PathDSP", ":material/info:"),
]
NAV = [item[0] for item in NAV_ITEMS]

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "sidebar_collapsed" not in st.session_state:
    st.session_state.sidebar_collapsed = False

with st.sidebar:
    collapsed = st.session_state.sidebar_collapsed

    if collapsed:
        st.markdown('<div class="pd-sidebar-collapsed"></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="pd-sidebar-expanded"></div>', unsafe_allow_html=True)
        st.markdown('<h2 class="pd-login-title">🧬 PathDSP</h2>', unsafe_allow_html=True)
        st.caption("RESEARCH PLATFORM")

    with st.container(key="pd_sidebar_toggle_wrap"):
        if st.button(
            "",
            key="pd_sidebar_toggle",
            icon=":material/chevron_right:" if collapsed else ":material/chevron_left:",
            use_container_width=True,
            help="Expand or collapse navigation"
        ):
            st.session_state.sidebar_collapsed = not collapsed
            st.rerun()

    if not collapsed:
        st.markdown("---")
        st.caption("WORKSPACE")

    for item, icon in NAV_ITEMS:
        button_label = "" if collapsed else item

        if st.button(
            button_label,
            key="nav_" + item,
            icon=icon,
            help=item,
            use_container_width=True,
            type="primary" if st.session_state.page == item else "secondary"
        ):
            st.session_state.page = item
            st.rerun()

    if not collapsed:
        st.markdown("---")
        st.caption(f"Signed in: {user.get('full_name', user.get('email', 'Researcher'))}")

        if st.button("Logout", icon=":material/logout:", use_container_width=True, key="pd_logout"):
            st.session_state.user = None
            st.session_state.page = "Dashboard"
            st.session_state.sidebar_collapsed = False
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