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
st.markdown('<div class="pd-drug-atmosphere" aria-hidden="true">\n<div class="pd-pathway-network">\n<svg viewBox="0 0 250 190" aria-hidden="true">\n<line x1="25" y1="35" x2="110" y2="80"/>\n<line x1="110" y1="80" x2="205" y2="35"/>\n<line x1="110" y1="80" x2="70" y2="165"/>\n<line x1="110" y1="80" x2="205" y2="145"/>\n<line x1="205" y1="35" x2="205" y2="145"/>\n<circle cx="25" cy="35" r="8"/>\n<circle cx="110" cy="80" r="11"/>\n<circle cx="205" cy="35" r="8"/>\n<circle cx="70" cy="165" r="8"/>\n<circle cx="205" cy="145" r="9"/>\n</svg>\n</div>\n<div class="pd-drug-molecule"></div>\n<div class="pd-cancer-cell"></div>\n<div class="pd-gene one"></div>\n<div class="pd-gene two"></div>\n<div class="pd-gene three"></div>\n<div class="pd-signal"></div>\n</div>', unsafe_allow_html=True)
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

/* ===== PathDSP Pastel Motion Effects ===== */

@keyframes pdFadeUp {
    from { opacity: 0; transform: translateY(18px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes pdFloat {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-10px); }
}

@keyframes pdGlow {
    0%, 100% { box-shadow: 0 4px 18px rgba(135,104,220,.07); }
    50% { box-shadow: 0 8px 28px rgba(135,104,220,.16); }
}

.pd-hero {
    animation: pdFadeUp .8s ease both;
    position: relative;
    overflow: hidden;
}

.pd-hero::after {
    content: "✧  ·  ✦  ·  ✧";
    position: absolute;
    right: 5%;
    top: 20%;
    color: #a58bd4;
    font-size: 27px;
    letter-spacing: 12px;
    opacity: .55;
    animation: pdFloat 4s ease-in-out infinite;
    pointer-events: none;
}

.pd-panel, .pd-entity, .pd-about {
    animation: pdFadeUp .65s ease both;
    transition: transform .3s ease, box-shadow .3s ease;
}

.pd-panel:hover, .pd-entity:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 28px rgba(110,85,155,.10);
}

div[data-testid="stMetric"] {
    animation: pdFadeUp .7s ease both, pdGlow 4s ease-in-out infinite;
    transition: transform .3s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
}

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    transition: transform .25s ease, box-shadow .25s ease,
                background .25s ease !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 17px rgba(128,104,189,.22);
}

.pd-art {
    animation: pdFadeUp .9s ease both;
}

.pd-art h2 {
    animation: pdFloat 5s ease-in-out infinite;
}

.pd-eyebrow {
    animation: pdFadeUp .7s ease both;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .01ms !important;
    }
}


/* ===== PathDSP GLOBAL ANIMATION SYSTEM ===== */

@keyframes pathPageEnter {
    from { opacity: 0; transform: translateY(24px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes pathFadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes pathFloat {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-12px); }
}

@keyframes pathPulse {
    0%, 100% { box-shadow: 0 4px 18px rgba(135,104,220,.08); }
    50% { box-shadow: 0 10px 30px rgba(135,104,220,.20); }
}

@keyframes pathShine {
    0% { background-position: -200% center; }
    100% { background-position: 200% center; }
}

@keyframes pathPop {
    0% { opacity: 0; transform: scale(.94); }
    70% { transform: scale(1.015); }
    100% { opacity: 1; transform: scale(1); }
}

@keyframes pathSlideRight {
    from { opacity: 0; transform: translateX(-20px); }
    to { opacity: 1; transform: translateX(0); }
}

/* Every page */
.stApp {
    animation: pathFadeIn .6s ease both;
}

.main .block-container {
    animation: pathPageEnter .75s cubic-bezier(.2,.7,.2,1) both;
}

/* Content sections and columns */
[data-testid="stVerticalBlock"] > div {
    animation: pathFadeIn .65s ease both;
}

[data-testid="stHorizontalBlock"] {
    animation: pathPageEnter .7s ease both;
}

/* Sidebar and navigation */
[data-testid="stSidebar"] {
    animation: pathSlideRight .7s ease both;
}

[data-testid="stSidebar"] [data-testid="stButton"] > button {
    transition: all .3s ease !important;
}

[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
    transform: translateX(6px) !important;
}

/* Login page and forms */
[data-testid="stForm"],
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stDialog"] {
    animation: pathPop .8s cubic-bezier(.2,.7,.2,1) both;
    transition: box-shadow .3s ease, transform .3s ease;
}

[data-testid="stForm"]:hover,
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 12px 32px rgba(135,104,220,.12);
}

/* Inputs */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
.stSelectbox [data-baseweb="select"] > div {
    transition: border-color .3s ease, box-shadow .3s ease,
                transform .3s ease !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus,
.stNumberInput input:focus {
    box-shadow: 0 0 0 4px rgba(135,104,220,.13) !important;
    border-color: #a58bd4 !important;
}

/* All buttons */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button,
[data-testid="stPopover"] button {
    transition: all .3s cubic-bezier(.2,.7,.2,1) !important;
    position: relative;
    overflow: hidden;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-3px) scale(1.015) !important;
    box-shadow: 0 8px 22px rgba(128,104,189,.25) !important;
}

/* Metrics */
div[data-testid="stMetric"] {
    animation: pathPop .8s ease both, pathPulse 4s ease-in-out infinite;
    transition: transform .3s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-6px) scale(1.02);
}

/* Custom PathDSP cards */
.pd-hero,
.pd-panel,
.pd-entity,
.pd-about,
.pd-art {
    animation: pathPageEnter .8s ease both;
    transition: transform .35s ease, box-shadow .35s ease;
}

.pd-panel:hover,
.pd-entity:hover,
.pd-about:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 30px rgba(135,104,220,.13);
}

.pd-hero {
    position: relative;
    overflow: hidden;
}

.pd-hero::after {
    content: "✧  ·  ✦  ·  ✧  ·  ✦";
    position: absolute;
    right: 5%;
    top: 18%;
    font-size: 25px;
    letter-spacing: 9px;
    color: #a58bd4;
    opacity: .65;
    pointer-events: none;
    animation: pathFloat 4s ease-in-out infinite;
}

/* Result sections */
[data-testid="stAlert"],
[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stPlotlyChart"],
[data-testid="stImage"] {
    animation: pathPop .8s ease both;
}

/* Headings */
h1, h2, h3 {
    animation: pathSlideRight .65s ease both;
}

/* Tabs */
button[data-baseweb="tab"] {
    transition: all .3s ease !important;
}

button[data-baseweb="tab"]:hover {
    transform: translateY(-2px);
}

/* Expander */
[data-testid="stExpander"] {
    transition: box-shadow .3s ease;
}

[data-testid="stExpander"]:hover {
    box-shadow: 0 6px 20px rgba(135,104,220,.10);
}

/* Accessibility */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .01ms !important;
    }
}


/* ===== VISIBLE ANIMATED PASTEL BACKGROUND ===== */

@keyframes pdBackgroundMove {
    0%   { background-position: 0% 0%, 100% 100%, 50% 50%; }
    50%  { background-position: 100% 50%, 0% 20%, 80% 80%; }
    100% { background-position: 0% 0%, 100% 100%, 50% 50%; }
}

@keyframes pdOrbOne {
    0%, 100% { transform: translate(0, 0) scale(1); }
    50% { transform: translate(65px, 45px) scale(1.18); }
}

@keyframes pdOrbTwo {
    0%, 100% { transform: translate(0, 0) scale(1); }
    50% { transform: translate(-55px, -40px) scale(1.2); }
}

.stApp {
    background-color: #f8f7fb !important;
    background-image:
        radial-gradient(ellipse at 12% 18%, rgba(190, 166, 245, .30), transparent 38%),
        radial-gradient(ellipse at 88% 75%, rgba(245, 177, 215, .27), transparent 40%),
        radial-gradient(ellipse at 55% 45%, rgba(145, 224, 204, .20), transparent 42%) !important;
    background-size: 160% 160%, 170% 170%, 150% 150% !important;
    animation: pdBackgroundMove 16s ease-in-out infinite !important;
    background-attachment: fixed !important;
}

[data-testid="stAppViewContainer"] {
    background: transparent !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

/* Soft moving pastel light effects */
[data-testid="stAppViewContainer"]::before,
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    width: 280px;
    height: 280px;
    border-radius: 50%;
    filter: blur(65px);
    opacity: .32;
    pointer-events: none;
    z-index: 0;
}

[data-testid="stAppViewContainer"]::before {
    background: #c7b3f3;
    top: 12%;
    left: 8%;
    animation: pdOrbOne 12s ease-in-out infinite;
}

[data-testid="stAppViewContainer"]::after {
    background: #f3b8d9;
    right: 8%;
    bottom: 8%;
    animation: pdOrbTwo 15s ease-in-out infinite;
}

/* Keep dashboard content above background effects */
[data-testid="stMain"],
[data-testid="stSidebar"] {
    position: relative;
    z-index: 1;
}

@media (prefers-reduced-motion: reduce) {
    .stApp,
    [data-testid="stAppViewContainer"]::before,
    [data-testid="stAppViewContainer"]::after {
        animation: none !important;
    }
}


/* ===== PathDSP DRUG-THEME ANIMATIONS ===== */

@keyframes pdDrugFloat {
    0%,100% { transform: translateY(0) rotate(-12deg); }
    50% { transform: translateY(-35px) rotate(12deg); }
}

@keyframes pdCellFloat {
    0%,100% { transform: translate(0,0) scale(1); }
    50% { transform: translate(25px,-35px) scale(1.12); }
}

@keyframes pdMoleculePulse {
    0%,100% { opacity:.35; transform:scale(.85); }
    50% { opacity:.9; transform:scale(1.15); }
}

@keyframes pdDnaMove {
    from { transform:translateY(-50%) rotate(0deg); }
    to { transform:translateY(-50%) rotate(360deg); }
}

@keyframes pdCapsuleDrift {
    0% { transform:translate(0,0) rotate(-35deg); }
    50% { transform:translate(35px,-45px) rotate(15deg); }
    100% { transform:translate(0,0) rotate(-35deg); }
}

.pd-drug-atmosphere {
    position:fixed;
    inset:0;
    overflow:hidden;
    pointer-events:none;
    z-index:0;
}

.pd-drug-atmosphere .pd-capsule {
    position:absolute;
    width:72px;
    height:30px;
    border:2px solid rgba(135,104,220,.35);
    border-radius:30px;
    background:linear-gradient(90deg,#d9ccfa 50%,#f6d6e9 50%);
    box-shadow:0 5px 22px rgba(135,104,220,.12);
}

.pd-capsule.one {
    top:20%;
    left:5%;
    animation:pdDrugFloat 9s ease-in-out infinite;
}

.pd-capsule.two {
    right:8%;
    top:58%;
    transform:rotate(35deg);
    animation:pdCapsuleDrift 13s ease-in-out infinite;
}

.pd-drug-atmosphere .pd-cell {
    position:absolute;
    width:100px;
    height:100px;
    border:2px solid rgba(101,203,181,.35);
    border-radius:48% 52% 60% 40%;
    background:radial-gradient(circle,rgba(238,143,199,.16) 0 18%,rgba(101,203,181,.08) 19% 100%);
}

.pd-cell.one {
    top:65%;
    left:20%;
    animation:pdCellFloat 12s ease-in-out infinite;
}

.pd-cell.two {
    top:12%;
    right:20%;
    width:65px;
    height:65px;
    animation:pdCellFloat 10s ease-in-out infinite reverse;
}

.pd-drug-atmosphere .pd-molecule {
    position:absolute;
    width:12px;
    height:12px;
    border-radius:50%;
    background:#a58bd4;
    box-shadow:0 0 0 7px rgba(165,139,212,.10),
               25px 20px 0 -2px #ee8fc7,
               50px 0 0 -2px #65cbb5,
               25px -20px 0 -2px #77a9ed;
    animation:pdMoleculePulse 4s ease-in-out infinite;
}

.pd-molecule.one { top:35%; right:12%; }
.pd-molecule.two { bottom:18%; left:8%; animation-delay:2s; }

.pd-drug-atmosphere .pd-dna {
    position:absolute;
    width:45px;
    height:190px;
    right:4%;
    top:32%;
    opacity:.23;
    background:repeating-linear-gradient(
        to bottom,
        transparent 0 10px,
        #8768dc 11px 13px,
        transparent 14px 22px
    );
    border-left:3px solid #ee8fc7;
    border-right:3px solid #65cbb5;
    border-radius:50%;
    animation:pdDnaMove 18s linear infinite;
}

.pd-drug-atmosphere .pd-orb {
    position:absolute;
    width:9px;
    height:9px;
    border-radius:50%;
    background:#ee8fc7;
    box-shadow:0 0 18px 5px rgba(238,143,199,.22);
    animation:pdCellFloat 8s ease-in-out infinite;
}

.pd-orb.one { top:42%; left:42%; }
.pd-orb.two { bottom:28%; right:35%; animation-delay:2s; }

[data-testid="stMain"],
[data-testid="stSidebar"],
[data-testid="stHeader"] {
    position:relative;
    z-index:1;
}

@media(prefers-reduced-motion:reduce) {
    .pd-drug-atmosphere *,
    .pd-drug-atmosphere {
        animation:none !important;
    }
}


/* ===== PATHDSP ADVANCED SCIENTIFIC ANIMATIONS ===== */

@keyframes pdOrbit {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

@keyframes pdBubbleRise {
    0% { transform: translateY(40px) scale(.7); opacity: 0; }
    20% { opacity: .65; }
    80% { opacity: .45; }
    100% { transform: translateY(-150px) scale(1.2); opacity: 0; }
}

@keyframes pdScan {
    0% { transform: translateY(-100%); opacity: 0; }
    20% { opacity: .5; }
    80% { opacity: .35; }
    100% { transform: translateY(100%); opacity: 0; }
}

@keyframes pdHelix {
    0%,100% { transform: rotateY(0deg) rotateZ(0deg); }
    50% { transform: rotateY(180deg) rotateZ(12deg); }
}

@keyframes pdHeartbeat {
    0%,100% { transform: scale(1); }
    15% { transform: scale(1.12); }
    30% { transform: scale(1); }
    45% { transform: scale(1.07); }
}

@keyframes pdParticleDrift {
    0% { transform: translate(0,0); }
    25% { transform: translate(18px,-24px); }
    50% { transform: translate(-12px,-48px); }
    75% { transform: translate(-24px,-20px); }
    100% { transform: translate(0,0); }
}

@keyframes pdRingPulse {
    0% { transform: scale(.75); opacity: .65; }
    100% { transform: scale(1.5); opacity: 0; }
}

/* Floating scientific particles */
.pd-drug-atmosphere::before {
    content: "";
    position: absolute;
    width: 190px;
    height: 190px;
    top: 35%;
    left: 48%;
    border: 1px solid rgba(135,104,220,.25);
    border-radius: 50%;
    box-shadow:
        0 0 0 18px rgba(135,104,220,.035),
        0 0 0 38px rgba(238,143,199,.035);
    animation: pdOrbit 24s linear infinite;
}

.pd-drug-atmosphere::after {
    content: "";
    position: absolute;
    width: 130px;
    height: 130px;
    right: 25%;
    top: 22%;
    border: 1px dashed rgba(101,203,181,.5);
    border-radius: 50%;
    animation: pdOrbit 16s linear infinite reverse;
}

/* Additional floating bubbles */
.pd-drug-atmosphere .pd-cell {
    box-shadow:
        0 0 20px rgba(101,203,181,.08),
        inset 0 0 25px rgba(238,143,199,.12);
}

/* Animated molecular nodes */
.pd-drug-atmosphere .pd-molecule {
    animation: pdHeartbeat 3s ease-in-out infinite,
               pdParticleDrift 10s ease-in-out infinite;
}

.pd-drug-atmosphere .pd-molecule.two {
    animation-delay: 1.5s, 2s;
}

/* DNA movement */
.pd-drug-atmosphere .pd-dna {
    animation: pdHelix 8s ease-in-out infinite,
               pdDnaMove 18s linear infinite;
}

/* Animated capsule highlights */
.pd-drug-atmosphere .pd-capsule {
    background-size: 200% 100%;
    background-image: linear-gradient(
        90deg,
        #d9ccfa 0%,
        #eee5ff 25%,
        #f6d6e9 50%,
        #fff0f7 75%,
        #d9ccfa 100%
    );
    animation: pdCapsuleDrift 12s ease-in-out infinite,
               pdHeartbeat 5s ease-in-out infinite;
}

/* Background scientific scan effect */
.pd-drug-atmosphere {
    background-image: repeating-linear-gradient(
        0deg,
        transparent 0px,
        transparent 79px,
        rgba(135,104,220,.035) 80px
    );
}

/* Animated hero and prediction panels */
.pd-hero {
    background-size: 200% 200%;
    animation: pdBackgroundMove 12s ease infinite,
               pathPageEnter .8s ease both;
}

.pd-panel:hover,
.pd-entity:hover,
.pd-about:hover {
    border-color: #d8c9f1;
}

/* Prediction and research visualisations */
[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"],
[data-testid="stMetric"] {
    transition: transform .35s ease, box-shadow .35s ease;
}

[data-testid="stPlotlyChart"]:hover,
[data-testid="stDataFrame"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 26px rgba(135,104,220,.10);
}

/* Subtle animated underline for section headings */
.pd-head h2 {
    position: relative;
    display: inline-block;
}

.pd-head h2::after {
    content: "";
    display: block;
    width: 45%;
    height: 3px;
    margin-top: 7px;
    border-radius: 5px;
    background: linear-gradient(90deg,#8768dc,#ee8fc7,#65cbb5);
    background-size: 200% 100%;
    animation: pdShimmer 4s linear infinite;
}

@media (prefers-reduced-motion: reduce) {
    .pd-drug-atmosphere *,
    .pd-drug-atmosphere::before,
    .pd-drug-atmosphere::after {
        animation: none !important;
    }
}


/* ===== PATHDSP DRUG DISCOVERY & CANCER PATHWAY VISUAL EFFECTS ===== */

@keyframes pdPathwayFlow {
    from { stroke-dashoffset: 1000; }
    to { stroke-dashoffset: 0; }
}

@keyframes pdSignalPulse {
    0%,100% { opacity:.35; transform:scale(.85); }
    50% { opacity:1; transform:scale(1.2); }
}

@keyframes pdDrugTravel {
    0% { transform:translateX(-35px); opacity:0; }
    15% { opacity:1; }
    85% { opacity:1; }
    100% { transform:translateX(35px); opacity:0; }
}

@keyframes pdCancerCell {
    0%,100% { transform:scale(1); filter:brightness(1); }
    50% { transform:scale(1.12); filter:brightness(1.12); }
}

@keyframes pdMoleculeRotate {
    from { transform:rotate(0deg); }
    to { transform:rotate(360deg); }
}

@keyframes pdGeneGlow {
    0%,100% { box-shadow:0 0 5px rgba(135,104,220,.15); }
    50% { box-shadow:0 0 22px rgba(135,104,220,.4); }
}

@keyframes pdPathwayDash {
    to { stroke-dashoffset:-100; }
}

/* Floating pathway network */
.pd-drug-atmosphere .pd-pathway-network {
    position:absolute;
    width:250px;
    height:190px;
    top:30%;
    left:35%;
    opacity:.23;
    animation:pdParticleDrift 12s ease-in-out infinite;
}

.pd-pathway-network svg {
    width:100%;
    height:100%;
    overflow:visible;
}

.pd-pathway-network line {
    stroke:#8768dc;
    stroke-width:1.8;
    stroke-dasharray:7 7;
    animation:pdPathwayDash 5s linear infinite;
}

.pd-pathway-network circle {
    fill:#ee8fc7;
    animation:pdSignalPulse 3s ease-in-out infinite;
    transform-box:fill-box;
    transform-origin:center;
}

.pd-pathway-network circle:nth-of-type(2n) {
    fill:#65cbb5;
    animation-delay:1s;
}

/* Drug molecule */
.pd-drug-atmosphere .pd-drug-molecule {
    position:absolute;
    top:48%;
    right:17%;
    width:65px;
    height:65px;
    border:2px solid rgba(135,104,220,.45);
    border-radius:50%;
    animation:pdMoleculeRotate 16s linear infinite;
}

.pd-drug-molecule::before,
.pd-drug-molecule::after {
    content:"";
    position:absolute;
    width:18px;
    height:18px;
    border-radius:50%;
    background:#ee8fc7;
    box-shadow:0 0 15px rgba(238,143,199,.5);
}

.pd-drug-molecule::before {
    top:-8px;
    left:22px;
}

.pd-drug-molecule::after {
    bottom:-8px;
    right:0;
    background:#65cbb5;
}

/* Cancer cell */
.pd-drug-atmosphere .pd-cancer-cell {
    position:absolute;
    width:88px;
    height:88px;
    left:12%;
    top:52%;
    border:2px solid rgba(238,143,199,.55);
    border-radius:45% 55% 48% 52%;
    background:radial-gradient(circle,#ee8fc755 0 15%,#e7dafa55 16% 45%,transparent 70%);
    animation:pdCancerCell 5s ease-in-out infinite;
}

.pd-cancer-cell::before {
    content:"";
    position:absolute;
    width:27px;
    height:27px;
    background:#b99bdf;
    border-radius:50%;
    top:29px;
    left:29px;
    box-shadow:0 0 18px #b99bdf;
}

/* Gene expression signals */
.pd-drug-atmosphere .pd-gene {
    position:absolute;
    width:9px;
    height:9px;
    border-radius:50%;
    background:#65cbb5;
    animation:pdSignalPulse 2.5s ease-in-out infinite;
    box-shadow:0 0 15px rgba(101,203,181,.6);
}

.pd-gene.one { top:23%; left:25%; }
.pd-gene.two { top:70%; right:27%; animation-delay:1s; }
.pd-gene.three { top:18%; right:38%; animation-delay:2s; }

/* Drug-to-pathway signal */
.pd-drug-atmosphere .pd-signal {
    position:absolute;
    width:7px;
    height:7px;
    border-radius:50%;
    background:#8768dc;
    top:44%;
    left:45%;
    box-shadow:0 0 15px #8768dc;
    animation:pdDrugTravel 5s ease-in-out infinite;
}

/* Pathway and research cards */
.pd-panel,
.pd-entity {
    position:relative;
    overflow:hidden;
}

.pd-panel:hover,
.pd-entity:hover {
    animation:pdGeneGlow 2s ease-in-out infinite;
}

/* Research headings */
.pd-head h2::after {
    background:linear-gradient(90deg,#8768dc,#ee8fc7,#65cbb5,#77a9ed);
    background-size:300% 100%;
    animation:pdShimmer 5s linear infinite;
}

/* Respect motion accessibility */
@media(prefers-reduced-motion:reduce) {
    .pd-pathway-network,
    .pd-drug-molecule,
    .pd-cancer-cell,
    .pd-gene,
    .pd-signal {
        animation:none !important;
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