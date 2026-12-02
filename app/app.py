"""Streamlit front end (premium UI).  Run from repo root:  streamlit run app/app.py

Only the presentation layer lives here. Models, SHAP, PDF generation and data
processing are untouched and are called exactly as before.
"""
import inspect
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ai_assistant as ai
from src import auth
from src import history_db as hdb
from src.config import DATA_DIR, DISEASES, HIGH_THRESHOLD, LOW_THRESHOLD, RESULTS_DIR
from src.explain import force_figure, waterfall_figure
from src.predict import predict, to_frame
from src.report import build_pdf

st.set_page_config(page_title="Explainable Multi-Disease Risk Platform", page_icon="🫀",
                   layout="wide", initial_sidebar_state="auto")

# ====================================================================== constants
PAGES = ["🏠  Home", "🩺  Risk Prediction", "📊  Model Insights", "🗂️  History", "ℹ️  About"]
P_HOME, P_PREDICT, P_INSIGHTS, P_HISTORY, P_ABOUT = PAGES

NAVY, TEAL, MINT, GREY = "#0a1428", "#14b8a6", "#2dd4bf", "#94a3b8"
RISK_COLOR = {"Low": "#2dd4bf", "Medium": "#fbbf24", "High": "#f87171"}
RISK_MSG = {"Low": "Estimated risk is low. Maintain healthy habits and routine check-ups.",
            "Medium": "Estimated risk is moderate. Consider a clinical review and follow-up tests.",
            "High": "Estimated risk is high. Prompt clinical evaluation is recommended."}
MODEL_COLOR = {"Logistic Regression": GREY, "Random Forest": MINT, "XGBoost": "#f1f5f9"}

D_ICON = {"diabetes": "🩸", "heart": "🫀", "liver": "🧪"}
D_BLURB = {"diabetes": "Glucose, BMI, insulin and family history signals.",
           "heart": "Blood pressure, cholesterol, ECG and exercise markers.",
           "liver": "Bilirubin, liver enzymes and protein levels."}
D_STAT = {"diabetes": "PIMA Indians", "heart": "UCI Cleveland", "liver": "ILPD India"}

F_ICON = {
    "Pregnancies": "🤰", "Glucose": "🍬", "BloodPressure": "💓", "SkinThickness": "📏", "Insulin": "💉",
    "BMI": "⚖️", "DiabetesPedigreeFunction": "🧬", "Age": "🎂", "age": "🎂", "sex": "👤", "cp": "💢",
    "trestbps": "💓", "chol": "🧈", "fbs": "🍬", "restecg": "📈", "thalach": "🏃", "exang": "🏋️",
    "oldpeak": "📉", "slope": "⛰️", "ca": "🩻", "thal": "🧬", "Gender": "👤", "Total_Bilirubin": "🟡",
    "Direct_Bilirubin": "🟠", "Alkaline_Phosphotase": "🧪", "Alamine_Aminotransferase": "🔬",
    "Aspartate_Aminotransferase": "🔬", "Total_Protiens": "🥚", "Albumin": "💧",
    "Albumin_and_Globulin_Ratio": "⚗️",
}
F_HELP = {
    "Pregnancies": "Number of times the patient has been pregnant.",
    "Glucose": "Plasma glucose concentration from an oral glucose tolerance test.",
    "BloodPressure": "Diastolic blood pressure (the lower number).",
    "SkinThickness": "Triceps skin fold thickness, an estimate of body fat.",
    "Insulin": "2-hour serum insulin level.",
    "BMI": "Body mass index: weight in kg divided by height in metres squared.",
    "DiabetesPedigreeFunction": "Score estimating genetic diabetes risk from family history.",
    "Age": "Patient age in years.", "age": "Patient age in years.", "sex": "Biological sex of the patient.",
    "cp": "Type of chest pain experienced.", "trestbps": "Resting systolic blood pressure on admission.",
    "chol": "Serum cholesterol concentration.", "fbs": "Whether fasting blood sugar exceeds 120 mg/dL.",
    "restecg": "Resting electrocardiogram result.", "thalach": "Maximum heart rate achieved during exercise test.",
    "exang": "Whether exercise triggers angina.", "oldpeak": "ST depression induced by exercise relative to rest.",
    "slope": "Slope of the peak exercise ST segment.", "ca": "Major vessels (0-4) coloured by fluoroscopy.",
    "thal": "Thalassemia blood disorder status.", "Gender": "Biological sex of the patient.",
    "Total_Bilirubin": "Total bilirubin in blood; high values can indicate liver dysfunction.",
    "Direct_Bilirubin": "Conjugated bilirubin processed by the liver.",
    "Alkaline_Phosphotase": "Enzyme (ALP) raised in bile-duct and liver conditions.",
    "Alamine_Aminotransferase": "ALT (SGPT): liver enzyme that rises with liver cell injury.",
    "Aspartate_Aminotransferase": "AST (SGOT): enzyme found in liver and muscle.",
    "Total_Protiens": "Total protein in blood.", "Albumin": "Main protein made by the liver.",
    "Albumin_and_Globulin_Ratio": "Ratio of albumin to globulin proteins.",
}

# ====================================================================== helpers
def html(s: str) -> None:
    """Render HTML safely (strip indentation so markdown never treats it as code)."""
    st.markdown("\n".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def show_plot(fig) -> None:
    kw = {"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters \
        else {"use_container_width": True}
    st.plotly_chart(fig, config={"displayModeBar": False}, **kw)


def plot_layout(fig, height=340, **kw):
    kw.setdefault("margin", dict(l=10, r=10, t=30, b=10))
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cbd5e1", family="Inter, sans-serif"), **kw)
    return fig


def nav_to(page, disease=None):
    st.session_state["nav"] = page
    if disease:
        st.session_state["disease"] = disease


def set_disease(key):
    st.session_state["disease"] = key


@st.cache_data
def load_table():
    csv = RESULTS_DIR / "model_comparison.csv"
    return pd.read_csv(csv) if csv.exists() else None


@st.cache_data
def load_info():
    p = RESULTS_DIR / "training_info.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def record_count():
    total = 0
    for cfg in DISEASES.values():
        p = DATA_DIR / cfg["file"]
        if p.exists():
            total += len(pd.read_csv(p))
    return total


def kpi(icon, label, value, sub="", accent=TEAL):
    html(f"""<div class="kpi fade" style="--accent:{accent}">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div></div>""")


def section(num, title, sub=""):
    n = f'<span class="step">{num}</span>' if num else ""
    html(f'<div class="section fade">{n}<div><div class="sec-title">{title}</div>'
         f'<div class="sec-sub">{sub}</div></div></div>')


def disease_cards(prefix, on_select=None):
    """Interactive disease cards. `on_select` = callable(key) run when a card is clicked."""
    current = st.session_state["disease"]
    cols = st.columns(3, gap="medium")
    for col, (k, cfg) in zip(cols, DISEASES.items()):
        with col, st.container(key=f"dcard_{prefix}_{k}"):
            sel = " selected" if k == current else ""
            badge = '<span class="pill on">Selected</span>' if k == current else '<span class="pill">Click to select</span>'
            html(f"""<div class="dcard{sel}"><div class="d-emoji">{D_ICON[k]}</div>
                <div class="d-title">{cfg['label']}</div><div class="d-blurb">{D_BLURB[k]}</div>
                <div class="d-foot"><span>{len(cfg['features'])} inputs · {D_STAT[k]}</span>{badge}</div></div>""")
            st.button("Select" if k != current else "Selected ✓", key=f"btn_{prefix}_{k}",
                      type="primary" if k == current else "secondary", width="stretch",
                      on_click=on_select or set_disease, args=(k,) if on_select is None else (k,))


def gauge(prob, risk):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "font": {"size": 52, "color": "#fff"}},
        gauge={"axis": {"range": [0, 100], "tickcolor": GREY, "tickwidth": 1},
               "bar": {"color": RISK_COLOR[risk], "thickness": 0.3}, "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
               "steps": [{"range": [0, LOW_THRESHOLD * 100], "color": "rgba(45,212,191,.18)"},
                         {"range": [LOW_THRESHOLD * 100, HIGH_THRESHOLD * 100], "color": "rgba(251,191,36,.18)"},
                         {"range": [HIGH_THRESHOLD * 100, 100], "color": "rgba(248,113,113,.18)"}]}))
    return plot_layout(fig, 280, margin=dict(l=25, r=25, t=25, b=0))


def factor_chart(factors):
    rows = sorted(factors, key=lambda r: r["shap"])
    fig = go.Figure(go.Bar(
        x=[r["shap"] for r in rows], y=[f"{r['feature']} = {r['value']}" for r in rows], orientation="h",
        marker=dict(color=["#f87171" if r["shap"] > 0 else MINT for r in rows], cornerradius=6),
        hovertemplate="%{y}<br>SHAP: %{x:+.3f}<extra></extra>"))
    plot_layout(fig, 300, xaxis=dict(title="← lowers risk      raises risk →", gridcolor="rgba(255,255,255,.06)",
                                     zerolinecolor="rgba(255,255,255,.3)"), yaxis=dict(gridcolor="rgba(0,0,0,0)"))
    return fig


def risk_band(prob):
    lo, hi = LOW_THRESHOLD * 100, HIGH_THRESHOLD * 100
    html(f"""<div class="band fade"><div class="band-bar">
        <div style="width:{lo}%;background:#2dd4bf55"></div><div style="width:{hi-lo}%;background:#fbbf2455"></div>
        <div style="width:{100-hi}%;background:#f8717155"></div>
        <div class="marker" style="left:{prob*100:.1f}%"></div></div>
        <div class="band-labels"><span>Low &lt; {lo:.0f}%</span><span>Medium {lo:.0f}–{hi:.0f}%</span>
        <span>High &gt; {hi:.0f}%</span></div></div>""")


def disclaimer():
    html("""<div class="disclaimer"><b>⚕️ Medical disclaimer.</b> This platform is a screening and education aid trained on
        small public datasets. It is <b>not a diagnosis</b> and has not been clinically validated. Always confirm results
        with a qualified healthcare professional, clinical examination and laboratory tests.</div>""")


def footer():
    disclaimer()
    html("""<div class="footer"><div><b>🫀 Explainable Multi-Disease Risk Platform</b><br>
        Early-screening decision support with transparent AI.</div>
        <div class="foot-r">Built with Streamlit · XGBoost · SHAP<br>For education and research use only.</div></div>""")


# ====================================================================== styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family: 'Inter', system-ui, sans-serif;}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden; height: 0;}
header[data-testid="stHeader"] {background: transparent;}
.stApp {background: radial-gradient(900px 500px at 85% -5%, rgba(20,184,166,.16), transparent 60%),
        radial-gradient(800px 500px at -5% 10%, rgba(59,91,219,.14), transparent 60%), #0a1428;}
        /* ---------- text visibility fix ---------- */
.stApp {color: #e2e8f0;}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label, [data-testid="stSlider"] label,
[data-testid="stSlider"] p, [data-testid="stTextInput"] label,
[data-testid="stSelectbox"] label, [data-testid="stNumberInput"] label,
[data-testid="stCaptionContainer"], [data-testid="stExpander"] summary p,
[data-testid="stTooltipIcon"] {color: #e2e8f0 !important;}
[data-testid="stSliderThumbValue"] {color: #5eead4 !important;}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {color: #94a3b8 !important;}
section[data-testid="stSidebar"] [role="radiogroup"] label,
section[data-testid="stSidebar"] [role="radiogroup"] label p,
section[data-testid="stSidebar"] [role="radiogroup"] label div {color: #e2e8f0 !important;}
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondary"] p {color: #e8eefb !important;}
[data-testid="stBaseButton-secondary"] {background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.16);}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p {color: #04201d !important;}
.block-container {padding: 1.4rem 2.2rem 2rem; max-width: 1280px;}
@keyframes fadeUp {from {opacity: 0; transform: translateY(14px);} to {opacity: 1; transform: none;}}
@keyframes flow {0%,100% {background-position: 0% 50%;} 50% {background-position: 100% 50%;}}
@keyframes draw {to {stroke-dashoffset: 0;}}
@keyframes pulse {0%,100% {box-shadow: 0 0 0 0 rgba(45,212,191,.5);} 70% {box-shadow: 0 0 0 10px rgba(45,212,191,0);}}
.fade {animation: fadeUp .55s ease both;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #0c1a36 0%, #08111f 100%);
        border-right: 1px solid rgba(255,255,255,.07);}
.brand {display: flex; align-items: center; gap: 12px; padding: 6px 4px 18px;}
.brand .logo {width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; font-size: 22px;
        background: linear-gradient(135deg, #14b8a6, #3b5bdb); box-shadow: 0 6px 18px rgba(20,184,166,.35);}
.brand .name {font-weight: 800; line-height: 1.1; color: #fff;} .brand .tag {font-size: .72rem; color: #94a3b8;}
.nav-label {font-size: .7rem; letter-spacing: 1.5px; color: #64748b; margin: 6px 4px 6px; font-weight: 700;}
section[data-testid="stSidebar"] [role="radiogroup"] {gap: 6px;}
section[data-testid="stSidebar"] [role="radiogroup"] label {padding: 11px 14px; border-radius: 12px; width: 100%;
        border: 1px solid transparent; transition: all .2s ease; cursor: pointer;}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
section[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:has(> div:empty) {display: none;}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: rgba(255,255,255,.05); transform: translateX(3px);}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(20,184,166,.22), rgba(20,184,166,.05));
        border-color: rgba(45,212,191,.35); box-shadow: inset 3px 0 0 #2dd4bf;}
.side-card {margin-top: 18px; padding: 14px; border-radius: 14px; background: rgba(255,255,255,.04);
        border: 1px solid rgba(255,255,255,.07); font-size: .8rem; color: #cbd5e1;}
.live {display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #2dd4bf; margin-right: 6px;
        animation: pulse 2s infinite;}

/* ---------- hero ---------- */
.hero {position: relative; overflow: hidden; border-radius: 26px; padding: 54px 46px 46px; margin-bottom: 18px;
        background: linear-gradient(120deg, #0b1f4a 0%, #0f3a6b 45%, #0d7f86 100%); background-size: 200% 200%;
        animation: flow 14s ease infinite; border: 1px solid rgba(255,255,255,.1);
        box-shadow: 0 24px 70px rgba(13,127,134,.28);}
.hero .eyebrow {display: inline-block; padding: 6px 14px; border-radius: 999px; font-size: .78rem; font-weight: 600;
        background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.25); color: #ccfbf1; margin-bottom: 18px;}
.hero h1 {margin: 0 0 12px; font-size: 3rem; line-height: 1.08; font-weight: 800; color: #fff; letter-spacing: -1px; max-width: 760px;}
.hero h1 .grad {background: linear-gradient(90deg, #5eead4, #a5f3fc); -webkit-background-clip: text; background-clip: text; color: transparent;}
.hero p {margin: 0 0 22px; color: #d5e4f5; font-size: 1.08rem; max-width: 620px; line-height: 1.55;}
.chip {display: inline-block; margin: 0 8px 8px 0; padding: 7px 14px; border-radius: 999px; font-size: .82rem;
        background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.22); color: #fff; backdrop-filter: blur(6px);}
.ecg {position: absolute; right: -10px; bottom: 14px; width: 48%; opacity: .45; pointer-events: none;}
.ecg path {stroke-dasharray: 1000; stroke-dashoffset: 1000; animation: draw 3.6s linear infinite;}
.orb {position: absolute; right: 8%; top: -60px; width: 240px; height: 240px; border-radius: 50%;
        background: radial-gradient(circle, rgba(94,234,212,.35), transparent 70%); filter: blur(6px);}

/* ---------- cards ---------- */
.kpi {position: relative; overflow: hidden; border-radius: 18px; padding: 18px 20px; height: 100%; min-height: 158px;
        background: linear-gradient(160deg, rgba(255,255,255,.06), rgba(255,255,255,.02));
        border: 1px solid rgba(255,255,255,.08); box-shadow: 0 10px 30px rgba(0,0,0,.25); transition: all .25s ease;}
.kpi:hover {transform: translateY(-4px); border-color: rgba(45,212,191,.45); box-shadow: 0 16px 40px rgba(20,184,166,.18);}
.kpi::after {content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 3px; background: var(--accent);}
.kpi-icon {font-size: 1.35rem; width: 38px; height: 38px; display: grid; place-items: center; border-radius: 11px;
        background: rgba(255,255,255,.07); margin-bottom: 10px;}
.kpi-label {font-size: .78rem; color: #94a3b8; font-weight: 600; letter-spacing: .3px;}
.kpi-value {font-size: 1.9rem; font-weight: 800; color: #fff; line-height: 1.15; margin: 2px 0;}
.kpi-sub {font-size: .78rem; color: #94a3b8;}

.section {display: flex; align-items: center; gap: 14px; margin: 30px 0 14px;}
.section .step {width: 34px; height: 34px; border-radius: 50%; display: grid; place-items: center; font-weight: 800;
        background: linear-gradient(135deg, #14b8a6, #3b5bdb); color: #fff; flex: none;}
.sec-title {font-size: 1.3rem; font-weight: 700; color: #fff;} .sec-sub {font-size: .86rem; color: #94a3b8;}

.dcard {border-radius: 20px; padding: 22px; background: linear-gradient(160deg, rgba(255,255,255,.06), rgba(255,255,255,.02));
        border: 1.5px solid rgba(255,255,255,.09); transition: all .25s ease; min-height: 190px; margin-bottom: 6px;}
.dcard:hover {transform: translateY(-5px); border-color: rgba(45,212,191,.55); box-shadow: 0 18px 44px rgba(20,184,166,.2);}
.dcard.selected {border-color: #2dd4bf; background: linear-gradient(160deg, rgba(20,184,166,.22), rgba(59,91,219,.10));
        box-shadow: 0 0 0 1px #2dd4bf, 0 18px 44px rgba(20,184,166,.22);}
.d-emoji {font-size: 2.2rem; width: 58px; height: 58px; display: grid; place-items: center; border-radius: 16px;
        background: rgba(255,255,255,.08); margin-bottom: 12px;}
.d-title {font-size: 1.2rem; font-weight: 700; color: #fff;} .d-blurb {font-size: .87rem; color: #aab8cd; margin: 4px 0 14px; min-height: 40px;}
.d-foot {display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: .74rem; color: #8091aa; flex-wrap: wrap;}
.pill {padding: 3px 10px; border-radius: 999px; background: rgba(255,255,255,.07); color: #aab8cd; font-size: .72rem; font-weight: 600;}
.pill.on {background: #2dd4bf; color: #04201d;}

[class*="st-key-feat_"] {border-radius: 16px; padding: 14px 18px 8px; margin-bottom: 8px;
        background: linear-gradient(160deg, rgba(255,255,255,.055), rgba(255,255,255,.02));
        border: 1px solid rgba(255,255,255,.08); transition: all .2s ease;}
[class*="st-key-feat_"]:hover {border-color: rgba(45,212,191,.4); transform: translateY(-2px); box-shadow: 0 10px 26px rgba(0,0,0,.28);}
[class*="st-key-panel"] {border-radius: 20px; padding: 18px 22px; background: rgba(255,255,255,.04);
        border: 1px solid rgba(255,255,255,.08); box-shadow: 0 10px 34px rgba(0,0,0,.25);}

.result-hero {border-radius: 20px; padding: 22px; text-align: center; height: 100%;
        background: linear-gradient(160deg, rgba(20,184,166,.14), rgba(59,91,219,.08)); border: 1px solid rgba(45,212,191,.25);}
.badge {display: inline-block; padding: 10px 28px; border-radius: 999px; font-weight: 800; font-size: 1.45rem; letter-spacing: 1.5px;
        color: #06201e; animation: fadeUp .5s ease both;}
.insight {border-radius: 14px; padding: 14px 18px; margin: 10px 0; background: rgba(45,212,191,.08);
        border-left: 4px solid #2dd4bf; color: #d7e3f4; font-size: .93rem;}
.band {margin: 6px 0 4px;} .band-bar {position: relative; display: flex; height: 14px; border-radius: 99px; overflow: hidden;}
.marker {position: absolute; top: -3px; width: 4px; height: 20px; background: #fff; border-radius: 3px; box-shadow: 0 0 10px #fff;
        transform: translateX(-50%); transition: left .6s ease;}
.band-labels {display: flex; justify-content: space-between; font-size: .74rem; color: #94a3b8; margin-top: 8px;}

.disclaimer {margin-top: 34px; padding: 16px 20px; border-radius: 14px; background: rgba(251,191,36,.08);
        border: 1px solid rgba(251,191,36,.35); color: #f5e6bd; font-size: .86rem; line-height: 1.5;}
.footer {display: flex; justify-content: space-between; gap: 20px; flex-wrap: wrap; margin-top: 16px; padding: 20px 4px 4px;
        border-top: 1px solid rgba(255,255,255,.08); color: #8091aa; font-size: .82rem;}
.footer b {color: #e2e8f0;} .foot-r {text-align: right;}
.step-card {border-radius: 18px; padding: 20px; height: 100%; background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.08);}
.step-card .n {color: #2dd4bf; font-weight: 800; font-size: .8rem; letter-spacing: 1.5px;}
.step-card h4 {margin: 6px 0; color: #fff;} .step-card p {margin: 0; color: #9fb0c8; font-size: .88rem; line-height: 1.5;}

/* ---------- streamlit widgets ---------- */
.stButton > button {border-radius: 12px; font-weight: 600; transition: all .2s ease;}
.stButton > button[kind="secondary"] {background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.16); color: #e8eefb;}
.stButton > button[kind="secondary"]:hover {border-color: #2dd4bf; color: #2dd4bf; transform: translateY(-1px);}
.stButton > button[kind="primary"] {border: 0; color: #04201d; background: linear-gradient(90deg, #2dd4bf, #5eead4);}
.stButton > button[kind="primary"]:hover {transform: translateY(-2px); box-shadow: 0 10px 28px rgba(45,212,191,.4);}
[class*="st-key-predict"] .stButton > button {height: 3.6rem; font-size: 1.12rem; font-weight: 800; letter-spacing: .4px;
        border-radius: 16px; background: linear-gradient(90deg, #14b8a6, #2dd4bf 50%, #5eead4); background-size: 200% 100%;
        box-shadow: 0 12px 34px rgba(20,184,166,.38); animation: flow 6s ease infinite;}
.stDownloadButton > button {border-radius: 12px; font-weight: 700; border: 1px solid #2dd4bf; background: rgba(45,212,191,.1); color: #5eead4;}
.stDownloadButton > button:hover {background: #2dd4bf; color: #04201d;}
button[data-baseweb="tab"] {font-weight: 600; border-radius: 10px 10px 0 0;}
div[data-testid="stImage"] img, div[data-testid="stPyplot"] img {border-radius: 14px; background: #fff;}
div[data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden;}

/* ---------- responsive ---------- */
@media (max-width: 900px) {
  .block-container {padding: 1rem .9rem 2rem;}
  .hero {padding: 30px 22px;} .hero h1 {font-size: 2rem;} .hero p {font-size: .96rem;} .ecg {display: none;}
  .kpi-value {font-size: 1.55rem;} .foot-r {text-align: left;}
}

/* ---------- auth ---------- */
.auth-brand {position: relative; overflow: hidden; border-radius: 26px; padding: 44px 38px; height: 100%; min-height: 520px;
        background: linear-gradient(130deg, #0b1f4a 0%, #0f3a6b 50%, #0d7f86 100%); background-size: 200% 200%;
        animation: flow 14s ease infinite; border: 1px solid rgba(255,255,255,.1); box-shadow: 0 24px 70px rgba(13,127,134,.28);}
.auth-brand h1 {margin: 18px 0 10px; font-size: 2.3rem; line-height: 1.1; font-weight: 800; color: #fff; letter-spacing: -.8px;}
.auth-brand p {color: #d5e4f5; line-height: 1.55; max-width: 420px;}
.auth-brand ul {list-style: none; padding: 0; margin: 22px 0 0;}
.auth-brand li {margin: 12px 0; color: #e6f4f6; font-size: .95rem;}
.auth-brand li span {display: inline-grid; place-items: center; width: 30px; height: 30px; margin-right: 10px; border-radius: 9px;
        background: rgba(255,255,255,.12);}
.auth-logo {width: 52px; height: 52px; border-radius: 15px; display: grid; place-items: center; font-size: 26px;
        background: linear-gradient(135deg, #14b8a6, #3b5bdb); box-shadow: 0 8px 22px rgba(20,184,166,.4);}
.user-card {display: flex; align-items: center; gap: 12px; margin-top: 18px; padding: 12px 14px; border-radius: 14px;
        background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08);}
.avatar {width: 38px; height: 38px; flex: none; border-radius: 50%; display: grid; place-items: center; font-weight: 800;
        background: linear-gradient(135deg, #14b8a6, #3b5bdb); color: #fff;}
.user-card .n {font-weight: 700; color: #fff; font-size: .9rem;} .user-card .e {font-size: .72rem; color: #94a3b8; word-break: break-all;}
.welcome {display: inline-block; margin: 0 0 12px; padding: 7px 16px; border-radius: 999px; font-size: .9rem;
        background: rgba(45,212,191,.12); border: 1px solid rgba(45,212,191,.3); color: #ccfbf1;}
@media (max-width: 900px) {.auth-brand {min-height: 0; padding: 28px 22px;} .auth-brand h1 {font-size: 1.7rem;}}
</style>
""", unsafe_allow_html=True)

# ====================================================================== authentication gate
def _login():
    if time.time() < st.session_state.get("lock_until", 0):
        st.session_state["auth_err"] = "Too many failed attempts. Please wait a minute and try again."
        return
    user = auth.authenticate(st.session_state.get("li_email", ""), st.session_state.get("li_pw", ""))
    if user:
        st.session_state.update(user=user, fails=0, auth_err=None, auth_ok=None, nav=P_HOME)
        st.session_state.pop("li_pw", None)
    else:
        fails = st.session_state.get("fails", 0) + 1
        if fails >= 5:
            st.session_state["lock_until"], fails = time.time() + 60, 0
        st.session_state.update(fails=fails, auth_ok=None, auth_err="Incorrect email or password.")


def _signup():
    ss = st.session_state
    if ss.get("su_pw") != ss.get("su_pw2"):
        ss["auth_err"] = "The two passwords do not match."
    elif not ss.get("su_consent"):
        ss["auth_err"] = "Please tick the box to confirm you understand this is a screening aid."
    else:
        ok, res = auth.create_user(ss.get("su_name", ""), ss.get("su_email", ""), ss.get("su_pw", ""))
        if ok:
            ss.update(auth_mode="Log in", auth_err=None, li_email=res["email"],
                      auth_ok="Account created! Please log in to continue.")
            for k in ("su_pw", "su_pw2", "su_name", "su_email", "su_consent"):
                ss.pop(k, None)
        else:
            ss["auth_err"] = res


def _logout():
    for k in ("user", "result", "chat", "chat_sig", "patient_label", "api_key_input", "li_pw"):
        st.session_state.pop(k, None)
    st.session_state.update(nav=P_HOME, auth_mode="Log in")


if "user" not in st.session_state:
    st.markdown("<style>section[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'], "
                "[data-testid='collapsedControl'] {display: none !important;}</style>", unsafe_allow_html=True)
    st.session_state.setdefault("auth_mode", "Log in")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        html("""<div class="auth-brand fade"><div class="auth-logo">🫀</div>
            <h1>Understand health risk, with reasons.</h1>
            <p>RiskLens AI estimates diabetes, heart and liver disease risk and shows exactly which factors drove the result.</p>
            <ul><li><span>🔎</span>Patient-level SHAP explanations</li><li><span>🤖</span>AI assistant in plain language</li>
            <li><span>🗂️</span>Private history of your assessments</li><li><span>📄</span>Downloadable PDF reports</li></ul></div>""")
    with right, st.container(key="panel_auth"):
        mode = st.segmented_control("Account", ["Log in", "Sign up"], key="auth_mode", label_visibility="collapsed") or "Log in"
        if mode == "Log in":
            html('<div class="sec-title" style="margin-top:8px">Welcome back 👋</div><div class="sec-sub">Log in to continue to your dashboard.</div>')
        else:
            html('<div class="sec-title" style="margin-top:8px">Create your account</div><div class="sec-sub">Takes 20 seconds. Your history stays private to you.</div>')
        if st.session_state.get("auth_ok"):
            st.success(st.session_state["auth_ok"])
        if st.session_state.get("auth_err"):
            st.error(st.session_state["auth_err"])
        if mode == "Log in":
            with st.form("login_form"):
                st.text_input("Email", key="li_email", placeholder="you@example.com")
                st.text_input("Password", key="li_pw", type="password")
                st.form_submit_button("Log in  →", type="primary", width="stretch", on_click=_login)
            st.caption("New here? Choose **Sign up** above.")
        else:
            with st.form("signup_form"):
                st.text_input("Full name", key="su_name", placeholder="Your name")
                st.text_input("Email", key="su_email", placeholder="you@example.com")
                st.text_input("Password", key="su_pw", type="password", help="At least 8 characters, with a letter and a number.")
                st.text_input("Confirm password", key="su_pw2", type="password")
                st.checkbox("I understand this tool is a screening aid, not a medical diagnosis.", key="su_consent")
                st.form_submit_button("Create account", type="primary", width="stretch", on_click=_signup)
            st.caption("Passwords are salted and hashed. They are never stored in plain text.")
    disclaimer()
    st.stop()

# ====================================================================== state & sidebar
st.session_state.setdefault("nav", P_HOME)
st.session_state.setdefault("disease", "diabetes")

with st.sidebar:
    html("""<div class="brand"><div class="logo">🫀</div><div><div class="name">RiskLens AI</div>
        <div class="tag">Explainable health screening</div></div></div><div class="nav-label">NAVIGATION</div>""")
    st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")
    d = DISEASES[st.session_state["disease"]]
    html(f"""<div class="side-card"><span class="live"></span><b>Active condition</b><br>
        <span style="font-size:1.05rem">{D_ICON[st.session_state['disease']]} {d['label']}</span><br>
        <span style="color:#94a3b8">XGBoost · SHAP explanations</span></div>
        <div class="side-card" style="font-size:.74rem">⚕️ Screening aid only. Not a medical diagnosis.</div>""")

    with st.expander("🤖 AI settings"):
        st.text_input("Anthropic API key", type="password", key="api_key_input",
                      help="Optional. Or set the ANTHROPIC_API_KEY environment variable. Kept only in this session.")
        st.caption("With a key: AI explanations and chat. Without: offline summary.")

    u = st.session_state["user"]
    initials = "".join(w[0] for w in u["name"].split()[:2]).upper() or "U"
    html(f"""<div class="user-card"><div class="avatar">{initials}</div><div><div class="n">{u['name']}</div>
        <div class="e">{u['email']}</div></div></div>""")
    st.button("Log out", key="logout_btn", on_click=_logout, width="stretch")

page = st.session_state["nav"]
disease = st.session_state["disease"]
cfg = DISEASES[disease]

# ====================================================================== HOME
if page == P_HOME:
    html(f'<div class="welcome fade">👋 Welcome back, <b>{st.session_state["user"]["name"].split()[0]}</b></div>')
    html("""<div class="hero fade"><div class="orb"></div>
        <span class="eyebrow">✨ AI-powered clinical decision support</span>
        <h1>Understand health risk <span class="grad">before it becomes a diagnosis.</span></h1>
        <p>Predict diabetes, heart and liver disease risk in seconds, and see exactly <i>why</i> the model made
        its decision with patient-level SHAP explanations.</p>
        <span class="chip">⚡ XGBoost</span><span class="chip">🔎 SHAP explainability</span>
        <span class="chip">📊 3-model comparison</span><span class="chip">📄 PDF reports</span>
        <svg class="ecg" viewBox="0 0 600 120" fill="none"><path stroke="#99f6e4" stroke-width="3" stroke-linecap="round"
        d="M0 60 H140 L165 60 L180 20 L205 100 L225 60 H330 L350 60 L365 30 L385 90 L400 60 H600"/></svg></div>""")
    b1, b2, _ = st.columns([1.2, 1.2, 3])
    b1.button("Start risk assessment  →", type="primary", width="stretch", on_click=nav_to, args=(P_PREDICT,), key="hero_go")
    b2.button("View model insights", width="stretch", on_click=nav_to, args=(P_INSIGHTS,), key="hero_ins")

    table = load_table()
    best_auc = f"{table['AUC-ROC'].max():.3f}" if table is not None else "–"
    k = st.columns(4, gap="medium")
    with k[0]: kpi("🩺", "Conditions covered", len(DISEASES), "Diabetes · Heart · Liver", TEAL)
    with k[1]: kpi("🧠", "Models compared", 3, "LogReg · Random Forest · XGBoost", "#3b5bdb")
    with k[2]: kpi("🗂️", "Patient records", f"{record_count():,}", "Used for training & testing", MINT)
    with k[3]: kpi("🎯", "Best AUC-ROC", best_auc, "On held-out test sets", "#f1f5f9")

    section("", "Choose a condition to begin", "Pick a card and jump straight into the assessment.")
    disease_cards("home", on_select=lambda k: nav_to(P_PREDICT, k))

    section("", "How it works", "From vitals to an explainable result in three steps.")
    s = st.columns(3, gap="medium")
    steps = [("STEP 01", "Enter patient vitals", "Adjust clinical sliders with built-in tooltips explaining each measurement."),
             ("STEP 02", "Get a risk estimate", "An XGBoost model returns a calibrated probability with a Low / Medium / High band."),
             ("STEP 03", "See the reasons", "SHAP waterfall and force plots reveal which factors raised or lowered the risk.")]
    for col, (n, t, p) in zip(s, steps):
        col.markdown(f'<div class="step-card fade"><div class="n">{n}</div><h4>{t}</h4><p>{p}</p></div>', unsafe_allow_html=True)
    footer()

# ====================================================================== RISK PREDICTION
elif page == P_PREDICT:
    html("""<div class="fade"><div style="font-size:2rem;font-weight:800;color:#fff">🩺 Risk Prediction</div>
        <div style="color:#94a3b8">Select a condition, enter vitals and get an explainable risk estimate.</div></div>""")

    section(1, "Select condition", "Switch any time. Your inputs are remembered per condition.")
    disease_cards("pred")
    disease = st.session_state["disease"]; cfg = DISEASES[disease]

    section(2, f"{cfg['label']}: patient vitals", "Hover the ⓘ icon on a field to learn what it measures.")
    values, cols = {}, st.columns(3, gap="medium")
    for i, f in enumerate(cfg["features"]):
        with cols[i % 3], st.container(key=f"feat_{disease}_{f['name']}"):
            key = f"{disease}_{f['name']}"
            label = f"{F_ICON.get(f['name'], '🔹')} {f['label']}" + (f" ({f['unit']})" if f["unit"] else "")
            tip = F_HELP.get(f["name"], f["label"])
            if f["options"]:
                values[f["name"]] = st.selectbox(label, list(f["options"]), index=list(f["options"]).index(f["default"]),
                                                 format_func=lambda v, o=f["options"]: o[v], key=key, help=tip)
            elif isinstance(f["step"], float):
                values[f["name"]] = st.slider(label, float(f["min"]), float(f["max"]), float(f["default"]),
                                              float(f["step"]), key=key, help=tip)
            else:
                values[f["name"]] = st.slider(label, int(f["min"]), int(f["max"]), int(f["default"]), key=key, help=tip)

    st.write("")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.text_input("Patient label (optional)", key="patient_label", max_chars=60,
                      placeholder="Case ID or initials, not a full name",
                      help="Saved with the prediction in your private history.")
        with st.container(key="predict_btn"):
            clicked = st.button("🔍  Predict Risk", type="primary", width="stretch")
    if clicked:
        with st.spinner("Running the model and computing SHAP explanations..."):
            st.session_state["result"] = (disease, dict(values), predict(disease, values))
        try:
            hdb.save_prediction(disease, values, st.session_state["result"][2], st.session_state.get("patient_label", ""),
                                user_id=st.session_state["user"]["id"])
            st.toast("Saved to History 🗂️")
        except Exception as e:  # never block a prediction because of storage
            st.toast(f"Could not save history ({type(e).__name__})")

    if "result" in st.session_state and st.session_state["result"][0] == disease:
        _, feats, res = st.session_state["result"]
        risk, prob, top = res["risk"], res["probability"], res["top_factors"]
        color = RISK_COLOR[risk]

        section(3, "Results dashboard", f"{cfg['label']} risk assessment")
        k = st.columns(4, gap="medium")
        with k[0]: kpi("📊", "Risk probability", f"{prob:.1%}", f"Of {cfg['label'].lower()}", color)
        with k[1]: kpi({"Low": "🟢", "Medium": "🟡", "High": "🔴"}[risk], "Risk level", risk, "Low < 35% · High > 65%", color)
        with k[2]: kpi("🔑", "Top driver", top[0]["feature"], f"{top[0]['effect'].capitalize()}", "#3b5bdb")
        with k[3]: kpi("🧠", "Model", "XGBoost", "SHAP TreeExplainer", "#f1f5f9")
        st.write("")

        g, r = st.columns([1.2, 1], gap="large")
        with g, st.container(key="panel_gauge"):
            show_plot(gauge(prob, risk))
            risk_band(prob)
        with r:
            html(f"""<div class="result-hero fade"><div style="color:#94a3b8;margin-bottom:12px">Overall assessment</div>
                <span class="badge" style="background:{color}">{risk.upper()} RISK</span>
                <div style="margin:16px 0 4px;color:#e2e8f0">{RISK_MSG[risk]}</div></div>""")
        ups = [t for t in top if t["shap"] > 0]; downs = [t for t in top if t["shap"] < 0]
        parts = []
        if ups: parts.append(f"<b>{ups[0]['feature']}</b> is the strongest factor <b>raising</b> risk")
        if downs: parts.append(f"<b>{downs[0]['feature']}</b> is the strongest factor <b>lowering</b> it")
        if parts:
            html(f'<div class="insight fade">💡 {" while ".join(parts)}.</div>')

        section(4, "Why this prediction?", "SHAP values show how each input pushed the risk up or down.")
        with st.container(key="panel_factors"):
            st.caption("Top 5 factors · red raises risk, teal lowers it · hover for exact SHAP values (log-odds).")
            show_plot(factor_chart(top))

        df = to_frame(disease, feats)
        wf = waterfall_figure(disease, df)
        buf = io.BytesIO(); wf.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        with st.container(key="panel_shap"):
            t1, t2, t3 = st.tabs(["📈 Waterfall plot", "⚡ Force plot", "📋 Factor table"])
            with t1:
                st.caption("Starts at the model's average prediction and adds each factor's contribution to reach this patient's score.")
                st.pyplot(wf)
            with t2:
                st.caption("Red features push the prediction higher; blue features push it lower.")
                st.pyplot(force_figure(disease, df))
            with t3:
                st.dataframe(pd.DataFrame(top), hide_index=True, width="stretch")

        section(5, "AI health assistant", "Plain-language explanation and follow-up questions about this result.")
        with st.container(key="panel_ai"):
            sig = (disease, tuple(sorted(feats.items())), prob)
            if st.session_state.get("chat_sig") != sig:
                st.session_state["chat_sig"], st.session_state["chat"] = sig, []
            msgs = st.session_state["chat"]
            api_key = ai.resolve_key(st.session_state.get("api_key_input"))
            st.caption(("🟢 AI connected" if api_key else "🔌 Offline mode (add an API key in the sidebar for full AI)")
                       + " · Explains the model's result; it never changes it.")
            for m in msgs:
                with st.chat_message(m["role"]):
                    st.markdown(m.get("show", m["content"]))

            prompt, label = None, None
            q = st.columns(4, gap="small")
            if q[0].button("✨ Explain my result", key="ai_q0", width="stretch"):
                prompt, label = ai.EXPLAIN_PROMPT, "Explain my result in plain language"
            for i, text in enumerate(["What does this risk level mean?", "How can I lower my risk?",
                                      "What should I ask my doctor?"], start=1):
                if q[i].button(text, key=f"ai_q{i}", width="stretch"):
                    prompt, label = text, text
            typed = st.chat_input("Ask about this result...")
            if typed:
                prompt, label = typed, typed

            if prompt:
                msgs.append({"role": "user", "content": prompt, "show": label})
                with st.chat_message("user"):
                    st.markdown(label)
                with st.chat_message("assistant"):
                    history = [{"role": m["role"], "content": m["content"]} for m in msgs]
                    text = st.write_stream(ai.reply_stream(api_key, history, disease, feats, res))
                msgs.append({"role": "assistant", "content": text})
            st.caption("🔒 When AI is connected, your inputs and questions are sent to the Anthropic API. "
                       "Avoid entering real patient identities. Not medical advice.")

        st.write("")
        d1, d2 = st.columns([1, 2], gap="large")
        d1.download_button("📄 Download PDF report", build_pdf(disease, feats, res, buf.getvalue()),
                           file_name=f"{disease}_risk_report.pdf", mime="application/pdf", width="stretch")
        d2.caption("The report includes the patient inputs, risk level, probability and SHAP explanation.")
    else:
        html('<div class="insight">👆 Set the vitals above and press <b>Predict Risk</b> to see the dashboard.</div>')
    footer()

# ====================================================================== MODEL INSIGHTS
elif page == P_INSIGHTS:
    html("""<div class="fade"><div style="font-size:2rem;font-weight:800;color:#fff">📊 Model Insights</div>
        <div style="color:#94a3b8">How Logistic Regression, Random Forest and XGBoost perform on the held-out 20% test set.</div></div>""")
    table = load_table()
    if table is None:
        st.warning("results/model_comparison.csv not found. Run `python -m src.train` first.")
    else:
        section("", "Best model per condition", "Highest AUC-ROC on the test set.")
        best = table.loc[table.groupby("Disease")["AUC-ROC"].idxmax()]
        k = st.columns(3, gap="medium")
        for col, (_, row) in zip(k, best.iterrows()):
            ico = next((D_ICON[key] for key, c in DISEASES.items() if c["label"] == row["Disease"]), "🩺")
            with col:
                kpi(ico, row["Disease"], f"{row['AUC-ROC']:.3f}", f"{row['Model']} · Accuracy {row['Accuracy']:.1%}", MINT)

        metrics = [c for c in table.columns if c not in ("Disease", "Model")]
        section("", "Compare models", "Grouped by condition; choose the metric you care about.")
        with st.container(key="panel_cmp"):
            metric = st.segmented_control("Metric", metrics, default="AUC-ROC", key="metric") or "AUC-ROC"
            fig = go.Figure()
            for model, g in table.groupby("Model", sort=False):
                fig.add_bar(name=model, x=g["Disease"], y=g[metric], marker=dict(color=MODEL_COLOR.get(model), cornerradius=8),
                            text=g[metric].map("{:.2f}".format), textposition="outside")
            plot_layout(fig, 380, barmode="group", yaxis=dict(range=[0, 1.08], gridcolor="rgba(255,255,255,.07)", title=metric),
                        legend=dict(orientation="h", y=1.12))
            show_plot(fig)

        section("", "Full results table", "Bars show the score on a 0–1 scale.")
        cc = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.3f") for c in metrics}
        st.dataframe(table, hide_index=True, width="stretch", column_config=cc)
        st.download_button("⬇️ Download table (CSV)", table.to_csv(index=False), "model_comparison.csv", mime="text/csv")

        section("", "Diagnostics", "Per-condition performance and global feature importance.")
        pick = st.segmented_control("Condition", list(DISEASES), default=disease, key="diag",
                                    format_func=lambda k: f"{D_ICON[k]} {DISEASES[k]['label']}") or disease
        info = load_info().get(pick, {})
        if info:
            c = st.columns(3, gap="medium")
            with c[0]: kpi("🧾", "Samples", f"{info.get('n_samples', '–'):,}" if info.get("n_samples") else "–", "Rows in dataset", TEAL)
            with c[1]: kpi("🧮", "Features", info.get("n_features", "–"), "Clinical inputs", "#3b5bdb")
            with c[2]: kpi("⚖️", "After SMOTE", " / ".join(str(v) for v in info.get("after_smote", {}).values()) or "–",
                           "Balanced training classes", MINT)
            st.write("")
        sub = table[table["Disease"] == DISEASES[pick]["label"]]
        r1, r2 = st.columns([1, 1], gap="large")
        with r1, st.container(key="panel_radar"):
            st.caption("Model profile across metrics")
            cats = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
            fig = go.Figure()
            for _, row in sub.iterrows():
                fig.add_trace(go.Scatterpolar(r=[row[c] for c in cats] + [row[cats[0]]], theta=cats + [cats[0]], name=row["Model"],
                                              line=dict(color=MODEL_COLOR.get(row["Model"])), fill="toself", opacity=.55))
            plot_layout(fig, 360, polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0.4, 1], gridcolor="rgba(255,255,255,.12)"),
                                             angularaxis=dict(gridcolor="rgba(255,255,255,.12)")), legend=dict(orientation="h", y=-0.1))
            show_plot(fig)
        with r2, st.container(key="panel_imgs"):
            ti = st.tabs(["ROC curves", "SMOTE class balance", "Global SHAP importance"])
            for tab, suffix in zip(ti, ["roc", "class_balance", "shap_summary"]):
                img = RESULTS_DIR / f"{pick}_{suffix}.png"
                with tab:
                    if img.exists():
                        st.image(str(img))
                    else:
                        st.info("Image not available. Run `python -m src.train`.")
    footer()

# ====================================================================== HISTORY
elif page == P_HISTORY:
    html("""<div class="fade"><div style="font-size:2rem;font-weight:800;color:#fff">🗂️ Prediction History</div>
        <div style="color:#94a3b8">Your predictions are saved to your account (SQLite) so you can review trends and export records. Only you can see them.</div></div>""")
    flt = st.segmented_control("Condition", ["all"] + list(DISEASES), default="all", key="hist_filter",
                               format_func=lambda k: "All" if k == "all" else f"{D_ICON[k]} {DISEASES[k]['label']}") or "all"
    uid = st.session_state["user"]["id"]
    rows = hdb.list_predictions(None if flt == "all" else flt, user_id=uid)
    if not rows:
        html('<div class="insight">No predictions saved yet. Run one on the <b>Risk Prediction</b> page and it will appear here.</div>')
    else:
        df = pd.DataFrame([{"ID": r["id"], "Time": r["created_at"].replace("T", " "), "Condition": DISEASES[r["disease"]]["label"],
                            "Label": r["label"], "Risk": r["risk"], "Risk %": round(r["probability"] * 100, 1)} for r in rows])
        k = st.columns(4, gap="medium")
        with k[0]: kpi("🗂️", "Saved predictions", len(df), "In your account", TEAL)
        with k[1]: kpi("🔴", "High-risk cases", int((df["Risk"] == "High").sum()), "Probability > 65%", RISK_COLOR["High"])
        with k[2]: kpi("📊", "Average risk", f"{df['Risk %'].mean():.1f}%", "Across shown records", "#3b5bdb")
        with k[3]: kpi("🕒", "Latest", df.iloc[0]["Risk"], f"{df.iloc[0]['Condition']} · {df.iloc[0]['Time']}", RISK_COLOR[df.iloc[0]["Risk"]])

        section("", "Risk over time", "Each dot is one saved prediction, coloured by risk level.")
        with st.container(key="panel_trend"):
            tr = df.iloc[::-1]
            fig = go.Figure(go.Scatter(x=tr["Time"], y=tr["Risk %"], mode="lines+markers", line=dict(color=GREY, width=1.5),
                                       marker=dict(size=11, color=[RISK_COLOR[r] for r in tr["Risk"]]),
                                       text=tr["Condition"], hovertemplate="%{text}<br>%{x}<br>%{y}%<extra></extra>"))
            for y, c in [(LOW_THRESHOLD * 100, "#2dd4bf"), (HIGH_THRESHOLD * 100, "#f87171")]:
                fig.add_hline(y=y, line_dash="dot", line_color=c, opacity=.5)
            plot_layout(fig, 300, yaxis=dict(range=[0, 100], title="Risk %", gridcolor="rgba(255,255,255,.07)"),
                        xaxis=dict(gridcolor="rgba(0,0,0,0)"))
            show_plot(fig)

        section("", "Records", "Select a row to see its inputs and explanation.")
        ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          column_config={"Risk %": st.column_config.ProgressColumn("Risk %", min_value=0, max_value=100, format="%.1f%%")})
        picked = [rows[i] for i in ev.selection.rows] if ev and ev.selection.rows else []
        if picked:
            r = picked[0]; cfg_r = DISEASES[r["disease"]]
            with st.container(key="panel_detail"):
                st.markdown(f"**{D_ICON[r['disease']]} {cfg_r['label']}** · {r['created_at'].replace('T', ' ')}"
                            + (f" · *{r['label']}*" if r["label"] else ""))
                c1, c2 = st.columns([1, 1], gap="large")
                with c1:
                    st.markdown(f"<span class='badge' style='background:{RISK_COLOR[r['risk']]}'>{r['risk'].upper()} · {r['probability']:.1%}</span>",
                                unsafe_allow_html=True)
                    st.write("")
                    for f in cfg_r["features"]:
                        v = r["inputs"].get(f["name"]); shown = f["options"].get(v, v) if f["options"] else v
                        st.markdown(f"- {F_ICON.get(f['name'], '🔹')} {f['label']}: **{shown}** {f['unit'] or ''}")
                with c2:
                    if r["top_factors"]:
                        st.caption("Top SHAP factors")
                        show_plot(factor_chart(r["top_factors"]))
            if st.button("🗑️ Delete this record", key="hist_del"):
                hdb.delete_predictions([r["id"]], user_id=uid); st.rerun()

        st.write("")
        d1, d2, d3 = st.columns([1, 1, 2], gap="medium")
        d1.download_button("⬇️ Export CSV", df.to_csv(index=False), "prediction_history.csv", mime="text/csv", width="stretch")
        with d2.popover("🧹 Clear all history", width="stretch"):
            st.warning("This permanently deletes all of YOUR saved predictions.")
            if st.button("Yes, delete everything", key="hist_clear", type="primary"):
                hdb.clear_all(user_id=uid); st.rerun()
        d3.caption(f"Stored locally in `{hdb.db_path()}` and visible only to your account. Use case IDs or initials, not real names.")
    footer()

# ====================================================================== ABOUT
else:
    html("""<div class="fade"><div style="font-size:2rem;font-weight:800;color:#fff">ℹ️ About</div>
        <div style="color:#94a3b8">The science, data and limitations behind the platform.</div></div>""")
    section("", "Modelling pipeline", "Applied identically to every condition.")
    p = st.columns(4, gap="medium")
    pipe = [("01", "Clean", "Median imputation; clinically impossible zeros are treated as missing."),
            ("02", "Scale", "StandardScaler normalises every numeric feature."),
            ("03", "Balance", "SMOTE oversampling, applied to training folds only."),
            ("04", "Train", "Logistic Regression, Random Forest and XGBoost tuned with 5-fold grid search.")]
    for col, (n, t, d_) in zip(p, pipe):
        col.markdown(f'<div class="step-card fade"><div class="n">{n}</div><h4>{t}</h4><p>{d_}</p></div>', unsafe_allow_html=True)
    section("", "Explainability", "Transparent, patient-level reasoning.")
    st.markdown("SHAP `TreeExplainer` on XGBoost produces a per-patient **waterfall** and **force plot** showing how each "
                "input moved the prediction away from the average.")
    section("", "Datasets", "Public benchmark datasets.")
    d = st.columns(3, gap="medium")
    for col, (t, s, ico) in zip(d, [("PIMA Indians Diabetes", "768 records · 8 features", "🩸"),
                                    ("UCI Heart Disease (Cleveland)", "Cleveland cohort · 13 features", "🫀"),
                                    ("Indian Liver Patient (ILPD)", "Liver function tests · 10 features", "🧪")]):
        with col: kpi(ico, "Dataset", t, s, TEAL)
    section("", "Limitations", "Please read before relying on any output.")
    html('<div class="insight">Small public datasets · not clinically validated · intended for education and screening support only.</div>')
    footer()
