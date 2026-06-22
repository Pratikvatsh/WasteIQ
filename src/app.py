from pathlib import Path
import io

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

# --- Constants ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CANDIDATES = [
    PROJECT_ROOT / "models" / "waste_classifier_mobilenetv2.keras",
    PROJECT_ROOT / "models" / "waste_classifier.h5",
    PROJECT_ROOT / "notebooks" / "models" / "waste_classifier.h5",
    PROJECT_ROOT / "waste_classifier.h5",
]

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

ICONS = {
    "cardboard": "\U0001F4E6", "glass": "\U0001FAD9", "metal": "\U0001F529",
    "paper": "\U0001F4C4", "plastic": "\U0001F9F4", "trash": "\U0001F5D1\uFE0F",
}

CLASS_COLORS = {
    "cardboard": "#F97316",
    "glass":     "#A78BFA",
    "metal":     "#38BDF8",
    "paper":     "#34D399",
    "plastic":   "#FBBF24",
    "trash":     "#F87171",
}

CLASS_GRADIENTS = {
    "cardboard": "linear-gradient(135deg, #F97316, #FB923C)",
    "glass":     "linear-gradient(135deg, #A78BFA, #C4B5FD)",
    "metal":     "linear-gradient(135deg, #38BDF8, #7DD3FC)",
    "paper":     "linear-gradient(135deg, #34D399, #6EE7B7)",
    "plastic":   "linear-gradient(135deg, #FBBF24, #FCD34D)",
    "trash":     "linear-gradient(135deg, #F87171, #FCA5A5)",
}

IMPACT_DATA = {
    "cardboard": {
        "recyclability": 75, "co2": 1.1,
        "bin": "Dry recycling / cardboard collection",
        "desc": "Flatten clean cardboard before recycling. Wet or oily cardboard should stay out of the recycling stream.",
        "recommendation": "Flatten boxes, remove excess tape, and keep the material dry before collection.",
        "tip": "Pizza boxes can be recycled only when the greasy section is torn away.",
    },
    "glass": {
        "recyclability": 85, "co2": 0.9,
        "bin": "Glass bank or dry recycling",
        "desc": "Glass can be recycled repeatedly when sorted correctly and kept free from ceramic or mirror glass.",
        "recommendation": "Rinse bottles and jars, remove lids, and separate broken glass safely.",
        "tip": "Pyrex, mirrors, bulbs, and window glass need separate handling.",
    },
    "metal": {
        "recyclability": 90, "co2": 2.9,
        "bin": "Metal or mixed dry recycling",
        "desc": "Metal is highly recyclable and usually saves substantial energy compared with new production.",
        "recommendation": "Rinse cans, crush them if needed, and send larger pieces to scrap collection.",
        "tip": "Aluminium recycling can save about 95% of the energy used for primary production.",
    },
    "paper": {
        "recyclability": 70, "co2": 1.3,
        "bin": "Paper recycling",
        "desc": "Clean, dry paper is recyclable, but food grease and wax coatings reduce recovery quality.",
        "recommendation": "Keep paper dry and separate glossy, waxed, or food-soiled paper when required locally.",
        "tip": "Shredded paper is easier to recover when bagged rather than loose.",
    },
    "plastic": {
        "recyclability": 30, "co2": 6.0,
        "bin": "Plastic or mixed dry recycling",
        "desc": "Plastic varies widely by resin type. PET and HDPE containers are the easiest to recycle.",
        "recommendation": "Rinse containers, check the resin code, and avoid recycling greasy or multilayer plastic.",
        "tip": "Types 1 and 2 are commonly accepted; films and packets often need special collection.",
    },
    "trash": {
        "recyclability": 5, "co2": 8.5,
        "bin": "General waste",
        "desc": "Residual waste usually goes to landfill or incineration, so reduction and separation matter most.",
        "recommendation": "Before disposal, separate any recyclable, reusable, or compostable parts.",
        "tip": "A quick second sort can divert a surprising amount from the black bin.",
    },
}

MODEL_LABELS = {
    "sequential": "MobileNetV2 CNN",
    "functional":  "MobileNetV2 CNN",
}

# --- Page Config -------------------------------------------------------------
st.set_page_config(
    page_title="WasteIQ - AI Waste Management",
    page_icon="\u267B\uFE0F",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- CSS (Light-mode Glassmorphism) ------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=SF+Pro+Display:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

:root {
    --green:         #16A34A;
    --green-dim:     rgba(22,163,74,0.10);
    --green-glow:    rgba(22,163,74,0.35);
    --teal:          #0D9488;
    --amber:         #D97706;
    --red:           #DC2626;
    --purple:        #7C3AED;
    --sky:           #0284C7;
    --text:          #1A1A2E;
    --muted:         #475569;
    --soft:          #94A3B8;
    --glass:         rgba(255,255,255,0.10);
    --glass-hover:   rgba(255,255,255,0.20);
    --glass-deep:    rgba(255,255,255,0.06);
    --border:        rgba(255,255,255,0.25);
    --border-bright: rgba(255,255,255,0.40);
    --shadow:        rgba(0,0,0,0.03);
    --shadow-lg:     rgba(0,0,0,0.06);
    --inner-glow:    inset 0 1px 0 rgba(255,255,255,0.95), inset 0 0 50px rgba(255,255,255,0.25);
    --blur:          blur(90px) saturate(280%);
    --blur-sm:       blur(70px) saturate(260%);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    color: var(--text);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

/* ---- Vibrant animated mesh background ---- */
body {
    background:
        radial-gradient(ellipse at 20% 50%, rgba(52,211,153,0.45) 0%, transparent 50%),
        radial-gradient(ellipse at 80% 20%, rgba(96,165,250,0.42) 0%, transparent 50%),
        radial-gradient(ellipse at 70% 80%, rgba(167,139,250,0.40) 0%, transparent 50%),
        radial-gradient(ellipse at 30% 90%, rgba(251,191,36,0.30) 0%, transparent 50%),
        radial-gradient(ellipse at 50% 50%, rgba(244,114,182,0.28) 0%, transparent 60%),
        linear-gradient(160deg, #ecfdf5 0%, #eff6ff 30%, #f5f3ff 55%, #fdf2f8 80%, #ecfdf5 100%) !important;
    background-attachment: fixed !important;
}
[data-testid="stAppViewContainer"] { background: transparent !important; }
[data-testid="stHeader"] { background: transparent !important; }

/* Floating color blobs - animated */
body::before {
    content: '';
    position: fixed; top: -10%; left: 5%;
    width: 700px; height: 700px; border-radius: 50%;
    background: radial-gradient(ellipse, rgba(34,197,94,0.35) 0%, transparent 58%);
    pointer-events: none; z-index: 0;
    animation: float-blob1 20s ease-in-out infinite alternate;
}
body::after {
    content: '';
    position: fixed; bottom: -5%; right: 0%;
    width: 600px; height: 600px; border-radius: 50%;
    background: radial-gradient(ellipse, rgba(124,58,237,0.30) 0%, transparent 55%);
    pointer-events: none; z-index: 0;
    animation: float-blob2 25s ease-in-out infinite alternate;
}
@keyframes float-blob1 {
    0%   { transform: translate(0, 0) scale(1); }
    100% { transform: translate(80px, 60px) scale(1.12); }
}
@keyframes float-blob2 {
    0%   { transform: translate(0, 0) scale(1); }
    100% { transform: translate(-60px, -50px) scale(1.08); }
}

/* Extra floating orb via box-shadow trick on the container */
.block-container::before {
    content: '';
    position: fixed; top: 40%; left: 60%;
    width: 500px; height: 500px; border-radius: 50%;
    background: radial-gradient(ellipse, rgba(96,165,250,0.28) 0%, transparent 55%);
    pointer-events: none; z-index: 0;
    animation: float-blob1 30s ease-in-out infinite alternate-reverse;
}

/* Cursor glow */
#cursor-glow {
    position: fixed; top: 0; left: 0;
    width: 420px; height: 420px; border-radius: 50%;
    background: radial-gradient(ellipse, rgba(22,163,74,0.08) 0%, rgba(96,165,250,0.04) 40%, transparent 70%);
    pointer-events: none; transform: translate(-50%, -50%);
    z-index: 9999; mix-blend-mode: multiply; transition: opacity 0.4s;
}

/* Hide Streamlit chrome */
#MainMenu, footer, .stDeployButton, header { visibility: hidden; }
.block-container { padding: 0 2.5rem 4rem 2.5rem; max-width: 1380px; position: relative; }

/* ---- Apple-style frosted glass card ---- */
.glass-card {
    background: var(--glass);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--border);
    border-radius: 22px;
    box-shadow: 0 8px 40px var(--shadow-lg), var(--inner-glow);
    transition: all 0.35s cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
.glass-card:hover {
    background: var(--glass-hover);
    box-shadow: 0 20px 60px var(--shadow-lg), var(--inner-glow);
    transform: translateY(-3px);
}

/* ---- Topbar ---- */
.topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 1.2rem 1.6rem;
    background: var(--glass);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--border);
    border-radius: 18px;
    box-shadow: 0 4px 30px var(--shadow), var(--inner-glow);
    margin-bottom: 2rem;
}
.topbar-logo {
    display: flex; align-items: center; gap: 0.6rem;
    font-family: 'Inter', -apple-system, sans-serif;
    font-size: 1.3rem; font-weight: 700; color: var(--text); letter-spacing: -0.02em;
}
.logo-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--green); box-shadow: 0 0 12px var(--green-glow);
    animation: pulse-dot 2.5s ease-in-out infinite;
}
@keyframes pulse-dot {
    0%,100% { box-shadow: 0 0 8px var(--green-glow); transform: scale(1); }
    50% { box-shadow: 0 0 22px var(--green-glow), 0 0 44px rgba(22,163,74,0.15); transform: scale(1.15); }
}
.topbar-right { display: flex; align-items: center; gap: 0.6rem; }
.status-badge {
    display: inline-flex; align-items: center; gap: 0.35rem;
    background: rgba(22,163,74,0.12); border: 1px solid rgba(22,163,74,0.20);
    border-radius: 999px; padding: 0.28rem 0.75rem;
    font-size: 0.74rem; font-weight: 600; color: var(--green);
    backdrop-filter: blur(20px);
}
.status-badge.offline {
    background: rgba(220,38,38,0.10); border-color: rgba(220,38,38,0.20); color: var(--red);
}
.topbar-tag {
    background: rgba(255,255,255,0.45); backdrop-filter: blur(30px);
    border: 1px solid rgba(255,255,255,0.55); border-radius: 10px;
    padding: 0.28rem 0.7rem; font-size: 0.74rem; color: var(--muted); font-weight: 500;
    box-shadow: 0 2px 10px var(--shadow), inset 0 1px 0 rgba(255,255,255,0.7);
}

/* ---- Hero ---- */
.hero { text-align: center; padding: 2.5rem 1rem 2.2rem; }
.hero-eyebrow {
    display: inline-block;
    background: rgba(22,163,74,0.08); backdrop-filter: blur(20px);
    border: 1px solid rgba(22,163,74,0.18); border-radius: 999px;
    padding: 0.3rem 1.1rem; font-size: 0.72rem; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase; color: var(--green); margin-bottom: 1.1rem;
}
.hero-title {
    font-family: 'Inter', -apple-system, sans-serif;
    font-size: 3.4rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1.08;
    background: linear-gradient(145deg, #0F172A 0%, #166534 55%, #22C55E 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    margin-bottom: 0.9rem;
}
.hero-sub {
    font-size: 1rem; color: var(--muted); max-width: 560px;
    margin: 0 auto; line-height: 1.7; font-weight: 400;
}

/* ---- Stat tiles ---- */
.stat-strip { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.7rem; margin-bottom: 2rem; }
.stat-tile {
    background: var(--glass);
    backdrop-filter: var(--blur-sm); -webkit-backdrop-filter: var(--blur-sm);
    border: 1px solid var(--border); border-radius: 16px;
    padding: 1rem 1rem; text-align: center;
    box-shadow: 0 4px 20px var(--shadow), var(--inner-glow);
    transition: all 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
.stat-tile:hover {
    background: var(--glass-hover); transform: translateY(-3px);
    box-shadow: 0 12px 40px var(--shadow-lg), var(--inner-glow);
}
.stat-num {
    font-family: 'Inter', -apple-system, sans-serif;
    font-size: 1.65rem; font-weight: 700; color: var(--text); line-height: 1; margin-bottom: 0.2rem;
}
.stat-num.green { color: var(--green); }
.stat-label {
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--soft);
}

/* ---- Section heading ---- */
.section-head { display: flex; align-items: center; gap: 0.55rem; margin-bottom: 1rem; }
.section-head-dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--green);
    flex-shrink: 0; box-shadow: 0 0 8px var(--green-glow);
}
.section-head-label {
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--muted);
}

/* ---- Upload zone ---- */
.upload-zone {
    border: 1.5px dashed rgba(22,163,74,0.30); border-radius: 18px;
    padding: 1.5rem 1rem; text-align: center;
    background: rgba(22,163,74,0.04); backdrop-filter: blur(30px);
    color: var(--soft); font-size: 0.85rem; line-height: 1.9;
    transition: all 0.35s;
}
.upload-zone:hover {
    border-color: rgba(22,163,74,0.55); background: rgba(22,163,74,0.08);
    box-shadow: 0 8px 30px rgba(22,163,74,0.06);
}
.upload-icon { font-size: 2rem; display: block; margin-bottom: 0.3rem; opacity: 0.5; }

/* ---- Category grid ---- */
.cat-card {
    background: var(--glass);
    backdrop-filter: var(--blur-sm); -webkit-backdrop-filter: var(--blur-sm);
    border: 1px solid var(--border); border-radius: 14px;
    padding: 0.7rem 0.8rem; display: flex; flex-direction: column; gap: 0.25rem;
    box-shadow: 0 2px 16px var(--shadow), var(--inner-glow);
    transition: all 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
.cat-card:hover {
    background: var(--glass-hover); transform: translateY(-3px);
    box-shadow: 0 10px 36px var(--shadow-lg), var(--inner-glow);
}
.cat-icon { font-size: 1.1rem; }
.cat-name { font-size: 0.78rem; font-weight: 700; color: var(--text); text-transform: capitalize; }
.cat-rec { font-size: 0.68rem; font-weight: 600; }
.rec-bar-track { height: 3px; border-radius: 999px; background: rgba(15,23,42,0.06); margin-top: 0.2rem; overflow: hidden; }
.rec-bar-fill { height: 100%; border-radius: 999px; }

/* ---- Result card ---- */
.result-header {
    padding: 1.5rem 1.6rem 1.3rem;
    background: var(--glass);
    backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--border); border-radius: 22px; margin-bottom: 0.8rem;
    box-shadow: 0 10px 40px var(--shadow-lg), var(--inner-glow);
}
.result-kicker {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--soft); margin-bottom: 0.4rem;
}
.result-class-name {
    font-family: 'Inter', -apple-system, sans-serif;
    font-size: 2.6rem; font-weight: 800; letter-spacing: -0.03em;
    line-height: 1; margin-bottom: 0.5rem; text-transform: capitalize;
}
.conf-badge {
    display: inline-flex; align-items: center; gap: 0.35rem;
    border-radius: 999px; padding: 0.3rem 0.8rem;
    font-size: 0.78rem; font-weight: 700; border: 1px solid currentColor;
    backdrop-filter: blur(20px);
}
.result-desc { margin-top: 0.8rem; font-size: 0.87rem; color: var(--muted); line-height: 1.65; }

/* ---- Metric tiles ---- */
.metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.7rem; margin-bottom: 0.8rem; }
.metric-tile {
    background: var(--glass);
    backdrop-filter: var(--blur-sm); -webkit-backdrop-filter: var(--blur-sm);
    border: 1px solid var(--border); border-radius: 18px; padding: 1rem 1.2rem;
    box-shadow: 0 4px 20px var(--shadow), var(--inner-glow);
    transition: all 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
.metric-tile:hover { background: var(--glass-hover); transform: translateY(-3px); }
.metric-icon { font-size: 1.3rem; margin-bottom: 0.35rem; }
.metric-label-text {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--soft); margin-bottom: 0.1rem;
}
.metric-value-big { font-family: 'Inter', -apple-system, sans-serif; font-size: 1.9rem; font-weight: 700; line-height: 1; }
.metric-sub { font-size: 0.73rem; color: var(--muted); margin-top: 0.15rem; }

/* ---- Reco / tip boxes ---- */
.reco-box {
    background: rgba(22,163,74,0.06); backdrop-filter: blur(30px);
    border: 1px solid rgba(22,163,74,0.18);
    border-radius: 16px; padding: 1rem 1.2rem; font-size: 0.88rem;
    color: #166534; line-height: 1.6; display: flex; gap: 0.65rem;
    align-items: flex-start; margin-bottom: 0.7rem;
    box-shadow: 0 2px 16px rgba(22,163,74,0.06), inset 0 1px 0 rgba(255,255,255,0.5);
}
.tip-box {
    background: var(--glass); backdrop-filter: var(--blur-sm);
    border: 1px solid var(--border); border-radius: 16px; padding: 0.9rem 1.2rem;
    font-size: 0.85rem; color: var(--muted); line-height: 1.6; margin-bottom: 0.8rem;
    box-shadow: 0 2px 16px var(--shadow), var(--inner-glow);
}
.tip-box strong { color: var(--text); }

/* ---- Confidence bars ---- */
.prob-row {
    display: grid; grid-template-columns: 80px 1fr 48px;
    align-items: center; gap: 0.7rem; margin-bottom: 0.6rem;
}
.prob-label { font-size: 0.8rem; font-weight: 600; text-transform: capitalize; color: var(--text); }
.prob-track {
    height: 10px; border-radius: 999px; overflow: hidden;
    background: #E2E8F0;
}
.prob-fill { height: 100%; border-radius: 999px; transition: width 0.6s ease; }
.prob-pct { font-size: 0.78rem; font-weight: 700; text-align: right; color: var(--muted); }

/* ---- Disposal badge ---- */
.disposal-badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: rgba(124,58,237,0.08); backdrop-filter: blur(20px);
    border: 1px solid rgba(124,58,237,0.18);
    border-radius: 10px; padding: 0.3rem 0.7rem;
    font-size: 0.75rem; font-weight: 600; color: var(--purple); margin-top: 0.6rem;
}

/* ---- Analytics section ---- */
.analytics-card {
    background: var(--glass);
    backdrop-filter: var(--blur); -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--border); border-radius: 22px; padding: 1.4rem 1.5rem;
    box-shadow: 0 10px 40px var(--shadow-lg), var(--inner-glow);
}
.analytics-title {
    font-family: 'Inter', -apple-system, sans-serif;
    font-size: 0.88rem; font-weight: 600; color: var(--text); margin-bottom: 0.25rem;
}
.analytics-sub { font-size: 0.73rem; color: var(--soft); margin-bottom: 1rem; }
.summary-stat {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.55rem 0; border-bottom: 1px solid rgba(15,23,42,0.05); font-size: 0.82rem;
}
.summary-stat:last-child { border-bottom: none; }
.summary-key { color: var(--muted); font-weight: 500; }
.summary-val { font-family: 'Inter', -apple-system, sans-serif; font-weight: 700; color: var(--text); }

/* ---- Placeholder ---- */
.placeholder-box {
    height: 260px;
    border: 1.5px dashed rgba(15,23,42,0.10); border-radius: 20px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    color: var(--soft); font-size: 0.85rem; line-height: 2.2; text-align: center;
    background: var(--glass-deep); backdrop-filter: var(--blur-sm);
    box-shadow: var(--inner-glow);
}
.placeholder-icon { font-size: 2.2rem; opacity: 0.3; margin-bottom: 0.4rem; }

/* ---- Footer ---- */
.footer {
    text-align: center; margin-top: 3rem; padding-top: 1.4rem;
    border-top: 1px solid rgba(15,23,42,0.06);
    font-size: 0.76rem; color: var(--soft); line-height: 1.9;
}

/* ---- Streamlit overrides for Apple feel ---- */
.stButton > button {
    background: var(--glass) !important;
    backdrop-filter: var(--blur-sm) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 20px var(--shadow), var(--inner-glow) !important;
    color: var(--text) !important;
    font-weight: 600 !important;
    transition: all 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94) !important;
}
.stButton > button:hover {
    background: var(--glass-hover) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 36px var(--shadow-lg), var(--inner-glow) !important;
}
.stButton > button[kind="primary"] {
    background: rgba(22,163,74,0.18) !important;
    border: 1px solid rgba(22,163,74,0.28) !important;
    color: #166534 !important;
}
.stButton > button[kind="primary"]:hover {
    background: rgba(22,163,74,0.28) !important;
}

/* File uploader glass */
[data-testid="stFileUploader"] {
    background: var(--glass-deep); backdrop-filter: var(--blur-sm);
    border: 1px solid var(--border); border-radius: 18px;
    padding: 1rem; box-shadow: var(--inner-glow);
}
</style>
""", unsafe_allow_html=True)


# --- Helpers -----------------------------------------------------------------
def conf_color(c: float) -> str:
    if c >= 80: return "#16A34A"
    if c >= 55: return "#D97706"
    return "#DC2626"

def rec_color(r: int) -> str:
    if r >= 70: return "#16A34A"
    if r >= 30: return "#D97706"
    return "#DC2626"

def co2_color(v: float) -> str:
    if v <= 1.5: return "#16A34A"
    if v <= 4.0: return "#D97706"
    return "#DC2626"


# --- Model Loader -----------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_classifier():
    try:
        from tensorflow.keras.models import load_model
    except Exception as exc:
        return None, None, f"TensorFlow import error: {exc}"
    for p in MODEL_CANDIDATES:
        if p.exists():
            try:
                m = load_model(p)
                return m, p, None
            except Exception as exc:
                return None, p, f"Model load error: {exc}"
    return None, None, "No model file found."


def model_input_size(model) -> tuple:
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list): shape = shape[0]
    if not shape or len(shape) < 3: return 128, 128
    return int(shape[2] or 128), int(shape[1] or 128)


def preprocess(image: Image.Image, model) -> np.ndarray:
    w, h = model_input_size(model)
    arr = np.asarray(image.convert("RGB").resize((w, h)), dtype=np.float32)
    lname = model.layers[0].__class__.__name__.lower() if getattr(model, "layers", None) else ""
    if lname not in {"lambda", "rescaling", "normalization"}:
        arr /= 255.0
    return np.expand_dims(arr, 0)


def run_predict(image: Image.Image, model):
    probs = np.asarray(model.predict(preprocess(image, model), verbose=0))[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx]) * 100, probs


# --- Chart builders ----------------------------------------------------------
CHART_BG = "#F5FAF7"

def hex_to_rgba(hex_color: str, alpha: float):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255
    return (r, g, b, alpha)

@st.cache_data(show_spinner=False)
def make_recyclability_donut(highlight: str | None = None) -> io.BytesIO:
    cats = list(IMPACT_DATA)
    vals = [IMPACT_DATA[c]["recyclability"] for c in cats]

    colors_list = []
    for c in cats:
        if highlight is None or c == highlight:
            colors_list.append(hex_to_rgba(CLASS_COLORS[c], 1.0))
        else:
            colors_list.append(hex_to_rgba(CLASS_COLORS[c], 0.28))

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    wedges, _ = ax.pie(
        vals, labels=None, colors=colors_list,
        startangle=90, counterclock=False,
        wedgeprops=dict(width=0.52, edgecolor=CHART_BG, linewidth=2),
    )

    if highlight:
        for w, c in zip(wedges, cats):
            if c == highlight:
                ang = (w.theta1 + w.theta2) / 2
                w.set_center((0.07 * np.cos(np.radians(ang)), 0.07 * np.sin(np.radians(ang))))

    centre_val = f"{IMPACT_DATA[highlight]['recyclability']}%" if highlight else "--"
    centre_sub = highlight.capitalize() if highlight else "All Materials"
    ax.text(0, 0.1, centre_val, ha='center', va='center',
            fontsize=20, fontweight='bold', color='#0F172A', fontfamily='sans-serif')
    ax.text(0, -0.18, centre_sub, ha='center', va='center',
            fontsize=9, color='#64748B', fontfamily='sans-serif')

    legend_patches = [mpatches.Patch(color=CLASS_COLORS[c], label=c.capitalize()) for c in cats]
    ax.legend(handles=legend_patches, loc='lower center', ncol=3,
              fontsize=7.5, labelcolor='#475569', frameon=False,
              bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Recyclability by Material", color='#475569', fontsize=9, pad=14, fontweight='600')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=CHART_BG)
    buf.seek(0)
    plt.close(fig)
    return buf


@st.cache_data(show_spinner=False)
def make_co2_chart(highlight: str | None = None) -> io.BytesIO:
    cats = list(IMPACT_DATA)
    vals = [IMPACT_DATA[c]["co2"] for c in cats]
    colors_list = [
        hex_to_rgba(CLASS_COLORS[c], 1.0) if (highlight is None or c == highlight)
        else hex_to_rgba(CLASS_COLORS[c], 0.28)
        for c in cats
    ]

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    bars = ax.barh(cats, vals, color=colors_list, height=0.55, edgecolor='none')
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_title("CO\u2082 Impact (kg/item)", color='#475569', fontsize=9, pad=12, fontweight='600')
    ax.tick_params(axis='y', colors='#475569', labelsize=8.5)
    ax.tick_params(axis='x', colors='#94A3B8', labelsize=7.5)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#E2E8F0')

    for bar, cat, val in zip(bars, cats, vals):
        is_h = (highlight is None or cat == highlight)
        ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                f'{val}', va='center', fontsize=7.5,
                color='#0F172A' if is_h else '#94A3B8')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=CHART_BG)
    buf.seek(0)
    plt.close(fig)
    return buf


# --- Load model --------------------------------------------------------------
model, model_path, model_error = load_classifier()
model_ok = model is not None
iw, ih = model_input_size(model) if model_ok else (128, 128)
model_file = model_path.name if model_path else "N/A"

# --- TOPBAR ------------------------------------------------------------------
status_cls = "status-badge" if model_ok else "status-badge offline"
status_txt = "Model Active" if model_ok else "Model Offline"
st.markdown(f"""
<div class="topbar">
    <div class="topbar-logo">
        <div class="logo-dot"></div>
        WasteIQ
    </div>
    <div class="topbar-right">
        <span class="topbar-tag">MobileNetV2 CNN</span>
        <span class="topbar-tag">{iw}\u00D7{ih}px</span>
        <span class="{status_cls}">\u25CF {status_txt}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# --- CURSOR GLOW -------------------------------------------------------------
st.markdown("""
<div id="cursor-glow"></div>
<script>
(function() {
    const glow = document.getElementById('cursor-glow');
    if (!glow) return;
    document.addEventListener('mousemove', e => {
        glow.style.left = e.clientX + 'px';
        glow.style.top  = e.clientY + 'px';
    });
})();
</script>
""", unsafe_allow_html=True)

# --- HERO --------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">\u267B AI-Powered \u00B7 Deep Learning \u00B7 Environmental Impact</div>
    <div class="hero-title">Smart Waste Intelligence<br>&amp; Impact Dashboard</div>
    <div class="hero-sub">Upload any waste image for instant AI classification, recyclability scoring, CO\u2082 footprint estimation, and personalised disposal guidance.</div>
</div>
""", unsafe_allow_html=True)

# --- STAT STRIP --------------------------------------------------------------
st.markdown(f"""
<div class="stat-strip">
    <div class="stat-tile">
        <div class="stat-num green">6</div>
        <div class="stat-label">Waste Categories</div>
    </div>
    <div class="stat-tile">
        <div class="stat-num">~92%</div>
        <div class="stat-label">Model Accuracy</div>
    </div>
    <div class="stat-tile">
        <div class="stat-num">{iw}px</div>
        <div class="stat-label">Input Resolution</div>
    </div>
    <div class="stat-tile">
        <div class="stat-num">&lt;1s</div>
        <div class="stat-label">Inference Time</div>
    </div>
    <div class="stat-tile">
        <div class="stat-num green">10k+</div>
        <div class="stat-label">Training Images</div>
    </div>
</div>
""", unsafe_allow_html=True)

if model_error:
    st.warning(f"Warning: {model_error}")

# --- MAIN LAYOUT -------------------------------------------------------------
left, right = st.columns([1, 1.4], gap="large")

with left:
    st.markdown('<div class="section-head"><div class="section-head-dot"></div><span class="section-head-label">Upload Waste Image</span></div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("", type=["jpg","jpeg","png","webp"],
                                label_visibility="collapsed",
                                help="Drop any clear waste photo - JPG, PNG, WEBP")
    pil_img = None
    if uploaded:
        try:
            pil_img = Image.open(uploaded).convert("RGB")
            st.image(pil_img, use_container_width=True, caption=f"Uploaded: {uploaded.name}")
        except UnidentifiedImageError:
            st.error("That doesn't appear to be a valid image.")
    else:
        st.markdown("""
        <div class="upload-zone">
            <span class="upload-icon">\U0001F4C2</span>
            Drop your waste image here<br>
            or click <strong>Browse files</strong> above
        </div>
        """, unsafe_allow_html=True)

    run_btn = st.button("\U0001F50D  Analyse Waste", type="primary",
                        use_container_width=True,
                        disabled=(pil_img is None or not model_ok))


with right:
    if pil_img and run_btn and model_ok:
        with st.spinner("Running AI classification..."):
            pred_class, confidence, all_probs = run_predict(pil_img, model)
            impact = IMPACT_DATA[pred_class]

        icon = ICONS[pred_class]
        cls_col = CLASS_COLORS[pred_class]
        cls_grad = CLASS_GRADIENTS[pred_class]
        c_col = conf_color(confidence)
        r_col = rec_color(impact["recyclability"])
        c2_col = co2_color(impact["co2"])
        rec = impact["recyclability"]

        # Result header card
        st.markdown(f"""
        <div class="result-header">
            <div class="result-kicker">Classification Result</div>
            <div class="result-class-name" style="background:{cls_grad};-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">
                {icon} {pred_class.capitalize()}
            </div>
            <span class="conf-badge" style="color:{c_col};border-color:{c_col}40;background:{c_col}15;">
                \u25CF Confidence {confidence:.1f}%
            </span>
            <div class="result-desc">{impact['desc']}</div>
            <div class="disposal-badge">\U0001F5C2 {impact['bin']}</div>
        </div>
        """, unsafe_allow_html=True)

        # Metric tiles
        st.markdown(f"""
        <div class="metric-grid">
            <div class="metric-tile">
                <div class="metric-icon">\u267B\uFE0F</div>
                <div class="metric-label-text">Recyclability</div>
                <div class="metric-value-big" style="color:{r_col};">{rec}<span style="font-size:1rem;font-weight:400;color:#94A3B8;">%</span></div>
                <div class="metric-sub">Material score</div>
            </div>
            <div class="metric-tile">
                <div class="metric-icon">\U0001F33F</div>
                <div class="metric-label-text">CO\u2082 Impact</div>
                <div class="metric-value-big" style="color:{c2_col};">{impact['co2']}<span style="font-size:1rem;font-weight:400;color:#94A3B8;"> kg</span></div>
                <div class="metric-sub">Estimated per item</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Reco + Tip
        st.markdown(f"""
        <div class="reco-box">
            <span style="font-size:1.1rem;flex-shrink:0;margin-top:0.05rem;">\U0001F4A1</span>
            <div><strong style="color:#166534;">Disposal Guidance</strong><br>{impact['recommendation']}</div>
        </div>
        <div class="tip-box">\U0001F50E <strong>Pro Tip:</strong> {impact['tip']}</div>
        """, unsafe_allow_html=True)

        # Confidence bars
        st.markdown('<div class="section-head"><div class="section-head-dot"></div><span class="section-head-label">Class Confidence</span></div>', unsafe_allow_html=True)
        rows_html = ""
        for cname, prob in sorted(zip(CLASS_NAMES, all_probs), key=lambda x: x[1], reverse=True):
            pct = float(prob) * 100
            is_pred = (cname == pred_class)
            bar_bg = CLASS_GRADIENTS[cname] if is_pred else CLASS_COLORS[cname]
            label_col = CLASS_COLORS[cname] if is_pred else "var(--muted)"
            rows_html += f"""
            <div class="prob-row">
                <div class="prob-label" style="color:{label_col};">{cname}</div>
                <div class="prob-track"><div class="prob-fill" style="width:{pct:.2f}%;background:{bar_bg};"></div></div>
                <div class="prob-pct">{pct:.1f}%</div>
            </div>"""
        st.markdown(rows_html, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="placeholder-box">
            <div class="placeholder-icon">\U0001F52C</div>
            <div>
                <strong>No analysis yet</strong><br>
                Upload a waste image and click<br>
                <em>Analyse Waste</em> to see results
            </div>
        </div>
        """, unsafe_allow_html=True)


# --- ANALYTICS DASHBOARD ----------------------------------------------------
highlight = pred_class if (pil_img and run_btn and model_ok) else None

st.markdown("""
<div style="margin-top:2.5rem;">
<div class="section-head">
    <div class="section-head-dot"></div>
    <span class="section-head-label">Environmental Analytics Dashboard</span>
</div>
</div>
""", unsafe_allow_html=True)

an1, an2, an3 = st.columns(3, gap="medium")

with an1:
    st.markdown('<div class="analytics-card"><div class="analytics-title">Recyclability Overview</div><div class="analytics-sub">Material breakdown by recovery rate</div>', unsafe_allow_html=True)
    st.image(make_recyclability_donut(highlight), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with an2:
    st.markdown('<div class="analytics-card"><div class="analytics-title">CO\u2082 Impact Comparison</div><div class="analytics-sub">Estimated carbon cost per disposed item</div>', unsafe_allow_html=True)
    st.image(make_co2_chart(highlight), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with an3:
    st.markdown('<div class="analytics-card"><div class="analytics-title">Material Insights</div><div class="analytics-sub">Key environmental data by category</div>', unsafe_allow_html=True)

    best_rec = max(CLASS_NAMES, key=lambda c: IMPACT_DATA[c]["recyclability"])
    worst_co2 = max(CLASS_NAMES, key=lambda c: IMPACT_DATA[c]["co2"])
    avg_rec = round(sum(IMPACT_DATA[c]["recyclability"] for c in CLASS_NAMES) / len(CLASS_NAMES))

    rows = [
        ("Best Recyclable", f"{best_rec.capitalize()} ({IMPACT_DATA[best_rec]['recyclability']}%)", CLASS_COLORS[best_rec]),
        ("Highest CO\u2082", f"{worst_co2.capitalize()} ({IMPACT_DATA[worst_co2]['co2']}kg)", "#DC2626"),
        ("Avg Recyclability", f"{avg_rec}%", "#16A34A"),
        ("Categories Tracked", "6", "#7C3AED"),
        ("Training Images", "10,000+", "#0284C7"),
        ("Model Accuracy", "~92%", "#16A34A"),
    ]
    if highlight:
        rows.insert(0, ("\U0001F3AF Detected", highlight.capitalize(), CLASS_COLORS[highlight]))

    rows_html = "\n".join(
        f'<div class="summary-stat"><span class="summary-key">{k}</span><span class="summary-val" style="color:{vc};">{v}</span></div>'
        for k, v, vc in rows
    )
    st.markdown(rows_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- DETECTABLE CATEGORIES ---------------------------------------------------
st.markdown("""
<div style="margin-top:2rem;">
<div class="section-head">
    <div class="section-head-dot"></div>
    <span class="section-head-label">Detectable Waste Categories</span>
</div>
</div>
""", unsafe_allow_html=True)

cats_html = '<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:0.7rem;margin-bottom:2.5rem;">'
for cls in CLASS_NAMES:
    rec = IMPACT_DATA[cls]["recyclability"]
    col = CLASS_COLORS[cls]
    icon = ICONS[cls]
    cats_html += f"""
    <div class="cat-card">
        <span class="cat-icon">{icon}</span>
        <div class="cat-name">{cls}</div>
        <div class="cat-rec" style="color:{col};">{rec}% recyclable</div>
        <div class="rec-bar-track">
            <div class="rec-bar-fill" style="width:{rec}%;background:{col};opacity:0.85;"></div>
        </div>
    </div>"""
cats_html += '</div>'
st.markdown(cats_html, unsafe_allow_html=True)

# --- FOOTER ------------------------------------------------------------------
st.markdown("""
<div class="footer">
    <strong style="color:#0F172A;">WasteIQ</strong> - AI-powered Smart Waste Management &amp; Environmental Impact Platform<br>
    MobileNetV2 CNN \u00B7 TensorFlow / Keras \u00B7 Streamlit \u00B7 Built for sustainability research
</div>
""", unsafe_allow_html=True)
