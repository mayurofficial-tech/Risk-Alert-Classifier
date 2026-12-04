import json
import math
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.joblib"
SCHEMA_PATH = BASE_DIR / "outputs" / "input_schema.json"

st.set_page_config(
    page_title="RiskGuard · Risk Alert Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def H(html: str) -> str:
    """Flatten HTML so Markdown never mistakes indented lines for a code block."""
    return " ".join(line.strip() for line in html.strip().splitlines())


# ----------------------------------------------------------------------------
# Illustrations (inline SVG)
# ----------------------------------------------------------------------------
HERO_SVG = """
<svg viewBox="0 0 220 180" xmlns="http://www.w3.org/2000/svg" class="art">
  <circle class="ring" cx="110" cy="90" r="60" fill="none" stroke="#19C3B1" stroke-width="1.5"/>
  <circle class="ring r2" cx="110" cy="90" r="60" fill="none" stroke="#19C3B1" stroke-width="1.5"/>
  <circle cx="110" cy="90" r="78" fill="none" stroke="#22364A" stroke-width="1" stroke-dasharray="3 6"/>
  <g class="float">
    <path d="M110 34 L156 52 V92 C156 120 134 140 110 150 C86 140 64 120 64 92 V52 Z" fill="#152231" stroke="#19C3B1" stroke-width="3" stroke-linejoin="round"/>
    <path d="M84 100 A28 28 0 0 1 136 100" fill="none" stroke="#22364A" stroke-width="8" stroke-linecap="round"/>
    <path class="needle-arc" d="M84 100 A28 28 0 0 1 136 100" fill="none" stroke="#FFB547" stroke-width="8" stroke-linecap="round" pathLength="100"/>
    <circle cx="110" cy="100" r="5" fill="#E6EEF5"/>
  </g>
  <circle cx="34" cy="44" r="4" fill="#FFB547" class="blink"/>
  <circle cx="194" cy="58" r="3" fill="#FF5A5F" class="blink b2"/>
  <circle cx="190" cy="150" r="4" fill="#19C3B1" class="blink b3"/>
</svg>
"""

EMPTY_SVG = """
<svg viewBox="0 0 200 150" xmlns="http://www.w3.org/2000/svg" class="art small">
  <g class="float">
    <path d="M100 18 L142 34 V70 C142 96 122 114 100 122 C78 114 58 96 58 70 V34 Z" fill="#152231" stroke="#19C3B1" stroke-width="3" stroke-linejoin="round"/>
    <path d="M80 70 L94 84 L122 54" fill="none" stroke="#19C3B1" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" opacity=".55"/>
  </g>
</svg>
"""

SCAN_SVG = """
<svg viewBox="0 0 200 150" xmlns="http://www.w3.org/2000/svg" class="art small">
  <g>
    <path d="M100 18 L142 34 V70 C142 96 122 114 100 122 C78 114 58 96 58 70 V34 Z" fill="#152231" stroke="#19C3B1" stroke-width="3" stroke-linejoin="round"/>
    <rect class="sweep2" x="62" y="36" width="76" height="5" rx="2.5" fill="#19C3B1"/>
  </g>
</svg>
"""

HIGH_ICON = """
<svg viewBox="0 0 64 70" xmlns="http://www.w3.org/2000/svg" width="64" height="70">
  <path d="M32 4 L56 13 V34 C56 50 44 61 32 66 C20 61 8 50 8 34 V13 Z" fill="#fff"/>
  <rect x="29.5" y="20" width="5" height="20" rx="2.5" fill="#D6336C"/>
  <circle cx="32" cy="49" r="3.4" fill="#D6336C"/>
</svg>
"""

LOW_ICON = """
<svg viewBox="0 0 64 70" xmlns="http://www.w3.org/2000/svg" width="64" height="70">
  <path d="M32 4 L56 13 V34 C56 50 44 61 32 66 C20 61 8 50 8 34 V13 Z" fill="#fff"/>
  <path d="M20 35 L28 43 L44 25" fill="none" stroke="#12A57A" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Nunito+Sans:wght@400;600;700&display=swap');

@property --num { syntax: '<integer>'; inherits: false; initial-value: 0; }

:root {
    --bg: #0A1118; --panel: #101A24; --panel2: #152231; --line: #22364A;
    --text: #E6EEF5; --muted: #8AA0B5;
    --accent: #19C3B1; --accent2: #2F8CFF; --high: #FF5A5F; --low: #2ED39B; --amber: #FFB547;
}

html, body, .stApp { font-family: 'Nunito Sans', sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, #0F2B33 0%, var(--bg) 60%); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1180px; }

h1, h2, h3, h4, h5 { font-family: 'Sora', sans-serif !important; color: var(--text) !important; letter-spacing: -0.01em; }
.stMarkdown p, .stMarkdown li { color: var(--text); }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: var(--text) !important; font-weight: 600; }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-family: 'Sora', sans-serif; }

/* Sidebar */
section[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: 10px; margin: 4px 0 8px 0; }
.brand .name { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.25rem; color: var(--text); }
.side-title { font-family: 'Sora', sans-serif; font-weight: 600; color: var(--text); margin: 6px 0 2px 0; }

/* Inputs */
div[data-baseweb="input"], div[data-baseweb="base-input"] { background: var(--panel2) !important; border-radius: 12px !important; }
div[data-baseweb="input"] { border: 1px solid var(--line) !important; }
div[data-baseweb="input"]:focus-within { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(25,195,177,.25); }
input, textarea { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }
button[data-testid="stNumberInputStepDown"], button[data-testid="stNumberInputStepUp"] { background: transparent !important; color: var(--muted) !important; }
div[data-baseweb="select"] > div { background: var(--panel2) !important; border: 1px solid var(--line) !important; border-radius: 12px !important; color: var(--text) !important; }
[data-baseweb="popover"] ul { background: var(--panel2) !important; }
[data-baseweb="popover"] li { color: var(--text) !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--accent) !important; box-shadow: 0 0 0 4px rgba(25,195,177,.25); }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--muted) !important; }
[data-testid="stFileUploader"] section { background: var(--panel2); border: 1px dashed var(--line); border-radius: 14px; }
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color: var(--muted); }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--line);
    border-radius: 12px; font-weight: 700; transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--accent); color: #fff; transform: translateY(-1px); }
section[data-testid="stSidebar"] .stButton > button { justify-content: flex-start; padding-left: 14px; }
button[data-testid="stBaseButton-primary"], button[kind="primary"] {
    background: linear-gradient(135deg, #19C3B1, #2F8CFF) !important; color: #04202A !important;
    border: none !important; padding: .7rem 1.2rem; font-size: 1.02rem;
    box-shadow: 0 8px 22px rgba(25,195,177,.3);
}
button[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover { transform: translateY(-2px); box-shadow: 0 12px 28px rgba(25,195,177,.45); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { color: var(--muted); font-weight: 700; padding: 10px 18px; }
.stTabs [aria-selected="true"] { color: var(--text) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--accent) !important; }
.stTabs [data-baseweb="tab-border"] { background: var(--line) !important; }

/* Hero */
.hero {
    background: linear-gradient(135deg, #0D1F2B 0%, #0F3140 100%);
    border: 1px solid var(--line); border-radius: 24px; padding: 30px 38px;
    display: flex; align-items: center; justify-content: space-between; gap: 20px;
    overflow: hidden; margin-bottom: 22px;
}
.hero .badge {
    display: inline-flex; align-items: center; gap: 8px; font-size: .82rem; color: #BCD6DC;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
    padding: 4px 12px; border-radius: 999px; margin-bottom: 14px;
}
.hero .live { width: 8px; height: 8px; border-radius: 50%; background: var(--low); animation: livepulse 1.6s infinite; }
.hero .title { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 2.6rem; color: #fff; line-height: 1.1; margin-bottom: 8px; }
.hero .lead { color: #B3CBD2; font-size: 1.05rem; max-width: 560px; line-height: 1.5; }
.hero .chips { margin-top: 18px; display: flex; gap: 10px; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.15); padding: 5px 13px; border-radius: 999px; font-size: .84rem; color: #E3F1F4; }
.hero .art-wrap { flex-shrink: 0; width: 250px; }
svg.art { width: 100%; height: auto; overflow: visible; }
svg.art.small { max-width: 190px; display: block; margin: 0 auto; }

/* Cards */
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 22px 24px; margin-bottom: 16px; }
.section-title { font-family: 'Sora', sans-serif; font-weight: 600; font-size: 1.05rem; color: var(--text); margin-bottom: 4px; }
.section-sub { color: var(--muted); font-size: .92rem; margin-bottom: 10px; }
.empty { text-align: center; }
.empty .section-sub { max-width: 330px; margin: 6px auto 0 auto; }

/* Verdict */
.verdict { display: flex; align-items: center; gap: 18px; border-radius: 20px; padding: 22px 26px; margin-bottom: 16px; }
.verdict.high { background: linear-gradient(135deg, #FF5A5F, #D6336C); color: #fff; }
.verdict.low { background: linear-gradient(135deg, #2ED39B, #12A57A); color: #04281D; }
.verdict .big { font-family: 'Sora', sans-serif; font-size: 1.6rem; font-weight: 700; line-height: 1.2; }
.verdict .small { opacity: .93; margin-top: 6px; font-size: .97rem; }
.verdict .v-icon svg { animation: float 2.6s ease-in-out infinite; display: block; }

/* Gauge */
.gauge { position: relative; max-width: 320px; margin: 0 auto; }
.gauge svg { width: 100%; height: auto; display: block; }
.gauge-num { position: absolute; left: 0; right: 0; bottom: 4px; text-align: center; }
.pct { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 2rem; color: var(--text); counter-reset: num var(--num); }
.pct::before { content: counter(num) "%"; }
.gauge-cap { color: var(--muted); font-size: .85rem; margin-top: -2px; }
.gauge-foot { display: flex; justify-content: space-between; color: var(--muted); font-size: .8rem; max-width: 320px; margin: 4px auto 0 auto; }
.gauge-note { text-align: center; color: var(--muted); font-size: .88rem; margin-top: 10px; }
.garc { stroke-dasharray: 100 100; }

/* Drivers */
.drv { display: grid; grid-template-columns: 1fr 1.2fr auto; gap: 12px; align-items: center; padding: 8px 0; border-bottom: 1px solid var(--line); font-size: .93rem; color: var(--text); }
.drv:last-child { border-bottom: none; padding-bottom: 0; }
.drv .bar { height: 9px; border-radius: 6px; background: var(--panel2); overflow: hidden; }
.drv .bar i { display: block; height: 100%; border-radius: 6px; transform-origin: left; animation: grow .9s cubic-bezier(.2,.8,.2,1) both; }
.drv .up i { background: var(--high); }
.drv .down i { background: var(--low); }
.drv .val { font-family: 'Sora', sans-serif; font-weight: 600; font-size: .85rem; min-width: 64px; text-align: right; }
.drv .val.up { color: var(--high); }
.drv .val.down { color: var(--low); }

/* Scanning */
.scanbox { text-align: center; }
.loader { display: inline-flex; gap: 6px; margin-top: 10px; }
.loader i { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); animation: bounce 1s infinite ease-in-out; }
.loader i:nth-child(2) { animation-delay: .15s; }
.loader i:nth-child(3) { animation-delay: .3s; }

/* Illustration animations */
.float { animation: float 4s ease-in-out infinite; }
.ring { transform-origin: center; transform-box: fill-box; animation: ping 3.2s ease-out infinite; }
.ring.r2 { animation-delay: 1.6s; }
.sweep2 { animation: sweep2 1s ease-in-out infinite; }
.blink { animation: blink 2.4s ease-in-out infinite; }
.blink.b2 { animation-delay: .8s; }
.blink.b3 { animation-delay: 1.5s; }
.needle-arc { stroke-dasharray: 100 100; animation: needle 3.6s ease-in-out infinite; }

@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-7px); } }
@keyframes ping { 0% { transform: scale(.85); opacity: .7; } 100% { transform: scale(1.35); opacity: 0; } }
@keyframes sweep2 { 0% { transform: translateY(0); } 100% { transform: translateY(66px); } }
@keyframes blink { 0%,100% { opacity: .25; } 50% { opacity: 1; } }
@keyframes livepulse { 0% { box-shadow: 0 0 0 0 rgba(46,211,155,.6); } 100% { box-shadow: 0 0 0 10px rgba(46,211,155,0); } }
@keyframes bounce { 0%,80%,100% { transform: scale(.6); opacity: .5; } 40% { transform: scale(1.1); opacity: 1; } }
@keyframes fadein { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes needle { 0% { stroke-dashoffset: 90; } 50% { stroke-dashoffset: 25; } 100% { stroke-dashoffset: 90; } }
.card, .verdict { animation: fadein .35s ease both; }

@media (max-width: 760px) {
    .hero { padding: 24px 22px; }
    .hero .art-wrap { display: none; }
    .hero .title { font-size: 2rem; }
    .verdict { flex-direction: column; text-align: center; }
    .drv { grid-template-columns: 1fr auto; }
    .drv .bar { grid-column: 1 / -1; order: 3; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
"""

# Two copies (A/B) of each result animation; alternating them makes the browser
# replay the animation on every new prediction.
DYNAMIC_CSS = ""
for s in "AB":
    DYNAMIC_CSS += f"""
@keyframes pop{s} {{ 0% {{ transform: scale(.85); opacity: 0; }} 100% {{ transform: scale(1); opacity: 1; }} }}
@keyframes shake{s} {{ 0%,100% {{ transform: translateX(0); }} 20% {{ transform: translateX(-9px); }} 40% {{ transform: translateX(8px); }} 60% {{ transform: translateX(-5px); }} 80% {{ transform: translateX(3px); }} }}
@keyframes glow{s} {{ 0% {{ box-shadow: 0 0 0 0 rgba(255,90,95,.55); }} 100% {{ box-shadow: 0 0 0 22px rgba(255,90,95,0); }} }}
@keyframes garc{s} {{ from {{ stroke-dashoffset: 100; }} to {{ stroke-dashoffset: var(--off); }} }}
@keyframes count{s} {{ from {{ --num: 0; }} to {{ --num: var(--to-num); }} }}
.verdict.high.p{s} {{ animation: shake{s} .6s ease, glow{s} 1.6s ease-out .6s 2; }}
.verdict.low.p{s} {{ animation: pop{s} .55s cubic-bezier(.2,1.4,.4,1); }}
.garc.p{s} {{ animation: garc{s} 1.4s cubic-bezier(.2,.8,.2,1) forwards; }}
.pct.p{s} {{ animation: count{s} 1.4s cubic-bezier(.2,.8,.2,1) forwards; }}
"""

st.markdown(f"<style>{STATIC_CSS}{DYNAMIC_CSS}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Load model + schema
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_schema():
    with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    schema = load_schema()
except Exception as error:
    st.error(f"Could not load the model or schema: {error}")
    st.caption(f"Expected files: `{MODEL_PATH}` and `{SCHEMA_PATH}`")
    st.stop()

FEATURES = list(schema.keys())


def pretty(name):
    return name.replace("_", " ").title()


def build_specs(schema_dict):
    """Turn the raw schema into safe, ready-to-use widget settings."""
    specs = {}
    for feature, cfg in schema_dict.items():
        if cfg.get("type") == "numeric":
            default = float(cfg.get("default", 0))
            lo = float(cfg.get("min", default))
            hi = float(cfg.get("max", default))
            if hi <= lo:
                lo, hi = default - 1, default + 1
            default = min(max(default, lo), hi)
            span = hi - lo
            whole = all(float(x).is_integer() for x in (lo, hi, default))
            if whole and span >= 5:
                step = 1.0
            else:
                step = 10 ** math.floor(math.log10(span / 100)) if span > 0 else 0.1
            specs[feature] = {"kind": "numeric", "lo": lo, "hi": hi, "default": default, "step": step}
        else:
            choices = list(cfg.get("choices", []))
            default = cfg.get("default", choices[0] if choices else "Unknown")
            if not choices:
                choices = [default]
            if default not in choices:
                choices.insert(0, default)
            specs[feature] = {"kind": "category", "choices": choices, "default": default}
    return specs


SPECS = build_specs(schema)
NUMERIC = [f for f in FEATURES if SPECS[f]["kind"] == "numeric"]
CATEGORICAL = [f for f in FEATURES if SPECS[f]["kind"] == "category"]
DEFAULT_ROW = {f: SPECS[f]["default"] for f in FEATURES}


def high_risk_probability(df):
    """High-risk probability for every row of df, as a numpy array (or None)."""
    try:
        proba = model.predict_proba(df)
        classes = list(getattr(model, "classes_", [0, 1]))
        idx = classes.index(1) if 1 in classes else len(classes) - 1
        return proba[:, idx]
    except Exception:
        pass
    try:
        score = model.decision_function(df)
        return 1 / (1 + pd.Series(score).apply(lambda z: math.exp(-z)))
    except Exception:
        return None


def risk_drivers(row, base_prob, top=5):
    """Which inputs push the risk up or down compared with a typical customer."""
    rows, names = [], []
    for f in FEATURES:
        if row[f] != DEFAULT_ROW[f]:
            alt = dict(row)
            alt[f] = DEFAULT_ROW[f]
            rows.append(alt)
            names.append(f)
    if not rows:
        return []
    probs = high_risk_probability(pd.DataFrame(rows, columns=FEATURES))
    if probs is None:
        return []
    out = [(n, base_prob - float(p)) for n, p in zip(names, probs)]
    out = [(n, d) for n, d in out if abs(d) >= 0.005]
    out.sort(key=lambda x: abs(x[1]), reverse=True)
    return out[:top]


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
def key_of(feature):
    return f"in_{feature}"


for f in FEATURES:
    st.session_state.setdefault(key_of(f), SPECS[f]["default"])
st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("run_count", 0)


def use_typical():
    for f in FEATURES:
        st.session_state[key_of(f)] = SPECS[f]["default"]
    st.session_state["result"] = None


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        H("""
        <div class="brand">
          <svg viewBox="0 0 40 40" width="36" height="36" xmlns="http://www.w3.org/2000/svg">
            <rect width="40" height="40" rx="11" fill="#19C3B1"/>
            <path d="M20 7 L32 12 V21 C32 28 26 33 20 35 C14 33 8 28 8 21 V12 Z" fill="#04202A"/>
            <path d="M14 20 L18.5 24.5 L26 16" fill="none" stroke="#19C3B1" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <span class="name">RiskGuard</span>
        </div>
        """),
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-title">Settings</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "High-risk threshold", 0.05, 0.95, 0.50, 0.05,
        help="A customer is marked HIGH RISK when the probability reaches this value. "
             "Lower it to catch more risky customers (more false alarms). Raise it to be stricter.",
    )
    input_style = st.radio("Numeric inputs", ["Sliders", "Number boxes"], horizontal=True)

    st.divider()
    st.markdown('<div class="side-title">Quick actions</div>', unsafe_allow_html=True)
    st.button("↺ Use typical values", on_click=use_typical, use_container_width=True)
    st.caption("Resets every field to the default value from your input schema.")

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    H(f"""
    <div class="hero">
      <div>
        <div class="badge"><span class="live"></span> Model ready · {len(FEATURES)} inputs</div>
        <div class="title">RiskGuard</div>
        <div class="lead">Enter customer details and get the probability of High Risk,
        with a clear gauge and the inputs that matter most.</div>
        <div class="chips">
          <span class="chip">Risk gauge</span>
          <span class="chip">Top risk drivers</span>
          <span class="chip">Bulk CSV check</span>
          <span class="chip">Adjustable threshold</span>
        </div>
      </div>
      <div class="art-wrap">{HERO_SVG}</div>
    </div>
    """),
    unsafe_allow_html=True,
)

tab_predict, tab_bulk, tab_history, tab_help = st.tabs(
    ["🛡️ Predict", "📂 Bulk check", "🕘 History", "💡 Help"]
)


# ----------------------------------------------------------------------------
# Predict tab
# ----------------------------------------------------------------------------
def render_inputs(features, container):
    cols = container.columns(2)
    for i, f in enumerate(features):
        spec = SPECS[f]
        col = cols[i % 2]
        if spec["kind"] == "numeric":
            hint = f"Allowed range: {spec['lo']:g} to {spec['hi']:g}"
            if input_style == "Sliders":
                col.slider(pretty(f), min_value=spec["lo"], max_value=spec["hi"],
                           step=spec["step"], key=key_of(f), format="%g", help=hint)
            else:
                col.number_input(pretty(f), min_value=spec["lo"], max_value=spec["hi"],
                                 step=spec["step"], key=key_of(f), format="%g", help=hint)
        else:
            col.selectbox(pretty(f), options=spec["choices"], key=key_of(f))


def gauge_html(prob, thr, phase):
    pct = round(prob * 100)
    off = 100 - pct
    # threshold tick on the arc
    ang = math.pi * thr
    x1, y1 = 110 - 78 * math.cos(ang), 110 - 78 * math.sin(ang)
    x2, y2 = 110 - 102 * math.cos(ang), 110 - 102 * math.sin(ang)
    arc = "M20 110 A90 90 0 0 1 200 110"
    return H(f"""
    <div class="gauge">
      <svg viewBox="0 0 220 125" xmlns="http://www.w3.org/2000/svg">
        <defs><linearGradient id="gg" x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stop-color="#2ED39B"/><stop offset=".5" stop-color="#FFB547"/><stop offset="1" stop-color="#FF5A5F"/>
        </linearGradient></defs>
        <path d="{arc}" fill="none" stroke="#22364A" stroke-width="16" stroke-linecap="round" pathLength="100"/>
        <path class="garc p{phase}" d="{arc}" fill="none" stroke="url(#gg)" stroke-width="16" stroke-linecap="round"
              pathLength="100" style="stroke-dashoffset:{off}; --off:{off};"/>
        <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#E6EEF5" stroke-width="3" stroke-linecap="round"/>
      </svg>
      <div class="gauge-num"><div class="pct p{phase}" style="--num:{pct}; --to-num:{pct};"></div><div class="gauge-cap">High risk probability</div></div>
    </div>
    <div class="gauge-foot"><span>Low</span><span>Threshold {thr:.0%}</span><span>High</span></div>
    """)


with tab_predict:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        if NUMERIC:
            st.markdown('<div class="section-title">Customer numbers</div><div class="section-sub">Drag a slider or type a value.</div>', unsafe_allow_html=True)
            render_inputs(NUMERIC, st)
        if CATEGORICAL:
            st.markdown('<div class="section-title" style="margin-top:18px;">Customer categories</div><div class="section-sub">Choose the option that fits best.</div>', unsafe_allow_html=True)
            render_inputs(CATEGORICAL, st)
        predict = st.button("Predict risk", type="primary", use_container_width=True)

    values = {f: st.session_state[key_of(f)] for f in FEATURES}

    if predict:
        scan_slot = right.empty()
        scan_slot.markdown(
            H(f"""
            <div class="card scanbox">
              {SCAN_SVG}
              <div class="section-title">Analyzing customer profile</div>
              <div class="section-sub">Running the model on {len(FEATURES)} inputs</div>
              <div class="loader"><i></i><i></i><i></i></div>
            </div>
            """),
            unsafe_allow_html=True,
        )
        time.sleep(1.0)
        try:
            input_df = pd.DataFrame([values], columns=FEATURES)
            probs = high_risk_probability(input_df)
            if probs is None:
                raise ValueError("This model does not provide probabilities.")
            prob = float(probs[0])
            drivers = risk_drivers(values, prob)
            scan_slot.empty()
            st.session_state["run_count"] += 1
            st.session_state["result"] = {
                "prob": prob, "thr": threshold, "values": values,
                "drivers": drivers, "n": st.session_state["run_count"],
            }
            verdict = "High risk" if prob >= threshold else "Low risk"
            st.session_state["history"].append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Verdict": verdict,
                "High risk probability": round(prob, 4),
                "Threshold": threshold,
                **values,
            })
            st.toast(verdict, icon="🚨" if prob >= threshold else "✅")
        except Exception as error:
            scan_slot.empty()
            st.session_state["result"] = None
            st.error(f"Prediction failed: {error}")

    with right:
        res = st.session_state["result"]
        if res is None:
            st.markdown(
                H(f"""
                <div class="card empty">
                  {EMPTY_SVG}
                  <div class="section-title" style="margin-top:8px;">Your result will appear here</div>
                  <div class="section-sub">Set the customer details on the left,
                  then press Predict risk.</div>
                </div>
                """),
                unsafe_allow_html=True,
            )
        else:
            prob, thr = res["prob"], res["thr"]
            phase = "AB"[res["n"] % 2]
            is_high = prob >= thr
            if is_high:
                cls, icon = "high", HIGH_ICON
                title = "High risk"
                sub = "Review this customer closely before taking any decision."
            else:
                cls, icon = "low", LOW_ICON
                title = "Low risk"
                sub = "No strong risk signal from the model for this profile."
            st.markdown(
                H(f"""
                <div class="verdict {cls} p{phase}">
                  <div class="v-icon">{icon}</div>
                  <div><div class="big">{title}</div><div class="small">{sub}</div></div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            note = ""
            if abs(prob - thr) <= 0.08:
                note = '<div class="gauge-note">Borderline case: the probability is very close to the threshold.</div>'
            st.markdown(
                H(f'<div class="card">{gauge_html(prob, thr, phase)}{note}</div>'),
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            m1.metric("High risk probability", f"{prob:.1%}")
            m2.metric("Low risk probability", f"{1 - prob:.1%}")

            if res["drivers"]:
                biggest = max(abs(d) for _, d in res["drivers"])
                rows = ""
                for name, delta in res["drivers"]:
                    direction = "up" if delta > 0 else "down"
                    width = max(6, round(abs(delta) / biggest * 100))
                    rows += (
                        f'<div class="drv"><span>{pretty(name)}</span>'
                        f'<div class="bar {direction}"><i style="width:{width}%"></i></div>'
                        f'<span class="val {direction}">{delta * 100:+.1f} pts</span></div>'
                    )
                st.markdown(
                    H(f"""
                    <div class="card">
                      <div class="section-title">What moves this result</div>
                      <div class="section-sub">Effect of each input compared with a typical customer.
                      Red raises the risk, green lowers it.</div>
                      {rows}
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("All inputs match the typical values, so no single input stands out.")

            st.caption(
                f"Threshold used: {thr:.0%}. Validate the model and threshold before using it "
                "for real credit or financial decisions."
            )

# ----------------------------------------------------------------------------
# Bulk check tab
# ----------------------------------------------------------------------------
with tab_bulk:
    st.markdown('<div class="section-title">Check many customers at once</div><div class="section-sub">Upload a CSV with one row per customer. Extra columns are kept in the download.</div>', unsafe_allow_html=True)

    template = pd.DataFrame([DEFAULT_ROW], columns=FEATURES)
    st.download_button(
        "Download CSV template", template.to_csv(index=False).encode("utf-8"),
        file_name="risk_template.csv", mime="text/csv",
    )
    st.caption("Required columns: " + ", ".join(FEATURES))

    upload = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
        except Exception as error:
            st.error(f"Could not read this file: {error}")
            raw = None

        if raw is not None:
            missing = [f for f in FEATURES if f not in raw.columns]
            if missing:
                st.error("These required columns are missing: " + ", ".join(missing))
            else:
                data = raw.copy()
                for f in NUMERIC:
                    data[f] = pd.to_numeric(data[f], errors="coerce")
                bad = data[FEATURES].isna().any(axis=1)
                if bad.any():
                    st.warning(f"{int(bad.sum())} row(s) have empty or invalid values and were skipped.")
                good = data[~bad]
                if good.empty:
                    st.error("No valid rows to score.")
                else:
                    probs = high_risk_probability(good[FEATURES])
                    if probs is None:
                        st.error("This model does not provide probabilities.")
                    else:
                        out = good.copy()
                        out["high_risk_probability"] = [round(float(p), 4) for p in probs]
                        out["prediction"] = ["High risk" if p >= threshold else "Low risk" for p in probs]
                        n_high = int((out["prediction"] == "High risk").sum())
                        b1, b2, b3 = st.columns(3)
                        b1.metric("Customers scored", len(out))
                        b2.metric("High risk", n_high)
                        b3.metric("Low risk", len(out) - n_high)
                        st.dataframe(
                            out, hide_index=True, use_container_width=True,
                            column_config={"high_risk_probability": st.column_config.ProgressColumn(
                                "High risk probability", min_value=0.0, max_value=1.0, format="%.2f")},
                        )
                        st.download_button(
                            "Download results (CSV)", out.to_csv(index=False).encode("utf-8"),
                            file_name="risk_predictions.csv", mime="text/csv", type="primary",
                        )

# ----------------------------------------------------------------------------
# History tab
# ----------------------------------------------------------------------------
with tab_history:
    hist = st.session_state["history"]
    if not hist:
        st.markdown(
            H(f'<div class="card empty">{EMPTY_SVG}<div class="section-title">No predictions yet</div>'
              '<div class="section-sub">Every prediction you make is saved here for this session.</div></div>'),
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame(hist)
        h1, h2, h3 = st.columns(3)
        h1.metric("Predictions", len(df))
        h2.metric("High risk", int((df["Verdict"] == "High risk").sum()))
        h3.metric("Low risk", int((df["Verdict"] == "Low risk").sum()))
        st.dataframe(df.iloc[::-1], hide_index=True, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download history (CSV)", df.to_csv(index=False).encode("utf-8"),
            file_name="riskguard_history.csv", mime="text/csv", use_container_width=True,
        )
        if d2.button("Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()

# ----------------------------------------------------------------------------
# Help tab
# ----------------------------------------------------------------------------
with tab_help:
    st.markdown("#### How to use RiskGuard")
    st.markdown(
        """
1. Set the customer details with sliders and dropdowns.
2. Press **Predict risk** to see the verdict, the gauge and the inputs that matter most.
3. Use **Bulk check** to score a whole CSV file at once.
4. Use the **threshold** in the sidebar to make the alert stricter or more relaxed.
        """
    )
    st.markdown("#### Reading the result")
    st.markdown(
        """
- **Gauge**: the model's probability that the customer is High Risk. The white tick marks your threshold.
- **What moves this result**: each bar shows how much the probability would change if that input had its typical value. Red inputs raise the risk, green inputs lower it.
- **Borderline**: the probability is within a few points of the threshold, so treat the verdict with care.
        """
    )
    st.caption("This tool gives a model estimate, not a guarantee. Do not use it alone for real credit or financial decisions.")
