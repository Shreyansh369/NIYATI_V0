"""
NIYATI V0 — Structural Health Monitoring Platform
Physics-Informed Neural Networks for Indian Railways
"""
import sys, os, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "core"))

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from data_generator import generate_signal
from pinn_model import extract_fft_features, estimate_rul, beam_pinn_simulation, physics_spectral_residual

st.set_page_config(page_title="NIYATI", page_icon=None, layout="wide",
                   initial_sidebar_state="expanded")

# ─────────────────────────────────────────────────────────────────────────────
# Theme state
# ─────────────────────────────────────────────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

is_dark = st.session_state.theme == "dark"

# All colours — contrast-verified (min 4.5:1 on all text elements)
# Dark:  tab_inactive #888 on #0a0a0a = 5.6:1 ✓  btn #aaa on #181818 = 7.1:1 ✓
#        sec/sidebar labels #888 on dark bgs = 5.4-5.6:1 ✓
# Light: tab_inactive #6a6050 on #f4f2ee = 5.5:1 ✓  btn #3a3028 on #e8e4de = 10:1 ✓
#        sec labels #686058 on light bgs = 5.5:1 ✓
T = {
    # backgrounds
    "bg":      "#0a0a0a"   if is_dark else "#f4f4f0",
    "bg2":     "#141414"   if is_dark else "#eceae4",
    "bg3":     "#1c1c1c"   if is_dark else "#e2dfd8",
    "sidebar": "#0e0e0e"   if is_dark else "#edeae4",
    # borders — visible against bg
    "border":  "#333333"   if is_dark else "#c8c4bc",
    "border2": "#222222"   if is_dark else "#d4d0c8",
    # text hierarchy — all contrast-verified
    "fg":      "#d8d8d8"   if is_dark else "#1e1c18",   # body text
    "fg2":     "#aaaaaa"   if is_dark else "#3a3830",   # secondary text, btn text
    "fg3":     "#888888"   if is_dark else "#6a6050",   # labels, tab inactive (5.6 / 5.5)
    "fg4":     "#888888"   if is_dark else "#686058",   # sec labels (reuse fg3 for clarity)
    # accents
    "acc":     "#f0f0f0"   if is_dark else "#18140c",   # tab active, kpi values
    "hi":      "#d4983a"   if is_dark else "#8a5e08",   # amber
    "red":     "#c04848"   if is_dark else "#8a2828",
    "grn":     "#4aaa6a"   if is_dark else "#1e7040",
    "blu":     "#4a7aaa"   if is_dark else "#1e5888",
    # mode bands
    "band_live_bg":  "#0c1a0c" if is_dark else "#e8f2e8",
    "band_live_brd": "#2a6a2a" if is_dark else "#6aaa6a",
    "band_live_fg":  "#5aaa5a" if is_dark else "#1a5a1a",
    "band_val_bg":   "#1a160a" if is_dark else "#f2ede0",
    "band_val_brd":  "#7a6a1a" if is_dark else "#b89830",
    "band_val_fg":   "#aaa030" if is_dark else "#6a5008",
    # kpi cards
    "kpi_bg":  "#141414"   if is_dark else "#eceae4",
    "kpi_gap": "#0a0a0a"   if is_dark else "#f4f4f0",
    # misc
    "scroll_thumb": "#3a3a3a" if is_dark else "#b8b4ac",
    "loaded_bg":    "#0c1a0c" if is_dark else "#e8f2e8",
    "loaded_brd":   "#2a6a2a" if is_dark else "#6aaa6a",
    "loaded_fg":    "#5aaa5a" if is_dark else "#1a5a1a",
    "pf_bg":        "#141414" if is_dark else "#eceae4",
}

# Plot palette (passed to matplotlib)
P = {
    "bg":   T["bg2"],
    "grid": T["bg3"],
    "ax":   T["border"],
    "fg":   T["fg2"],
    "dim":  T["fg3"],
    "acc":  T["acc"],
    "hi":   T["hi"],
    "red":  T["red"],
    "grn":  T["grn"],
    "blu":  T["blu"],
}

# ─────────────────────────────────────────────────────────────────────────────
# CSS  — single block, all values from T dict
# ─────────────────────────────────────────────────────────────────────────────
css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ background: {T['bg']} !important; }}

[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"],
.main, .block-container, [data-testid="block-container"] {{
    background: {T['bg']} !important;
    color: {T['fg']} !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    max-width: 100% !important;
    padding: 1.4rem 2rem 2rem !important;
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: {T['sidebar']} !important;
    border-right: 1px solid {T['border']} !important;
}}
[data-testid="stSidebar"] > div {{ padding: 1.1rem !important; }}
[data-testid="stSidebar"] section {{ background: transparent !important; }}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {{ color: {T['fg2']} !important; font-size: 0.78rem !important; }}
[data-testid="stSidebar"] label {{
    color: {T['fg3']} !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,[data-testid="stSidebar"] strong,
[data-testid="stSidebar"] b {{
    color: {T['fg2']} !important;
    font-size: 0.72rem !important; font-weight: 500 !important;
}}
[data-testid="stSidebar"] hr {{
    border: none !important;
    border-top: 1px solid {T['border']} !important;
    margin: 0.7rem 0 !important;
}}

/* Hide chrome */
#MainMenu, footer, header,
[data-testid="stToolbar"],[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {{ display: none !important; }}

/* Tabs — inactive tabs use fg3 which is contrast-verified at 5.5+:1 */
[data-testid="stTabs"] [role="tablist"] {{
    border-bottom: 2px solid {T['border']} !important;
    gap: 0 !important; background: transparent !important;
}}
[data-testid="stTabs"] button[role="tab"] {{
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.68rem !important; font-weight: 400 !important;
    letter-spacing: 0.14em !important; text-transform: uppercase !important;
    color: {T['fg3']} !important;
    border: none !important; border-bottom: 2px solid transparent !important;
    border-radius: 0 !important; padding: 0.65rem 1.5rem !important;
    background: transparent !important;
    transition: color 0.12s, background 0.12s, border-color 0.12s !important;
}}
[data-testid="stTabs"] button[role="tab"]:hover {{
    color: {T['fg2']} !important;
    background: {T['bg2']} !important;
}}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: {T['acc']} !important;
    border-bottom: 2px solid {T['hi']} !important;
    font-weight: 500 !important;
}}
[data-testid="stTabs"] [role="tabpanel"] {{
    padding-top: 1.4rem !important; background: transparent !important;
}}

/* Buttons — explicit solid background so they're always visible */
.stButton > button {{
    background: {T['bg3']} !important;
    border: 1px solid {T['border']} !important;
    border-radius: 2px !important;
    color: {T['fg2']} !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.68rem !important; letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    padding: 0.55rem 1.2rem !important;
    transition: all 0.12s !important; width: 100% !important;
}}
.stButton > button:hover {{
    background: {T['border']} !important;
    border-color: {T['fg3']} !important;
    color: {T['acc']} !important;
}}
.stButton > button:focus {{
    outline: 2px solid {T['hi']} !important;
    outline-offset: 1px !important;
}}

/* Selectbox */
[data-baseweb="select"] > div {{
    background: {T['bg2']} !important; border: 1px solid {T['border']} !important;
    border-radius: 0 !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.76rem !important; color: {T['fg2']} !important;
}}
[data-baseweb="select"] svg {{ fill: {T['fg3']} !important; }}
[data-baseweb="menu"] {{
    background: {T['bg2']} !important; border: 1px solid {T['border']} !important;
    border-radius: 0 !important;
}}
[data-baseweb="menu"] li {{
    background: transparent !important; color: {T['fg2']} !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 0.74rem !important;
}}
[data-baseweb="menu"] li:hover {{
    background: {T['bg3']} !important; color: {T['acc']} !important;
}}

/* Number input */
[data-testid="stNumberInput"] input {{
    background: {T['bg2']} !important; border: 1px solid {T['border']} !important;
    border-radius: 0 !important; color: {T['fg2']} !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 0.76rem !important;
}}
[data-testid="stNumberInput"] button {{
    background: {T['bg3']} !important; border: 1px solid {T['border']} !important;
    border-radius: 0 !important; color: {T['fg3']} !important;
}}

/* Sliders */
[data-testid="stSlider"] {{ padding: 0.2rem 0 !important; }}
[data-testid="stSlider"] label {{
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.68rem !important; text-transform: uppercase !important;
    letter-spacing: 0.08em !important; color: {T['fg2']} !important;
}}
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child {{
    background: {T['border']} !important; height: 2px !important;
}}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
    background: {T['fg2']} !important; border: none !important;
    width: 10px !important; height: 10px !important; top: -4px !important;
}}
[data-testid="stSlider"] [data-testid="stThumbValue"] {{
    background: {T['bg2']} !important; border: 1px solid {T['border']} !important;
    color: {T['fg2']} !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.63rem !important; border-radius: 0 !important;
}}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"] {{
    color: {T['fg3']} !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.63rem !important;
}}

/* File uploader */
[data-testid="stFileUploader"] {{
    background: {T['bg2']} !important; border: 1px dashed {T['border']} !important;
    border-radius: 0 !important;
}}
[data-testid="stFileUploader"] label {{
    color: {T['fg3']} !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.7rem !important;
}}
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {{
    background: transparent !important; border: none !important; padding: 1rem !important;
}}
[data-testid="stFileUploader"] span {{ color: {T['fg3']} !important; }}
[data-testid="stFileUploader"] button {{
    background: transparent !important; border: 1px solid {T['border']} !important;
    border-radius: 0 !important; color: {T['fg3']} !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 0.64rem !important;
}}
[data-testid="stFileUploaderFileName"] {{
    color: {T['grn']} !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.7rem !important;
}}
[data-testid="stFileUploaderFileData"] {{
    background: {T['bg2']} !important; border: 1px solid {T['border2']} !important;
}}

/* Checkbox */
[data-testid="stCheckbox"] label {{ color: {T['fg2']} !important; }}
[data-baseweb="checkbox"] div {{
    background: {T['bg2']} !important; border: 1px solid {T['border']} !important;
    border-radius: 0 !important;
}}

/* Alert */
[data-testid="stAlert"] {{
    background: {T['bg2']} !important; border: 1px solid {T['border']} !important;
    border-radius: 0 !important; color: {T['fg2']} !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 0.74rem !important;
}}

/* Spinner */
[data-testid="stSpinner"] p {{
    color: {T['fg3']} !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.7rem !important;
}}

/* Caption */
[data-testid="stCaptionContainer"] p, .stCaption {{
    color: {T['fg3']} !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.65rem !important;
}}

/* Scrollbar */
::-webkit-scrollbar {{ width: 3px; height: 3px; }}
::-webkit-scrollbar-track {{ background: {T['bg']}; }}
::-webkit-scrollbar-thumb {{ background: {T['scroll_thumb']}; }}

/* ── Component classes ── */
.hdr {{
    border-bottom: 1px solid {T['border']};
    padding: 1.1rem 0 0.8rem; margin-bottom: 1.3rem;
    display: flex; align-items: baseline; gap: 1rem;
}}
.hdr-name {{
    font-family: 'IBM Plex Mono', monospace; font-size: 1rem;
    font-weight: 500; letter-spacing: 0.3em; color: {T['acc']};
}}
.hdr-desc {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.63rem;
    color: {T['fg3']}; letter-spacing: 0.08em; text-transform: uppercase;
}}
.hdr-ver {{
    margin-left: auto; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem; color: {T['fg3']};
    border: 1px solid {T['border']}; padding: 0.15rem 0.55rem;
}}

.band {{
    padding: 0.5rem 0.9rem; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.63rem; letter-spacing: 0.12em; text-transform: uppercase;
    margin-bottom: 1.1rem;
}}
.band-live {{
    background: {T['band_live_bg']};
    border-left: 2px solid {T['band_live_brd']};
    color: {T['band_live_fg']};
}}
.band-val {{
    background: {T['band_val_bg']};
    border-left: 2px solid {T['band_val_brd']};
    color: {T['band_val_fg']};
}}

.kpi-row {{ display: flex; gap: 1px; background: {T['kpi_gap']}; margin: 0.9rem 0; }}
.kpi {{ flex: 1; background: {T['kpi_bg']}; padding: 0.85rem 1rem; min-width: 0; }}
.kpi-v {{
    font-family: 'IBM Plex Mono', monospace; font-size: 1.45rem;
    font-weight: 400; color: {T['acc']}; line-height: 1;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.kpi-v.ok   {{ color: {T['grn']}; }}
.kpi-v.warn {{ color: {T['hi']}; }}
.kpi-v.crit {{ color: {T['red']}; }}
.kpi-l {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
    text-transform: uppercase; letter-spacing: 0.1em;
    color: {T['fg3']}; margin-top: 0.32rem;
}}

.sec {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
    text-transform: uppercase; letter-spacing: 0.14em; color: {T['fg3']};
    border-bottom: 1px solid {T['border2']};
    padding-bottom: 0.4rem; margin: 1.1rem 0 0.6rem;
}}

.loaded-file {{
    background: {T['loaded_bg']}; border: 1px solid {T['loaded_brd']};
    padding: 0.65rem 0.9rem; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem; color: {T['loaded_fg']};
    display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.6rem;
}}
.loaded-file span {{ color: {T['band_live_brd']}; font-size: 0.6rem; }}

.pf {{
    background: {T['pf_bg']}; border: 1px solid {T['border']};
    padding: 0.6rem 0.9rem; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem; color: {T['fg2']}; margin-top: 0.5rem; line-height: 1.9;
}}
.pf .a {{ color: {T['hi']}; }}

.eq {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    color: {T['fg3']}; line-height: 2; padding: 0.65rem 0;
    border-top: 1px solid {T['border2']};
    border-bottom: 1px solid {T['border2']}; margin: 0.65rem 0;
}}

.fn-row {{ display: flex; gap: 1px; background: {T['kpi_gap']}; margin: 0.5rem 0; }}
.fn-cell {{
    flex: 1; background: {T['kpi_bg']}; padding: 0.4rem 0.65rem;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.63rem;
}}
.fn-k {{ color: {T['hi']}; }}
.fn-v {{ color: {T['fg2']}; }}

.ft-row {{
    display: flex; align-items: center; gap: 0.5rem;
    padding: 0.22rem 0; border-bottom: 1px solid {T['border2']};
}}
.ft-name {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.63rem; color: {T['fg2']}; width: 7.5rem; flex-shrink: 0; }}
.ft-val  {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.63rem; color: {T['fg2']}; width: 6rem; flex-shrink: 0; }}
.ft-bar  {{ flex: 1; height: 2px; background: {T['border2']}; }}
.ft-fill {{ height: 100%; background: {T['grn']}; opacity: 0.5; }}
.ft-fill.hi {{ background: {T['hi']}; opacity: 0.8; }}

.note {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem; color: {T['fg3']};
    border-left: 2px solid {T['border']}; padding: 0.4rem 0.7rem;
    margin: 0.6rem 0; line-height: 1.75;
}}
</style>
"""
st.markdown(css, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers — use P palette
# ─────────────────────────────────────────────────────────────────────────────
def _sax(ax, xl="", yl="", t=""):
    ax.set_facecolor(P["bg"])
    for s in ax.spines.values(): s.set_color(P["ax"])
    ax.tick_params(colors=P["dim"], labelsize=7, length=2)
    ax.xaxis.label.set_color(P["dim"]); ax.xaxis.label.set_size(7.5)
    ax.yaxis.label.set_color(P["dim"]); ax.yaxis.label.set_size(7.5)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    if t: ax.set_title(t, color=P["dim"], fontsize=7, loc="left",
                       fontweight="normal", pad=7, fontfamily="monospace")
    ax.grid(True, color=P["grid"], lw=0.4); ax.set_axisbelow(True)

def _fig(*a, **k):
    return plt.figure(*a, facecolor=P["bg"], **k)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_model():
    p = os.path.join(os.path.dirname(__file__), "models", "niyati_v0_classifier.pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None

@st.cache_data(show_spinner=False)
def _ref_cloud(rpm, fs):
    cloud = {}
    for ft in ["healthy","inner","outer","ball"]:
        rp, fp = [], []
        for s in range(20):
            _, xs = generate_signal(ft, rpm=rpm, fs=fs, duration=0.1, snr_db=14, seed=s+100)
            ff = extract_fft_features(xs, fs, rpm)
            rp.append(float(ff[0])); fp.append(float(ff[12]))
        cloud[ft] = (rp, fp)
    return cloud

def _parse_csv(f):
    try:
        d = np.loadtxt(f, delimiter=",", skiprows=1)
        if d.ndim == 1 or d.shape[1] < 2:
            return None, None, "Need 2 columns: time_s, acceleration_g"
        return d[:,0].astype(np.float32), d[:,1].astype(np.float32), None
    except Exception as e:
        return None, None, str(e)

def _analyse(x, fs, rpm, bundle):
    t0    = time.time()
    feats = extract_fft_features(x, fs, rpm)
    phys  = physics_spectral_residual(x, fs, rpm)
    res   = bundle["classifier"].predict_single(x)
    return {"feats":feats,"phys":phys,"result":res,
            "elapsed":time.time()-t0,"n":len(x),"ts":time.strftime("%H:%M:%S")}

def _fault_freqs(rpm):
    fr = rpm / 60.; r = 7.94 / 38.5
    return {"BPFO":(9/2)*fr*(1-r),"BPFI":(9/2)*fr*(1+r),
            "BSF":(38.5/(2*7.94))*fr*(1-r**2),"FTF":(fr/2)*(1-r),"1X":fr}

FL = {"healthy":"Healthy","inner":"Inner Race","outer":"Outer Race","ball":"Ball"}
SC = {"Normal": T["grn"], "Watch": T["hi"], "Warning": T["hi"], "Critical": T["red"]}

bundle = _load_model()

# ─────────────────────────────────────────────────────────────────────────────
# Header + theme toggle
# ─────────────────────────────────────────────────────────────────────────────
hcol1, hcol2 = st.columns([6, 1])
with hcol1:
    st.markdown(f"""
    <div class="hdr">
      <span class="hdr-name">NIYATI</span>
      <span class="hdr-desc">Structural Health Monitoring &nbsp;&middot;&nbsp; Physics-Informed Neural Networks</span>
      <span class="hdr-ver">V0</span>
    </div>""", unsafe_allow_html=True)
with hcol2:
    label = "Light" if is_dark else "Dark"
    if st.button(label, key="theme_toggle"):
        st.session_state.theme = "light" if is_dark else "dark"
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("**Sensor config**")
    rpm = st.selectbox("Shaft speed (RPM)",
                        [600,900,1200,1500,1797,2400,3000,3600], index=4, key="sb_rpm")
    fs  = st.selectbox("Sample rate (Hz)", [12000,24000,48000], index=0, key="sb_fs")
    st.markdown("---")
    st.markdown("**Bridge config**")
    L_b     = st.selectbox("Span (m)", [5,8,10,15,20,25,30], index=2)
    EI_v    = st.select_slider("EI (N·m²)", [1e5,5e5,1e6,5e6,1e7,5e7,1e8], value=1e7)
    dmg_loc = st.slider("Damage loc (m)", 0.0, float(L_b), float(L_b)/2, 0.5)
    dmg_sev = st.slider("Severity", 0.0, 0.9, 0.35, 0.05)
    add_dmg = st.checkbox("Enable damage", value=True)
    st.markdown("---")
    if bundle:
        st.markdown(
            f'<div style="font-size:.63rem;color:{T["fg4"]};font-family:monospace;line-height:2">'
            f'ACCURACY&nbsp;{bundle["accuracy"]*100:.0f}%<br>'
            f'FEATURES&nbsp;14-dim<br>CLASSES&nbsp;&nbsp;4</div>',
            unsafe_allow_html=True)

FT = _fault_freqs(rpm)
FC = {"BPFO": P["hi"], "BPFI": P["red"], "BSF": P["blu"], "FTF": P["grn"]}

tab1, tab2, tab3, tab4 = st.tabs(["Bearing Analysis","Bridge SHM","RUL","Validation"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — BEARING ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="band band-live">Live analysis &nbsp;·&nbsp; upload sensor CSV &rarr; analyse</div>',
                unsafe_allow_html=True)
    left, right = st.columns([1, 3], gap="large")

    with left:
        if "loaded_signal" not in st.session_state:
            st.markdown('<div class="sec">Signal</div>', unsafe_allow_html=True)
            up = st.file_uploader("", type=["csv"],
                                   label_visibility="collapsed", key="up_t1")
            if up is not None:
                tc, xc, err = _parse_csv(up)
                if err:
                    st.error(err)
                else:
                    st.session_state["loaded_signal"] = {"t":tc,"x":xc,"name":up.name}
                    st.rerun()
            dd = os.path.join(os.path.dirname(__file__), "data")
            if os.path.exists(dd):
                samples = sorted(f for f in os.listdir(dd) if f.endswith(".csv"))
                if samples:
                    st.markdown('<div class="sec">Sample files (data/ folder)</div>',
                                unsafe_allow_html=True)
                    for s in samples:
                        st.markdown(
                            f'<div style="font-family:monospace;font-size:.63rem;'
                            f'color:{T["fg4"]};padding:.18rem 0">{s}</div>',
                            unsafe_allow_html=True)
                    st.markdown('<div class="note">Copy from data/ and upload above.</div>',
                                unsafe_allow_html=True)
        else:
            sig = st.session_state["loaded_signal"]
            st.markdown(f"""
            <div class="loaded-file">
              <div>
                <div style="font-size:.72rem">{sig['name']}</div>
                <span>{len(sig['x'])} samples &nbsp;&middot;&nbsp; ready</span>
              </div>
            </div>""", unsafe_allow_html=True)
            if st.button("Load different file", key="t1_unload"):
                st.session_state.pop("loaded_signal", None)
                st.session_state.pop("t1_res", None)
                st.rerun()

        if "loaded_signal" in st.session_state:
            st.markdown("")
            if st.button("Analyse", key="t1_run"):
                if not bundle:
                    st.error("Model not loaded. Run: python core/train.py")
                else:
                    sig = st.session_state["loaded_signal"]
                    with st.spinner(""):
                        ana = _analyse(sig["x"], fs, rpm, bundle)
                    st.session_state["t1_res"] = {"ana":ana,"sig":sig}
            if "t1_res" in st.session_state:
                if st.button("Clear result", key="t1_clear"):
                    st.session_state.pop("t1_res", None); st.rerun()

        st.markdown('<div class="sec">Fault frequencies</div>', unsafe_allow_html=True)
        fn_cells = "".join(
            f'<div class="fn-cell"><span class="fn-k">{k}</span>'
            f'<br><span class="fn-v">{v:.1f} Hz</span></div>'
            for k, v in FT.items()
        )
        st.markdown(f'<div class="fn-row">{fn_cells}</div>', unsafe_allow_html=True)
        st.markdown('<div class="eq">F(ω) = H(ω)·X(ω)<br>H = −mω² + icω + k</div>',
                    unsafe_allow_html=True)

    with right:
        if "t1_res" not in st.session_state:
            msg = "Upload a CSV and press Analyse" if "loaded_signal" not in st.session_state \
                  else "Press Analyse"
            st.markdown(f'<div style="color:{T["fg4"]};font-family:monospace;font-size:.78rem;'
                        f'padding:4rem 0;text-align:center">{msg}</div>',
                        unsafe_allow_html=True)
        else:
            R    = st.session_state["t1_res"]
            ana  = R["ana"]; sig  = R["sig"]
            res  = ana["result"]; feats = ana["feats"]; phys = ana["phys"]
            pred = res["fault_type"]; conf = res["confidence"]
            proba = res["probabilities"]; fk = phys["forcing_kurtosis"]
            pred_cls = "ok" if pred == "healthy" else "crit"

            st.markdown(f"""
            <div class="kpi-row">
              <div class="kpi" style="flex:2">
                <div class="kpi-v {pred_cls}">{FL[pred].upper()}</div>
                <div class="kpi-l">{sig['name']}</div>
              </div>
              <div class="kpi">
                <div class="kpi-v">{conf*100:.1f}%</div>
                <div class="kpi-l">Confidence</div>
              </div>
              <div class="kpi">
                <div class="kpi-v {'warn' if feats[1]>6 else ''}">{feats[1]:.2f}</div>
                <div class="kpi-l">Signal kurtosis</div>
              </div>
              <div class="kpi">
                <div class="kpi-v {'warn' if fk>8 else ''}">{fk:.2f}</div>
                <div class="kpi-l">Forcing kurtosis</div>
              </div>
              <div class="kpi">
                <div class="kpi-v" style="font-size:.9rem;padding-top:.3rem">{ana['elapsed']*1000:.0f} ms</div>
                <div class="kpi-l">Compute time</div>
              </div>
            </div>""", unsafe_allow_html=True)

            xs = sig["x"]; ts = sig["t"]
            N   = len(xs)
            psd = np.abs(np.fft.rfft(xs * np.hanning(N)))**2 / N
            fa  = np.fft.rfftfreq(N, 1./fs)

            fig = _fig(figsize=(11,6))
            gs  = fig.add_gridspec(2,3,hspace=0.55,wspace=0.4,
                                   left=0.06,right=0.97,top=0.93,bottom=0.1)

            ax_t = fig.add_subplot(gs[0,:])
            _sax(ax_t,"Time (ms)","Acceleration (g)",
                 f"TIME DOMAIN  ·  {sig['name'].upper()}")
            ax_t.plot(ts*1000, xs, color=P["acc"], lw=0.5, alpha=0.85)
            ax_t.set_xlim([ts[0]*1000, ts[-1]*1000])

            ax_f = fig.add_subplot(gs[1,0])
            _sax(ax_f,"Frequency (Hz)","PSD","POWER SPECTRUM")
            ax_f.semilogy(fa, psd+1e-14, color=P["fg"], lw=0.6, alpha=0.8)
            for fn,fv in {k:v for k,v in FT.items() if k in FC}.items():
                ax_f.axvline(fv,color=FC[fn],lw=0.7,alpha=0.65,linestyle="--",label=fn)
            ax_f.set_xlim([0,min(5000,fs//2)])
            ax_f.legend(fontsize=6,facecolor=P["bg"],edgecolor=P["ax"],
                        labelcolor=P["fg"],framealpha=1,loc="upper right")

            ax_p = fig.add_subplot(gs[1,1])
            _sax(ax_p,"Frequency (Hz)","|F(ω)|","FORCING SPECTRUM  [PHYSICS RESIDUAL]")
            ax_p.plot(phys["freq"],phys["F_mag"],color=P["hi"],lw=0.6,alpha=0.85)
            for fn,fv in {k:v for k,v in FT.items() if k in FC}.items():
                ax_p.axvline(fv,color=FC[fn],lw=0.7,alpha=0.35,linestyle="--")
            ax_p.set_xlim([0,min(5000,fs//2)])
            ax_p.text(0.97,0.95,f"Kurt={fk:.2f}",transform=ax_p.transAxes,
                      ha="right",va="top",
                      color=P["hi"] if fk>8 else P["fg"],
                      fontfamily="monospace",fontsize=7.5)

            ax_b = fig.add_subplot(gs[1,2])
            _sax(ax_b,"Probability","","CLASS PROBABILITIES")
            cls = list(proba.keys()); vls = [proba[c] for c in cls]
            ys  = np.arange(len(cls))
            bc  = [P["grn"] if c=="healthy" else (P["acc"] if c==pred else P["dim"]) for c in cls]
            ax_b.barh(ys,vls,color=bc,height=0.4,edgecolor="none",alpha=0.85)
            ax_b.set_yticks(ys)
            ax_b.set_yticklabels([FL[c] for c in cls],color=P["fg"],fontsize=7.5)
            ax_b.set_xlim([0,1.12])
            ax_b.axvline(0.5,color=P["ax"],lw=0.7,linestyle=":")
            for bar,val in zip(ax_b.patches,vls):
                ax_b.text(val+0.02,bar.get_y()+bar.get_height()/2,
                          f"{val*100:.0f}%",va="center",
                          color=P["acc"] if val>0.07 else P["dim"],
                          fontfamily="monospace",fontsize=7)

            st.pyplot(fig,use_container_width=True); plt.close(fig)

            fn_names = ["RMS","Kurtosis","Crest","BPFO","BPFI","BSF","FTF",
                        "1X","2X","3X","SpEnt","HFR","ForcingKurt","FaultFreqRatio"]
            imp_map  = bundle["classifier"].feature_importance()
            rows_html = ""
            for name, val in zip(fn_names, feats):
                imp = imp_map.get(name, 0)
                pct = min(int(imp * 400), 100)
                hi  = "hi" if imp > 0.08 else ""
                rows_html += (f'<div class="ft-row"><div class="ft-name">{name}</div>'
                              f'<div class="ft-val">{val:.5f}</div>'
                              f'<div class="ft-bar"><div class="ft-fill {hi}" style="width:{pct}%"></div></div></div>')
            st.markdown(f'<div class="sec">Feature vector &nbsp;·&nbsp; 14-dim &nbsp;·&nbsp; computed live</div>'
                        f'{rows_html}', unsafe_allow_html=True)

            st.markdown(f"""
            <div class="pf">
            {ana['ts']} &nbsp;·&nbsp; {ana['n']} samples<br>
            physics_spectral_residual() &nbsp; F(ω)=H(ω)·X(ω) &nbsp; kurt=<span class="a">{fk:.4f}</span><br>
            classifier.predict_single() &nbsp; RF on live 14-dim feature vector<br>
            elapsed: <span class="a">{ana['elapsed']*1000:.1f} ms</span>
            </div>""", unsafe_allow_html=True)

            rul = estimate_rul(pred, conf, float(feats[1]), float(feats[0]))
            sc  = SC[rul["severity"]]; D = rul["degradation_index"]
            st.markdown('<div class="sec">RUL estimate from this signal</div>',
                        unsafe_allow_html=True)
            st.markdown(f"""
            <div class="kpi-row">
              <div class="kpi" style="flex:2">
                <div class="kpi-v" style="color:{sc};font-size:1.75rem">{rul['rul_hours']:.0f} h</div>
                <div class="kpi-l">Remaining life</div>
              </div>
              <div class="kpi">
                <div class="kpi-v" style="color:{sc}">{D*100:.1f}%</div>
                <div class="kpi-l">Degradation</div>
              </div>
              <div class="kpi">
                <div class="kpi-v" style="color:{sc};font-size:0.95rem;padding-top:.3rem">{rul['severity'].upper()}</div>
                <div class="kpi-l">Severity</div>
              </div>
            </div>
            <div style="font-family:monospace;font-size:.68rem;color:{T['fg3']};padding:.3rem 0">
            {rul['recommended_action']}
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BRIDGE SHM
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="band band-live">Live simulation &nbsp;·&nbsp; bridge parameters from sidebar</div>',
                unsafe_allow_html=True)
    bl, br = st.columns([1,3], gap="large")

    with bl:
        st.markdown('<div class="sec">Solver</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-family:monospace;font-size:.63rem;color:{T["fg4"]};line-height:2">'
            f'SPAN&nbsp;&nbsp;&nbsp;{L_b} m<br>EI&nbsp;&nbsp;&nbsp;&nbsp;{EI_v:.0e} N·m²<br>'
            f'SOLVER&nbsp;FD quasi-static<br>BCs&nbsp;&nbsp;&nbsp;&nbsp;Simply supported<br>'
            f'LOAD&nbsp;&nbsp;&nbsp;Moving point</div>',
            unsafe_allow_html=True)
        if st.button("Run simulation", key="beam_run"):
            with st.spinner(""):
                t0  = time.time()
                res = beam_pinn_simulation(
                    L=float(L_b), EI=EI_v, rhoA=500.,
                    damage_location=dmg_loc if add_dmg else None,
                    damage_severity=dmg_sev, n_x=50, n_t=35)
                ela = time.time() - t0
            st.session_state["beam_res"] = {
                "res":res,"ela":ela,"L":L_b,
                "dmg_loc":dmg_loc,"add_dmg":add_dmg,
                "ts":time.strftime("%H:%M:%S")}
        if "beam_res" in st.session_state:
            if st.button("Clear", key="beam_clr"):
                st.session_state.pop("beam_res"); st.rerun()
        st.markdown('<div class="eq">EI·∂⁴w/∂x⁴ + ρA·∂²w/∂t² = q<br>D(x) = Δw / w_ref</div>',
                    unsafe_allow_html=True)

    with br:
        if "beam_res" not in st.session_state:
            st.markdown(
                f'<div style="color:{T["fg4"]};font-family:monospace;font-size:.78rem;'
                f'padding:4rem 0;text-align:center">Configure bridge in sidebar and press Run simulation</div>',
                unsafe_allow_html=True)
        else:
            BR  = st.session_state["beam_res"]; res = BR["res"]
            ds  = res["damage_score"]; det = res["x"][np.argmax(ds)]
            max_ds = float(np.max(ds))

            fig4 = _fig(figsize=(11,7))
            gs4  = fig4.add_gridspec(2,3,hspace=0.52,wspace=0.38,
                                     left=0.07,right=0.97,top=0.94,bottom=0.1)

            ax_hm = fig4.add_subplot(gs4[0,:2])
            _sax(ax_hm,"Time (s)","Position (m)","DEFLECTION FIELD  w(x,t)  [mm]")
            cmap  = "RdBu_r" if is_dark else "RdBu"
            im    = ax_hm.imshow(res["w_field"].T*1000,aspect="auto",origin="lower",
                                  cmap=cmap,extent=[0,res["t"][-1],0,BR["L"]])
            cb    = fig4.colorbar(im,ax=ax_hm,fraction=0.025,pad=0.02)
            cb.ax.tick_params(colors=P["dim"],labelsize=6.5)

            ax_md = fig4.add_subplot(gs4[0,2])
            _sax(ax_md,"Max |w| (mm)","Position (m)","DEFLECTION ENVELOPE")
            ax_md.plot(np.max(np.abs(res["w_reference"]),axis=0)*1000,res["x"],
                       color=P["grn"],lw=1.2,label="Reference")
            ax_md.plot(np.max(np.abs(res["w_noisy"]),axis=0)*1000,res["x"],
                       color=P["red"],lw=1.2,label="Measured",alpha=0.85)
            ax_md.legend(fontsize=6.5,facecolor=P["bg"],edgecolor=P["ax"],labelcolor=P["fg"])

            ax_ei = fig4.add_subplot(gs4[1,:2])
            _sax(ax_ei,"Position (m)","EI (N·m²)","STIFFNESS IDENTIFICATION  EI(x)")
            ax_ei.plot(res["x"],res["EI_true"],color=P["grn"],lw=1.4,label="True")
            ax_ei.plot(res["x"],res["EI_identified"],color=P["hi"],lw=1.2,
                       linestyle="--",label="Identified",alpha=0.9)
            if BR["add_dmg"]:
                ax_ei.axvline(BR["dmg_loc"],color=P["red"],lw=0.8,alpha=0.5,linestyle=":")
            ax_ei.legend(fontsize=6.5,facecolor=P["bg"],edgecolor=P["ax"],labelcolor=P["fg"])
            ax_ei.set_xlim([0,BR["L"]])

            ax_ds = fig4.add_subplot(gs4[1,2])
            _sax(ax_ds,"D(x)","Position (m)","DAMAGE LOCALISATION")
            ax_ds.fill_betweenx(res["x"],ds,alpha=0.2,color=P["red"])
            ax_ds.plot(ds,res["x"],color=P["red"],lw=1.4)
            if BR["add_dmg"]:
                ax_ds.axhline(BR["dmg_loc"],color=P["acc"],lw=0.7,linestyle=":",
                               alpha=0.6,label=f"True {BR['dmg_loc']:.1f}m")
                ax_ds.axhline(det,color=P["hi"],lw=0.7,linestyle="--",
                               label=f"Det. {det:.1f}m")
                ax_ds.legend(fontsize=6.5,facecolor=P["bg"],edgecolor=P["ax"],labelcolor=P["fg"])

            st.pyplot(fig4,use_container_width=True); plt.close(fig4)

            err = f"{abs(det-BR['dmg_loc']):.2f} m" if BR["add_dmg"] else "—"
            st.markdown(f"""
            <div class="kpi-row">
              <div class="kpi"><div class="kpi-v">{res['max_deflection_mm']:.2f}</div><div class="kpi-l">Max defl. (mm)</div></div>
              <div class="kpi"><div class="kpi-v {'crit' if max_ds>0.5 else 'warn' if max_ds>0.2 else ''}">{max_ds:.3f}</div><div class="kpi-l">Peak D(x)</div></div>
              <div class="kpi"><div class="kpi-v">{f"{det:.1f} m" if BR["add_dmg"] else "—"}</div><div class="kpi-l">Detected</div></div>
              <div class="kpi"><div class="kpi-v">{err}</div><div class="kpi-l">Error</div></div>
            </div>""", unsafe_allow_html=True)
            st.markdown(f"""
            <div class="pf">{BR['ts']} &nbsp;·&nbsp; FD solver n_x=50 n_t=35<br>
            2× _beam_fd_sim() &nbsp;elapsed: <span class="a">{BR['ela']*1000:.0f} ms</span>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RUL
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    if "t1_res" in st.session_state:
        st.markdown('<div class="band band-live">Live &nbsp;·&nbsp; RUL from bearing analysis result</div>',
                    unsafe_allow_html=True)
        R    = st.session_state["t1_res"]["ana"]
        pred = R["result"]["fault_type"]; conf = R["result"]["confidence"]
        feat = R["feats"]
        rul  = estimate_rul(pred, conf, float(feat[1]), float(feat[0]))
    else:
        st.markdown('<div class="band band-val">No signal loaded &nbsp;·&nbsp; run bearing analysis first for live RUL &nbsp;·&nbsp; manual inputs below</div>',
                    unsafe_allow_html=True)
        mc, _ = st.columns([1,3])
        with mc:
            st.markdown('<div class="sec">Manual input</div>', unsafe_allow_html=True)
            pred     = st.selectbox("Fault",["healthy","inner","outer","ball"],
                                     format_func=lambda x:FL[x],key="rul_f")
            rul_conf = st.slider("Confidence",0.0,1.0,0.85,0.01,key="rul_c")
            rul_kurt = st.slider("Kurtosis",3.0,30.0,8.5,0.1,key="rul_k")
            rul_rms  = st.slider("RMS (g)",0.01,3.0,0.3,0.01,key="rul_r")
            rul_oh   = st.slider("Operating hrs",0,2000,0,10,key="rul_o")
        rul  = estimate_rul(pred,rul_conf,rul_kurt,rul_rms,rul_oh)
        feat = None

    D  = rul["degradation_index"]; sc = SC[rul["severity"]]
    st.markdown(f"""
    <div class="kpi-row">
      <div class="kpi" style="flex:2">
        <div class="kpi-v" style="color:{sc};font-size:2.1rem">{rul['rul_hours']:.0f}</div>
        <div class="kpi-l">Remaining hours</div>
      </div>
      <div class="kpi">
        <div class="kpi-v" style="color:{sc}">{D*100:.1f}%</div>
        <div class="kpi-l">Degradation</div>
      </div>
      <div class="kpi">
        <div class="kpi-v" style="color:{sc};font-size:0.95rem;padding-top:.3rem">{rul['severity'].upper()}</div>
        <div class="kpi-l">Severity</div>
      </div>
    </div>
    <div style="font-family:monospace;font-size:.68rem;color:{T['fg3']};padding:.4rem 0">
    {rul['recommended_action']}
    </div>""", unsafe_allow_html=True)

    fig5 = _fig(figsize=(8,3.5))
    ax5  = fig5.add_subplot(111)
    fig5.subplots_adjust(left=0.1,right=0.95,top=0.88,bottom=0.18)
    _sax(ax5,"Degradation D","Remaining life (h)",f"RUL CURVE  ·  {FL[pred].upper()}")
    base = {"healthy":8760,"inner":480,"outer":720,"ball":960}
    B    = base[pred]; dr = np.linspace(0,1,200)
    ax5.fill_between(dr,B*(1-dr),alpha=0.06,color=P["fg"])
    ax5.plot(dr,B*(1-dr),color=P["fg"],lw=1.3)
    ax5.axvline(D,color=sc,lw=0.9,linestyle="--",alpha=0.8)
    ax5.axhline(rul["rul_hours"],color=sc,lw=0.7,linestyle=":",alpha=0.6)
    ax5.scatter([D],[rul["rul_hours"]],c=sc,s=50,zorder=5)
    ax5.set_xlim([0,1]); ax5.set_ylim([0,B*1.05])
    st.pyplot(fig5,use_container_width=False); plt.close(fig5)

    st.markdown(f"""
    <div class="pf">
    D = 0.4·conf·(fault≠healthy) + 0.35·kurt_norm + 0.25·RMS_norm<br>
    Base MTBF: healthy=8760h &nbsp; inner=480h &nbsp; outer=720h &nbsp; ball=960h<br>
    Literature estimates. Not calibrated on IR failure records.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="band band-val">Validation mode &nbsp;·&nbsp; synthetic signals with known labels &nbsp;·&nbsp; not field use</div>',
                unsafe_allow_html=True)
    vl, vr = st.columns([1,3], gap="large")

    with vl:
        st.markdown('<div class="sec">Generate test signal</div>', unsafe_allow_html=True)
        v_fault = st.selectbox("Fault (ground truth)",["healthy","inner","outer","ball"],
                                format_func=lambda x:FL[x],key="v_f")
        v_dur   = st.slider("Duration (ms)",20,200,100,10,key="v_d")
        v_snr   = st.slider("SNR (dB)",5,30,15,1,key="v_s")
        v_seed  = st.number_input("Seed",0,9999,42,key="v_sd")
        if st.button("Generate + Analyse",key="v_run"):
            if not bundle:
                st.error("Model not loaded.")
            else:
                with st.spinner(""):
                    tv,xv = generate_signal(v_fault,rpm=rpm,fs=fs,
                                             duration=v_dur/1000.,
                                             snr_db=v_snr,seed=int(v_seed))
                    av = _analyse(xv,fs,rpm,bundle)
                st.session_state["v_res"] = {"t":tv,"x":xv,"ana":av,
                                              "truth":v_fault,"snr":v_snr}
        if "v_res" in st.session_state:
            if st.button("Clear",key="v_clr"):
                st.session_state.pop("v_res"); st.rerun()
        st.markdown(f"""
        <div class="note">
        SNR and fault are known here because this signal is synthetic.<br>
        In field use these are unknown — the sensor gives the signal,<br>
        Niyati returns the fault type.
        </div>""", unsafe_allow_html=True)

    with vr:
        if "v_res" not in st.session_state:
            st.markdown(
                f'<div style="color:{T["fg4"]};font-family:monospace;font-size:.78rem;'
                f'padding:4rem 0;text-align:center">Press Generate + Analyse</div>',
                unsafe_allow_html=True)
        else:
            VR = st.session_state["v_res"]; av = VR["ana"]
            truth = VR["truth"]; pv = av["result"]["fault_type"]
            cv = av["result"]["confidence"]; fv = av["feats"]
            correct = pv == truth; fkv = fv[12]

            st.markdown(f"""
            <div class="kpi-row">
              <div class="kpi"><div class="kpi-v {'ok' if correct else 'crit'}">{FL[pv].upper()}</div><div class="kpi-l">Predicted</div></div>
              <div class="kpi"><div class="kpi-v">{FL[truth].upper()}</div><div class="kpi-l">Ground truth</div></div>
              <div class="kpi"><div class="kpi-v {'ok' if correct else 'crit'}">{'CORRECT' if correct else 'MISMATCH'}</div><div class="kpi-l">Verdict</div></div>
              <div class="kpi"><div class="kpi-v">{cv*100:.1f}%</div><div class="kpi-l">Confidence</div></div>
            </div>""", unsafe_allow_html=True)

            tv2,xv2 = VR["t"],VR["x"]
            Nv  = len(xv2)
            psdv = np.abs(np.fft.rfft(xv2*np.hanning(Nv)))**2/Nv
            fv2  = np.fft.rfftfreq(Nv,1./fs)

            figv = _fig(figsize=(11,5))
            gsv  = figv.add_gridspec(1,2,wspace=0.38,
                                      left=0.07,right=0.97,top=0.88,bottom=0.15)
            ax1v = figv.add_subplot(gsv[0])
            _sax(ax1v,"Frequency (Hz)","PSD",
                 f"POWER SPECTRUM  ·  {FL[truth].upper()}  ·  SNR={VR['snr']}dB")
            ax1v.semilogy(fv2,psdv+1e-14,color=P["fg"],lw=0.6)
            for fn,fval in {k:v for k,v in FT.items() if k in FC}.items():
                ax1v.axvline(fval,color=FC[fn],lw=0.8,alpha=0.65,
                             linestyle="--",label=fn)
            ax1v.set_xlim([0,min(5000,fs//2)])
            ax1v.legend(fontsize=6,facecolor=P["bg"],edgecolor=P["ax"],
                        labelcolor=P["fg"],loc="upper right")

            ax2v = figv.add_subplot(gsv[1])
            _sax(ax2v,"Frequency (Hz)","|F(ω)|",
                 f"FORCING SPECTRUM  ·  ForcingKurt={fkv:.2f}")
            ax2v.plot(av["phys"]["freq"],av["phys"]["F_mag"],
                      color=P["hi"],lw=0.6,alpha=0.85)
            for fn,fval in {k:v for k,v in FT.items() if k in FC}.items():
                ax2v.axvline(fval,color=FC[fn],lw=0.7,alpha=0.35,linestyle="--")
            ax2v.set_xlim([0,min(5000,fs//2)])
            st.pyplot(figv,use_container_width=True); plt.close(figv)

            cloud = _ref_cloud(rpm,fs)
            figs  = _fig(figsize=(11,3.5))
            axs   = figs.add_subplot(111)
            figs.subplots_adjust(left=0.08,right=0.97,top=0.88,bottom=0.15)
            _sax(axs,"Forcing kurtosis","RMS (g)","PHYSICS SPACE  ·  CURRENT (+)")
            fc_map = {"healthy":P["grn"],"inner":P["red"],"outer":P["hi"],"ball":P["blu"]}
            for ft,(rp2,fp2) in cloud.items():
                axs.scatter(fp2,rp2,c=fc_map[ft],s=9,alpha=0.3,
                            edgecolors="none",label=FL[ft])
            axs.scatter([fv[12]],[fv[0]],c=P["acc"],s=110,zorder=10,
                        marker="+",linewidths=2,label="Current")
            axs.legend(fontsize=7,facecolor=P["bg"],edgecolor=P["ax"],labelcolor=P["fg"])
            st.pyplot(figs,use_container_width=True); plt.close(figs)