import streamlit as st
import numpy as np
import pandas as pd
import requests
import base64
import io
import os
import re
import html
from pathlib import Path
from urllib.parse import quote
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from streamlit_js_eval import get_geolocation
from google import genai
import folium
from streamlit_folium import st_folium
from streamlit_searchbox import st_searchbox

st.set_page_config(
    page_title="KISAAN-NOVA",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- STYLING (works in Light + Dark mode) ----------------
CSS = """
<style>
  /*BG*/
  /* ---------- Hide Streamlit top-right toolbar (GitHub, Share, Edit) ---------- */
  header[data-testid="stHeader"] {
    visibility: hidden !important;
    height: 0 !important;
  }
  div[data-testid="stToolbar"] {
    display: none !important;
  }

  :root {
    --g1: #16a34a; --g2: #15803d;
    --card-bg: rgba(128,128,128,0.07);
    --card-border: rgba(128,128,128,0.22);
    --card-shadow: 0 6px 22px rgba(0,0,0,0.10);
  }
  .block-container { padding-top: 1.6rem; padding-bottom: 5.5rem; max-width: 1180px; }

  /* ---------- Compact Language Picker (top-right corner) ---------- */
  .st-key-lang_corner {
    display: flex;
    justify-content: flex-end;
    margin-bottom: -10px;
  }
  .st-key-lang_corner div[data-testid="stSelectbox"] {
    width: 118px !important;
    max-width: 118px !important;
  }
  .st-key-lang_corner div[data-baseweb="select"] > div {
    min-height: 32px !important;
    padding: 0 8px !important;
    font-size: 0.80rem !important;
    border-radius: 999px !important;
    border: 1px solid var(--card-border) !important;
    background: var(--card-bg) !important;
  }

  /* ---------- Hero banner (KISAAN-NOVA) ---------- */
  .hero {
    background: linear-gradient(135deg, #072213 0%, #0d331d 60%, #061c10 100%);
    color: #ffffff;
    border-radius: 18px;
    padding: 24px 28px;
    margin-bottom: 14px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  }
  .hero h1 {
    font-family: 'Montserrat', 'Poppins', 'Arial Black', sans-serif;
    font-size: 3.1rem;
    font-weight: 900;
    line-height: 1.05;
    letter-spacing: 2px;
    margin: 0 0 10px 0;
    padding: 0;
    text-transform: uppercase;
  }
  .hero h1 .kn-k { color: #15803d; }
  .hero h1 .kn-n { color: #ff0000; }
  .hero h1 .kn-w { color: #ffffff; }
  .hero p {
    margin: 0;
    font-size: 1.05rem;
    font-weight: 400;
    line-height: 1.45;
    color: rgba(255, 255, 255, 0.92);
    max-width: 680px;
  }

  /* ---------- Step badges ---------- */
  .steps { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 12px 0; }
  .step {
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 13px 5px 6px;
    border-radius: 999px; border: 1px solid var(--card-border); background: var(--card-bg);
    font-size: 0.86rem; font-weight: 600;
  }
  .step b {
    display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px;
    border-radius: 50%; background: linear-gradient(135deg, #16a34a, #15803d); color: #fff; font-size: 0.75rem;
  }
  .step-sep { opacity: 0.45; font-size: 0.9rem; }

  /* ---------- Glass cards (st.container(border=True, key="card-...")) ---------- */
  div[class*="st-key-card-"] {
    border: 1px solid var(--card-border) !important;
    border-radius: 16px !important;
    background: var(--card-bg) !important;
    box-shadow: var(--card-shadow);
    -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
  }

  /* ---------- Stat tiles ---------- */
  .stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 6px 0 12px 0; }
  .stat {
    border: 1px solid rgba(22,163,74,0.25); border-radius: 12px; padding: 9px 13px;
    background: var(--card-bg);
  }
  .stat .s-label { font-size: 0.74rem; opacity: 0.72; margin-bottom: 2px; }
  .stat .s-value { font-size: 1.08rem; font-weight: 700; line-height: 1.25; word-break: break-word; }

  /* ---------- Crop cards ---------- */
  .crop-top { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; }
  .rank {
    display: inline-flex; align-items: center; justify-content: center; min-width: 34px; height: 28px;
    padding: 0 8px; border-radius: 8px; background: linear-gradient(135deg, #16a34a, #15803d);
    color: #fff; font-weight: 700; font-size: 0.85rem;
  }
  .crop-name { font-size: 1.15rem; font-weight: 700; margin-right: auto; }
  .pill {
    display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
    border: 1px solid; white-space: nowrap;
  }
  .pill-low  { color: #16a34a; background: rgba(22,163,74,0.14);  border-color: rgba(22,163,74,0.45); }
  .pill-med  { color: #d97706; background: rgba(245,158,11,0.16); border-color: rgba(217,119,6,0.50); }
  .pill-high { color: #dc2626; background: rgba(220,38,38,0.13);  border-color: rgba(220,38,38,0.45); }
  .crop-badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 8px 0; }
  .profit-badge {
    display: inline-block; padding: 5px 13px; border-radius: 10px; font-weight: 700; font-size: 0.95rem;
    color: #fff; background: linear-gradient(135deg, #16a34a, #15803d);
  }
  .profit-badge.neg { background: linear-gradient(135deg, #dc2626, #b91c1c); }
  .meta-chip {
    display: inline-block; padding: 5px 11px; border-radius: 10px; font-size: 0.84rem;
    border: 1px solid var(--card-border); background: var(--card-bg);
  }
  .match-label { display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 600; margin-bottom: 4px; }
  .match-track { height: 9px; border-radius: 999px; background: rgba(128,128,128,0.22); overflow: hidden; }
  .match-fill  { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #86efac, #16a34a); }

  /* ---------- Advisory cards ---------- */
  .tip-card {
    border-left: 4px solid #16a34a; background: rgba(22,163,74,0.08);
    padding: 12px 16px; border-radius: 10px; margin-bottom: 12px; line-height: 1.55;
  }
  .adv-card {
    border-left: 4px solid #2563eb; background: rgba(37,99,235,0.08);
    padding: 12px 16px; border-radius: 10px; margin-bottom: 12px; line-height: 1.55;
  }
  .wa-btn {
    display: inline-block; width: 100%; text-align: center; background-color: #25D366;
    color: #ffffff !important; font-weight: 600; padding: 10px 16px; border-radius: 10px;
    text-decoration: none !important; margin-top: 4px;
  }
  .wa-btn:hover { background-color: #1ebe5d; }

  /* ---------- About Us & Team Contact ---------- */
  .about-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 10px;
    margin: 10px 0 14px 0;
  }
  .team-card {
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 12px 14px;
    background: var(--card-bg);
    text-align: center;
    font-weight: 700;
    font-size: 0.98rem;
  }
  .wa-contact-wrap {
    display: flex;
    justify-content: center;
    margin-top: 6px;
  }
  .wa-contact-btn {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 10px 22px;
    border-radius: 999px;
    background: #25D366;
    color: #ffffff !important;
    font-size: 0.95rem;
    font-weight: 700;
    text-decoration: none !important;
    box-shadow: 0 6px 18px rgba(37, 211, 102, 0.30);
    transition: transform 0.15s ease, background 0.15s ease;
  }
  .wa-contact-btn:hover {
    background: #1ebe5d;
    transform: translateY(-1px);
  }

  /* ---------- Prominent action bar for primary buttons ---------- */
  div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"] {
    width: 100%; min-height: 3.1rem; font-size: 1.05rem; font-weight: 700; letter-spacing: 0.2px;
    border: none; border-radius: 14px; color: #fff;
    background: linear-gradient(135deg, #16a34a 0%, #15803d 100%);
    box-shadow: 0 8px 20px rgba(22,163,74,0.32);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }
  div.stButton > button[kind="primary"]:hover, div.stButton > button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-1px); box-shadow: 0 10px 24px rgba(22,163,74,0.42); color: #fff;
  }

  /* ---------- Tabs ---------- */
  button[data-baseweb="tab"] { font-weight: 600; padding: 8px 12px; }

  /* ---------- Floating AI bubble (lifted above Streamlit badge) ---------- */
  .st-key-ai_fab {
    position: fixed !important;
    bottom: 84px !important;
    right: 20px !important;
    z-index: 99999 !important;
    width: 58px !important;
    height: 58px !important;
  }
  .st-key-ai_fab div[data-testid="stPopover"] { position: static !important; }
  .st-key-ai_fab button {
    width: 58px !important; height: 58px !important; padding: 0 !important; border-radius: 50% !important;
    background: linear-gradient(135deg, #16a34a, #0d9488) !important; color: #ffffff !important;
    font-size: 26px !important; border: none !important;
    display: flex !important; align-items: center !important; justify-content: center !important;
    box-shadow: 0 8px 24px rgba(0,0,0,0.35) !important; transition: transform 0.18s ease !important;
  }
  .st-key-ai_fab button svg { display: none !important; }
  .st-key-ai_fab button:hover { transform: scale(1.08) !important; }

  /* Small chat panel that pops up above the bubble */
  div[data-testid="stPopoverBody"] {
    width: min(370px, 92vw) !important; max-width: 92vw !important; max-height: 72vh !important;
    overflow-y: auto !important; border-radius: 18px !important;
    box-shadow: 0 18px 50px rgba(0,0,0,0.35) !important;
  }

  /* ---------- Mobile polish ---------- */
  @media (max-width: 768px) {
    .block-container { padding-left: 0.8rem; padding-right: 0.8rem; padding-top: 1.4rem; padding-bottom: 5.5rem; }
    .hero { padding: 18px 16px; border-radius: 14px; }
    .hero h1 { font-size: 2.1rem; letter-spacing: 1px; }
    .hero p { font-size: 0.92rem; }
    .step { font-size: 0.8rem; padding: 4px 10px 4px 5px; }
    .stat-grid { grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .stat { padding: 8px 10px; }
    .stat .s-value { font-size: 0.98rem; }
    .crop-name { font-size: 1.02rem; }
    button[data-baseweb="tab"] { padding: 6px 9px; font-size: 0.85rem; }
    .st-key-ai_fab { bottom: 76px !important; right: 14px !important; width: 52px !important; height: 52px !important; }
    .st-key-ai_fab button { width: 52px !important; height: 52px !important; font-size: 24px !important; }
  }
</style>
"""


@st.cache_data(show_spinner=False)
def load_bg_base64(image_name="bg.png"):
    """Find the image next to this script (case-insensitive), shrink it, return (base64, mime)."""
    folders = [Path(__file__).resolve().parent, Path.cwd()]
    found = None
    for folder in folders:
        if folder.exists():
            for f in folder.iterdir():
                if f.is_file() and f.name.lower() == image_name.lower():
                    found = f
                    break
        if found:
            break
    if not found:
        return None, None
    try:
        from PIL import Image
        img = Image.open(found).convert("RGB")
        img.thumbnail((1600, 1600))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82, optimize=True)
        return base64.b64encode(buf.getvalue()).decode(), "jpeg"
    except Exception:
        raw = found.read_bytes()
        mime = "jpeg" if raw[:3] == b"\xff\xd8\xff" else "png"
        return base64.b64encode(raw).decode(), mime


def apply_styles(image_file="bg.png"):
    encoded, mime = load_bg_base64(image_file)
    bg_css = ""
    backdrop_html = ""
    if encoded:
        data_url = f"data:image/{mime};base64,{encoded}"
        backdrop_html = (
            f'<div id="kn-bg-layer" style="position:fixed;inset:0;z-index:0;pointer-events:none;'
            f'background:linear-gradient(rgba(10,14,18,0.42),rgba(10,14,18,0.66)),url(\'{data_url}\') center/cover no-repeat;"></div>'
        )
        bg_css = """
          html, body, .stApp, [data-testid="stAppViewContainer"],
          [data-testid="stMain"], [data-testid="stHeader"],
          [data-testid="stBottom"], .main {
            background: transparent !important;
          }
          [data-testid="stAppViewContainer"] {
            position: relative;
            z-index: 1;
          }
        """
    st.markdown(CSS.replace("/*BG*/", bg_css), unsafe_allow_html=True)
    if backdrop_html:
        st.markdown(backdrop_html, unsafe_allow_html=True)


apply_styles("bg.png")

# ---------------- UI HELPERS ----------------
def card(key):
    """Bordered container; gets a CSS class (st-key-card-*) on newer Streamlit versions."""
    try:
        return st.container(border=True, key=key)
    except TypeError:
        return st.container(border=True)

def md_bold(text):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)

def stat_grid(items):
    tiles = "".join(
        f'<div class="stat"><div class="s-label">{html.escape(str(label))}</div>'
        f'<div class="s-value">{html.escape(str(value))}</div></div>'
        for label, value in items
    )
    return f'<div class="stat-grid">{tiles}</div>'

def crop_card_html(rank, name, risk_level, net_profit, score, duration, match_label):
    pill_cls = {"Low": "pill-low", "Medium": "pill-med", "High": "pill-high"}.get(risk_level, "pill-med")
    profit_cls = "profit-badge neg" if net_profit < 0 else "profit-badge"
    sign = "-" if net_profit < 0 else ""
    score = max(0.0, min(100.0, float(score)))
    return (
        f'<div class="crop-top"><span class="rank">#{rank}</span>'
        f'<span class="crop-name">{html.escape(name)}</span>'
        f'<span class="pill {pill_cls}">{html.escape(risk_level)} risk</span></div>'
        f'<div class="crop-badges"><span class="{profit_cls}">{sign}₹{abs(net_profit):,.0f}</span>'
        f'<span class="meta-chip">⏱ {html.escape(duration)}</span></div>'
        f'<div class="match-label"><span>{html.escape(match_label)}</span><span>{score:.1f}%</span></div>'
        f'<div class="match-track"><div class="match-fill" style="width:{score:.1f}%"></div></div>'
    )

# ---------------- TRANSLATIONS ----------------
LANG_SHORT = {
    "English": "🌐 EN",
    "বাংলা (Bengali)": "🌐 বাংলা",
    "हिन्दी (Hindi)": "🌐 हिन्दी",
}

LANG_TEXT = {
    "English": {
        "title": "KISAAN-NOVA",
        "caption": "Ranked crops, live weather and profit estimates for any farm, with no soil lab report needed.",
        "sec1": "1. Your Farmland",
        "step1": "Location", "step2": "Area", "step3": "Soil",
        "loc_mode": "How do you want to set location?",
        "sec2": "2. Land Area",
        "area": "Area",
        "unit": "Unit",
        "sec3": "3. Soil Profile (Auto-Detected)",
        "region": "Fallback Regional Soil Zone",
        "ph_slider": "Soil pH (adjust if you have a lab/meter reading)",
        "analyze_btn": "🌾 Analyze My Farmland",
        "fine_tune": "Fine-tune coordinates",
        "match": "Match score",
        "details": "Details & profit calculator",
        "tab_crops": "🏆 Top Crops",
        "tab_weather": "🌦️ Weather & Spray",
        "tab_soil": "🧪 Soil & Fertilizer",
        "tab_export": "📥 Export",
        "outlook": "Farmland & Seasonal Outlook",
        "avg_temp": "Avg Temperature",
        "humidity": "Humidity",
        "est_rain": "Est. 4–5 Mo Rainfall",
        "land_area": "Land Area",
        "weather7": "7-Day Weather & Spraying Advisory",
        "soil_title": "Topsoil Profile (ISRIC SoilGrids, 0–5 cm)",
        "fert_title": "Fertilizer & Soil pH Adjustment Tips",
        "top6": "Top 6 Recommended Crops (Ranked by Suitability & Profit)",
        "invest": "Est. Investment",
        "rev": "Est. Market Revenue",
        "profit": "Est. Net Profit",
        "cycle": "Growth Cycle",
        "season": "Best Season",
        "water": "Water Need",
        "rotation": "Next-Season Rotation",
        "override": "Adjust Local Mandi Price & Yield",
        "why_good": "Why it's suitable:",
        "risks": "Actual risk factors:",
        "no_risk": "No major climate or soil mismatches detected for this crop.",
        "steps": "Step-by-Step Farming Guide:",
        "chart_title": "Profit vs. Cost Comparison (Top 6 Crops)",
        "compare_title": "Compare All Top Recommendations",
        "dl_title": "Download or Share Your Farm Plan",
        "dl_txt": "Download Full Report (.txt)",
        "dl_csv": "Download Comparison Table (.csv)",
        "wa_share": "Share Top 3 Plan on WhatsApp",
        "prompt": "👆 Set your **Location**, **Land Area**, and **Soil Profile** above, then click **Analyze My Farmland**.",
        "note": "Note: Market prices, yields, growth durations, and soil baselines are approximate estimates for decision support. Always check your local mandi (AGMARKNET) and local agricultural officer before final sowing.",
    },
    "বাংলা (Bengali)": {
        "title": "KISAAN-NOVA",
        "caption": "মাটি পরীক্ষার রিপোর্ট ছাড়াই আপনার অবস্থান ও জমির পরিমাণ দিয়ে সেরা ফসল, ৭ দিনের আবহাওয়া সতর্কতা, স্থানীয় মান্ডি দামে লাভের হিসাব ও সার পরামর্শ পান।",
        "sec1": "১. আপনার জমি",
        "step1": "অবস্থান", "step2": "জমি", "step3": "মাটি",
        "loc_mode": "কিভাবে অবস্থান নির্বাচন করবেন?",
        "sec2": "২. জমির পরিমাণ",
        "area": "পরিমাণ",
        "unit": "একক",
        "sec3": "৩. মাটির ধরন (স্বয়ংক্রিয়)",
        "region": "আঞ্চলিক মাটির জোন (ব্যাকআপ)",
        "ph_slider": "মাটির pH (রিপোর্ট থাকলে পরিবর্তন করুন)",
        "analyze_btn": "🌾 আমার জমি বিশ্লেষণ করুন",
        "fine_tune": "স্থানাঙ্ক ঠিক করুন",
        "match": "মিল",
        "details": "বিস্তারিত ও লাভের হিসাব",
        "tab_crops": "🏆 সেরা ফসল",
        "tab_weather": "🌦️ আবহাওয়া ও স্প্রে",
        "tab_soil": "🧪 মাটি ও সার",
        "tab_export": "📥 এক্সপোর্ট",
        "outlook": "জমি ও মৌসুমি আবহাওয়া",
        "avg_temp": "গড় তাপমাত্রা",
        "humidity": "আর্দ্রতা",
        "est_rain": "আনুমানিক বৃষ্টিপাত (৪–৫ মাস)",
        "land_area": "জমির পরিমাণ",
        "weather7": "৭ দিনের আবহাওয়া ও স্প্রে পরামর্শ",
        "soil_title": "মাটির উপরিভাগের তথ্য (SoilGrids, ০–৫ সেমি)",
        "fert_title": "সার ও মাটির pH সমন্বয় পরামর্শ",
        "top6": "শীর্ষ ৬টি প্রস্তাবিত ফসল (লাভ ও উপযোগিতা অনুযায়ী)",
        "invest": "আনুমানিক খরচ",
        "rev": "আনুমানিক আয়",
        "profit": "আনুমানিক নিট লাভ",
        "cycle": "ফলন সময়কাল",
        "season": "উপযুক্ত মৌসুম",
        "water": "পানির চাহিদা",
        "rotation": "পরবর্তী মৌসুমে ফসল আবর্তন",
        "override": "স্থানীয় মান্ডি দাম ও ফলন পরিবর্তন করুন",
        "why_good": "কেন এটি উপযুক্ত:",
        "risks": "সম্ভাব্য ঝুঁকি:",
        "no_risk": "এই ফসলের জন্য বড় কোনো আবহাওয়া বা মাটির সমস্যা পাওয়া যায়নি।",
        "steps": "ধাপে ধাপে চাষ পদ্ধতি:",
        "chart_title": "খরচ বনাম লাভের তুলনা (শীর্ষ ৬টি ফসল)",
        "compare_title": "সব প্রস্তাবিত ফসলের তুলনা",
        "dl_title": "আপনার চাষের রিপোর্ট ডাউনলোড বা শেয়ার করুন",
        "dl_txt": "পূর্ণাঙ্গ রিপোর্ট ডাউনলোড (.txt)",
        "dl_csv": "তুলনামূলক টেবিল ডাউনলোড (.csv)",
        "wa_share": "WhatsApp-এ শেয়ার করুন",
        "prompt": "👆 উপরে **অবস্থান**, **জমির পরিমাণ** এবং **মাটির তথ্য** দিয়ে **আমার জমি বিশ্লেষণ করুন** বাটনে ক্লিক করুন।",
        "note": "দ্রষ্টব্য: বাজারদর, ফলন ও মাটির তথ্য আনুমানিক। চূড়ান্ত চাষের আগে স্থানীয় কৃষি অফিসার ও মান্ডির (AGMARKNET) দাম যাচাই করুন।",
    },
    "हिन्दी (Hindi)": {
        "title": "KISAAN-NOVA",
        "caption": "बिना मिट्टी जांच रिपोर्ट के अपनी लोकेशन और जमीन के आधार पर बेहतरीन फसल, 7-दिन का स्प्रे अलर्ट, स्थानीय मंडी भाव से मुनाफा और खाद की सलाह पाएं।",
        "sec1": "1. आपका खेत",
        "step1": "लोकेशन", "step2": "क्षेत्रफल", "step3": "मिट्टी",
        "loc_mode": "लोकेशन कैसे चुनें?",
        "sec2": "2. जमीन का क्षेत्रफल",
        "area": "क्षेत्रफल",
        "unit": "इकाई",
        "sec3": "3. मिट्टी प्रोफ़ाइल (ऑटो-डिटेक्टेड)",
        "region": "क्षेत्रीय मिट्टी ज़ोन (बैकअप)",
        "ph_slider": "मिट्टी का pH (जांच रिपोर्ट हो तो बदलें)",
        "analyze_btn": "🌾 मेरे खेत का विश्लेषण करें",
        "fine_tune": "निर्देशांक ठीक करें",
        "match": "मेल स्कोर",
        "details": "विवरण और लाभ कैलकुलेटर",
        "tab_crops": "🏆 शीर्ष फसलें",
        "tab_weather": "🌦️ मौसम और स्प्रे",
        "tab_soil": "🧪 मिट्टी और खाद",
        "tab_export": "📥 एक्सपोर्ट",
        "outlook": "खेत और मौसमी अनुमान",
        "avg_temp": "औसत तापमान",
        "humidity": "नमी (Humidity)",
        "est_rain": "अनुमानित बारिश (4–5 माह)",
        "land_area": "जमीन का क्षेत्रफल",
        "weather7": "7-दिन का मौसम और स्प्रे सलाह",
        "soil_title": "ऊपरी मिट्टी प्रोफ़ाइल (SoilGrids, 0–5 सेमी)",
        "fert_title": "उर्वरक और मिट्टी pH सुधार सलाह",
        "top6": "शीर्ष 6 अनुशंसित फसलें (उपयुक्तता और लाभ के क्रम में)",
        "invest": "अनुमानित लागत",
        "rev": "अनुमानित आय",
        "profit": "अनुमानित शुद्ध लाभ",
        "cycle": "फसल अवधि",
        "season": "उपयुक्त मौसम",
        "water": "पानी की जरूरत",
        "rotation": "अगले मौसम में फसल चक्र",
        "override": "स्थानीय मंडी भाव और उपज बदलें",
        "why_good": "यह क्यों उपयुक्त है:",
        "risks": "संभावित जोखिम:",
        "no_risk": "इस फसल के लिए कोई बड़ा मौसम या मिट्टी जोखिम नहीं मिला।",
        "steps": "चरण-दर-चरण खेती गाइड:",
        "chart_title": "लागत बनाम लाभ तुलना (शीर्ष 6 फसलें)",
        "compare_title": "सभी शीर्ष फसलों की तुलना",
        "dl_title": "अपनी खेती रिपोर्ट डाउनलोड या शेयर करें",
        "dl_txt": "पूरी रिपोर्ट डाउनलोड करें (.txt)",
        "dl_csv": "तुलना तालिका डाउनलोड करें (.csv)",
        "wa_share": "WhatsApp पर शेयर करें",
        "prompt": "👆 ऊपर **लोकेशन**, **जमीन का क्षेत्रफल**, और **मिट्टी प्रोफ़ाइल** सेट करें, फिर **मेरे खेत का विश्लेषण करें** पर क्लिक करें।",
        "note": "नोट: मंडी भाव, उपज और मिट्टी का डेटा अनुमानित हैं। बुवाई से पहले स्थानीय मंडी (AGMARKNET) और कृषि अधिकारी से सलाह अवश्य लें।",
    },
}

CROP_NAMES = {
    "rice": {"বাংলা (Bengali)": "ধান", "हिन्दी (Hindi)": "धान (चावल)"},
    "maize": {"বাংলা (Bengali)": "ভুট্টা", "हिन्दी (Hindi)": "मक्का"},
    "chickpea": {"বাংলা (Bengali)": "ছোলা", "हिन्दी (Hindi)": "चना"},
    "kidneybeans": {"বাংলা (Bengali)": "রাজমা", "हिन्दी (Hindi)": "राजमा"},
    "pigeonpeas": {"বাংলা (Bengali)": "অড়হর ডাল", "हिन्दी (Hindi)": "अरहर (तुअर)"},
    "mothbeans": {"বাংলা (Bengali)": "মঠ ডাল", "हिन्दी (Hindi)": "मोठ"},
    "mungbean": {"বাংলা (Bengali)": "মুগ ডাল", "हिन्दी (Hindi)": "मूंग"},
    "blackgram": {"বাংলা (Bengali)": "মাষকলাই", "हिन्दी (Hindi)": "उड़द"},
    "lentil": {"বাংলা (Bengali)": "মসুর ডাল", "हिन्दी (Hindi)": "मसूर"},
    "pomegranate": {"বাংলা (Bengali)": "ডালিম", "हिन्दी (Hindi)": "अनार"},
    "banana": {"বাংলা (Bengali)": "কলা", "हिन्दी (Hindi)": "केला"},
    "mango": {"বাংলা (Bengali)": "আম", "हिन्दी (Hindi)": "आम"},
    "grapes": {"বাংলা (Bengali)": "আঙুর", "हिन्दी (Hindi)": "अंगूर"},
    "watermelon": {"বাংলা (Bengali)": "তরমুজ", "हिन्दी (Hindi)": "तरबूज"},
    "muskmelon": {"বাংলা (Bengali)": "ফুটি/খরবুজ", "हिन्दी (Hindi)": "खरबूजा"},
    "apple": {"বাংলা (Bengali)": "আপেল", "हिन्दी (Hindi)": "सेब"},
    "orange": {"বাংলা (Bengali)": "কমলা", "हिन्दी (Hindi)": "संतरा"},
    "papaya": {"বাংলা (Bengali)": "পেঁপে", "हिन्दी (Hindi)": "पपीता"},
    "coconut": {"বাংলা (Bengali)": "নারিকেল", "हिन्दी (Hindi)": "नारियल"},
    "cotton": {"বাংলা (Bengali)": "তুলা", "हिन्दी (Hindi)": "कपास"},
    "jute": {"বাংলা (Bengali)": "পাট", "हिन्दी (Hindi)": "जूট (पटसन)"},
    "coffee": {"বাংলা (Bengali)": "কফি", "हिन्दी (Hindi)": "कॉफ़ी"},
}

def crop_display_name(crop, lang):
    if lang == "English":
        return crop.title()
    local = CROP_NAMES.get(crop, {}).get(lang)
    return f"{local} ({crop.title()})" if local else crop.title()

@st.cache_resource
def load_artifacts():
    df = pd.read_csv("archive (1).zip")
    X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
    y = df["label"]
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)
    profiles = df.groupby("label")[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]].mean().to_dict(orient="index")
    return model, profiles

model, crop_profiles = load_artifacts()

REGIONAL_SOIL = {
    "East India (Alluvial / Deltaic - WB, Bihar, Odisha, Assam)": {"N": 80, "P": 45, "K": 45, "ph": 6.2},
    "North India (Indo-Gangetic Plains - UP, Punjab, Haryana)": {"N": 90, "P": 50, "K": 50, "ph": 7.2},
    "West India (Black / Arid - Maharashtra, Gujarat, Rajasthan)": {"N": 60, "P": 40, "K": 55, "ph": 7.5},
    "South India (Red / Laterite - TN, Karnataka, AP, Telangana, Kerala)": {"N": 70, "P": 42, "K": 48, "ph": 6.4},
    "Central India (Mixed Black & Red - MP, Chhattisgarh)": {"N": 68, "P": 44, "K": 42, "ph": 6.8},
}

CROP_ECONOMICS = {
    "rice": {"cost": 18000, "yield": 22, "price": 2300},
    "maize": {"cost": 13000, "yield": 20, "price": 2100},
    "chickpea": {"cost": 11000, "yield": 8, "price": 5400},
    "kidneybeans": {"cost": 14000, "yield": 9, "price": 7500},
    "pigeonpeas": {"cost": 12000, "yield": 7, "price": 7000},
    "mothbeans": {"cost": 9000, "yield": 6, "price": 6800},
    "mungbean": {"cost": 10000, "yield": 6, "price": 8200},
    "blackgram": {"cost": 10500, "yield": 6, "price": 7600},
    "lentil": {"cost": 10500, "yield": 7, "price": 6400},
    "pomegranate": {"cost": 45000, "yield": 45, "price": 6000},
    "banana": {"cost": 40000, "yield": 150, "price": 1200},
    "mango": {"cost": 30000, "yield": 35, "price": 3500},
    "grapes": {"cost": 55000, "yield": 60, "price": 4500},
    "watermelon": {"cost": 22000, "yield": 80, "price": 900},
    "muskmelon": {"cost": 20000, "yield": 60, "price": 1300},
    "apple": {"cost": 50000, "yield": 40, "price": 6500},
    "orange": {"cost": 32000, "yield": 45, "price": 3200},
    "papaya": {"cost": 28000, "yield": 110, "price": 1100},
    "coconut": {"cost": 26000, "yield": 50, "price": 2500},
    "cotton": {"cost": 22000, "yield": 10, "price": 6800},
    "jute": {"cost": 16000, "yield": 12, "price": 5200},
    "coffee": {"cost": 38000, "yield": 6, "price": 18000},
}

CROP_WATER_ROTATION = {
    "rice": {"water": "High (standing water / every 3–5 days)", "rotation": "Follow with Lentil, Chickpea, or Mungbean to restore soil nitrogen."},
    "maize": {"water": "Medium (every 8–12 days if dry)", "rotation": "Rotate with Chickpea, Lentil, or Blackgram next season."},
    "chickpea": {"water": "Low (1–2 light irrigations total)", "rotation": "Great after Rice or Maize; naturally fixes nitrogen."},
    "kidneybeans": {"water": "Medium (light, every 7–10 days)", "rotation": "Rotate with Maize or leafy vegetables next cycle."},
    "pigeonpeas": {"water": "Low–Medium (mostly rainfed)", "rotation": "Intercrop with Mungbean/Blackgram; rotate with Cereals."},
    "mothbeans": {"water": "Low (drought-tolerant, rainfed)", "rotation": "Follow with Rabi cereals or oilseeds."},
    "mungbean": {"water": "Low (2–3 light irrigations)", "rotation": "Ideal catch crop between Rice and Wheat/Mustard."},
    "blackgram": {"water": "Low (mostly rainfed)", "rotation": "Rotate with Maize, Rice, or Rabi pulses."},
    "lentil": {"water": "Low (1–2 light irrigations)", "rotation": "Follow Rice to boost soil nitrogen for the next Kharif."},
    "pomegranate": {"water": "Medium (drip every 3–5 days)", "rotation": "Perennial; intercrop short pulses during early years."},
    "banana": {"water": "High (consistent moist soil / drip)", "rotation": "After 2–3 cycles, rotate with Pulses or Rice to break pest cycles."},
    "mango": {"water": "Low–Medium (seasonal basin/drip)", "rotation": "Perennial; intercrop Mungbean or vegetables in young orchards."},
    "grapes": {"water": "Medium (controlled drip irrigation)", "rotation": "Perennial; grow green manure cover crops between rows."},
    "watermelon": {"water": "Medium (every 5–7 days; reduce near harvest)", "rotation": "Follow with Rice, Maize, or Pulses after summer harvest."},
    "muskmelon": {"water": "Medium (every 5–7 days; avoid wetting leaves)", "rotation": "Rotate with non-cucurbit crops (Cereals or Pulses)."},
    "apple": {"water": "Low–Medium (mulched basins)", "rotation": "Perennial; maintain legume cover crop in orchard floor."},
    "orange": {"water": "Medium (every 7–12 days in dry spells)", "rotation": "Perennial; intercrop short legumes while trees are young."},
    "papaya": {"water": "Medium (frequent light drip, no waterlogging)", "rotation": "After 2–3 years, rotate with Pulses or Cereals."},
    "coconut": {"water": "Medium (steady basin moisture)", "rotation": "Perennial; intercrop Banana, Pepper, or Cocoa."},
    "cotton": {"water": "Medium (critical at flowering & boll stage)", "rotation": "Rotate with Pulses (Pigeonpea/Chickpea) to manage pests."},
    "jute": {"water": "Medium–High (moist soil during growth)", "rotation": "Follow with Rice or Rabi vegetables/Lentil."},
    "coffee": {"water": "Medium (blossom/backing showers or sprinkler)", "rotation": "Perennial; grow under shade with Black Pepper."},
}

CROP_GUIDE = {
    "rice": {
        "duration": "110–140 days",
        "season": "Kharif (Jun–Jul) / Boro (Nov–Dec)",
        "steps": [
            "Puddle the field thoroughly and level it for uniform water depth.",
            "Transplant 20–25 day old seedlings at 20×15 cm spacing.",
            "Keep 2–5 cm standing water during active vegetative growth; drain 10–14 days before harvest.",
            "Apply nitrogen in 3 split doses (basal, active tillering, panicle initiation).",
            "Harvest when ~80–85% of grains turn golden yellow.",
        ],
    },
    "maize": {
        "duration": "90–115 days",
        "season": "Kharif (Jun–Jul) / Rabi (Oct–Nov)",
        "steps": [
            "Plough deep and incorporate well-rotted FYM before sowing.",
            "Sow seeds on ridges at 60×20 cm spacing for good drainage.",
            "Irrigate at critical stages: knee-high, tasseling, and grain filling.",
            "Earth up rows around 30 days after sowing to prevent lodging.",
            "Harvest when husks dry and kernels reach hard-dough stage.",
        ],
    },
    "chickpea": {
        "duration": "95–120 days",
        "season": "Rabi (Oct–Nov)",
        "steps": [
            "Prepare a cloddy yet firm seedbed; avoid waterlogged soils.",
            "Treat seeds with Rhizobium + Trichoderma before sowing at 30×10 cm spacing.",
            "Usually needs 1–2 light irrigations (branching and pod filling).",
            "Monitor closely for pod borer during flowering and podding.",
            "Harvest when leaves turn yellow and pods rattle dry.",
        ],
    },
    "kidneybeans": {
        "duration": "90–110 days",
        "season": "Rabi / Cool Hills",
        "steps": [
            "Ensure well-drained loamy soil; add compost during land prep.",
            "Sow seeds 4–5 cm deep at 45×15 cm spacing.",
            "Give light, regular irrigation—avoid standing water near stems.",
            "Stake climbing varieties and keep rows weed-free for the first 40 days.",
            "Harvest dry pods before they shatter in the field.",
        ],
    },
    "pigeonpeas": {
        "duration": "150–180 days",
        "season": "Kharif (Jun–Jul)",
        "steps": [
            "Deep plough once before monsoon and form raised beds or ridges.",
            "Sow at 60–90 cm row spacing; ideal for intercropping with short pulses.",
            "Provide drainage during heavy rains; irrigate at flowering if dry.",
            "Watch for wilt and pod borer during pod development.",
            "Harvest when ~75–80% of pods turn brown and dry.",
        ],
    },
    "mothbeans": {
        "duration": "70–90 days",
        "season": "Kharif (Jun–Jul)",
        "steps": [
            "Prepare light sandy or loamy soil with minimal tillage.",
            "Sow at 30–45 cm row spacing with the onset of monsoon.",
            "Very drought-tolerant; usually rainfed—avoid over-irrigation.",
            "Do one hand weeding 25 days after sowing.",
            "Harvest when pods turn brown and crisp.",
        ],
    },
    "mungbean": {
        "duration": "60–75 days",
        "season": "Summer (Mar–Apr) / Kharif (Jun–Jul)",
        "steps": [
            "Use fine tilth soil and treat seeds with Rhizobium culture.",
            "Sow at 30×10 cm spacing; keep soil moist for even germination.",
            "Apply 2–3 light irrigations for summer crop (flowering & pod filling).",
            "Control sucking pests early to prevent yellow mosaic virus.",
            "Pick mature black pods in 2–3 rounds to avoid shattering.",
        ],
    },
    "blackgram": {
        "duration": "70–90 days",
        "season": "Kharif / Summer",
        "steps": [
            "Ensure good surface drainage; plough twice and level.",
            "Sow treated seeds at 30×10 cm spacing.",
            "Weed within 20–25 days; avoid waterlogging at any stage.",
            "Give protective irrigation at flowering if rainfall pauses.",
            "Harvest when ~80% of pods turn black.",
        ],
    },
    "lentil": {
        "duration": "110–130 days",
        "season": "Rabi (Oct–Nov)",
        "steps": [
            "Conserve residual soil moisture with shallow ploughing and planking.",
            "Sow at 25–30 cm row spacing in cool weather.",
            "Apply 1–2 light irrigations (pre-flowering and pod development).",
            "Keep weeds under control during the first 45 days.",
            "Harvest early in the morning when pods turn golden-brown.",
        ],
    },
    "pomegranate": {
        "duration": "150–180 days (per fruiting cycle; perennial)",
        "season": "Year-round (Ambe/Mrig/Hasta Bahar)",
        "steps": [
            "Dig 60×60×60 cm pits and fill with topsoil + well-rotted FYM.",
            "Use drip irrigation to maintain steady moisture without wetting trunks.",
            "Prune water shoots regularly and thin excess fruits for better size.",
            "Apply balanced NPK and micronutrients (Boron, Zinc) via fertigation.",
            "Harvest when fruits develop deep color and give a metallic sound when tapped.",
        ],
    },
    "banana": {
        "duration": "11–13 months",
        "season": "Year-round (best: Jun–Jul / Feb–Mar)",
        "steps": [
            "Select disease-free tissue-culture suckers and plant in 45×45×45 cm pits.",
            "Keep soil consistently moist with drip irrigation; ensure fast drainage.",
            "Remove unwanted side suckers (desuckering) to focus energy on the main bunch.",
            "Prop heavy bunches with bamboo poles to prevent wind damage.",
            "Harvest when fingers fill out, lose sharp angles, and turn light green.",
        ],
    },
    "mango": {
        "duration": "100–120 days (fruit set to harvest; perennial)",
        "season": "Summer harvest (Apr–Jul)",
        "steps": [
            "Plant grafted saplings at 8×8 m or 10×10 m spacing in sunny, well-drained soil.",
            "Apply organic manure and NPK after harvest each year.",
            "Restrict irrigation during flower induction; resume lightly after fruit set.",
            "Protect blossoms from powdery mildew and hoppers.",
            "Harvest when fruits show shoulders rising above the stalk and slight color change.",
        ],
    },
    "grapes": {
        "duration": "120–140 days (pruning to harvest; perennial)",
        "season": "Rabi / Dry Winter-Spring",
        "steps": [
            "Install trellis/bower support in well-drained sandy loam soil.",
            "Follow timed pruning (foundation & fruit pruning) to regulate yield.",
            "Use drip irrigation and withhold water briefly before harvest for sweetness.",
            "Monitor closely for downy and powdery mildew during humid spells.",
            "Harvest whole bunches when berries reach desired Brix (sweetness).",
        ],
    },
    "watermelon": {
        "duration": "80–100 days",
        "season": "Summer (Jan–Mar)",
        "steps": [
            "Prepare raised beds or furrows with rich organic compost.",
            "Sow seeds on bed edges at 2–2.5 m row spacing; mulch to retain moisture.",
            "Irrigate regularly during vine growth and fruiting; reduce near maturity.",
            "Encourage bee pollination during morning hours for better fruit set.",
            "Harvest when the tendril near the fruit dries and the underside turns creamy yellow.",
        ],
    },
    "muskmelon": {
        "duration": "75–95 days",
        "season": "Summer (Feb–Mar)",
        "steps": [
            "Use sandy loam soil with good drainage and basal FYM.",
            "Sow seeds on raised beds; avoid overhead watering on leaves.",
            "Keep vines healthy and reduce irrigation 7–10 days before harvest for higher sweetness.",
            "Watch for fruit flies and powdery mildew.",
            "Harvest at 'full-slip' stage when the fruit separates easily from the stem.",
        ],
    },
    "apple": {
        "duration": "150–180 days (bloom to harvest; perennial)",
        "season": "Temperate Hills (harvest Aug–Oct)",
        "steps": [
            "Ensure adequate winter chilling hours and well-drained hillside soil.",
            "Train and prune trees annually to allow sunlight inside the canopy.",
            "Mulch basins to conserve moisture and suppress weeds.",
            "Manage scab and mites with timely preventative sprays.",
            "Harvest when seeds turn brown and skin develops varietal color.",
        ],
    },
    "orange": {
        "duration": "240–270 days (per fruiting cycle; perennial)",
        "season": "Winter / Spring harvest",
        "steps": [
            "Plant budded grafts in well-drained, slightly acidic to neutral soil.",
            "Keep tree basins weed-free and avoid waterlogging around the trunk.",
            "Supply micronutrients (Zinc, Magnesium, Iron) along with balanced NPK.",
            "Prune dead twigs after harvest and control citrus leaf miner.",
            "Harvest when fruit skin turns uniformly bright and juice sweetness peaks.",
        ],
    },
    "papaya": {
        "duration": "9–11 months (planting to first harvest)",
        "season": "Year-round (avoid peak frost/flood)",
        "steps": [
            "Plant healthy seedlings on raised beds—papaya is highly sensitive to waterlogging.",
            "Maintain 2×2 m spacing and apply balanced NPK in frequent light doses.",
            "Irrigate via drip or ring basin without touching the main stem.",
            "Watch for papaya ring spot virus and control aphid vectors early.",
            "Harvest when streaks of yellow appear on the green skin.",
        ],
    },
    "coconut": {
        "duration": "11–12 months (per bunch; perennial)",
        "season": "Year-round",
        "steps": [
            "Plant quality seedlings in 1×1×1 m pits filled with compost and sand.",
            "Maintain palm basins with organic mulch and steady moisture.",
            "Apply NPK and salt/boron supplements twice a year.",
            "Monitor crowns regularly for rhinoceros beetle and red palm weevil.",
            "Harvest mature nuts (11–12 months old) for copra or tender nuts at ~7 months.",
        ],
    },
    "cotton": {
        "duration": "150–180 days",
        "season": "Kharif (May–Jun)",
        "steps": [
            "Deep plough in summer to expose pupae and add basal FYM.",
            "Sow on ridges at 90×60 cm (or hybrid-recommended) spacing.",
            "Avoid waterlogging; irrigate at squaring, flowering, and boll development.",
            "Monitor closely for bollworms and whitefly using pheromone traps.",
            "Pick clean, dry open bolls in 3–4 rounds.",
        ],
    },
    "jute": {
        "duration": "100–120 days",
        "season": "Pre-Kharif (Mar–May)",
        "steps": [
            "Prepare fine, moist seedbed; sow in lines at 25–30 cm spacing.",
            "Thin crowded plants around 20–25 days after sowing for uniform fiber.",
            "Provide light irrigation if early summer rains are delayed.",
            "Harvest at the small-pod stage for best fiber quality and strength.",
            "Ret bundles in clean, slow-moving water for 12–20 days, then strip and dry.",
        ],
    },
    "coffee": {
        "duration": "240–270 days (berry maturation; perennial)",
        "season": "Hill Plantations (harvest Nov–Feb)",
        "steps": [
            "Grow under partial shade trees on well-drained hill slopes.",
            "Maintain soil pH around 6.0–6.5 with lime/compost as needed.",
            "Prune bushes after harvest to encourage fresh bearing wood.",
            "Ensure timely blossom and backing showers (or sprinkler irrigation).",
            "Pick only fully ripe red cherries for highest grade.",
        ],
    },
}

# ---------------- LOCATION / SOIL / WEATHER HELPERS ----------------
def geocode_city(city_name):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    res = requests.get(url, params={"name": city_name, "count": 1, "language": "en", "format": "json"}, timeout=8)
    res.raise_for_status()
    data = res.json()
    if data.get("results"):
        r = data["results"][0]
        return r["latitude"], r["longitude"], f"{r.get('name')}, {r.get('admin1', '')}, {r.get('country', '')}"
    return None, None, None

def search_places_photon(searchterm: str):
    q = (searchterm or "").strip()
    if len(q) < 3:
        return []

    g_key = st.secrets.get("GOOGLE_MAPS_API_KEY") if "GOOGLE_MAPS_API_KEY" in st.secrets else None
    results = []

    if g_key:
        try:
            ac_res = requests.post(
                "https://places.googleapis.com/v1/places:autocomplete",
                headers={"Content-Type": "application/json", "X-Goog-Api-Key": g_key},
                json={
                    "input": q,
                    "includedRegionCodes": ["in"],
                    "locationBias": {"circle": {"center": {"latitude": 22.44, "longitude": 88.43}, "radius": 50000.0}},
                },
                timeout=5,
            )
            ac_res.raise_for_status()
            for s in ac_res.json().get("suggestions", [])[:6]:
                pred = s.get("placePrediction")
                if not pred:
                    continue
                place_id = pred.get("placeId")
                text = pred.get("text", {}).get("text", q)
                det_res = requests.get(
                    f"https://places.googleapis.com/v1/places/{place_id}",
                    headers={"X-Goog-Api-Key": g_key, "X-Goog-FieldMask": "location,displayName"},
                    timeout=5,
                )
                det_res.raise_for_status()
                det = det_res.json()
                loc = det.get("location", {})
                if "latitude" in loc and "longitude" in loc:
                    title = det.get("displayName", {}).get("text", text.split(",")[0])
                    results.append((text, (float(loc["latitude"]), float(loc["longitude"]), title)))
        except Exception:
            pass

    if results:
        return results

    headers = {"User-Agent": "KisaanNova/1.0 (https://ariyan-crop-advisor.streamlit.app)"}
    try:
        res = requests.get(
            "https://photon.komoot.io/api/",
            params={"q": q, "limit": 6, "lang": "en", "lat": 22.44, "lon": 88.43},
            headers=headers,
            timeout=5,
        )
        res.raise_for_status()
        for f in res.json().get("features", []):
            p = f.get("properties", {})
            coords = f["geometry"]["coordinates"]
            title = p.get("name") or p.get("city") or p.get("county") or "Location"
            sub = ", ".join([x for x in [p.get("district"), p.get("county"), p.get("state")] if x])
            label = f"{title} — {sub}" if sub else title
            results.append((label, (float(coords[1]), float(coords[0]), title)))
    except Exception:
        pass

    if not results:
        try:
            res = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": f"{q}, India", "format": "json", "limit": 6, "addressdetails": 1},
                headers=headers,
                timeout=6,
            )
            res.raise_for_status()
            for item in res.json():
                disp = item.get("display_name", q)
                short = ", ".join(disp.split(",")[:4])
                results.append((short, (float(item["lat"]), float(item["lon"]), short.split(",")[0])))
        except Exception:
            pass

    if not results:
        try:
            res = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": q, "count": 6, "language": "en", "format": "json"},
                timeout=5,
            )
            res.raise_for_status()
            for r in res.json().get("results", []):
                sub = ", ".join([x for x in [r.get("admin2"), r.get("admin1"), r.get("country")] if x])
                label = f"{r.get('name')} — {sub}" if sub else r.get("name")
                results.append((label, (float(r["latitude"]), float(r["longitude"]), r.get("name"))))
        except Exception:
            pass

    return results

@st.cache_data(ttl=86400)
def _fetch_reverse_geocode(lat, lon):
    try:
        url = "https://api.bigdatacloud.net/data/reverse-geocode-client"
        params = {"latitude": lat, "longitude": lon, "localityLanguage": "en"}
        res = requests.get(url, params=params, headers={"User-Agent": "KisaanNova/1.0"}, timeout=6)
        res.raise_for_status()
        data = res.json()
        locality = data.get("locality") or data.get("city") or ""
        subdivision = data.get("principalSubdivision") or ""
        district = ""
        for item in data.get("localityInfo", {}).get("administrative", []):
            if item.get("adminLevel") == 5 or "district" in item.get("description", "").lower():
                district = item.get("name", "")
                break
        parts = list(dict.fromkeys([p for p in [locality, district, subdivision] if p]))
        if parts:
            return ", ".join(parts)
    except Exception:
        pass

    url = "https://nominatim.openstreetmap.org/reverse"
    params = {"lat": lat, "lon": lon, "format": "json", "zoom": 18, "addressdetails": 1}
    res = requests.get(url, params=params, headers={"User-Agent": "KisaanNova/1.0"}, timeout=8)
    res.raise_for_status()
    addr = res.json().get("address", {})
    place = (
        addr.get("locality") or addr.get("quarter") or addr.get("neighbourhood")
        or addr.get("suburb") or addr.get("hamlet") or addr.get("village")
        or addr.get("town") or addr.get("city") or addr.get("county")
    )
    district = addr.get("state_district") or ""
    state = addr.get("state", "")
    parts = list(dict.fromkeys([p for p in [place, district, state] if p]))
    if parts:
        return ", ".join(parts)
    raise ValueError("No locality found")

def reverse_geocode(lat, lon):
    try:
        return _fetch_reverse_geocode(round(lat, 4), round(lon, 4))
    except Exception:
        return f"GPS ({lat:.4f}, {lon:.4f})"

def classify_soil_texture(clay, sand, silt):
    if clay >= 40:
        return "Clayey (Heavy)"
    if sand >= 70:
        return "Sandy (Light)"
    if clay >= 27 and sand < 45:
        return "Clay Loam"
    if sand >= 50 and clay < 20:
        return "Sandy Loam"
    if silt >= 50:
        return "Silt Loam"
    return "Loamy (Balanced)"

@st.cache_data(ttl=86400)
def get_soilgrids_profile(lat, lon):
    try:
        url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
        params = [
            ("lat", round(lat, 4)), ("lon", round(lon, 4)),
            ("property", "phh2o"), ("property", "nitrogen"), ("property", "soc"),
            ("property", "clay"), ("property", "sand"), ("property", "silt"),
            ("property", "cec"), ("property", "bdod"),
            ("depth", "0-5cm"), ("value", "mean"),
        ]
        res = requests.get(url, params=params, headers={"User-Agent": "KisaanNova/1.0"}, timeout=12)
        res.raise_for_status()
        layers = res.json().get("properties", {}).get("layers", [])
        raw = {}
        for layer in layers:
            val = layer["depths"][0]["values"].get("mean")
            if val is not None:
                raw[layer["name"]] = val
        if not raw:
            return None, False, "No soil layers returned for this point"

        ph = round(raw["phh2o"] / 10.0, 1) if "phh2o" in raw else None
        n_g_kg = round(raw["nitrogen"] / 100.0, 2) if "nitrogen" in raw else None
        soc_g_kg = round(raw["soc"] / 10.0, 1) if "soc" in raw else None
        clay_pct = round(raw["clay"] / 10.0, 1) if "clay" in raw else 0.0
        sand_pct = round(raw["sand"] / 10.0, 1) if "sand" in raw else 0.0
        silt_pct = round(raw["silt"] / 10.0, 1) if "silt" in raw else 0.0
        cec = round(raw["cec"] / 10.0, 1) if "cec" in raw else None
        bulk_density = round(raw["bdod"] / 100.0, 2) if "bdod" in raw else None
        est_n_index = int(np.clip(n_g_kg * 35, 20, 140)) if n_g_kg is not None else None

        return {
            "ph": ph, "n_g_kg": n_g_kg, "est_n_index": est_n_index,
            "soc_g_kg": soc_g_kg, "clay_pct": clay_pct, "sand_pct": sand_pct,
            "silt_pct": silt_pct, "cec": cec, "bulk_density": bulk_density,
            "texture": classify_soil_texture(clay_pct, sand_pct, silt_pct),
        }, True, ""
    except Exception as e:
        return None, False, str(e)

@st.cache_data(ttl=3600)
def _fetch_open_meteo(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": round(lat, 3), "longitude": round(lon, 3),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "current": "relative_humidity_2m", "timezone": "auto", "forecast_days": 7,
    }
    res = requests.get(url, params=params, headers={"User-Agent": "KisaanNova/1.0"}, timeout=10)
    res.raise_for_status()
    data = res.json()
    daily = data["daily"]
    avg_temp = (np.mean(daily["temperature_2m_max"]) + np.mean(daily["temperature_2m_min"])) / 2
    humidity = data.get("current", {}).get("relative_humidity_2m", 68)
    weekly_rain = np.sum(daily["precipitation_sum"])
    forecast_df = pd.DataFrame({
        "Date": daily["time"],
        "Max °C": daily["temperature_2m_max"],
        "Min °C": daily["temperature_2m_min"],
        "Rain (mm)": daily["precipitation_sum"],
    })
    return float(avg_temp), float(humidity), float(weekly_rain), forecast_df

@st.cache_data(ttl=3600)
def _fetch_wttr(lat, lon):
    url = f"https://wttr.in/{round(lat, 3)},{round(lon, 3)}?format=j1"
    res = requests.get(url, headers={"User-Agent": "KisaanNova/1.0"}, timeout=10)
    res.raise_for_status()
    data = res.json()
    current = data["current_condition"][0]
    weekly_rain = sum(float(h.get("precipMM", 0)) for day in data.get("weather", [])[:3] for h in day.get("hourly", [])) * (7 / 3)
    return float(current["temp_C"]), float(current["humidity"]), weekly_rain, None

def get_weather_outlook(lat, lon):
    month = datetime.now().month
    last_err = ""
    def scale_rain(weekly_rain):
        if month in [6, 7, 8, 9]:
            return max(180.0, weekly_rain * 10)
        elif month in [10, 11, 12, 1, 2]:
            return max(55.0, weekly_rain * 6)
        return max(110.0, weekly_rain * 8)

    for fetcher in (_fetch_open_meteo, _fetch_wttr):
        try:
            avg_temp, humidity, weekly_rain, forecast_df = fetcher(lat, lon)
            return round(avg_temp, 1), round(humidity, 1), round(scale_rain(weekly_rain), 1), forecast_df, True, ""
        except Exception as e:
            last_err = str(e)
    return 25.0, 68.0, 120.0, None, False, last_err

def get_spray_advisories(forecast_df):
    tips = []
    if forecast_df is None or forecast_df.empty:
        return ["Live 7-day daily forecast is unavailable right now; check local weather before spraying."]
    next3_rain = forecast_df["Rain (mm)"].iloc[:3].sum()
    max_temp = forecast_df["Max °C"].max()
    if next3_rain >= 10:
        tips.append(f"**🌧️ Rain Alert ({next3_rain:.1f} mm in next 3 days):** Delay pesticide or foliar fertilizer spraying so it isn't washed away; ensure field drainage is clear.")
    elif next3_rain >= 3:
        tips.append(f"**🌦️ Light Rain Possible ({next3_rain:.1f} mm in next 3 days):** Aim to spray early morning on a dry day and avoid waterlogged plots.")
    else:
        tips.append("**✅ Dry Window Ahead:** Next 3 days look mostly dry—good window for spraying, weeding, or harvesting if needed.")
    if max_temp >= 36:
        tips.append(f"**🌡️ Heat Alert (up to {max_temp:.1f}°C):** Irrigate early morning or late evening to reduce evaporation and heat stress.")
    return tips

def get_soil_adjustment_tips(ph, n_val, p_val, k_val, soc_val=None):
    tips = []
    if ph < 5.8:
        tips.append(f"**Soil is acidic (pH {ph}):** Consider applying agricultural lime (dolomite or limestone) ~2–4 weeks before sowing to raise pH toward 6.2–6.8.")
    elif ph > 7.6:
        tips.append(f"**Soil is alkaline (pH {ph}):** Consider adding gypsum and well-rotted FYM/compost to help lower pH and unlock micronutrients like zinc and iron.")
    else:
        tips.append(f"**Soil pH is balanced (pH {ph}):** Good range for most nutrient uptake; maintain with regular organic compost.")

    if n_val < 65:
        tips.append(f"**Nitrogen (N ≈ {n_val}):** Baseline looks low. Use split urea applications or incorporate green manure / compost before sowing.")
    if p_val < 40:
        tips.append(f"**Phosphorus (P ≈ {p_val}):** Moderate-low baseline. Apply basal DAP or Single Super Phosphate (SSP) near the root zone.")
    if k_val < 40:
        tips.append(f"**Potassium (K ≈ {k_val}):** Moderate-low baseline. Add Muriate of Potash (MOP) to support stem strength and grain/fruit filling.")
    if soc_val is not None and soc_val < 12:
        tips.append(f"**Organic Carbon ({soc_val} g/kg):** On the lower side. Adding 2–4 tonnes/acre of FYM, vermicompost, or crop-residue mulch improves water retention.")
    return tips

def explain_crop(crop, user_vals):
    ideal = crop_profiles.get(crop, {})
    suitable_reasons, risk_reasons = [], []
    if not ideal:
        return suitable_reasons, risk_reasons

    t_diff = user_vals["temperature"] - ideal["temperature"]
    if abs(t_diff) <= 4:
        suitable_reasons.append(f"Temperature ({user_vals['temperature']}°C) closely matches the crop's ideal range (~{ideal['temperature']:.1f}°C).")
    elif t_diff > 4:
        risk_reasons.append(f"Heat risk: local temperature ({user_vals['temperature']}°C) is warmer than ideal (~{ideal['temperature']:.1f}°C).")
    else:
        risk_reasons.append(f"Cool-weather risk: local temperature ({user_vals['temperature']}°C) is lower than ideal (~{ideal['temperature']:.1f}°C).")

    r_ratio = user_vals["rainfall"] / max(ideal["rainfall"], 1)
    if 0.65 <= r_ratio <= 1.45:
        suitable_reasons.append(f"Estimated seasonal rainfall ({user_vals['rainfall']} mm) fits water needs (~{ideal['rainfall']:.0f} mm).")
    elif r_ratio < 0.65:
        risk_reasons.append(f"Water shortage risk: estimated rainfall ({user_vals['rainfall']} mm) is below typical need (~{ideal['rainfall']:.0f} mm); irrigation will likely be needed.")
    else:
        risk_reasons.append(f"Excess moisture risk: expected rainfall ({user_vals['rainfall']} mm) is above ideal (~{ideal['rainfall']:.0f} mm); ensure good drainage.")

    p_diff = user_vals["ph"] - ideal["ph"]
    if abs(p_diff) <= 0.8:
        suitable_reasons.append(f"Soil pH ({user_vals['ph']}) is well-suited (~{ideal['ph']:.1f}).")
    else:
        side = "more alkaline" if p_diff > 0 else "more acidic"
        risk_reasons.append(f"Soil pH gap: soil ({user_vals['ph']}) is {side} than ideal (~{ideal['ph']:.1f}).")

    low_nutrients = []
    for n_key, n_name in [("N", "Nitrogen"), ("P", "Phosphorus"), ("K", "Potassium")]:
        if user_vals[n_key] < ideal[n_key] * 0.75:
            low_nutrients.append(n_name)
    if low_nutrients:
        risk_reasons.append(f"Soil nutrient risk: baseline may be low in {', '.join(low_nutrients)}; light fertilizer supplementation recommended.")
    else:
        suitable_reasons.append("Soil nutrient baseline (N-P-K) is adequate for this crop.")

    return suitable_reasons, risk_reasons

def build_text_report(loc_label, lat, lon, acres, avg_temp, humidity, est_rainfall, custom_ph, soil_tips, rows):
    lines = [
        "KISAAN-NOVA - FARM SUMMARY REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 55,
        f"Location: {loc_label} ({lat:.4f}, {lon:.4f})",
        f"Land Area: {acres:.2f} acres",
        f"Weather Outlook: {avg_temp}°C avg | {humidity}% humidity | ~{est_rainfall} mm rainfall (4-5 mo)",
        f"Soil pH: {custom_ph}",
        "",
        "SOIL & FERTILIZER TIPS:",
    ]
    for tip in soil_tips:
        lines.append("- " + tip.replace("**", ""))
    lines.extend(["", "TOP 6 RECOMMENDED CROPS:"])
    for r in rows:
        lines.append(
            f"#{r['Rank']} {r['Crop']} | Match: {r['Match Score (%)']}% | {r['Duration']} | "
            f"Risk: {r['Risk Level']} | Cost: Rs.{r['Est. Investment (₹)']:,} | "
            f"Revenue: Rs.{r['Est. Revenue (₹)']:,} | Net Profit: Rs.{r['Est. Net Profit (₹)']:,}"
        )
    lines.extend([
        "",
        "Disclaimer: Estimates are for decision support only. Check local mandi (AGMARKNET) prices and consult your local agricultural officer before final sowing.",
    ])
    return "\n".join(lines)

def build_whatsapp_text(loc_label, acres, rows):
    top3 = rows[:3]
    lines = [
        f"🌱 KISAAN-NOVA Crop Plan — {loc_label} ({acres:.2f} acres)",
        "",
        "Top 3 Recommended Crops:",
    ]
    for r in top3:
        lines.append(
            f"#{r['Rank']} {r['Crop']} — Profit: ₹{r['Est. Net Profit (₹)']:,} | {r['Duration']} | Risk: {r['Risk Level']}"
        )
    lines.append("")
    lines.append("Try it: https://ariyan-crop-advisor.streamlit.app")
    return "\n".join(lines)

def ask_farm_ai(question, context_summary, lang, chat_history):
    api_key = st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else None
    if not api_key:
        return "⚠️ Add `GEMINI_API_KEY` in Streamlit Cloud → Settings → Secrets."

    try:
        client = genai.Client(api_key=api_key)
        history_text = "\n".join(
            [f"{m['role'].title()}: {m['content']}" for m in chat_history[-4:]]
        )
        prompt = f"""You are a helpful, practical agricultural advisor for Indian farmers.
Reply in the user's selected language: {lang}.
Keep answers short, clear, and actionable (3–5 bullet points max).
Do not give unsafe chemical dosages.

Farmland Context:
{context_summary}

Recent Chat:
{history_text}

Question: {question}"""

        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            input=prompt,
        )
        return interaction.output_text
    except Exception as e:
        return f"⚠️ Error: {e}"

# ---------------- COMPACT CORNER LANGUAGE PICKER ----------------
try:
    lang_box = st.container(key="lang_corner")
except TypeError:
    _, lang_box = st.columns([4.2, 1.0])

with lang_box:
    lang = st.selectbox(
        "Language",
        list(LANG_TEXT.keys()),
        format_func=lambda k: LANG_SHORT[k],
        label_visibility="collapsed",
        key="lang_selector",
    )
T = LANG_TEXT[lang]

# ---------------- HEADER (KISAAN-NOVA hero banner + step badges) ----------------
st.markdown(
    '<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@900&display=swap" rel="stylesheet">'
    '<div class="hero">'
    '<h1><span class="kn-k">K</span><span class="kn-w">ISAAN-</span><span class="kn-n">N</span><span class="kn-w">OVA</span></h1>'
    f'<p>{html.escape(T["caption"])}</p>'
    '</div>'
    f'<div class="steps">'
    f'<span class="step"><b>1</b>{html.escape(T["step1"])}</span><span class="step-sep">›</span>'
    f'<span class="step"><b>2</b>{html.escape(T["step2"])}</span><span class="step-sep">›</span>'
    f'<span class="step"><b>3</b>{html.escape(T["step3"])}</span>'
    f'</div>',
    unsafe_allow_html=True,
)

if "map_lat" not in st.session_state:
    st.session_state.map_lat = 22.44
    st.session_state.map_lon = 88.43
if "map_zoom" not in st.session_state:
    st.session_state.map_zoom = 16
if "last_search_result" not in st.session_state:
    st.session_state.last_search_result = None
if "show_map" not in st.session_state:
    st.session_state.show_map = False
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False

# ---------------- LOCATION MODE (compact chips) ----------------
LOC_OPTIONS = [
    "🗺️ Pick Location on Map",
    "📍 Use My Exact GPS Location",
    "🔍 Search City / District",
    "🧭 Enter GPS Coordinates",
]
LOC_SHORT = {
    LOC_OPTIONS[0]: "🗺️ Map",
    LOC_OPTIONS[1]: "📍 My GPS",
    LOC_OPTIONS[2]: "🔍 Search",
    LOC_OPTIONS[3]: "🧭 Coordinates",
}
if hasattr(st, "segmented_control"):
    loc_mode = st.segmented_control(
        T["loc_mode"], LOC_OPTIONS, default=LOC_OPTIONS[0],
        format_func=lambda o: LOC_SHORT[o], label_visibility="collapsed", key="loc_mode_sel",
    ) or LOC_OPTIONS[0]
else:
    loc_mode = st.radio(
        T["loc_mode"], LOC_OPTIONS, horizontal=True,
        format_func=lambda o: LOC_SHORT[o], label_visibility="collapsed",
    )

# ---------------- FRAGMENT HELPERS (rerun only the widget, not the whole app) ----------------
_fragment = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
if _fragment is None:
    def _fragment(fn):
        return fn

def rerun_fragment():
    try:
        st.rerun(scope="fragment")
    except Exception:
        st.rerun()

MAP_STYLES = {
    "🛰️ Satellite": "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
    "🗺️ Street": "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
}

# ---------------- MAP DRAWER (search bar + map + Confirm; coordinates tucked away) ----------------
@_fragment
def map_drawer():
    if "pin_lat" not in st.session_state:
        st.session_state.pin_lat = st.session_state.map_lat
        st.session_state.pin_lon = st.session_state.map_lon

    c_open, c_close = st.columns([2, 1])
    with c_open:
        if st.button(
            "🗺️ Open Interactive Map" if not st.session_state.show_map else "🔄 Reload Map View",
            use_container_width=True,
        ):
            st.session_state.show_map = True
            st.session_state.pin_lat = st.session_state.map_lat
            st.session_state.pin_lon = st.session_state.map_lon
            st.rerun()
    with c_close:
        if st.session_state.show_map and st.button("Hide Map", use_container_width=True):
            st.session_state.show_map = False
            st.rerun()

    if not st.session_state.show_map:
        return

    with card("card-map"):
        st.caption("Type 3+ letters for live suggestions, or tap the map to move the red pin. Press Confirm when done.")

        selected_place = st_searchbox(
            search_places_photon,
            placeholder="Search village, landmark, road, or city...",
            debounce=300,
            key="rapido_place_search",
        )
        if selected_place and selected_place != st.session_state.get("last_search_result"):
            p_lat, p_lon, p_title = selected_place
            st.session_state.last_search_result = selected_place
            st.session_state.pin_lat = float(p_lat)
            st.session_state.pin_lon = float(p_lon)
            st.session_state.map_zoom = 16
            rerun_fragment()

        style_options = list(MAP_STYLES.keys())
        if hasattr(st, "segmented_control"):
            map_style = st.segmented_control(
                "Map style", style_options, default=style_options[0],
                label_visibility="collapsed", key="map_style",
            ) or st.session_state.get("_last_map_style", style_options[0])
        else:
            map_style = st.radio(
                "Map style", style_options, horizontal=True,
                label_visibility="collapsed", key="map_style",
            )
        st.session_state["_last_map_style"] = map_style

        m = folium.Map(
            location=[st.session_state.pin_lat, st.session_state.pin_lon],
            zoom_start=st.session_state.get("map_zoom", 16),
            max_zoom=20,
            tiles=None,
            control_scale=True,
            prefer_canvas=True,
        )
        folium.TileLayer(
            tiles=MAP_STYLES[map_style], attr="Google", name=map_style, max_zoom=20,
        ).add_to(m)
        folium.Marker(
            [st.session_state.pin_lat, st.session_state.pin_lon],
            tooltip="Selected Location",
            icon=folium.Icon(color="red", icon="map-pin", prefix="fa"),
        ).add_to(m)

        map_output = st_folium(
            m,
            height=400,
            use_container_width=True,
            returned_objects=["last_clicked", "zoom"],
            key=f"crop_map_{style_options.index(map_style)}",
        )

        if map_output:
            if map_output.get("zoom"):
                st.session_state.map_zoom = map_output["zoom"]
            if map_output.get("last_clicked"):
                clicked_lat = float(map_output["last_clicked"]["lat"])
                clicked_lon = float(map_output["last_clicked"]["lng"])
                if (
                    round(clicked_lat, 5) != round(st.session_state.pin_lat, 5)
                    or round(clicked_lon, 5) != round(st.session_state.pin_lon, 5)
                ):
                    st.session_state.pin_lat = clicked_lat
                    st.session_state.pin_lon = clicked_lon
                    rerun_fragment()

        new_lat = float(st.session_state.pin_lat)
        new_lon = float(st.session_state.pin_lon)
        with st.expander("🎯 " + T["fine_tune"], expanded=False):
            col_lat, col_lon = st.columns(2)
            with col_lat:
                new_lat = st.number_input("Latitude", value=new_lat, format="%.5f")
            with col_lon:
                new_lon = st.number_input("Longitude", value=new_lon, format="%.5f")

        if st.button("✅ Confirm This Location", type="primary", use_container_width=True):
            st.session_state.map_lat = float(new_lat)
            st.session_state.map_lon = float(new_lon)
            st.session_state.pin_lat = float(new_lat)
            st.session_state.pin_lon = float(new_lon)
            st.session_state.show_map = False
            st.rerun()

if loc_mode == LOC_OPTIONS[0]:
    map_drawer()

# ---------------- SETUP CARD ----------------
with card("card-setup"):
    col_loc, col_area, col_soil = st.columns([1.2, 1, 1.2])

    lat, lon, loc_label = 22.44, 88.43, "Sonarpur, West Bengal, India"

    with col_loc:
        st.markdown(f"**{T['sec1']}**")
        if loc_mode == LOC_OPTIONS[0]:
            lat = st.session_state.map_lat
            lon = st.session_state.map_lon
            loc_label = reverse_geocode(lat, lon)
            custom_name = st.text_input("Optional: Edit Locality Name", value=loc_label)
            if custom_name.strip():
                loc_label = custom_name.strip()
            st.success(f"📍 {loc_label}\n({lat:.4f}, {lon:.4f})")
        elif loc_mode == LOC_OPTIONS[1]:
            st.caption("Allow browser location permission when prompted.")
            loc_data = get_geolocation()
            if loc_data and "coords" in loc_data:
                lat = loc_data["coords"]["latitude"]
                lon = loc_data["coords"]["longitude"]
                loc_label = reverse_geocode(lat, lon)
                st.success(f"📍 {loc_label}\n({lat:.4f}, {lon:.4f})")
            else:
                st.info("Waiting for GPS... Or switch to Map / Search.")
        elif loc_mode == LOC_OPTIONS[2]:
            city_input = st.text_input("Enter town, district, or city", value="Kolkata")
            if city_input:
                found_lat, found_lon, found_name = geocode_city(city_input)
                if found_lat is not None:
                    lat, lon, loc_label = found_lat, found_lon, found_name
                    st.success(f"Found: {loc_label}")
                else:
                    st.warning("Location not found. Using default.")
        else:
            lat = st.number_input("Latitude", value=22.44, format="%.4f")
            lon = st.number_input("Longitude", value=88.43, format="%.4f")
            loc_label = reverse_geocode(lat, lon)

    with col_area:
        st.markdown(f"**{T['sec2']}**")
        area_val = st.number_input(T["area"], min_value=0.1, value=2.0, step=0.5)
        area_unit = st.selectbox(T["unit"], ["Acres", "Hectares", "Bigha (approx 0.33 acre)"])
        if area_unit == "Hectares":
            acres = area_val * 2.471
        elif "Bigha" in area_unit:
            acres = area_val * 0.33
        else:
            acres = area_val

    with col_soil:
        st.markdown(f"**{T['sec3']}**")
        region = st.selectbox(T["region"], list(REGIONAL_SOIL.keys()))
        soil = REGIONAL_SOIL[region]

        sg_data, sg_ok, sg_err = get_soilgrids_profile(lat, lon)
        if sg_ok and sg_data["ph"] is not None:
            st.success(f"SoilGrids Loaded — **{sg_data['texture']}**")
            st.caption(
                f"pH: {sg_data['ph']} | Organic C: {sg_data['soc_g_kg']} g/kg | "
                f"C/S/Si: {sg_data['clay_pct']}%/{sg_data['sand_pct']}%/{sg_data['silt_pct']}%"
            )
            default_ph = float(sg_data["ph"])
            soil_n = sg_data["est_n_index"] if sg_data["est_n_index"] is not None else soil["N"]
        else:
            st.caption(f"Using regional baseline ({sg_err}).")
            default_ph = float(soil["ph"])
            soil_n = soil["N"]

        custom_ph = st.slider(T["ph_slider"], 4.5, 9.0, default_ph, 0.1)

    if st.button(T["analyze_btn"], type="primary", use_container_width=True):
        st.session_state.analyzed = True

# ---------------- RESULTS ----------------
if st.session_state.analyzed:
    with st.spinner("Fetching weather outlook, SoilGrids data, and analyzing crops..."):
        avg_temp, humidity, est_rainfall, forecast_df, api_ok, api_err = get_weather_outlook(lat, lon)
        user_vals = {
            "N": soil_n, "P": soil["P"], "K": soil["K"],
            "temperature": avg_temp, "humidity": humidity,
            "ph": custom_ph, "rainfall": est_rainfall,
        }
        X_input = np.array([[
            user_vals["N"], user_vals["P"], user_vals["K"],
            user_vals["temperature"], user_vals["humidity"],
            user_vals["ph"], user_vals["rainfall"]
        ]])
        probs = model.predict_proba(X_input)[0]
        classes = model.classes_
        ranked_idx = np.argsort(probs)[::-1]

    st.subheader(f"📊 {T['outlook']} — {loc_label}")
    st.markdown(
        stat_grid([
            (T["avg_temp"], f"{avg_temp} °C"),
            (T["humidity"], f"{humidity} %"),
            (T["est_rain"], f"{est_rainfall} mm"),
            (T["land_area"], f"{acres:.2f} acres"),
        ]),
        unsafe_allow_html=True,
    )

    tab_crops, tab_weather, tab_soil, tab_export = st.tabs(
        [T["tab_crops"], T["tab_weather"], T["tab_soil"], T["tab_export"]]
    )

    rows, chart_rows = [], []
    with tab_crops:
        st.markdown(f"##### {T['top6']}")
        top_crops = ranked_idx[:6]
        for rank, idx in enumerate(top_crops, start=1):
            crop = classes[idx]
            disp_name = crop_display_name(crop, lang)
            suit_score = probs[idx] * 100
            econ = CROP_ECONOMICS.get(crop, {"cost": 15000, "yield": 15, "price": 3000})
            guide = CROP_GUIDE.get(crop, {"duration": "90–120 days", "season": "Regional seasonal", "steps": []})
            wr = CROP_WATER_ROTATION.get(crop, {"water": "Medium", "rotation": "Rotate with legumes next season."})

            suit_reasons, risk_reasons = explain_crop(crop, user_vals)
            risk_level = "Low" if len(risk_reasons) == 0 else ("Medium" if len(risk_reasons) == 1 else "High")

            adj_price = st.session_state.get(f"price_{crop}", int(econ["price"]))
            adj_yield = st.session_state.get(f"yield_{crop}", float(econ["yield"]))
            total_cost = econ["cost"] * acres
            total_rev = adj_yield * adj_price * acres
            net_profit = total_rev - total_cost

            with card(f"card-crop-{rank}"):
                st.markdown(
                    crop_card_html(rank, disp_name, risk_level, net_profit, suit_score, guide["duration"], T["match"]),
                    unsafe_allow_html=True,
                )
                with st.expander("📋 " + T["details"], expanded=False):
                    st.caption(f"💡 **{T['override']}** (updates profit live)")
                    ov1, ov2 = st.columns(2)
                    with ov1:
                        adj_price = st.number_input(
                            "Local Mandi Price (₹/quintal)",
                            min_value=100, value=int(econ["price"]), step=100, key=f"price_{crop}",
                        )
                    with ov2:
                        adj_yield = st.number_input(
                            "Expected Yield (quintals/acre)",
                            min_value=1.0, value=float(econ["yield"]), step=1.0, key=f"yield_{crop}",
                        )
                    total_rev = adj_yield * adj_price * acres
                    net_profit = total_rev - total_cost

                    st.markdown(
                        stat_grid([
                            (T["invest"], f"₹{total_cost:,.0f}"),
                            (T["rev"], f"₹{total_rev:,.0f}"),
                            (T["profit"], f"₹{net_profit:,.0f}"),
                            (T["cycle"], guide["duration"]),
                        ]),
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"🗓️ **{T['season']}:** {guide['season']}  |  "
                        f"💧 **{T['water']}:** {wr['water']}"
                    )
                    st.info(f"🔄 **{T['rotation']}:** {wr['rotation']}")

                    st.markdown(f"**✅ {T['why_good']}**")
                    for r in suit_reasons:
                        st.write(f"- {r}")

                    if risk_reasons:
                        st.markdown(f"**⚠️ {T['risks']}**")
                        for r in risk_reasons:
                            st.write(f"- {r}")
                    else:
                        st.success(T["no_risk"])

                    if guide["steps"]:
                        st.markdown(f"**📋 {T['steps']}**")
                        for i, step in enumerate(guide["steps"], start=1):
                            st.write(f"{i}. {step}")

            rows.append({
                "Rank": rank, "Crop": disp_name, "Match Score (%)": round(suit_score, 1),
                "Duration": guide["duration"], "Risk Level": risk_level,
                "Est. Investment (₹)": round(total_cost), "Est. Revenue (₹)": round(total_rev),
                "Est. Net Profit (₹)": round(net_profit),
            })
            chart_rows.append({
                "Crop": crop.title(),
                "Est. Investment (₹)": round(total_cost),
                "Est. Revenue (₹)": round(total_rev),
                "Est. Net Profit (₹)": round(net_profit),
            })

        st.markdown(f"##### 📈 {T['chart_title']}")
        st.bar_chart(pd.DataFrame(chart_rows).set_index("Crop"), height=320)

        st.markdown(f"##### 🔍 {T['compare_title']}")
        df_rows = pd.DataFrame(rows)
        st.dataframe(df_rows, use_container_width=True, hide_index=True)

    with tab_weather:
        st.markdown(f"##### 🌦️ {T['weather7']}")
        spray_tips = get_spray_advisories(forecast_df)
        st.markdown(
            '<div class="adv-card">' + "<br>".join([f"• {md_bold(t)}" for t in spray_tips]) + "</div>",
            unsafe_allow_html=True,
        )
        if forecast_df is not None and not forecast_df.empty:
            st.dataframe(forecast_df, use_container_width=True, hide_index=True)
        if api_ok:
            st.caption("Weather source: Open-Meteo / wttr.in live API")
        else:
            st.warning(f"Could not reach live weather API ({api_err}); using seasonal regional defaults.")

    soil_tips = get_soil_adjustment_tips(
        custom_ph, soil_n, soil["P"], soil["K"],
        sg_data["soc_g_kg"] if sg_ok else None
    )
    with tab_soil:
        if sg_ok:
            st.markdown(f"##### 🪨 {T['soil_title']}")
            st.markdown(
                stat_grid([
                    ("Soil Texture", sg_data["texture"]),
                    ("Organic Carbon", f"{sg_data['soc_g_kg']} g/kg" if sg_data["soc_g_kg"] is not None else "N/A"),
                    ("Nitrogen (Total)", f"{sg_data['n_g_kg']} g/kg" if sg_data["n_g_kg"] is not None else "N/A"),
                    ("CEC (Fertility)", f"{sg_data['cec']} cmol/kg" if sg_data["cec"] is not None else "N/A"),
                ]),
                unsafe_allow_html=True,
            )
            st.caption(
                f"Composition: Clay {sg_data['clay_pct']}% · Sand {sg_data['sand_pct']}% · Silt {sg_data['silt_pct']}% "
                f"· Bulk Density: {sg_data['bulk_density']} g/cm³  |  Phosphorus (P) & Potassium (K) use regional baselines."
            )
        st.markdown(f"##### 🧪 {T['fert_title']}")
        st.markdown(
            '<div class="tip-card">' + "<br>".join([f"• {md_bold(t)}" for t in soil_tips]) + "</div>",
            unsafe_allow_html=True,
        )
        st.caption("Soil baseline: ISRIC SoilGrids | Market prices: AGMARKNET averages")

    with tab_export:
        st.markdown(f"##### 📥 {T['dl_title']}")
        dl1, dl2, dl3 = st.columns(3)
        report_txt = build_text_report(loc_label, lat, lon, acres, avg_temp, humidity, est_rainfall, custom_ph, soil_tips, rows)
        with dl1:
            st.download_button(
                T["dl_txt"],
                data=report_txt.encode("utf-8"),
                file_name=f"kisaan_nova_plan_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                T["dl_csv"],
                data=df_rows.to_csv(index=False).encode("utf-8"),
                file_name=f"kisaan_nova_comparison_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl3:
            wa_msg = quote(build_whatsapp_text(loc_label, acres, rows))
            st.markdown(
                f'<a class="wa-btn" href="https://wa.me/?text={wa_msg}" target="_blank">📲 {T["wa_share"]}</a>',
                unsafe_allow_html=True,
            )

    st.info(T["note"])
else:
    st.info(T["prompt"])

# ---------------- ABOUT US & CONTACT ----------------
TEAM_MEMBERS = [
    "Ariyan Sarkar",
    "Md Abu Raihan",
    "Wahid Raza",
    "Hemanta Mondal",
]
WHATSAPP_NO = "919647790122"
WHATSAPP_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="#ffffff">'
    '<path d="M20.52 3.48A11.86 11.86 0 0 0 12.06 0C5.5 0 .16 5.34.16 11.9c0 2.1.55 4.15 1.59 5.95L0 24l6.33-1.66a11.86 11.86 0 0 0 5.73 1.46h.01c6.56 0 11.9-5.34 11.9-11.9 0-3.18-1.24-6.17-3.45-8.42zM12.07 21.8h-.01a9.87 9.87 0 0 1-5.03-1.38l-.36-.21-3.76.99 1-3.66-.24-.38a9.86 9.86 0 0 1-1.51-5.26c0-5.45 4.44-9.89 9.9-9.89 2.64 0 5.13 1.03 7 2.9a9.84 9.84 0 0 1 2.89 7c0 5.45-4.44 9.89-9.88 9.89zm5.42-7.41c-.3-.15-1.76-.87-2.03-.97-.27-.1-.47-.15-.67.15-.2.3-.77.97-.94 1.17-.17.2-.35.22-.65.07-.3-.15-1.26-.46-2.4-1.48-.89-.79-1.49-1.77-1.66-2.07-.17-.3-.02-.46.13-.61.13-.13.3-.35.45-.52.15-.17.2-.3.3-.5.1-.2.05-.37-.02-.52-.07-.15-.67-1.62-.92-2.22-.24-.58-.49-.5-.67-.51h-.57c-.2 0-.52.07-.79.37-.27.3-1.04 1.02-1.04 2.48s1.07 2.88 1.22 3.08c.15.2 2.1 3.2 5.08 4.49.71.31 1.26.49 1.69.63.71.23 1.36.2 1.87.12.57-.09 1.76-.72 2.01-1.42.25-.7.25-1.3.17-1.42-.07-.12-.27-.2-.57-.35z"/>'
    '</svg>'
)

with st.expander("ℹ️ About Us & Contact", expanded=False):
    st.markdown(
        "**KISAAN-NOVA** is an AI-powered agricultural advisory app built to help farmers "
        "choose ranked crops, check 7-day spray weather, and estimate profit with no soil lab report needed."
    )
    team_html = "".join(
        f'<div class="team-card">{html.escape(name)}</div>'
        for name in TEAM_MEMBERS
    )
    wa_url = f"https://wa.me/{WHATSAPP_NO}?text=Hi%2C%20I%20have%20a%20question%20about%20KISAAN-NOVA"
    st.markdown(
        f'<div class="about-grid">{team_html}</div>'
        f'<div class="wa-contact-wrap">'
        f'<a class="wa-contact-btn" href="{wa_url}" target="_blank">'
        f'{WHATSAPP_SVG}<span>Chat on WhatsApp · +91 9647790122</span>'
        f'</a></div>',
        unsafe_allow_html=True,
    )

# ---------------- FLOATING AI ASSISTANT BUBBLE (ALWAYS VISIBLE ABOVE BADGE) ----------------
if "ai_messages" not in st.session_state:
    st.session_state.ai_messages = []

if st.session_state.analyzed and "rows" in locals():
    top_crops_summary = "\n".join([
        f"- #{r['Rank']} {r['Crop']}: Profit ₹{r['Est. Net Profit (₹)']:,}, Duration {r['Duration']}, Risk {r['Risk Level']}"
        for r in rows[:6]
    ])
    farm_context = f"""Location: {loc_label} ({lat:.4f}, {lon:.4f})
Land Area: {acres:.2f} acres
Weather: {avg_temp}°C avg, {humidity}% humidity, ~{est_rainfall} mm seasonal rainfall
Soil pH: {custom_ph}, Nitrogen index: {soil_n}, Phosphorus: {soil['P']}, Potassium: {soil['K']}
Top Recommended Crops:
{top_crops_summary}"""
else:
    farm_context = f"Location: {loc_label} ({lat:.4f}, {lon:.4f}), Land Area: {acres:.2f} acres, Soil pH: {custom_ph}. (User has not run the full crop analysis yet.)"

@_fragment
def ai_chat(farm_context, lang):
    st.markdown("**🌱 KISAAN-NOVA AI Assistant**")
    st.caption("Ask about crops, fertilizer, irrigation, or market tips.")

    chat_container = st.container(height=300)
    with chat_container:
        if not st.session_state.ai_messages:
            st.info("Hi! Ask me anything about your farmland or recommended crops.")
        for msg in st.session_state.ai_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with st.form("floating_ai_form", clear_on_submit=True):
        user_q = st.text_input(
            "Type your question...",
            label_visibility="collapsed",
            placeholder="Ask about crops, pH, fertilizer...",
        )
        send_btn = st.form_submit_button("Send", type="primary", use_container_width=True)

    if send_btn and user_q.strip():
        st.session_state.ai_messages.append({"role": "user", "content": user_q.strip()})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_q.strip())
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    reply = ask_farm_ai(user_q.strip(), farm_context, lang, st.session_state.ai_messages[:-1])
                    st.markdown(reply)
        st.session_state.ai_messages.append({"role": "assistant", "content": reply})

try:
    ai_fab = st.container(key="ai_fab")
except TypeError:
    ai_fab = st.container()
    st.markdown(
        "<style>div[data-testid='stPopover']{position:fixed!important;bottom:84px!important;right:20px!important;z-index:99999!important;}"
        "div[data-testid='stPopover']>button{width:56px!important;height:56px!important;border-radius:50%!important;"
        "background:#16a34a!important;color:#fff!important;font-size:26px!important;padding:0!important;border:none!important;}"
        "div[data-testid='stPopover']>button svg{display:none!important;}</style>",
        unsafe_allow_html=True,
    )

with ai_fab:
    with st.popover("🌿", help="AI Farming Assistant"):
        ai_chat(farm_context, lang)
