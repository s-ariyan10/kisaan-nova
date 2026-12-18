import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import requests
import base64
import os
from urllib.parse import quote
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from streamlit_js_eval import get_geolocation
from google import genai

st.set_page_config(
    page_title="Smart Crop Advisor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- STYLING & OPTIONAL BACKGROUND IMAGE ----------------
def apply_styles(image_file="bg.png"):
    bg_css = ""
    if os.path.exists(image_file):
        with open(image_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        bg_css = f"""
          .stApp {{
            background-image: linear-gradient(
              rgba(255, 255, 255, 0.80),
              rgba(255, 255, 255, 0.88)
            ), url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
          }}
        """

    st.markdown(
        f"""
        <style>
          {bg_css}
          .block-container {{ padding-top: 4rem; padding-bottom: 5.5rem; max-width: 1180px; }}
          @media (max-width: 768px) {{
            .block-container {{ padding-left: 0.9rem; padding-right: 0.9rem; padding-top: 3.8rem; padding-bottom: 5.5rem; }}
            div[data-testid="stMetric"] {{ padding: 8px 10px; border-radius: 10px; background: rgba(128,128,128,0.08); }}
          }}
          div[data-testid="stMetric"] {{
            border: 1px solid rgba(22, 163, 74, 0.22);
            border-radius: 12px;
            padding: 10px 14px;
            background: rgba(255, 255, 255, 0.04);
          }}
          .tip-card {{
            border-left: 4px solid #16a34a;
            background: rgba(22, 163, 74, 0.08);
            padding: 12px 16px;
            border-radius: 8px;
            margin-bottom: 12px;
          }}
          .adv-card {{
            border-left: 4px solid #2563eb;
            background: rgba(37, 99, 235, 0.08);
            padding: 12px 16px;
            border-radius: 8px;
            margin-bottom: 12px;
          }}
          .wa-btn {{
            display: inline-block;
            width: 100%;
            text-align: center;
            background-color: #25D366;
            color: #ffffff !important;
            font-weight: 600;
            padding: 10px 16px;
            border-radius: 8px;
            text-decoration: none !important;
            margin-top: 4px;
          }}
          .wa-btn:hover {{ background-color: #1ebe5d; }}

          /* Pin the AI assistant popover to the bottom-right corner */
          div[data-testid="stPopover"] {{
            position: fixed !important;
            bottom: 24px !important;
            right: 24px !important;
            z-index: 99999 !important;
          }}
          /* Make the trigger button a small, perfectly round bubble */
          div[data-testid="stPopover"] > button {{
            width: 56px !important;
            height: 56px !important;
            padding: 0 !important;
            border-radius: 50% !important;
            background-color: #16a34a !important;
            color: #ffffff !important;
            font-size: 26px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            border: none !important;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35) !important;
            transition: transform 0.2s ease !important;
          }}
          /* Hide the little chevron arrow inside the popover button */
          div[data-testid="stPopover"] > button svg {{
            display: none !important;
          }}
          div[data-testid="stPopover"] > button:hover {{
            background-color: #15803d !important;
            transform: scale(1.08) !important;
          }}
          @media (max-width: 768px) {{
            div[data-testid="stPopover"] {{
              bottom: 18px !important;
              right: 16px !important;
            }}
            div[data-testid="stPopover"] > button {{
              width: 52px !important;
              height: 52px !important;
              font-size: 24px !important;
            }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )

apply_styles("bg.png")

# ---------------- TRANSLATIONS ----------------
LANG_TEXT = {
    "English": {
        "title": "🌱 Smart Crop & Profit Advisor",
        "caption": "Built for farmers—no soil lab report needed. Set your location and land area to get ranked crop options, 7-day spray advisories, custom mandi profit calculators, and downloadable reports.",
        "sec1": "1. Your Farmland",
        "loc_mode": "How do you want to set location?",
        "sec2": "2. Land Area",
        "area": "Area",
        "unit": "Unit",
        "sec3": "3. Soil Profile (Auto-Detected)",
        "region": "Fallback Regional Soil Zone",
        "ph_slider": "Soil pH (adjust if you have a lab/meter reading)",
        "analyze_btn": "Analyze My Farmland",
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
        "title": "🌱 স্মার্ট ফসল ও লাভ পরামর্শদাতা",
        "caption": "কৃষকদের জন্য তৈরি—মাটি পরীক্ষার রিপোর্ট ছাড়াই আপনার অবস্থান ও জমির পরিমাণ দিয়ে সেরা ফসল, ৭ দিনের আবহাওয়া সতর্কতা, স্থানীয় মান্ডি দামে লাভের হিসাব ও সার পরামর্শ পান।",
        "sec1": "১. আপনার জমি",
        "loc_mode": "কিভাবে অবস্থান নির্বাচন করবেন?",
        "sec2": "২. জমির পরিমাণ",
        "area": "পরিমাণ",
        "unit": "একক",
        "sec3": "৩. মাটির ধরন (স্বয়ংক্রিয়)",
        "region": "আঞ্চলিক মাটির জোন (ব্যাকআপ)",
        "ph_slider": "মাটির pH (রিপোর্ট থাকলে পরিবর্তন করুন)",
        "analyze_btn": "আমার জমি বিশ্লেষণ করুন",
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
        "title": "🌱 स्मार्ट फसल और लाभ सलाहकार",
        "caption": "किसानों के लिए बनाया गया—बिना मिट्टी जांच रिपोर्ट के अपनी लोकेशन और जमीन के आधार पर बेहतरीन फसल, 7-दिन का स्प्रे अलर्ट, स्थानीय मंडी भाव से मुनाफा और खाद की सलाह पाएं।",
        "sec1": "1. आपका खेत",
        "loc_mode": "लोकेशन कैसे चुनें?",
        "sec2": "2. जमीन का क्षेत्रफल",
        "area": "क्षेत्रफल",
        "unit": "इकाई",
        "sec3": "3. मिट्टी प्रोफ़ाइल (ऑटो-डिटेक्टेड)",
        "region": "क्षेत्रीय मिट्टी ज़ोन (बैकअप)",
        "ph_slider": "मिट्टी का pH (जांच रिपोर्ट हो तो बदलें)",
        "analyze_btn": "मेरे खेत का विश्लेषण करें",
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
    "jute": {"বাংলা (Bengali)": "পাট", "हिन्दी (Hindi)": "जूट (पटसन)"},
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

def geocode_city(city_name):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    res = requests.get(url, params={"name": city_name, "count": 1, "language": "en", "format": "json"}, timeout=8)
    res.raise_for_status()
    data = res.json()
    if data.get("results"):
        r = data["results"][0]
        return r["latitude"], r["longitude"], f"{r.get('name')}, {r.get('admin1', '')}, {r.get('country', '')}"
    return None, None, None

@st.cache_data(ttl=86400)
def _fetch_reverse_geocode(lat, lon):
    try:
        url = "https://api.bigdatacloud.net/data/reverse-geocode-client"
        params = {"latitude": lat, "longitude": lon, "localityLanguage": "en"}
        res = requests.get(url, params=params, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=6)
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
    res = requests.get(url, params=params, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=8)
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
        res = requests.get(url, params=params, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=12)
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
    res = requests.get(url, params=params, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=10)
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
    res = requests.get(url, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=10)
    res.raise_for_status()
    data = res.json()
    current = data["current_condition"][0]
    weekly_rain = sum(float(h.get("precipMM", 0)) for day in data.get("weather", [])[:3] for h in day.get("hourly", [])) * (7 / 3)
    return float(current["temp_C"]), float(current["humidity"]), weekly_rain, None

def get_weather_outlook(lat, lon):
    month = datetime.now().month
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
        "SMART CROP & PROFIT ADVISOR - FARM SUMMARY REPORT",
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
        f"🌱 Smart Crop Plan — {loc_label} ({acres:.2f} acres)",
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
            [f"{m['role'].title()}: {m['content']}" for m in chat_history[-6:]]
        )
        prompt = f"""You are a helpful, practical agricultural advisor for Indian farmers.
Reply in the user's selected language: {lang}.
Keep answers clear, concise, and actionable. Use bullet points when helpful.
Do not give unsafe chemical dosages; always remind farmers to verify local regulations if prescribing pesticides.

Current Farmland Context:
{context_summary}

Recent Conversation:
{history_text}

Farmer's Question: {question}"""

        interaction = client.interactions.create(
            model="gemini-4-hydrogen",
            input=prompt,
            generation_config={"thinking_level": "low"},
        )
        return interaction.output_text
    except Exception as e:
        return f"⚠️ Could not reach AI Assistant: {e}"

# ---------------- MAIN-PAGE CONTROLS (Mobile-Friendly, Map on Top) ----------------
lang_col, _ = st.columns([1.2, 2.8])
with lang_col:
    lang = st.selectbox("🌐 Language / ভাষা / भाषा", list(LANG_TEXT.keys()), label_visibility="collapsed")
T = LANG_TEXT[lang]

st.title(T["title"])
st.caption(T["caption"])

if "map_lat" not in st.session_state:
    st.session_state.map_lat = 22.44
    st.session_state.map_lon = 88.43
if "show_map" not in st.session_state:
    st.session_state.show_map = False
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False

# 1. Location mode selector right at the top
st.markdown(f"**{T['sec1']}**")
loc_mode = st.radio(
    T["loc_mode"],
    [
        "🗺️ Pick Location on Map",
        "📍 Use My Exact GPS Location",
        "🔍 Search City / District",
        "🧭 Enter GPS Coordinates",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

# 2. Map picker sits HERE (upper side, before Land Area & Soil Profile)
if loc_mode == "🗺️ Pick Location on Map":
    c_open, c_close = st.columns([2, 1])
    with c_open:
        if st.button(
            "🗺️ Open Smooth Interactive Map" if not st.session_state.show_map else "🔄 Reload Map View",
            use_container_width=True,
        ):
            st.session_state.show_map = True
            st.rerun()
    with c_close:
        if st.session_state.show_map and st.button("Hide Map", use_container_width=True):
            st.session_state.show_map = False
            st.rerun()

    if st.session_state.show_map:
        st.subheader("🗺️ Search or Drag Map Under the Red Pin")
        st.caption(
            "1) Type 3+ letters in the **search bar inside the map** to pick a village/town from the live dropdown, or drag freely. "
            "2) Click **Copy** or enter the coordinates shown in the dark pill below and click **Confirm This Location**."
        )

        start_lat = st.session_state.map_lat
        start_lon = st.session_state.map_lon

        map_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
          <meta charset="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1.0">
          <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
          <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
          <style>
            html, body, #map {{ height: 100%; width: 100%; margin: 0; padding: 0; font-family: sans-serif; }}
            .search-container {{
              position: absolute; top: 12px; left: 54px; z-index: 1000; width: 265px;
            }}
            .search-wrap {{
              display: flex; gap: 6px; background: #fff; padding: 5px;
              border-radius: 10px; box-shadow: 0 3px 12px rgba(0,0,0,0.28);
            }}
            .search-wrap input {{
              border: 1px solid #d1d5db; border-radius: 6px; padding: 6px 10px;
              font-size: 13px; flex: 1; min-width: 0; outline: none; color: #111;
            }}
            .search-wrap button {{
              background: #16a34a; color: #fff; border: none; border-radius: 6px;
              padding: 6px 12px; font-size: 13px; font-weight: 600; cursor: pointer;
            }}
            .search-wrap button:hover {{ background: #15803d; }}
            .suggestions {{
              margin-top: 4px; background: #fff; border-radius: 8px;
              box-shadow: 0 4px 14px rgba(0,0,0,0.25); max-height: 210px;
              overflow-y: auto; display: none;
            }}
            .suggestion-item {{
              padding: 8px 10px; font-size: 12.5px; color: #111; cursor: pointer;
              border-bottom: 1px solid #f3f4f6;
            }}
            .suggestion-item:last-child {{ border-bottom: none; }}
            .suggestion-item:hover {{ background: #f0fdf4; }}
            .suggestion-sub {{ display: block; font-size: 11px; color: #6b7280; margin-top: 2px; }}
            .center-pin {{
              position: absolute; top: 50%; left: 50%; transform: translate(-50%, -100%);
              z-index: 1000; pointer-events: none; font-size: 38px;
              filter: drop-shadow(0 3px 4px rgba(0,0,0,0.45));
            }}
            .coord-box {{
              position: absolute; bottom: 14px; left: 50%; transform: translateX(-50%);
              z-index: 1000; background: rgba(17, 24, 39, 0.92); color: #fff;
              padding: 8px 14px; border-radius: 999px; font-size: 14px; font-weight: 600;
              box-shadow: 0 4px 12px rgba(0,0,0,0.3); white-space: nowrap;
              display: flex; align-items: center; gap: 10px;
            }}
            .copy-btn {{
              background: #2563eb; color: #fff; border: none; border-radius: 999px;
              padding: 4px 10px; font-size: 12px; cursor: pointer;
            }}
          </style>
        </head>
        <body>
          <div class="search-container">
            <div class="search-wrap">
              <input type="text" id="searchInput" placeholder="Search village, town, city..." autocomplete="off" />
              <button onclick="searchPlace()">Go</button>
            </div>
            <div id="suggestions" class="suggestions"></div>
          </div>
          <div id="map"></div>
          <div class="center-pin">📍</div>
          <div class="coord-box">
            <span id="coords">{start_lat:.5f}, {start_lon:.5f}</span>
            <button class="copy-btn" onclick="copyCoords()">Copy</button>
          </div>
          <script>
            var map = L.map('map', {{ zoomControl: true }}).setView([{start_lat}, {start_lon}], 15);
            var hybrid = L.tileLayer('https://mt1.google.com/vt/lyrs=y&x={{x}}&y={{y}}&z={{z}}', {{
              maxZoom: 20, attribution: 'Google'
            }}).addTo(map);
            var roads = L.tileLayer('https://mt1.google.com/vt/lyrs=m&x={{x}}&y={{y}}&z={{z}}', {{
              maxZoom: 20, attribution: 'Google'
            }});
            L.control.layers({{ 'Satellite + Labels': hybrid, 'Google Roads': roads }}).addTo(map);

            function updateCoords() {{
              var c = map.getCenter();
              document.getElementById('coords').innerText = c.lat.toFixed(5) + ', ' + c.lng.toFixed(5);
            }}
            map.on('move', updateCoords);
            map.on('zoom', updateCoords);

            function copyCoords() {{
              var text = document.getElementById('coords').innerText;
              navigator.clipboard.writeText(text);
              var btn = document.querySelector('.copy-btn');
              btn.innerText = 'Copied!';
              setTimeout(function() {{ btn.innerText = 'Copy'; }}, 1500);
            }}

            var inputEl = document.getElementById('searchInput');
            var suggBox = document.getElementById('suggestions');
            var debounceTimer = null;

            inputEl.addEventListener('input', function() {{
              clearTimeout(debounceTimer);
              var q = inputEl.value.trim();
              if (q.length < 3) {{
                suggBox.style.display = 'none';
                suggBox.innerHTML = '';
                return;
              }}
              debounceTimer = setTimeout(function() {{ fetchSuggestions(q); }}, 300);
            }});

            async function fetchSuggestions(q) {{
              try {{
                var res = await fetch('https://photon.komoot.io/api/?q=' + encodeURIComponent(q) + '&limit=6&lang=en');
                var data = await res.json();
                suggBox.innerHTML = '';
                if (data.features && data.features.length > 0) {{
                  data.features.forEach(function(f) {{
                    var p = f.properties || {{}};
                    var coords = f.geometry.coordinates;
                    var title = p.name || p.city || p.county || 'Location';
                    var sub = [p.district, p.county, p.state, p.country].filter(Boolean).join(', ');
                    var div = document.createElement('div');
                    div.className = 'suggestion-item';
                    div.innerHTML = '<strong>' + title + '</strong>' + (sub ? '<span class="suggestion-sub">' + sub + '</span>' : '');
                    div.onclick = function() {{
                      map.setView([coords[1], coords[0]], 15);
                      updateCoords();
                      inputEl.value = title + (p.state ? ', ' + p.state : '');
                      suggBox.style.display = 'none';
                    }};
                    suggBox.appendChild(div);
                  }});
                  suggBox.style.display = 'block';
                }} else {{
                  suggBox.style.display = 'none';
                }}
              }} catch (e) {{
                suggBox.style.display = 'none';
              }}
            }}

            async function searchPlace() {{
              var q = inputEl.value.trim();
              if (!q) return;
              suggBox.style.display = 'none';
              try {{
                var res = await fetch('https://photon.komoot.io/api/?q=' + encodeURIComponent(q) + '&limit=1&lang=en');
                var data = await res.json();
                if (data.features && data.features.length > 0) {{
                  var c = data.features[0].geometry.coordinates;
                  map.setView([c[1], c[0]], 15);
                  updateCoords();
                  return;
                }}
                var res2 = await fetch('https://geocoding-api.open-meteo.com/v1/search?name=' + encodeURIComponent(q) + '&count=1&language=en&format=json');
                var data2 = await res2.json();
                if (data2.results && data2.results.length > 0) {{
                  var r = data2.results[0];
                  map.setView([r.latitude, r.longitude], 14);
                  updateCoords();
                }} else {{
                  alert('Place not found. Try adding the district or state name.');
                }}
              }} catch (e) {{
                alert('Search error. Please try again.');
              }}
            }}

            inputEl.addEventListener('keydown', function(e) {{
              if (e.key === 'Enter') searchPlace();
            }});
            map.on('click', function() {{ suggBox.style.display = 'none'; }});
          </script>
        </body>
        </html>
        """
        components.html(map_html, height=440)

        col_lat, col_lon, col_btn = st.columns([1.2, 1.2, 1.2])
        with col_lat:
            new_lat = st.number_input("Latitude", value=float(start_lat), format="%.5f", key="confirm_lat_input")
        with col_lon:
            new_lon = st.number_input("Longitude", value=float(start_lon), format="%.5f", key="confirm_lon_input")
        with col_btn:
            st.write("")
            st.write("")
            if st.button("✅ Confirm This Location", type="primary", use_container_width=True):
                st.session_state.map_lat = float(new_lat)
                st.session_state.map_lon = float(new_lon)
                st.session_state.show_map = False
                st.rerun()

# 3. Setup card below the map
with st.expander("⚙️ " + T["sec1"] + " · " + T["sec2"] + " · " + T["sec3"], expanded=True):
    col_loc, col_area, col_soil = st.columns([1.2, 1, 1.2])

    lat, lon, loc_label = 22.44, 88.43, "Sonarpur, West Bengal, India"

    with col_loc:
        st.markdown(f"**{T['sec1']}**")
        if loc_mode == "🗺️ Pick Location on Map":
            lat = st.session_state.map_lat
            lon = st.session_state.map_lon
            loc_label = reverse_geocode(lat, lon)
            custom_name = st.text_input("Optional: Edit Locality Name", value=loc_label)
            if custom_name.strip():
                loc_label = custom_name.strip()
            st.success(f"📍 {loc_label}\n({lat:.4f}, {lon:.4f})")
        elif loc_mode == "📍 Use My Exact GPS Location":
            st.caption("Allow browser location permission when prompted.")
            loc_data = get_geolocation()
            if loc_data and "coords" in loc_data:
                lat = loc_data["coords"]["latitude"]
                lon = loc_data["coords"]["longitude"]
                loc_label = reverse_geocode(lat, lon)
                st.success(f"📍 {loc_label}\n({lat:.4f}, {lon:.4f})")
            else:
                st.info("Waiting for GPS... Or switch to Map / Search.")
        elif loc_mode == "🔍 Search City / District":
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
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(T["avg_temp"], f"{avg_temp} °C")
    c2.metric(T["humidity"], f"{humidity} %")
    c3.metric(T["est_rain"], f"{est_rainfall} mm")
    c4.metric(T["land_area"], f"{acres:.2f} acres")

    # 7-Day Weather & Spraying Advisory
    st.markdown(f"#### 🌦️ {T['weather7']}")
    spray_tips = get_spray_advisories(forecast_df)
    st.markdown(
        '<div class="adv-card">' + "<br>".join([f"• {t}" for t in spray_tips]) + "</div>",
        unsafe_allow_html=True,
    )
    if forecast_df is not None and not forecast_df.empty:
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    if sg_ok:
        st.markdown(f"#### 🪨 {T['soil_title']}")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Soil Texture", sg_data["texture"])
        s2.metric("Organic Carbon", f"{sg_data['soc_g_kg']} g/kg" if sg_data["soc_g_kg"] is not None else "N/A")
        s3.metric("Nitrogen (Total)", f"{sg_data['n_g_kg']} g/kg" if sg_data["n_g_kg"] is not None else "N/A")
        s4.metric("CEC (Fertility)", f"{sg_data['cec']} cmol/kg" if sg_data["cec"] is not None else "N/A")
        st.caption(
            f"Composition: Clay {sg_data['clay_pct']}% · Sand {sg_data['sand_pct']}% · Silt {sg_data['silt_pct']}% "
            f"· Bulk Density: {sg_data['bulk_density']} g/cm³  |  Phosphorus (P) & Potassium (K) use regional baselines."
        )

    # Fertilizer & Soil pH Adjustment Tips
    soil_tips = get_soil_adjustment_tips(
        custom_ph, soil_n, soil["P"], soil["K"],
        sg_data["soc_g_kg"] if sg_ok else None
    )
    st.markdown(f"#### 🧪 {T['fert_title']}")
    st.markdown(
        '<div class="tip-card">' + "<br>".join([f"• {t}" for t in soil_tips]) + "</div>",
        unsafe_allow_html=True,
    )

    if api_ok:
        st.caption("Weather source: Open-Meteo / wttr.in live API | Soil baseline: ISRIC SoilGrids | Market prices: AGMARKNET averages")
    else:
        st.warning(f"Could not reach live weather API ({api_err}); using seasonal regional defaults.")

    st.divider()
    st.subheader(f"🏆 {T['top6']}")

    rows, chart_rows = [], []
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

        default_cost = econ["cost"] * acres
        default_rev = econ["yield"] * econ["price"] * acres
        default_profit = default_rev - default_cost

        with st.expander(
            f"#{rank}  {disp_name}  —  {T['profit']}: ₹{default_profit:,.0f}  |  {guide['duration']}  |  Risk: {risk_level}",
            expanded=(rank <= 2),
        ):
            with st.container():
                st.caption(f"💡 **{T['override']}** (updates profit live below)")
                ov1, ov2 = st.columns(2)
                with ov1:
                    adj_price = st.number_input(
                        "Local Mandi Price (₹/quintal)",
                        min_value=100,
                        value=int(econ["price"]),
                        step=100,
                        key=f"price_{crop}",
                    )
                with ov2:
                    adj_yield = st.number_input(
                        "Expected Yield (quintals/acre)",
                        min_value=1.0,
                        value=float(econ["yield"]),
                        step=1.0,
                        key=f"yield_{crop}",
                    )

            total_cost = econ["cost"] * acres
            total_rev = adj_yield * adj_price * acres
            net_profit = total_rev - total_cost

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(T["invest"], f"₹{total_cost:,.0f}")
            m2.metric(T["rev"], f"₹{total_rev:,.0f}")
            m3.metric(T["profit"], f"₹{net_profit:,.0f}")
            m4.metric(T["cycle"], guide["duration"])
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

    st.divider()
    st.subheader(f"📈 {T['chart_title']}")
    st.bar_chart(pd.DataFrame(chart_rows).set_index("Crop"), height=340)

    st.divider()
    st.subheader(f"🔍 {T['compare_title']}")
    df_rows = pd.DataFrame(rows)
    st.dataframe(df_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader(f"📥 {T['dl_title']}")
    dl1, dl2, dl3 = st.columns(3)
    report_txt = build_text_report(loc_label, lat, lon, acres, avg_temp, humidity, est_rainfall, custom_ph, soil_tips, rows)
    with dl1:
        st.download_button(
            T["dl_txt"],
            data=report_txt.encode("utf-8"),
            file_name=f"crop_plan_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            T["dl_csv"],
            data=df_rows.to_csv(index=False).encode("utf-8"),
            file_name=f"crop_comparison_{datetime.now().strftime('%Y%m%d')}.csv",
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

# ---------------- FLOATING AI ASSISTANT BUBBLE (ALWAYS VISIBLE) ----------------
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

with st.popover("🌿", help="AI Farming Assistant"):
    st.markdown("**🌱 AI Farming Assistant**")
    st.caption("Ask about crops, fertilizer, irrigation, or market tips.")

    chat_container = st.container(height=320)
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
