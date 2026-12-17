import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import requests
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from streamlit_js_eval import get_geolocation

st.set_page_config(page_title="Smart Crop Advisor", page_icon="🌱", layout="wide")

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

# Approximate Indian regional soil profiles (reference: ISRIC SoilGrids & Indian soil zones)
REGIONAL_SOIL = {
    "East India (Alluvial / Deltaic - WB, Bihar, Odisha, Assam)": {"N": 80, "P": 45, "K": 45, "ph": 6.2},
    "North India (Indo-Gangetic Plains - UP, Punjab, Haryana)": {"N": 90, "P": 50, "K": 50, "ph": 7.2},
    "West India (Black / Arid - Maharashtra, Gujarat, Rajasthan)": {"N": 60, "P": 40, "K": 55, "ph": 7.5},
    "South India (Red / Laterite - TN, Karnataka, AP, Telangana, Kerala)": {"N": 70, "P": 42, "K": 48, "ph": 6.4},
    "Central India (Mixed Black & Red - MP, Chhattisgarh)": {"N": 68, "P": 44, "K": 42, "ph": 6.8},
}

# Approximate per-acre cost (INR), yield (quintals/acre), and mandi price (INR/quintal)
# Reference: AGMARKNET market trends & typical Indian cultivation averages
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
    # 1. Try BigDataCloud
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

    # 2. Fallback to OpenStreetMap Nominatim
    url = "https://nominatim.openstreetmap.org/reverse"
    params = {"lat": lat, "lon": lon, "format": "json", "zoom": 18, "addressdetails": 1}
    res = requests.get(url, params=params, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=8)
    res.raise_for_status()
    addr = res.json().get("address", {})
    place = (
        addr.get("locality")
        or addr.get("quarter")
        or addr.get("neighbourhood")
        or addr.get("suburb")
        or addr.get("hamlet")
        or addr.get("village")
        or addr.get("town")
        or addr.get("city")
        or addr.get("county")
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
    """Simple USDA-style texture label from SoilGrids % values."""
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
    """Fetches topsoil (0–5 cm) properties from ISRIC SoilGrids REST API."""
    try:
        url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
        params = [
            ("lat", round(lat, 4)),
            ("lon", round(lon, 4)),
            ("property", "phh2o"),
            ("property", "nitrogen"),
            ("property", "soc"),
            ("property", "clay"),
            ("property", "sand"),
            ("property", "silt"),
            ("property", "cec"),
            ("property", "bdod"),
            ("depth", "0-5cm"),
            ("value", "mean"),
        ]
        headers = {"User-Agent": "SmartCropAdvisor/1.0"}
        res = requests.get(url, params=params, headers=headers, timeout=12)
        res.raise_for_status()
        layers = res.json().get("properties", {}).get("layers", [])

        raw = {}
        for layer in layers:
            name = layer["name"]
            val = layer["depths"][0]["values"].get("mean")
            if val is not None:
                raw[name] = val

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

        profile = {
            "ph": ph,
            "n_g_kg": n_g_kg,
            "est_n_index": est_n_index,
            "soc_g_kg": soc_g_kg,
            "clay_pct": clay_pct,
            "sand_pct": sand_pct,
            "silt_pct": silt_pct,
            "cec": cec,
            "bulk_density": bulk_density,
            "texture": classify_soil_texture(clay_pct, sand_pct, silt_pct),
        }
        return profile, True, ""
    except Exception as e:
        return None, False, str(e)

@st.cache_data(ttl=3600)
def _fetch_open_meteo(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": round(lat, 3),
        "longitude": round(lon, 3),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "current": "relative_humidity_2m",
        "timezone": "auto",
        "forecast_days": 7,
    }
    res = requests.get(url, params=params, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=10)
    res.raise_for_status()
    data = res.json()
    tmax = np.mean(data["daily"]["temperature_2m_max"])
    tmin = np.mean(data["daily"]["temperature_2m_min"])
    avg_temp = (tmax + tmin) / 2
    humidity = data.get("current", {}).get("relative_humidity_2m", 68)
    weekly_rain = np.sum(data["daily"]["precipitation_sum"])
    return float(avg_temp), float(humidity), float(weekly_rain)

@st.cache_data(ttl=3600)
def _fetch_wttr(lat, lon):
    url = f"https://wttr.in/{round(lat, 3)},{round(lon, 3)}?format=j1"
    res = requests.get(url, headers={"User-Agent": "SmartCropAdvisor/1.0"}, timeout=10)
    res.raise_for_status()
    data = res.json()
    current = data["current_condition"][0]
    avg_temp = float(current["temp_C"])
    humidity = float(current["humidity"])
    weekly_rain = sum(float(h.get("precipMM", 0)) for day in data.get("weather", [])[:3] for h in day.get("hourly", [])) * (7 / 3)
    return avg_temp, humidity, weekly_rain

def get_weather_outlook(lat, lon):
    """Tries Open-Meteo first, falls back to wttr.in, then seasonal defaults."""
    month = datetime.now().month
    def scale_rain(weekly_rain):
        if month in [6, 7, 8, 9]:
            return max(180.0, weekly_rain * 10)
        elif month in [10, 11, 12, 1, 2]:
            return max(55.0, weekly_rain * 6)
        return max(110.0, weekly_rain * 8)

    for fetcher in (_fetch_open_meteo, _fetch_wttr):
        try:
            avg_temp, humidity, weekly_rain = fetcher(lat, lon)
            return round(avg_temp, 1), round(humidity, 1), round(scale_rain(weekly_rain), 1), True, ""
        except Exception as e:
            last_err = str(e)
    return 25.0, 68.0, 120.0, False, last_err

def explain_crop(crop, user_vals):
    """Generate plain-language reasons why a crop is suitable or risky."""
    ideal = crop_profiles.get(crop, {})
    suitable_reasons, risk_reasons = [], []
    if not ideal:
        return suitable_reasons, risk_reasons

    # Temperature check
    t_diff = user_vals["temperature"] - ideal["temperature"]
    if abs(t_diff) <= 4:
        suitable_reasons.append(f"Temperature ({user_vals['temperature']}°C) closely matches the crop's ideal range (~{ideal['temperature']:.1f}°C).")
    elif t_diff > 4:
        risk_reasons.append(f"Heat risk: local temperature ({user_vals['temperature']}°C) is warmer than ideal (~{ideal['temperature']:.1f}°C).")
    else:
        risk_reasons.append(f"Cool-weather risk: local temperature ({user_vals['temperature']}°C) is lower than ideal (~{ideal['temperature']:.1f}°C).")

    # Rainfall check
    r_ratio = user_vals["rainfall"] / max(ideal["rainfall"], 1)
    if 0.65 <= r_ratio <= 1.45:
        suitable_reasons.append(f"Estimated seasonal rainfall ({user_vals['rainfall']} mm) fits water needs (~{ideal['rainfall']:.0f} mm).")
    elif r_ratio < 0.65:
        risk_reasons.append(f"Water shortage risk: estimated rainfall ({user_vals['rainfall']} mm) is below typical need (~{ideal['rainfall']:.0f} mm); irrigation will likely be needed.")
    else:
        risk_reasons.append(f"Excess moisture risk: expected rainfall ({user_vals['rainfall']} mm) is above ideal (~{ideal['rainfall']:.0f} mm); ensure good drainage.")

    # Soil pH check
    p_diff = user_vals["ph"] - ideal["ph"]
    if abs(p_diff) <= 0.8:
        suitable_reasons.append(f"Soil pH ({user_vals['ph']}) is well-suited (~{ideal['ph']:.1f}).")
    else:
        side = "more alkaline" if p_diff > 0 else "more acidic"
        risk_reasons.append(f"Soil pH gap: soil ({user_vals['ph']}) is {side} than ideal (~{ideal['ph']:.1f}).")

    # Nutrient check
    low_nutrients = []
    for n_key, n_name in [("N", "Nitrogen"), ("P", "Phosphorus"), ("K", "Potassium")]:
        if user_vals[n_key] < ideal[n_key] * 0.75:
            low_nutrients.append(n_name)
    if low_nutrients:
        risk_reasons.append(f"Soil nutrient risk: baseline may be low in {', '.join(low_nutrients)}; light fertilizer supplementation recommended.")
    else:
        suitable_reasons.append("Soil nutrient baseline (N-P-K) is adequate for this crop.")

    return suitable_reasons, risk_reasons

# ---------------- UI ----------------
st.title("🌱 Smart Crop & Profit Advisor")
st.caption("Built for farmers—no soil lab report needed. Enter your location and land area to get ranked crop options, profit estimates, and clear risk explanations.")

with st.sidebar:
    st.header("1. Your Farmland")
    loc_mode = st.radio(
        "How do you want to set location?",
        [
            "🗺️ Pick Location on Map",
            "📍 Use My Exact GPS Location",
            "🔍 Search City / District",
            "🧭 Enter GPS Coordinates",
        ],
    )

    lat, lon, loc_label = 22.44, 88.43, "Sonarpur, West Bengal, India"

    if loc_mode == "🗺️ Pick Location on Map":
        st.caption("Click **Open Smooth Interactive Map** in the main area, drag under the pin, enter the live coordinates shown on the pill, and press **Confirm This Location**.")
        if "map_lat" not in st.session_state:
            st.session_state.map_lat = 22.44
            st.session_state.map_lon = 88.43
        lat = st.session_state.map_lat
        lon = st.session_state.map_lon
        loc_label = reverse_geocode(lat, lon)
        custom_name = st.text_input("Optional: Edit Locality Name", value=loc_label)
        if custom_name.strip():
            loc_label = custom_name.strip()
        st.success(f"Confirmed Location:\n{loc_label}\n({lat:.4f}, {lon:.4f})")
    elif loc_mode == "📍 Use My Exact GPS Location":
        st.caption("Click Allow when your browser asks for location permission (works best on mobile or Chrome).")
        loc_data = get_geolocation()
        if loc_data and "coords" in loc_data:
            lat = loc_data["coords"]["latitude"]
            lon = loc_data["coords"]["longitude"]
            loc_label = reverse_geocode(lat, lon)
            st.success(f"Exact Location Found:\n{loc_label}\n({lat:.4f}, {lon:.4f})")
        else:
            st.info("Waiting for GPS permission... If blocked, try 'Pick Location on Map'.")
    elif loc_mode == "🔍 Search City / District":
        city_input = st.text_input("Enter town, district, or city", value="Kolkata")
        if city_input:
            found_lat, found_lon, found_name = geocode_city(city_input)
            if found_lat is not None:
                lat, lon, loc_label = found_lat, found_lon, found_name
                st.success(f"Found: {loc_label}")
            else:
                st.warning("Location not found. Using default coordinates.")
    else:
        lat = st.number_input("Latitude", value=22.44, format="%.4f")
        lon = st.number_input("Longitude", value=88.43, format="%.4f")
        loc_label = reverse_geocode(lat, lon)

    st.header("2. Land Area")
    area_val = st.number_input("Area", min_value=0.1, value=2.0, step=0.5)
    area_unit = st.selectbox("Unit", ["Acres", "Hectares", "Bigha (approx 0.33 acre)"])
    if area_unit == "Hectares":
        acres = area_val * 2.471
    elif "Bigha" in area_unit:
        acres = area_val * 0.33
    else:
        acres = area_val

    st.header("3. Soil Profile (Auto-Detected)")
    region = st.selectbox("Fallback Regional Soil Zone", list(REGIONAL_SOIL.keys()))
    soil = REGIONAL_SOIL[region]

    sg_data, sg_ok, sg_err = get_soilgrids_profile(lat, lon)
    if sg_ok and sg_data["ph"] is not None:
        st.success(f"SoilGrids Satellite Data Loaded — **{sg_data['texture']}**")
        st.caption(
            f"pH: {sg_data['ph']} | Organic Carbon: {sg_data['soc_g_kg']} g/kg | "
            f"Clay/Sand/Silt: {sg_data['clay_pct']}% / {sg_data['sand_pct']}% / {sg_data['silt_pct']}%"
        )
        default_ph = float(sg_data["ph"])
        soil_n = sg_data["est_n_index"] if sg_data["est_n_index"] is not None else soil["N"]
    else:
        st.caption(f"Using regional baseline (SoilGrids API unavailable: {sg_err}).")
        default_ph = float(soil["ph"])
        soil_n = soil["N"]

    custom_ph = st.slider("Soil pH (adjust if you have a lab/meter reading)", 4.5, 9.0, default_ph, 0.1)

    run_btn = st.button("Analyze My Farmland", type="primary", use_container_width=True)

if loc_mode == "🗺️ Pick Location on Map":
    if "show_map" not in st.session_state:
        st.session_state.show_map = False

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
        st.subheader("🗺️ Drag the Map Under the Red Pin (Swiggy / Rapido Style)")
        st.caption("1) Drag/zoom smoothly—the pin stays locked in the center and coordinates update live.  2) Copy the coordinates into the box below and click **Confirm This Location**.")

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
            .center-pin {{
              position: absolute;
              top: 50%;
              left: 50%;
              transform: translate(-50%, -100%);
              z-index: 1000;
              pointer-events: none;
              font-size: 38px;
              filter: drop-shadow(0 3px 4px rgba(0,0,0,0.45));
            }}
            .coord-box {{
              position: absolute;
              bottom: 14px;
              left: 50%;
              transform: translateX(-50%);
              z-index: 1000;
              background: rgba(17, 24, 39, 0.9);
              color: #fff;
              padding: 8px 16px;
              border-radius: 999px;
              font-size: 14px;
              font-weight: 600;
              box-shadow: 0 4px 12px rgba(0,0,0,0.3);
              white-space: nowrap;
            }}
          </style>
        </head>
        <body>
          <div id="map"></div>
          <div class="center-pin">📍</div>
          <div class="coord-box" id="coords">{start_lat:.5f}, {start_lon:.5f}</div>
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
          </script>
        </body>
        </html>
        """
        components.html(map_html, height=460)

        col_lat, col_lon, col_btn = st.columns([1.2, 1.2, 1.2])
        with col_lat:
            new_lat = st.number_input("Latitude (from pill above)", value=float(start_lat), format="%.5f")
        with col_lon:
            new_lon = st.number_input("Longitude (from pill above)", value=float(start_lon), format="%.5f")
        with col_btn:
            st.write("")
            st.write("")
            if st.button("✅ Confirm This Location", type="primary", use_container_width=True):
                st.session_state.map_lat = new_lat
                st.session_state.map_lon = new_lon
                st.session_state.show_map = False
                st.rerun()

if run_btn:
    with st.spinner("Fetching weather outlook, SoilGrids data, and analyzing crops..."):
        avg_temp, humidity, est_rainfall, api_ok, api_err = get_weather_outlook(lat, lon)
        user_vals = {
            "N": soil_n,
            "P": soil["P"],
            "K": soil["K"],
            "temperature": avg_temp,
            "humidity": humidity,
            "ph": custom_ph,
            "rainfall": est_rainfall,
        }

        X_input = np.array([[
            user_vals["N"], user_vals["P"], user_vals["K"],
            user_vals["temperature"], user_vals["humidity"],
            user_vals["ph"], user_vals["rainfall"]
        ]])

        probs = model.predict_proba(X_input)[0]
        classes = model.classes_
        ranked_idx = np.argsort(probs)[::-1]

    st.subheader(f"📊 Farmland & Seasonal Outlook — {loc_label}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Temperature", f"{avg_temp} °C")
    c2.metric("Humidity", f"{humidity} %")
    c3.metric("Est. 4–5 Mo Rainfall", f"{est_rainfall} mm")
    c4.metric("Land Area", f"{acres:.2f} acres")

    if sg_ok:
        st.markdown("#### 🪨 Topsoil Profile (ISRIC SoilGrids, 0–5 cm)")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Soil Texture", sg_data["texture"])
        s2.metric("Organic Carbon", f"{sg_data['soc_g_kg']} g/kg" if sg_data["soc_g_kg"] is not None else "N/A")
        s3.metric("Nitrogen (Total)", f"{sg_data['n_g_kg']} g/kg" if sg_data["n_g_kg"] is not None else "N/A")
        s4.metric("CEC (Fertility)", f"{sg_data['cec']} cmol/kg" if sg_data["cec"] is not None else "N/A")
        st.caption(
            f"Composition: Clay {sg_data['clay_pct']}% · Sand {sg_data['sand_pct']}% · Silt {sg_data['silt_pct']}% "
            f"· Bulk Density: {sg_data['bulk_density']} g/cm³  |  Phosphorus (P) & Potassium (K) use regional baselines."
        )

    if api_ok:
        st.caption("Weather source: Open-Meteo / wttr.in live API | Soil baseline: ISRIC SoilGrids | Market prices: AGMARKNET averages")
    else:
        st.warning(f"Could not reach live weather API ({api_err}); using seasonal regional defaults.")

    st.divider()
    st.subheader("🏆 Top 6 Recommended Crops (Ranked by Suitability & Profit)")

    rows = []
    top_crops = ranked_idx[:6]
    for rank, idx in enumerate(top_crops, start=1):
        crop = classes[idx]
        suit_score = probs[idx] * 100
        econ = CROP_ECONOMICS.get(crop, {"cost": 15000, "yield": 15, "price": 3000})
        total_cost = econ["cost"] * acres
        total_rev = econ["yield"] * econ["price"] * acres
        net_profit = total_rev - total_cost

        suit_reasons, risk_reasons = explain_crop(crop, user_vals)
        risk_level = "Low" if len(risk_reasons) == 0 else ("Medium" if len(risk_reasons) == 1 else "High")

        rows.append({
            "Rank": rank,
            "Crop": crop.title(),
            "Match Score (%)": round(suit_score, 1),
            "Risk Level": risk_level,
            "Est. Investment (₹)": round(total_cost),
            "Est. Revenue (₹)": round(total_rev),
            "Est. Net Profit (₹)": round(net_profit),
        })

        with st.expander(f"#{rank}  {crop.title()}  —  Est. Net Profit: ₹{net_profit:,.0f}  |  Risk: {risk_level}", expanded=(rank <= 2)):
            m1, m2, m3 = st.columns(3)
            m1.metric("Est. Investment", f"₹{total_cost:,.0f}")
            m2.metric("Est. Market Revenue", f"₹{total_rev:,.0f}")
            m3.metric("Est. Net Profit", f"₹{net_profit:,.0f}")

            st.markdown("**✅ Why it's suitable:**")
            for r in suit_reasons:
                st.write(f"- {r}")

            if risk_reasons:
                st.markdown("**⚠️ Actual risk factors:**")
                for r in risk_reasons:
                    st.write(f"- {r}")
            else:
                st.success("No major climate or soil mismatches detected for this crop.")

    st.divider()
    st.subheader("🔍 Compare All Top Recommendations")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.info("Note: Market prices, yields, and soil baselines are approximate estimates for decision support. Always check your local mandi (AGMARKNET) and local agricultural officer before final sowing.")
else:
    st.info("👈 Set your **Location**, **Land Area**, and **Soil Profile** on the left sidebar, then click **Analyze My Farmland**.")
