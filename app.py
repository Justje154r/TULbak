"""
Flight Delay Prediction — Webová aplikace
==========================================
Spuštění: python app.py
Otevřete: http://localhost:5000
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, jsonify

from catboost import CatBoostClassifier

# =============================================
# NAČTENÍ ARTEFAKTŮ
# =============================================
ARTIFACTS_DIR = "web_artifacts"

print("Načítání modelu a artefaktů...")

# Model
model = CatBoostClassifier()
model.load_model(f"{ARTIFACTS_DIR}/catboost_v5.cbm")

# Encoding mapy
with open(f"{ARTIFACTS_DIR}/encoding_maps.pkl", "rb") as f:
    encoding_maps = pickle.load(f)

# Metadata
with open(f"{ARTIFACTS_DIR}/metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

# Vzdálenosti tras
with open(f"{ARTIFACTS_DIR}/route_distances.pkl", "rb") as f:
    route_distances = pickle.load(f)

GLOBAL_MEAN = meta["global_mean"]
THRESHOLD = meta["threshold"]
SVATKY = [pd.to_datetime(s) for s in meta["svatky"]]
WEATHER_MED = meta["weather_medians"]
TRAFFIC_MED = meta["traffic_medians"]

print(f"✓ Model načten ({len(meta['airports'])} letišť, {len(meta['carriers'])} dopravců)")

# =============================================
# FLASK APP
# =============================================
app = Flask(__name__)


def compute_features(origin, dest, carrier, date_str, dep_hour):
    """Spočítá všechny příznaky pro jeden let."""
    dt = pd.to_datetime(date_str)
    month = dt.month
    day_of_week = dt.dayofweek + 1  # 1=Po, 7=Ne
    day_of_month = dt.day

    # Časové příznaky
    hodina_priletu = min(dep_hour + 3, 23)  # odhad
    cast_dne = 0 if dep_hour <= 5 else (1 if dep_hour <= 11 else (2 if dep_hour <= 17 else 3))
    vikend = 1 if day_of_week in [6, 7] else 0
    season_map = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                  6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    rocni_obdobi = season_map.get(month, 0)
    pondelni_patek = 1 if day_of_week in [1, 5] else 0

    # Svátky
    svatek = 0
    obdobi_svatku = 0
    for s in SVATKY:
        diff = abs((dt - s).days)
        if diff == 0:
            svatek = 1
        if diff <= 2:
            obdobi_svatku = 1

    # Počasí (mediánové hodnoty — v produkci by se stahovala reálná data)
    origin_temp = WEATHER_MED.get("origin_temp", 15)
    origin_prcp = WEATHER_MED.get("origin_prcp", 0)
    origin_wspd = WEATHER_MED.get("origin_wspd", 12)
    origin_pres = WEATHER_MED.get("origin_pres", 1015)
    origin_cloud = WEATHER_MED.get("origin_cloud_cover", 50)
    dest_temp = WEATHER_MED.get("dest_temp", 15)
    dest_prcp = WEATHER_MED.get("dest_prcp", 0)
    dest_wspd = WEATHER_MED.get("dest_wspd", 12)
    dest_pres = WEATHER_MED.get("dest_pres", 1015)
    dest_cloud = WEATHER_MED.get("dest_cloud_cover", 50)

    # Binární počasí
    origin_mraz = int(origin_temp < 0)
    origin_srazky = int(origin_prcp > 0)
    origin_silne_srazky = int(origin_prcp > 5)
    origin_vitr = int(origin_wspd > 25)
    origin_silny_vitr = int(origin_wspd > 40)
    origin_zatazeno = int(origin_cloud > 80)
    origin_spatne = origin_mraz + origin_srazky + origin_vitr + origin_zatazeno

    dest_mraz = int(dest_temp < 0)
    dest_srazky = int(dest_prcp > 0)
    dest_silne_srazky = int(dest_prcp > 5)
    dest_vitr = int(dest_wspd > 25)
    dest_silny_vitr = int(dest_wspd > 40)
    dest_zatazeno = int(dest_cloud > 80)
    dest_spatne = dest_mraz + dest_srazky + dest_vitr + dest_zatazeno

    # Kombinované počasí
    rozdil_teplot = abs(dest_temp - origin_temp)
    max_vitr = max(origin_wspd, dest_wspd)
    max_srazky = max(origin_prcp, dest_prcp)
    max_spatne = max(origin_spatne, dest_spatne)
    celkove_spatne = origin_spatne + dest_spatne
    oba_spatne = int(origin_spatne > 0 and dest_spatne > 0)

    # Interakce počasí × čas
    spicka = int(dep_hour in [6, 7, 8, 9, 16, 17, 18, 19])
    spatne_pocasi_spicka = max_spatne * spicka
    noc = int(dep_hour in [22, 23, 0, 1, 2, 3, 4, 5])
    vitr_v_noci = int(max_vitr > 20) * noc
    spatne_pocasi_vikend = max_spatne * vikend
    origin_namraza = int(origin_prcp > 0 and origin_temp < 2)
    dest_namraza = int(dest_prcp > 0 and dest_temp < 2)
    namraza = int(origin_namraza or dest_namraza)
    origin_boure = int(origin_wspd > 30 and origin_prcp > 2)
    dest_boure = int(dest_wspd > 30 and dest_prcp > 2)

    # Vytíženost (mediánové)
    pocet_letu_hodina = TRAFFIC_MED.get("pocet_letu_hodina", 50)
    pocet_letu_dest_hodina = TRAFFIC_MED.get("pocet_letu_dest_hodina", 50)

    # Trasa
    route_key = f"{origin}_{dest}"
    route_info = route_distances.get(route_key, {"distance": 1000, "elapsed": 180})
    distance = route_info["distance"]
    crs_elapsed_time = route_info["elapsed"]

    kat_vzd = 0 if distance <= 500 else (1 if distance <= 1000 else (2 if distance <= 2000 else 3))
    doba_letu_hodiny = crs_elapsed_time / 60

    vytizenost_origin = 0.5  # normalizovaná
    vytizenost_dest = 0.5

    # Target-encoded příznaky (z uložených map)
    s_o = str(origin)
    s_d = str(dest)
    s_c = str(carrier)

    mira_origin = encoding_maps["origin"].get(s_o, GLOBAL_MEAN)
    mira_dest = encoding_maps["dest"].get(s_d, GLOBAL_MEAN)
    spolehlivost = encoding_maps["carrier"].get(s_c, GLOBAL_MEAN)
    mira_trasy = encoding_maps["route"].get(f"{s_o}_{s_d}", GLOBAL_MEAN)
    zpozd_carrier_hour = encoding_maps["carrier_hour"].get(f"{s_c}_{dep_hour}", GLOBAL_MEAN)
    zpozd_origin_dow = encoding_maps["origin_dow"].get(f"{s_o}_{day_of_week}", GLOBAL_MEAN)
    zpozd_origin_month = encoding_maps["origin_month"].get(f"{s_o}_{month}", GLOBAL_MEAN)

    # Sestavení feature vectoru — MUSÍ odpovídat pořadí v tréninku!
    features = {
        "month": month,
        "day_of_week": day_of_week,
        "day_of_month": day_of_month,
        "op_unique_carrier": str(carrier),
        "origin": str(origin),
        "dest": str(dest),
        "distance": distance,
        "crs_elapsed_time": crs_elapsed_time,
        "hodina_odletu": dep_hour,
        "hodina_priletu": hodina_priletu,
        "cast_dne": cast_dne,
        "vikend": vikend,
        "rocni_obdobi": rocni_obdobi,
        "svatek": svatek,
        "obdobi_svatku": obdobi_svatku,
        "pondelni_patek": pondelni_patek,
        "origin_temp": origin_temp,
        "origin_prcp": origin_prcp,
        "origin_wspd": origin_wspd,
        "origin_pres": origin_pres,
        "origin_cloud_cover": origin_cloud,
        "origin_mraz": origin_mraz,
        "origin_srazky": origin_srazky,
        "origin_silne_srazky": origin_silne_srazky,
        "origin_vitr": origin_vitr,
        "origin_silny_vitr": origin_silny_vitr,
        "origin_zatazeno": origin_zatazeno,
        "origin_spatne_pocasi": origin_spatne,
        "dest_temp": dest_temp,
        "dest_prcp": dest_prcp,
        "dest_wspd": dest_wspd,
        "dest_pres": dest_pres,
        "dest_cloud_cover": dest_cloud,
        "dest_mraz": dest_mraz,
        "dest_srazky": dest_srazky,
        "dest_silne_srazky": dest_silne_srazky,
        "dest_vitr": dest_vitr,
        "dest_silny_vitr": dest_silny_vitr,
        "dest_zatazeno": dest_zatazeno,
        "dest_spatne_pocasi": dest_spatne,
        "rozdil_teplot": rozdil_teplot,
        "max_vitr": max_vitr,
        "max_srazky": max_srazky,
        "max_spatne_pocasi": max_spatne,
        "celkove_spatne_pocasi": celkove_spatne,
        "oba_spatne_pocasi": oba_spatne,
        "spatne_pocasi_spicka": spatne_pocasi_spicka,
        "vitr_v_noci": vitr_v_noci,
        "spatne_pocasi_vikend": spatne_pocasi_vikend,
        "origin_namraza": origin_namraza,
        "dest_namraza": dest_namraza,
        "namraza": namraza,
        "origin_boure": origin_boure,
        "dest_boure": dest_boure,
        "pocet_letu_hodina": pocet_letu_hodina,
        "pocet_letu_dest_hodina": pocet_letu_dest_hodina,
        "kategorie_vzdalenosti": kat_vzd,
        "doba_letu_hodiny": doba_letu_hodiny,
        "vytizenost_origin": vytizenost_origin,
        "vytizenost_dest": vytizenost_dest,
        "mira_zpozdeni_origin": mira_origin,
        "mira_zpozdeni_dest": mira_dest,
        "spolehlivost_dopravce": spolehlivost,
        "mira_zpozdeni_trasy": mira_trasy,
        "zpozdeni_dopravce_hodina": zpozd_carrier_hour,
        "zpozdeni_origin_dow": zpozd_origin_dow,
        "zpozdeni_origin_mesic": zpozd_origin_month,
    }

    # Důležité faktory pro zobrazení
    factors = []
    if mira_trasy > GLOBAL_MEAN * 1.3:
        factors.append(("Trasa s vyšším rizikem zpoždění", "negative"))
    elif mira_trasy < GLOBAL_MEAN * 0.7:
        factors.append(("Trasa s nízkým rizikem", "positive"))

    if spolehlivost > GLOBAL_MEAN * 1.3:
        factors.append(("Dopravce s častějšími zpožděními", "negative"))
    elif spolehlivost < GLOBAL_MEAN * 0.7:
        factors.append(("Spolehlivý dopravce", "positive"))

    if spicka:
        factors.append(("Let v dopravní špičce", "negative"))
    if obdobi_svatku:
        factors.append(("Období svátku — vyšší vytíženost", "negative"))
    if vikend:
        factors.append(("Víkendový let", "neutral"))
    if celkove_spatne > 0:
        factors.append(("Nepříznivé počasí", "negative"))
    if distance > 2000:
        factors.append(("Dlouhý let (>2000 mil)", "neutral"))

    if not factors:
        factors.append(("Standardní podmínky", "positive"))

    return features, factors


@app.route("/")
def index():
    """Hlavní stránka."""
    return render_template(
        "index.html",
        airports=meta["airports"],
        airport_names=meta["airport_names"],
        carriers=meta["carriers"],
        carrier_names=meta.get("carrier_names", {}),
    )


@app.route("/predict", methods=["POST"])
def predict():
    """API endpoint pro predikci."""
    try:
        data = request.json
        origin = data["origin"]
        dest = data["dest"]
        carrier = data["carrier"]
        date_str = data["date"]
        dep_hour = int(data["hour"])

        if origin == dest:
            return jsonify({"error": "Origin a destinace nemohou být stejné!"})

        features, factors = compute_features(origin, dest, carrier, date_str, dep_hour)

        # Sestavit DataFrame pro model
        df_pred = pd.DataFrame([features])

        # Predikce
        proba = model.predict_proba(df_pred)[0][1]
        prediction = int(proba >= THRESHOLD)

        return jsonify({
            "probability": round(float(proba) * 100, 1),
            "prediction": prediction,
            "threshold": THRESHOLD * 100,
            "factors": factors,
            "route_info": {
                "distance": features["distance"],
                "flight_hours": round(features["doba_letu_hodiny"], 1),
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/api/routes/<origin>")
def get_destinations(origin):
    """Vrátí dostupné destinace pro dané letiště."""
    dests = set()
    for key in route_distances:
        o, d = key.split("_")
        if o == str(origin):
            dests.add(d)
    return jsonify(sorted(list(dests)))


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  Flight Delay Prediction — Web App")
    print("  http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, port=5000)