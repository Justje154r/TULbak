"""
Flight Delay Prediction — Webová aplikace s mapou
==================================================
Spuštění: python app.py
Otevřete: http://localhost:5000
"""

import os, json, pickle
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from catboost import CatBoostClassifier

# =============================================
# CESTY — funguje odkudkoliv
# =============================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "web_data")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

# =============================================
# NAČTENÍ DAT
# =============================================

print("Načítání dat...")
model = CatBoostClassifier()
model.load_model(f"{DATA_DIR}/model.cbm")

with open(f"{DATA_DIR}/encoding_maps.pkl", "rb") as f:
    encoding_maps = pickle.load(f)
with open(f"{DATA_DIR}/metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
with open(f"{DATA_DIR}/airports.json", "r", encoding="utf-8") as f:
    airports = json.load(f)
with open(f"{DATA_DIR}/routes.json", "r", encoding="utf-8") as f:
    routes = json.load(f)
with open(f"{DATA_DIR}/schedule.json", "r", encoding="utf-8") as f:
    schedule = json.load(f)
with open(f"{DATA_DIR}/route_distances.pkl", "rb") as f:
    route_distances = pickle.load(f)

# Statistiky pro grafy
stats_path = os.path.join(DATA_DIR, "stats.json")
if os.path.exists(stats_path):
    with open(stats_path, "r", encoding="utf-8") as f:
        chart_stats = json.load(f)
    print(f"✓ Statistiky načteny")
else:
    chart_stats = {}

# MLP model (volitelné)
mlp_path = os.path.join(DATA_DIR, "mlp_model.pkl")
MLP_MODEL = None
MLP_SCALER = None
MLP_FEATURES = None
MLP_THRESHOLD = 0.5
MLP_METRICS = {}
if os.path.exists(mlp_path):
    with open(mlp_path, "rb") as f:
        mlp_data = pickle.load(f)
    MLP_MODEL = mlp_data["model"]
    MLP_SCALER = mlp_data["scaler"]
    MLP_FEATURES = mlp_data["feature_cols"]
    MLP_THRESHOLD = mlp_data["threshold"]
    MLP_METRICS = mlp_data["metrics"]
    print(f"✓ MLP model načten (accuracy: {MLP_METRICS.get('accuracy')}%, AUC: {MLP_METRICS.get('auc')})")
else:
    print(f"⚠ MLP model nenalezen — spusťte train_mlp.py")
    print(f"⚠ stats.json nenalezen — spusťte prepare_web_data.py znovu")

# AviationStack API (volitelné)
AVIATIONSTACK_KEY = os.environ.get("AVIATIONSTACK_KEY", "3fee4f64ead43709ce11aa99d0e17164")

# Claude AI Bot (volitelné — vložte svůj klíč)
ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# IATA mapování
iata_path = os.path.join(DATA_DIR, "iata_mapping.json")
IATA_TO_CODE = {}
CODE_TO_IATA = {}
if os.path.exists(iata_path):
    with open(iata_path, "r", encoding="utf-8") as f:
        IATA_TO_CODE = json.load(f)
    c2i_path = os.path.join(DATA_DIR, "code_to_iata.json")
    if os.path.exists(c2i_path):
        with open(c2i_path, "r", encoding="utf-8") as f:
            CODE_TO_IATA = json.load(f)
    print(f"✓ IATA mapování: {len(IATA_TO_CODE)} letišť")
else:
    print(f"⚠ iata_mapping.json nenalezen — spusťte prepare_web_data.py")

# Reverse carrier: IATA name → our code
CARRIER_IATA_TO_CODE = {}

GLOBAL_MEAN = meta["global_mean"]
THRESHOLD = meta["threshold"]
SVATKY = [pd.to_datetime(s) for s in meta["svatky"]]
WEATHER_MED = meta["weather_medians"]
TRAFFIC_MED = meta["traffic_medians"]
CARRIER_NAMES = meta.get("carrier_names", {})

# BTS standard mapping (po načtení CARRIER_NAMES)
_BTS_IATA = {"AA":"0","AS":"1","B6":"2","DL":"3","F9":"4","G4":"5","HA":"6",
             "MQ":"7","NK":"8","OO":"9","QX":"10","UA":"11","WN":"12","YV":"13","YX":"14"}
for iata, code in _BTS_IATA.items():
    if code in CARRIER_NAMES:
        CARRIER_IATA_TO_CODE[iata] = code

print(f"✓ Načteno: {len(airports)} letišť, {len(routes)} tras, {len(schedule):,} rozvrh")
try:
    cat_idx = model.get_cat_feature_indices()
    cat_names = [model.feature_names_[i] for i in cat_idx]
    print(f"  Model features: {len(model.feature_names_)}")
    print(f"  Cat features: {cat_names}")
except Exception as e:
    print(f"  Model info error: {e}")
if CARRIER_NAMES:
    print(f"  Dopravci: {CARRIER_NAMES}")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# =============================================
# PREDIKČNÍ FUNKCE
# =============================================
def compute_features(origin, dest, carrier, date_str, dep_hour):
    dt = pd.to_datetime(date_str)
    month = dt.month
    day_of_week = dt.dayofweek + 1
    day_of_month = dt.day
    hodina_priletu = min(dep_hour + 3, 23)
    cast_dne = 0 if dep_hour <= 5 else (1 if dep_hour <= 11 else (2 if dep_hour <= 17 else 3))
    vikend = 1 if day_of_week in [6, 7] else 0
    season_map = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
    rocni_obdobi = season_map.get(month, 0)
    pondelni_patek = 1 if day_of_week in [1, 5] else 0

    svatek = 0; obdobi_svatku = 0
    for s in SVATKY:
        diff = abs((dt - s).days)
        if diff == 0: svatek = 1
        if diff <= 2: obdobi_svatku = 1

    ot = WEATHER_MED.get("origin_temp", 15); op = WEATHER_MED.get("origin_prcp", 0)
    ow = WEATHER_MED.get("origin_wspd", 12); opr = WEATHER_MED.get("origin_pres", 1015)
    oc = WEATHER_MED.get("origin_cloud_cover", 50)
    dt2 = WEATHER_MED.get("dest_temp", 15); dp = WEATHER_MED.get("dest_prcp", 0)
    dw = WEATHER_MED.get("dest_wspd", 12); dpr = WEATHER_MED.get("dest_pres", 1015)
    dc = WEATHER_MED.get("dest_cloud_cover", 50)

    om = int(ot<0); os_ = int(op>0); oss = int(op>5); ov = int(ow>25); osv = int(ow>40)
    oz = int(oc>80); osp = om+os_+ov+oz
    dm = int(dt2<0); ds_ = int(dp>0); dss = int(dp>5); dv = int(dw>25); dsv = int(dw>40)
    dz = int(dc>80); dsp = dm+ds_+dv+dz

    rz = abs(dt2-ot); mv = max(ow,dw); ms = max(op,dp)
    msp = max(osp,dsp); csp = osp+dsp; obsp = int(osp>0 and dsp>0)

    spicka = int(dep_hour in [6,7,8,9,16,17,18,19])
    sps = msp*spicka; noc = int(dep_hour in [22,23,0,1,2,3,4,5])
    vn = int(mv>20)*noc; spv = msp*vikend
    on = int(op>0 and ot<2); dn = int(dp>0 and dt2<2); nm = int(on or dn)
    ob = int(ow>30 and op>2); db = int(dw>30 and dp>2)

    rk = f"{origin}_{dest}"
    ri = route_distances.get(rk, {"distance": 1000, "elapsed": 180})
    distance = ri["distance"]; elapsed = ri["elapsed"]
    kv = 0 if distance<=500 else (1 if distance<=1000 else (2 if distance<=2000 else 3))
    dlh = elapsed/60

    so = str(origin); sd = str(dest); sc = str(carrier)
    features = {
        "month": month, "day_of_week": day_of_week, "day_of_month": day_of_month,
        "op_unique_carrier": sc, "origin": so, "dest": sd,
        "distance": distance, "crs_elapsed_time": elapsed,
        "hodina_odletu": dep_hour, "hodina_priletu": hodina_priletu,
        "cast_dne": cast_dne, "vikend": vikend, "rocni_obdobi": rocni_obdobi,
        "svatek": svatek, "obdobi_svatku": obdobi_svatku, "pondelni_patek": pondelni_patek,
        "origin_temp": ot, "origin_prcp": op, "origin_wspd": ow,
        "origin_pres": opr, "origin_cloud_cover": oc,
        "origin_mraz": om, "origin_srazky": os_, "origin_silne_srazky": oss,
        "origin_vitr": ov, "origin_silny_vitr": osv, "origin_zatazeno": oz,
        "origin_spatne_pocasi": osp,
        "dest_temp": dt2, "dest_prcp": dp, "dest_wspd": dw,
        "dest_pres": dpr, "dest_cloud_cover": dc,
        "dest_mraz": dm, "dest_srazky": ds_, "dest_silne_srazky": dss,
        "dest_vitr": dv, "dest_silny_vitr": dsv, "dest_zatazeno": dz,
        "dest_spatne_pocasi": dsp,
        "rozdil_teplot": rz, "max_vitr": mv, "max_srazky": ms,
        "max_spatne_pocasi": msp, "celkove_spatne_pocasi": csp, "oba_spatne_pocasi": obsp,
        "spatne_pocasi_spicka": sps, "vitr_v_noci": vn, "spatne_pocasi_vikend": spv,
        "origin_namraza": on, "dest_namraza": dn, "namraza": nm,
        "origin_boure": ob, "dest_boure": db,
        "pocet_letu_hodina": TRAFFIC_MED.get("pocet_letu_hodina", 50),
        "pocet_letu_dest_hodina": TRAFFIC_MED.get("pocet_letu_dest_hodina", 50),
        "kategorie_vzdalenosti": kv, "doba_letu_hodiny": dlh,
        "vytizenost_origin": 0.5, "vytizenost_dest": 0.5,
        "mira_zpozdeni_origin": encoding_maps["origin"].get(so, GLOBAL_MEAN),
        "mira_zpozdeni_dest": encoding_maps["dest"].get(sd, GLOBAL_MEAN),
        "spolehlivost_dopravce": encoding_maps["carrier"].get(sc, GLOBAL_MEAN),
        "mira_zpozdeni_trasy": encoding_maps["route"].get(f"{so}_{sd}", GLOBAL_MEAN),
        "zpozdeni_dopravce_hodina": encoding_maps["carrier_hour"].get(f"{sc}_{dep_hour}", GLOBAL_MEAN),
        "zpozdeni_origin_dow": encoding_maps["origin_dow"].get(f"{so}_{day_of_week}", GLOBAL_MEAN),
        "zpozdeni_origin_mesic": encoding_maps["origin_month"].get(f"{so}_{month}", GLOBAL_MEAN),
    }
    return features

def predict_flight(origin, dest, carrier, date_str, dep_hour):
    features = compute_features(origin, dest, carrier, date_str, dep_hour)
    df_pred = _prepare_df_for_model([features])
    proba = float(model.predict_proba(df_pred)[0][1])
    return round(proba * 100, 1)

def predict_batch(flights_list, date_str):
    """Batch predikce — mnohem rychlejší než po jednom."""
    if not flights_list:
        return []
    rows = []
    for f in flights_list:
        rows.append(compute_features(f["origin"], f["dest"], f["carrier"], date_str, f["hour"]))
    df_pred = _prepare_df_for_model(rows)
    probas = model.predict_proba(df_pred)[:, 1]
    return [round(float(p) * 100, 1) for p in probas]

def _prepare_df_for_model(rows):
    """Připraví DataFrame se správnými typy pro CatBoost."""
    df_pred = pd.DataFrame(rows)
    try:
        model_feature_names = model.feature_names_
        cat_indices = model.get_cat_feature_indices()
        cat_names = set(model_feature_names[i] for i in cat_indices)
    except Exception:
        cat_names = set()
    for col in df_pred.columns:
        if col in cat_names:
            df_pred[col] = df_pred[col].astype(str)
        else:
            df_pred[col] = pd.to_numeric(df_pred[col], errors='coerce').fillna(0).astype(float)
    try:
        df_pred = df_pred[model_feature_names]
    except Exception:
        pass
    return df_pred

def predict_mlp(origin, dest, carrier, date_str, dep_hour):
    """Predikce pomocí MLP neuronové sítě."""
    if not MLP_MODEL:
        return None
    features = compute_features(origin, dest, carrier, date_str, dep_hour)
    # MLP potřebuje jen numerické features (bez cat) + target-encoded
    df_pred = pd.DataFrame([features])
    # Přidat target-encoded sloupce pod MLP názvy
    so, sd, sc = str(origin), str(dest), str(carrier)
    df_pred["te_origin"] = encoding_maps["origin"].get(so, GLOBAL_MEAN)
    df_pred["te_dest"] = encoding_maps["dest"].get(sd, GLOBAL_MEAN)
    df_pred["te_carrier"] = encoding_maps["carrier"].get(sc, GLOBAL_MEAN)
    df_pred["te_route"] = encoding_maps["route"].get(f"{so}_{sd}", GLOBAL_MEAN)
    # Vybrat jen MLP features
    available = [c for c in MLP_FEATURES if c in df_pred.columns]
    missing = [c for c in MLP_FEATURES if c not in df_pred.columns]
    for c in missing:
        df_pred[c] = 0
    df_pred = df_pred[MLP_FEATURES].fillna(0).astype(float)
    scaled = MLP_SCALER.transform(df_pred)
    proba = float(MLP_MODEL.predict_proba(scaled)[0][1])
    return round(proba * 100, 1)

def predict_mlp_batch(flights_list, date_str):
    """Batch MLP predikce."""
    if not MLP_MODEL or not flights_list:
        return [None] * len(flights_list)
    rows = []
    for f in flights_list:
        features = compute_features(f["origin"], f["dest"], f["carrier"], date_str, f["hour"])
        so, sd, sc = str(f["origin"]), str(f["dest"]), str(f["carrier"])
        features["te_origin"] = encoding_maps["origin"].get(so, GLOBAL_MEAN)
        features["te_dest"] = encoding_maps["dest"].get(sd, GLOBAL_MEAN)
        features["te_carrier"] = encoding_maps["carrier"].get(sc, GLOBAL_MEAN)
        features["te_route"] = encoding_maps["route"].get(f"{so}_{sd}", GLOBAL_MEAN)
        rows.append(features)
    df_pred = pd.DataFrame(rows)
    for c in MLP_FEATURES:
        if c not in df_pred.columns:
            df_pred[c] = 0
    df_pred = df_pred[MLP_FEATURES].fillna(0).astype(float)
    scaled = MLP_SCALER.transform(df_pred)
    probas = MLP_MODEL.predict_proba(scaled)[:, 1]
    return [round(float(p) * 100, 1) for p in probas]

# =============================================
# ROUTES
# =============================================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/airports")
def api_airports():
    # Jen letiště se souřadnicemi
    result = {k: v for k, v in airports.items() if "lat" in v}
    return jsonify(result)

@app.route("/api/routes")
def api_routes():
    """Vrátí trasy s filtrováním."""
    airline = request.args.get("airline", "")
    origin = request.args.get("origin", "")
    dest = request.args.get("dest", "")
    min_flights = int(request.args.get("min_flights", 50))

    result = []
    for key, r in routes.items():
        if r["total_flights"] < min_flights:
            continue
        if airline and airline not in key:
            continue
        if origin and r["origin"] != origin:
            continue
        if dest and r["dest"] != dest:
            continue
        # Potřebujeme souřadnice obou letišť
        o = airports.get(r["origin"], {})
        d = airports.get(r["dest"], {})
        if "lat" not in o or "lat" not in d:
            continue
        result.append({
            **r,
            "origin_lat": o["lat"], "origin_lon": o["lon"],
            "dest_lat": d["lat"], "dest_lon": d["lon"],
            "origin_city": o.get("city", r["origin"]),
            "dest_city": d.get("city", r["dest"]),
        })

    return jsonify(result)

@app.route("/api/schedule")
def api_schedule():
    """Rozvrh letů pro danou trasu/letiště/datum — batch predikce."""
    origin = request.args.get("origin", "")
    dest = request.args.get("dest", "")
    airline = request.args.get("airline", "")
    date = request.args.get("date", "2024-07-15")

    # Filtrování
    filtered = []
    for s in schedule:
        if origin and s["origin"] != origin: continue
        if dest and s["dest"] != dest: continue
        if airline and s["carrier"] != airline: continue
        filtered.append(s)

    # Limit — bez filtru max 200
    if not origin and not dest and not airline:
        filtered = filtered[:200]

    # Batch predikce (1 volání modelu místo stovek)
    probas = predict_batch(filtered, date)

    result = []
    for s, prob in zip(filtered, probas):
        o = airports.get(s["origin"], {})
        d = airports.get(s["dest"], {})
        result.append({
            **s,
            "carrier_name": CARRIER_NAMES.get(s["carrier"], s["carrier"]),
            "probability": prob,
            "delayed": prob >= THRESHOLD * 100,
            "origin_city": o.get("city", s["origin"]),
            "dest_city": d.get("city", s["dest"]),
        })

    result.sort(key=lambda x: x["probability"])
    return jsonify(result)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    use_model = data.get("model", "catboost")  # "catboost" nebo "mlp"
    try:
        if use_model == "mlp" and MLP_MODEL:
            prob = predict_mlp(data["origin"], data["dest"], data["carrier"], data["date"], int(data["hour"]))
            threshold = MLP_THRESHOLD * 100
            model_name = "MLP Neural Network"
            model_metrics = MLP_METRICS
        else:
            prob = predict_flight(data["origin"], data["dest"], data["carrier"], data["date"], int(data["hour"]))
            threshold = THRESHOLD * 100
            model_name = "CatBoost Ensemble"
            model_metrics = {"accuracy": 79.9, "auc": 0.7345}

        rk = f"{data['origin']}_{data['dest']}"
        ri = routes.get(rk, {})
        return jsonify({
            "probability": prob,
            "delayed": prob >= threshold,
            "threshold": threshold,
            "model": model_name,
            "model_metrics": model_metrics,
            "route_info": {
                "distance": ri.get("distance", 0),
                "delay_rate": ri.get("delay_rate", 0),
                "total_flights": ri.get("total_flights", 0),
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/models")
def api_models():
    """Informace o dostupných modelech."""
    models = {
        "catboost": {
            "name": "CatBoost Ensemble",
            "type": "Gradient Boosting (rozhodovací stromy)",
            "accuracy": 79.9,
            "auc": 0.7345,
            "available": True,
        }
    }
    if MLP_MODEL:
        models["mlp"] = {
            "name": "MLP Neural Network",
            "type": "Neuronová síť (128→64→32)",
            "accuracy": MLP_METRICS.get("accuracy", 0),
            "auc": MLP_METRICS.get("auc", 0),
            "available": True,
        }
    return jsonify(models)

@app.route("/api/safest-route")
def api_safest_route():
    """Najde nejbezpečnější trasy mezi dvěma městy — optimalizováno."""
    origin = request.args.get("from", "")
    dest = request.args.get("to", "")
    date = request.args.get("date", "2024-07-15")

    if not origin or not dest:
        return jsonify({"error": "Zadejte origin a dest"}), 400

    # 1. Přímé lety — batch predikce
    direct_flights = [s for s in schedule if s["origin"] == origin and s["dest"] == dest]
    direct_probas = predict_batch(direct_flights, date)

    direct = []
    for s, prob in zip(direct_flights, direct_probas):
        o = airports.get(s["origin"], {})
        d = airports.get(s["dest"], {})
        direct.append({
            **s,
            "carrier_name": CARRIER_NAMES.get(s["carrier"], s["carrier"]),
            "probability": prob,
            "delayed": prob >= THRESHOLD * 100,
            "type": "direct",
            "origin_city": o.get("city", s["origin"]),
            "dest_city": d.get("city", s["dest"]),
        })
    direct.sort(key=lambda x: x["probability"])

    # 2. Přestupy — najít huby které mají trasy z origin i do dest
    # Místo hardcoded IATA kódů hledáme v reálných datech
    possible_hubs = set()
    origin_dests = set()
    hub_sources = set()
    for rk in routes:
        parts = rk.split("_")
        if parts[0] == origin:
            origin_dests.add(parts[1])
        if parts[1] == dest:
            hub_sources.add(parts[0])
    possible_hubs = origin_dests & hub_sources
    possible_hubs.discard(origin)
    possible_hubs.discard(dest)

    # Vybrat max 15 hubů s nejvíce lety
    hub_flights = {}
    for h in possible_hubs:
        r1 = routes.get(f"{origin}_{h}", {})
        r2 = routes.get(f"{h}_{dest}", {})
        hub_flights[h] = min(r1.get("total_flights", 0), r2.get("total_flights", 0))
    top_hubs = sorted(hub_flights, key=hub_flights.get, reverse=True)[:15]

    # Připravit batch pro všechny huby najednou
    conn_batch = []
    conn_meta = []
    for hub in top_hubs:
        seg1 = [s for s in schedule if s["origin"] == origin and s["dest"] == hub]
        seg2 = [s for s in schedule if s["origin"] == hub and s["dest"] == dest]
        if not seg1 or not seg2:
            continue
        best1 = min(seg1, key=lambda x: x["hour"])
        best2 = [s for s in seg2 if s["hour"] >= best1["hour"] + 3]
        if not best2:
            continue
        best2 = min(best2, key=lambda x: x["hour"])
        conn_batch.append({"origin": origin, "dest": hub, "carrier": best1["carrier"], "hour": best1["hour"]})
        conn_batch.append({"origin": hub, "dest": dest, "carrier": best2["carrier"], "hour": best2["hour"]})
        conn_meta.append({"hub": hub, "best1": best1, "best2": best2})

    # Batch predikce pro všechny segmenty najednou
    conn_probas = predict_batch(conn_batch, date)

    connections = []
    for i, cm in enumerate(conn_meta):
        p1 = conn_probas[i * 2]
        p2 = conn_probas[i * 2 + 1]
        combined = round((p1 + p2) / 2, 1)

        o = airports.get(origin, {}); h = airports.get(cm["hub"], {}); d = airports.get(dest, {})
        connections.append({
            "type": "connection",
            "hub": cm["hub"],
            "hub_city": h.get("city", cm["hub"]),
            "probability": combined,
            "delayed": combined >= THRESHOLD * 100,
            "leg1": {
                "origin": origin, "dest": cm["hub"],
                "carrier": cm["best1"]["carrier"], "hour": cm["best1"]["hour"],
                "carrier_name": CARRIER_NAMES.get(cm["best1"]["carrier"], cm["best1"]["carrier"]),
                "probability": p1,
                "origin_city": o.get("city", origin),
                "dest_city": h.get("city", cm["hub"]),
            },
            "leg2": {
                "origin": cm["hub"], "dest": dest,
                "carrier": cm["best2"]["carrier"], "hour": cm["best2"]["hour"],
                "carrier_name": CARRIER_NAMES.get(cm["best2"]["carrier"], cm["best2"]["carrier"]),
                "probability": p2,
                "origin_city": h.get("city", cm["hub"]),
                "dest_city": d.get("city", dest),
            },
        })

    connections.sort(key=lambda x: x["probability"])

    return jsonify({
        "origin": origin,
        "dest": dest,
        "date": date,
        "direct": direct[:10],
        "connections": connections[:5],
    })

@app.route("/api/carriers")
def api_carriers():
    return jsonify(CARRIER_NAMES if CARRIER_NAMES else {c: c for c in meta["carriers"]})

@app.route("/api/stats")
def api_stats():
    return jsonify(chart_stats)

@app.route("/api/iata-mapping")
def api_iata_mapping():
    return jsonify({"iata_to_code": IATA_TO_CODE, "code_to_iata": CODE_TO_IATA})

@app.route("/api/real-flights")
def api_real_flights():
    """Reálné lety + predikce + alternativy."""
    if not AVIATIONSTACK_KEY:
        return jsonify({"error": "AVIATIONSTACK_KEY není nastaven. Přidejte klíč do app.py nebo env."}), 400

    dep = request.args.get("dep", "").upper()
    arr = request.args.get("arr", "").upper()

    if not dep or len(dep) < 2:
        return jsonify({"error": "Zadejte IATA kód letiště (např. JFK)"}), 400

    import requests as req
    params = {
        "access_key": AVIATIONSTACK_KEY,
        "dep_iata": dep,
        "flight_status": "scheduled",
        "limit": 50,
    }
    if arr:
        params["arr_iata"] = arr

    try:
        resp = req.get("http://api.aviationstack.com/v1/flights", params=params, timeout=10)
        data = resp.json()

        if "error" in data:
            return jsonify({"error": data["error"].get("message", str(data["error"]))}), 400

        flights = []
        predict_queue = []

        for f in data.get("data", []):
            dep_info = f.get("departure", {})
            arr_info = f.get("arrival", {})
            airline_info = f.get("airline", {})
            dep_iata = dep_info.get("iata", "")
            arr_iata = arr_info.get("iata", "")
            airline_iata = airline_info.get("iata", "")
            dep_time_str = dep_info.get("scheduled", "")

            # Parse čas
            dep_hour = 12
            dep_date = "2024-07-15"
            if dep_time_str:
                try:
                    from datetime import datetime as dt
                    parsed = dt.fromisoformat(dep_time_str.replace("Z", "+00:00").replace("+00:00", ""))
                    dep_hour = parsed.hour
                    dep_date = parsed.strftime("%Y-%m-%d")
                except:
                    pass

            # Map na naše kódy
            origin_code = IATA_TO_CODE.get(dep_iata, "")
            dest_code = IATA_TO_CODE.get(arr_iata, "")
            carrier_code = CARRIER_IATA_TO_CODE.get(airline_iata, "")

            flight_data = {
                "flight": f.get("flight", {}).get("iata", ""),
                "airline": airline_info.get("name", ""),
                "airline_iata": airline_iata,
                "dep_airport": dep_iata,
                "arr_airport": arr_iata,
                "dep_time": dep_time_str,
                "dep_hour": dep_hour,
                "dep_date": dep_date,
                "status": f.get("flight_status", ""),
                "can_predict": bool(origin_code and dest_code and carrier_code),
                "origin_code": origin_code,
                "dest_code": dest_code,
                "carrier_code": carrier_code,
                "probability": None,
                "delayed": None,
            }

            if flight_data["can_predict"]:
                predict_queue.append({
                    "origin": origin_code,
                    "dest": dest_code,
                    "carrier": carrier_code,
                    "hour": dep_hour,
                })

            flights.append(flight_data)

        # Batch predikce
        if predict_queue:
            dep_date = flights[0]["dep_date"] if flights else "2024-07-15"
            probas = predict_batch(predict_queue, dep_date)
            qi = 0
            for fl in flights:
                if fl["can_predict"]:
                    fl["probability"] = probas[qi]
                    fl["delayed"] = probas[qi] >= THRESHOLD * 100
                    qi += 1

        # Najít alternativy pro vysokorizikové lety
        for fl in flights:
            if fl["probability"] is not None and fl["probability"] >= 30 and fl["can_predict"]:
                alts = []
                for s in schedule:
                    if s["origin"] == fl["origin_code"] and s["dest"] == fl["dest_code"] and s["carrier"] != fl["carrier_code"]:
                        alts.append(s)
                if alts:
                    alt_probas = predict_batch(alts[:5], fl["dep_date"])
                    best_alts = sorted(zip(alts, alt_probas), key=lambda x: x[1])[:3]
                    fl["alternatives"] = []
                    for alt_s, alt_p in best_alts:
                        if alt_p < fl["probability"]:
                            fl["alternatives"].append({
                                "carrier": CARRIER_NAMES.get(alt_s["carrier"], alt_s["carrier"]),
                                "hour": alt_s["hour"],
                                "probability": alt_p,
                            })

        return jsonify({
            "flights": flights,
            "count": len(flights),
            "predicted": sum(1 for f in flights if f["probability"] is not None),
            "source": "AviationStack API + ML predikce",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/stats")
def stats_page():
    return render_template("stats.html")

@app.route("/api/chat", methods=["POST"])
def api_chat():
    """AI asistent pro výběr letu."""
    if not ANTHROPIC_KEY:
        return jsonify({"error": "ANTHROPIC_API_KEY není nastaven v app.py"}), 400

    import requests as req
    data = request.json
    user_msg = data.get("message", "")
    history = data.get("history", [])

    carrier_list = ", ".join(sorted(CARRIER_NAMES.values()))
    airport_sample = ", ".join(f"{iata} ({airports.get(code,{}).get('city','')})" for iata, code in list(IATA_TO_CODE.items())[:30])

    system_prompt = f"""Jsi asistent pro predikci zpoždění letů v USA. Pomáháš uživateli najít nejlepší let.

KLÍČOVÉ POZNATKY Z DAT (2.5M letů 2024):
- Ranní lety (5:00-9:00) mají výrazně méně zpoždění než večerní
- Pátek a čtvrtek jsou nejhorší dny, sobota nejlepší
- Léto (červen-srpen) má více zpoždění
- Nejspolehlivější dopravci: HA (Hawaiian), OO (SkyWest)
- Nejméně spolehliví: NK (Spirit), F9 (Frontier), B6 (JetBlue)

DOPRAVCI: {carrier_list}
LETIŠTĚ: {airport_sample}

PRAVIDLA:
1. Ptej se odkud, kam, kdy chce letět
2. Doporuč čas a dopravce na základě dat
3. Buď stručný a přátelský, odpovídej v jazyce uživatele
4. Když doporučuješ, uveď proč"""

    messages = [{"role": h["role"], "content": h["content"]} for h in history]
    messages.append({"role": "user", "content": user_msg})

    try:
        resp = req.post("https://api.anthropic.com/v1/messages",
            headers={"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": "claude-sonnet-4-20250514", "max_tokens": 500, "system": system_prompt, "messages": messages},
            timeout=30)
        result = resp.json()
        if "error" in result:
            return jsonify({"error": result["error"].get("message", str(result["error"]))}), 400
        reply = "".join(b["text"] for b in result.get("content", []) if b.get("type") == "text")
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Lokálně: python app.py spustí Flask dev server
    # Produkčně (Railway/Docker): gunicorn importuje 'app' a běží přes WSGI
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"\n{'='*50}")
    print(f"  Flight Delay Prediction")
    print(f"  Listening on 0.0.0.0:{port}")
    if ANTHROPIC_KEY:
        print(f"  AI Bot: aktivní")
    if os.environ.get("AVIATIONSTACK_KEY"):
        print(f"  Live data: aktivní")
    print(f"{'='*50}\n")
    app.run(host="0.0.0.0", port=port, debug=debug)
    