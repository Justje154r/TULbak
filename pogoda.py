import pandas as pd
import glob
import os
from datetime import datetime, timedelta
from meteostat import Point, Hourly
import pytz

# --- Airport coordinates ---
AIRPORTS = {
    "JFK": (40.6413, -73.7781),
    "LAX": (33.9416, -118.4085),
    "ORD": (41.9742, -87.9073),
}

TZ = pytz.UTC

os.makedirs("parquet_weather", exist_ok=True)

# Čteme pouze původní části (bez _weather)
files = sorted(
    f for f in glob.glob("parquet_parts/part_*.parquet")
    if "_weather" not in os.path.basename(f)
)

print("Nalezeno částí:", len(files))

# --- Bezpečný parser času (číslo HHMM → hodina/minuta) ---
def parse_time_safe(t):
    """
    Převádí crs_dep_time (např. 935, 5, 2400, 9999)
    do (hour, minute). Vrací None pokud špatný formát.
    """
    try:
        t = int(t)
        if t < 0 or t > 2359:
            return None
        hour = t // 100
        minute = t % 100
        if hour > 23 or minute > 59:
            return None
        return hour, minute
    except:
        return None

def make_dep_datetime(row):
    parsed = parse_time_safe(row["crs_dep_time"])
    if parsed is None:
        return None

    hour, minute = parsed
    dt = pd.to_datetime(row["fl_date"], errors="coerce")
    if pd.isna(dt):
        return None

    return TZ.localize(datetime(dt.year, dt.month, dt.day, hour, minute))

def get_weather_features(row):
    if row["dep_dt"] is None:
        return pd.Series({"temp": None, "wspd": None, "pres": None, "prcp": None})

    origin = row["origin"]
    if origin not in AIRPORTS:
        return pd.Series({"temp": None, "wspd": None, "pres": None, "prcp": None})

    lat, lon = AIRPORTS[origin]
    point = Point(lat, lon)

    start = row["dep_dt"] - timedelta(hours=1)
    end = row["dep_dt"] + timedelta(hours=1)

    data = Hourly(point, start, end).fetch()
    if data.empty:
        return pd.Series({"temp": None, "wspd": None, "pres": None, "prcp": None})

    w = data.iloc[len(data)//2]  # nejbližší čas

    return pd.Series({
        "temp": float(w.get("temp", None)),
        "wspd": float(w.get("wspd", None)),
        "pres": float(w.get("pres", None)),
        "prcp": float(w.get("prcp", None)),
    })


# --- Zpracování všech částí ---
for f in files:
    print("\nZpracovávám:", f)

    df = pd.read_parquet(f)

    # Konverze datumu
    df["fl_date"] = pd.to_datetime(df["fl_date"], errors="coerce")

    # Odebereme řádky bez datumu
    df = df.dropna(subset=["fl_date"])

    # Přidáme dep_dt
    df["dep_dt"] = df.apply(make_dep_datetime, axis=1)

    # Odebereme špatné řádky (např. 2400, 9999)
    df = df.dropna(subset=["dep_dt"])

    # Přidáme počasí
    weather_df = df.apply(get_weather_features, axis=1)

    df = pd.concat([df, weather_df], axis=1)

    out_name = "parquet_weather/" + os.path.basename(f).replace(".parquet", "_weather.parquet")
    df.to_parquet(out_name, index=False)

    print("✔ Uloženo:", out_name)

print("\nHotovo! Nyní můžete spustit model.")
