"""
Příprava dat pro webovou aplikaci s mapou.
Spusťte JEDNOU po tréninku modelu.

Zvládá numericky zakódované sloupce (origin=163 místo 'JFK').
"""

import glob, json, pickle, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

PARQUET_DIR = "../parquet_weather_v2"
RANDOM_SEED = 42
SMOOTHING_FACTOR = 30
OUTPUT_DIR = "web_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================
# Souřadnice hlavních amerických letišť (podle města)
# =============================================
US_CITY_COORDS = {
    "New York, NY": (40.6413, -73.7781), "Los Angeles, CA": (33.9425, -118.4081),
    "Chicago, IL": (41.9742, -87.9073), "Dallas/Fort Worth, TX": (32.8998, -97.0403),
    "Denver, CO": (39.8561, -104.6737), "Atlanta, GA": (33.6407, -84.4277),
    "San Francisco, CA": (37.6213, -122.3790), "Seattle, WA": (47.4502, -122.3088),
    "Las Vegas, NV": (36.0840, -115.1537), "Orlando, FL": (28.4312, -81.3081),
    "Miami, FL": (25.7959, -80.2870), "Boston, MA": (42.3656, -71.0096),
    "Phoenix, AZ": (33.4373, -112.0078), "Minneapolis, MN": (44.8848, -93.2223),
    "Detroit, MI": (42.2162, -83.3554), "Houston, TX": (29.9902, -95.3368),
    "Charlotte, NC": (35.2144, -80.9473), "Newark, NJ": (40.6895, -74.1745),
    "Philadelphia, PA": (39.8744, -75.2424), "San Diego, CA": (32.7338, -117.1933),
    "Washington, DC": (38.8512, -77.0402), "Baltimore, MD": (39.1774, -76.6684),
    "Tampa, FL": (27.9756, -82.5333), "Salt Lake City, UT": (40.7899, -111.9791),
    "Nashville, TN": (36.1263, -86.6774), "Austin, TX": (30.1975, -97.6664),
    "Portland, OR": (45.5898, -122.5951), "Fort Lauderdale, FL": (26.0742, -80.1506),
    "San Antonio, TX": (29.5337, -98.4698), "St. Louis, MO": (38.7487, -90.3700),
    "Kansas City, MO": (39.2976, -94.7139), "Raleigh/Durham, NC": (35.8801, -78.7880),
    "San Jose, CA": (37.3626, -121.9290), "Pittsburgh, PA": (40.4957, -80.2328),
    "Indianapolis, IN": (39.7173, -86.2944), "Cleveland, OH": (41.4058, -81.8539),
    "Columbus, OH": (39.9981, -82.8919), "Cincinnati, OH": (39.0488, -84.6678),
    "Sacramento, CA": (38.6954, -121.5908), "Milwaukee, WI": (42.9472, -87.8966),
    "Honolulu, HI": (21.3187, -157.9224), "Anchorage, AK": (61.1744, -149.9964),
    "New Orleans, LA": (29.9934, -90.2580), "Memphis, TN": (35.0424, -89.9767),
    "Jacksonville, FL": (30.4941, -81.6879), "San Juan, PR": (18.4394, -66.0018),
    "Kahului, HI": (20.8986, -156.4305), "Kona, HI": (19.7388, -156.0456),
    "Lihue, HI": (21.9770, -159.3390), "Richmond, VA": (37.5052, -77.3197),
    "Norfolk, VA": (36.8946, -76.2012), "Buffalo, NY": (42.9405, -78.7322),
    "Hartford, CT": (41.9389, -72.6860), "Providence, RI": (41.7241, -71.4283),
    "Burbank, CA": (34.2007, -118.3585), "Long Beach, CA": (33.8177, -118.1516),
    "Ontario, CA": (34.0560, -117.6012), "Albuquerque, NM": (35.0402, -106.6090),
    "El Paso, TX": (31.8067, -106.3778), "Tucson, AZ": (32.1161, -110.9410),
    "Louisville, KY": (38.1744, -85.7360), "Oklahoma City, OK": (35.3931, -97.6007),
    "Tulsa, OK": (36.1984, -95.8881), "Omaha, NE": (41.3032, -95.8941),
    "Boise, ID": (43.5644, -116.2228), "Birmingham, AL": (33.5629, -86.7535),
    "Little Rock, AR": (34.7294, -92.2243), "Spokane, WA": (47.6199, -117.5338),
    "Reno, NV": (39.4991, -119.7681), "Knoxville, TN": (35.8108, -83.9940),
    "Greenville, SC": (34.8957, -82.2189), "Des Moines, IA": (41.5340, -93.6631),
    "Dayton, OH": (39.9024, -84.2194), "Colorado Springs, CO": (38.8058, -104.7009),
    "Wichita, KS": (37.6499, -97.4331), "Syracuse, NY": (43.1112, -76.1063),
    "Charleston, SC": (32.8986, -80.0405), "Savannah, GA": (32.1276, -81.2021),
    "Palm Springs, CA": (33.8303, -116.5067), "Pensacola, FL": (30.4734, -87.1866),
    "Myrtle Beach, SC": (33.6797, -78.9283), "Rochester, NY": (43.1189, -77.6724),
    "Albany, NY": (42.7483, -73.8029), "West Palm Beach, FL": (26.6832, -80.0956),
    "Fresno, CA": (36.7762, -119.7181), "Lexington, KY": (38.0365, -84.6059),
    "Madison, WI": (43.1399, -89.3375), "Baton Rouge, LA": (30.5328, -91.1499),
    "Asheville, NC": (35.4362, -82.5418), "Huntsville, AL": (34.6372, -86.7751),
    "Key West, FL": (24.5561, -81.7596), "Sarasota, FL": (27.3954, -82.5544),
    "Eugene, OR": (44.1248, -123.2120), "Grand Rapids, MI": (42.8808, -85.5228),
    "Bentonville, AR": (36.2819, -94.3069), "Lubbock, TX": (33.6636, -101.8228),
    "Midland/Odessa, TX": (31.9425, -102.2019), "Amarillo, TX": (35.2194, -101.7060),
    "Corpus Christi, TX": (27.7706, -97.5013), "Harlingen, TX": (26.2285, -97.6544),
    "Laredo, TX": (27.5438, -99.4613), "McAllen, TX": (26.1758, -98.2386),
    "Santa Barbara, CA": (34.4262, -119.8405), "Monterey, CA": (36.5870, -121.8428),
    "Rapid City, SD": (44.0453, -103.0574), "Billings, MT": (45.8077, -108.5429),
    "Missoula, MT": (46.9164, -114.0906), "Great Falls, MT": (47.4822, -111.3707),
    "Kalispell, MT": (48.3105, -114.2560), "Bozeman, MT": (45.7775, -111.1531),
    "Jackson, WY": (43.6073, -110.7377), "Helena, MT": (46.6068, -111.9827),
    "Fargo, ND": (46.9207, -96.8158), "Sioux Falls, SD": (43.5820, -96.7420),
    "Grand Junction, CO": (39.1224, -108.5267), "Hayden, CO": (40.4847, -107.2178),
    "Gunnison, CO": (38.5338, -106.9332), "Eagle, CO": (39.6426, -106.9176),
    "Durango, CO": (37.1515, -107.7537), "Aspen, CO": (39.2232, -106.8688),
    "Montrose, CO": (38.5098, -107.8942),
    "Portland, ME": (43.6462, -70.3087), "Burlington, VT": (44.4720, -73.1533),
    "Manchester, NH": (42.9326, -71.4357), "Bangor, ME": (44.8074, -68.8281),
    "Presque Isle, ME": (46.6890, -68.0438),
    "Nantucket, MA": (41.2531, -70.0604), "Martha's Vineyard, MA": (41.3931, -70.6143),
    "Hyannis, MA": (41.6693, -70.2804), "White Plains, NY": (41.0670, -73.7076),
    "Newburgh, NY": (41.5091, -74.1048), "Ithaca, NY": (42.4915, -76.4584),
    "Islip, NY": (40.7952, -73.1002), "Elmira, NY": (42.1599, -76.8916),
    "Traverse City, MI": (44.7414, -85.5822), "Kalamazoo, MI": (42.2350, -85.5521),
    "Saginaw, MI": (43.5329, -84.0796), "Lansing, MI": (42.7787, -84.5874),
    "Pellston, MI": (45.5709, -84.7917), "Marquette, MI": (46.3536, -87.3954),
    "Iron Mountain, MI": (45.8184, -88.1146), "Escanaba, MI": (45.7227, -87.0937),
    "Green Bay, WI": (44.4851, -88.1298), "Appleton, WI": (44.2581, -88.5191),
    "La Crosse, WI": (43.8790, -91.2566), "Eau Claire, WI": (44.8658, -91.4843),
    "Rhinelander, WI": (45.6312, -89.4675), "Mosinee, WI": (44.7776, -89.6677),
    "Duluth, MN": (46.8420, -92.1937), "Rochester, MN": (44.0890, -92.5000),
    "Brainerd, MN": (46.3983, -94.1372), "Bemidji, MN": (47.5094, -94.9347),
    "International Falls, MN": (48.5662, -93.3981), "Hibbing, MN": (47.3866, -92.8389),
    "Cedar Rapids, IA": (41.8847, -91.7108), "Waterloo, IA": (42.5572, -92.4003),
    "Dubuque, IA": (42.4020, -90.7095), "Mason City, IA": (43.1578, -93.3313),
    "Fort Wayne, IN": (40.9785, -85.1952), "South Bend, IN": (41.7087, -86.3173),
    "Evansville, IN": (38.0370, -87.5324), "Bloomington, IN": (39.1399, -86.6168),
    "Springfield, IL": (39.8441, -89.6779), "Champaign, IL": (40.0384, -88.2781),
    "Peoria, IL": (40.6675, -89.6934), "Decatur, IL": (39.8345, -88.8657),
    "Moline, IL": (41.4485, -90.5075), "Rockford, IL": (42.1954, -89.0972),
    "Santa Fe, NM": (35.6170, -106.0893), "Roswell, NM": (33.3016, -104.5308),
    "Hilo, HI": (19.7214, -155.0485), "Juneau, AK": (58.3550, -134.5763),
    "Fairbanks, AK": (64.8151, -147.8564), "Sitka, AK": (57.0471, -135.3616),
    "Ketchikan, AK": (55.3556, -131.7138), "Nome, AK": (64.5122, -165.4453),
    "Barrow, AK": (71.2854, -156.7660), "Kotzebue, AK": (66.8849, -162.5985),
    "Bethel, AK": (60.7798, -161.8380), "Kodiak, AK": (57.7490, -152.4937),
    "Adak Island, AK": (51.8780, -176.6460), "Dillingham, AK": (59.0447, -158.5057),
    "Cordova, AK": (60.4917, -145.4776), "Valdez, AK": (61.1339, -146.2484),
    "Yakutat, AK": (59.5033, -139.6604), "Gustavus, AK": (58.4253, -135.7074),
    "Petersburg, AK": (56.8017, -132.9453), "Wrangell, AK": (56.4843, -132.3698),
    "Fort Myers, FL": (26.5362, -81.7553), "Daytona Beach, FL": (29.1799, -81.0581),
    "Gainesville, FL": (29.6900, -82.2717), "Tallahassee, FL": (30.3965, -84.3503),
    "Panama City, FL": (30.2121, -85.7959), "Valparaiso, FL": (30.4833, -86.5254),
    "St. Augustine, FL": (29.9592, -81.3394),
}

print("=" * 60)
print("  PŘÍPRAVA DAT PRO WEBOVOU APLIKACI")
print("=" * 60)

# =============================================
# 1. NAČTENÍ DAT
# =============================================
print("\n[1/6] Načítání dat...")
soubory = sorted(glob.glob(f"{PARQUET_DIR}/*.parquet"))
if not soubory:
    print(f"  CHYBA: Žádné parquet soubory v {PARQUET_DIR}")
    exit(1)

dfs = []
for f in soubory:
    df_cast = pd.read_parquet(f)
    if len(df_cast) > 70000:
        df_cast = df_cast.sample(70000, random_state=RANDOM_SEED)
    dfs.append(df_cast)

df = pd.concat(dfs, ignore_index=True)
print(f"  Načteno: {len(df):,} řádků, {len(df.columns)} sloupců")

# =============================================
# Detekce typů — numerické kódy vs. textové
# =============================================
origin_is_numeric = pd.api.types.is_numeric_dtype(df["origin"])
print(f"  Origin typ: {'numerický kód' if origin_is_numeric else 'text (IATA)'}")

# Převod origin/dest na string klíče
df["origin_key"] = df["origin"].astype(str)
df["dest_key"] = df["dest"].astype(str)
df["carrier_key"] = df["op_unique_carrier"].astype(str)

if "delay" not in df.columns:
    df["delay"] = (df["dep_delay"] >= 15).astype(int)

if "crs_dep_time" in df.columns:
    df["hodina_odletu"] = (df["crs_dep_time"] // 100).clip(0, 23).astype(int)

# =============================================
# 2. MAPOVÁNÍ KÓDŮ NA NÁZVY
# =============================================
print("\n[2/6] Mapování kódů na názvy...")

# Origin: code → city name
origin_names = {}
for _, row in df[["origin_key", "origin_city_name"]].drop_duplicates().iterrows():
    origin_names[str(row["origin_key"])] = str(row["origin_city_name"])

# Dest: code → city name
dest_names = {}
for _, row in df[["dest_key", "dest_city_name"]].drop_duplicates().iterrows():
    dest_names[str(row["dest_key"])] = str(row["dest_city_name"])

# Merge — all airport names
all_names = {**origin_names, **dest_names}
print(f"  Mapování: {len(all_names)} letišť")

# Carrier: code → figure out real name from data patterns
carrier_codes = sorted(df["carrier_key"].unique())
# Pokus zjistit reálné názvy dopravců
# V BTS datech 2024 jsou hlavní dopravci:
BTS_CARRIERS_2024 = [
    "AA", "AS", "B6", "DL", "F9", "G4", "HA", "NK",
    "OO", "QX", "UA", "WN", "YV", "YX", "MQ", "OH",
    "9E", "ZW", "PT", "AX"
]
# Pokud je počet dopravců podobný, mapujeme po pořadí; jinak necháme čísla
carrier_names = {}
if len(carrier_codes) <= len(BTS_CARRIERS_2024):
    # Seřadit kódy a namapovat na abecedně seřazené IATA kódy
    # (BTS data jsou obvykle abecedně)
    bts_sorted = sorted(BTS_CARRIERS_2024[:len(carrier_codes)])
    for code, name in zip(sorted(carrier_codes, key=lambda x: int(x) if x.isdigit() else x), bts_sorted):
        carrier_names[code] = name
    print(f"  Dopravci: {carrier_names}")
else:
    for c in carrier_codes:
        carrier_names[c] = f"Carrier {c}"
    print(f"  Dopravci: {len(carrier_codes)} (numerické kódy)")

# =============================================
# 3. LETIŠTĚ SE SOUŘADNICEMI
# =============================================
print("\n[3/6] Zpracování letišť...")

airport_stats = df.groupby("origin_key").agg(
    total_flights=("delay", "count"),
    delayed_flights=("delay", "sum"),
    avg_delay=("dep_delay", "mean"),
).reset_index()

airport_stats["delay_rate"] = (airport_stats["delayed_flights"] / airport_stats["total_flights"] * 100).round(1)
airport_stats["avg_delay"] = airport_stats["avg_delay"].round(1)

airports = {}
found_coords = 0
for _, row in airport_stats.iterrows():
    code = str(row["origin_key"])
    city = all_names.get(code, code)

    ap = {
        "code": code,
        "city": city,
        "display": carrier_names.get(code, city),
        "total_flights": int(row["total_flights"]),
        "delay_rate": float(row["delay_rate"]),
        "avg_delay": float(row["avg_delay"]),
    }

    # Hledat souřadnice podle city name
    if city in US_CITY_COORDS:
        ap["lat"], ap["lon"] = US_CITY_COORDS[city]
        found_coords += 1
    else:
        # Zkusit částečnou shodu
        for ref_city, (lat, lon) in US_CITY_COORDS.items():
            if city.split(",")[0].strip() in ref_city or ref_city.split(",")[0].strip() in city:
                ap["lat"], ap["lon"] = lat, lon
                found_coords += 1
                break

    airports[code] = ap

# Přidat dest-only letiště
for _, row in df[["dest_key", "dest_city_name"]].drop_duplicates().iterrows():
    code = str(row["dest_key"])
    if code not in airports:
        city = str(row["dest_city_name"])
        ap = {"code": code, "city": city, "total_flights": 0, "delay_rate": 0, "avg_delay": 0}
        if city in US_CITY_COORDS:
            ap["lat"], ap["lon"] = US_CITY_COORDS[city]
            found_coords += 1
        airports[code] = ap

print(f"  Letišť celkem: {len(airports)}")
print(f"  Se souřadnicemi: {found_coords}")
without = [a for a in airports.values() if "lat" not in a]
if without:
    print(f"  Bez souřadnic ({len(without)}): {[a['city'] for a in without[:10]]}")

# =============================================
# 4. TRASY + ROZVRH
# =============================================
print("\n[4/6] Zpracování tras a rozvrhu...")

route_stats = df.groupby(["origin_key", "dest_key"]).agg(
    total_flights=("delay", "count"),
    delayed_flights=("delay", "sum"),
    avg_delay=("dep_delay", "mean"),
    distance=("distance", "first"),
    elapsed=("crs_elapsed_time", "median"),
).reset_index()

route_stats["delay_rate"] = (route_stats["delayed_flights"] / route_stats["total_flights"] * 100).round(1)

routes = {}
for _, row in route_stats.iterrows():
    key = f"{row['origin_key']}_{row['dest_key']}"
    routes[key] = {
        "origin": str(row["origin_key"]),
        "dest": str(row["dest_key"]),
        "total_flights": int(row["total_flights"]),
        "delay_rate": float(row["delay_rate"]),
        "avg_delay": round(float(row["avg_delay"]), 1),
        "distance": float(row["distance"]),
        "elapsed": float(row["elapsed"]) if pd.notna(row["elapsed"]) else 180,
    }
print(f"  Tras celkem: {len(routes)}")

# Rozvrh
schedule_data = df.groupby(["origin_key", "dest_key", "carrier_key", "hodina_odletu"]).agg(
    flights_count=("delay", "count"),
    delay_rate=("delay", "mean"),
).reset_index()

schedule_data = schedule_data[schedule_data["flights_count"] >= 10]
schedule_data["delay_rate"] = (schedule_data["delay_rate"] * 100).round(1)

schedule = []
for _, row in schedule_data.iterrows():
    schedule.append({
        "origin": str(row["origin_key"]),
        "dest": str(row["dest_key"]),
        "carrier": str(row["carrier_key"]),
        "hour": int(row["hodina_odletu"]),
        "freq": int(row["flights_count"]),
        "hist_delay_rate": float(row["delay_rate"]),
    })
print(f"  Rozvrh: {len(schedule):,} položek")

# =============================================
# 5. ENCODING MAPY
# =============================================
print("\n[5/6] Výpočet encoding map...")

zakladni = ["month", "day_of_week", "day_of_month", "op_unique_carrier",
            "origin", "dest", "distance", "crs_elapsed_time"]
if "hodina_odletu" in df.columns:
    zakladni.append("hodina_odletu")
cols = [c for c in zakladni if c in df.columns]

X_full = df[cols].copy()
y_full = df["delay"].copy()

X_temp, X_test, y_temp, y_test = train_test_split(
    X_full, y_full, test_size=0.1, random_state=RANDOM_SEED, stratify=y_full)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.111, random_state=RANDOM_SEED, stratify=y_temp)

global_mean = float(y_train.mean())

def compute_smoothed_map(keys, targets, min_samples=30):
    stats = pd.DataFrame({"key": keys, "target": targets})
    agg = stats.groupby("key")["target"].agg(["mean", "count"])
    agg["smoothed"] = (agg["count"] * agg["mean"] + SMOOTHING_FACTOR * global_mean) / (agg["count"] + SMOOTHING_FACTOR)
    agg.loc[agg["count"] < min_samples, "smoothed"] = global_mean
    return agg["smoothed"].to_dict()

train_origin = X_train["origin"].astype(str)
train_dest = X_train["dest"].astype(str)
train_carrier = X_train["op_unique_carrier"].astype(str)
train_hour = X_train["hodina_odletu"].astype(str) if "hodina_odletu" in X_train.columns else pd.Series(["12"]*len(X_train))
train_dow = X_train["day_of_week"].astype(str)
train_month = X_train["month"].astype(str)

encoding_maps = {}
encoding_maps["origin"] = compute_smoothed_map(train_origin.values, y_train.values, 50)
encoding_maps["dest"] = compute_smoothed_map(train_dest.values, y_train.values, 50)
encoding_maps["carrier"] = compute_smoothed_map(train_carrier.values, y_train.values, 100)
encoding_maps["route"] = compute_smoothed_map((train_origin + "_" + train_dest).values, y_train.values, 30)
encoding_maps["carrier_hour"] = compute_smoothed_map((train_carrier + "_" + train_hour).values, y_train.values, 50)
encoding_maps["origin_dow"] = compute_smoothed_map((train_origin + "_" + train_dow).values, y_train.values, 50)
encoding_maps["origin_month"] = compute_smoothed_map((train_origin + "_" + train_month).values, y_train.values, 50)

print(f"  Global mean: {global_mean:.4f}")
print(f"  Encoding maps: {list(encoding_maps.keys())}")

# =============================================
# 5b. STATISTIKY PRO GRAFY
# =============================================
print("\n[5b] Výpočet statistik pro grafy...")

# Zadržky podle dopravce
carrier_stats = df.groupby("carrier_key").agg(
    total=("delay", "count"), delayed=("delay", "sum"), avg_delay=("dep_delay", "mean")
).reset_index()
carrier_stats["delay_rate"] = (carrier_stats["delayed"] / carrier_stats["total"] * 100).round(1)
carrier_stats["avg_delay"] = carrier_stats["avg_delay"].round(1)

stats_by_carrier = []
for _, r in carrier_stats.sort_values("delay_rate", ascending=False).iterrows():
    stats_by_carrier.append({
        "code": r["carrier_key"],
        "name": carrier_names.get(r["carrier_key"], r["carrier_key"]),
        "delay_rate": float(r["delay_rate"]),
        "avg_delay": float(r["avg_delay"]),
        "total": int(r["total"]),
    })

# Zadržky podle měsíce
month_stats = df.groupby("month").agg(
    total=("delay", "count"), delayed=("delay", "sum")
).reset_index()
month_stats["delay_rate"] = (month_stats["delayed"] / month_stats["total"] * 100).round(1)
month_names = ["Led","Úno","Bře","Dub","Kvě","Čer","Čvc","Srp","Zář","Říj","Lis","Pro"]
stats_by_month = []
for _, r in month_stats.sort_values("month").iterrows():
    m = int(r["month"])
    stats_by_month.append({
        "month": m,
        "name": month_names[m-1] if 1 <= m <= 12 else str(m),
        "delay_rate": float(r["delay_rate"]),
        "total": int(r["total"]),
    })

# Zadržky podle dne v týdnu
dow_stats = df.groupby("day_of_week").agg(
    total=("delay", "count"), delayed=("delay", "sum")
).reset_index()
dow_stats["delay_rate"] = (dow_stats["delayed"] / dow_stats["total"] * 100).round(1)
dow_names = ["Po","Út","St","Čt","Pá","So","Ne"]
stats_by_dow = []
for _, r in dow_stats.sort_values("day_of_week").iterrows():
    d = int(r["day_of_week"])
    stats_by_dow.append({
        "dow": d,
        "name": dow_names[d-1] if 1 <= d <= 7 else str(d),
        "delay_rate": float(r["delay_rate"]),
        "total": int(r["total"]),
    })

# Zadržky podle hodiny
hour_stats = df.groupby("hodina_odletu").agg(
    total=("delay", "count"), delayed=("delay", "sum")
).reset_index()
hour_stats["delay_rate"] = (hour_stats["delayed"] / hour_stats["total"] * 100).round(1)
stats_by_hour = []
for _, r in hour_stats.sort_values("hodina_odletu").iterrows():
    stats_by_hour.append({
        "hour": int(r["hodina_odletu"]),
        "delay_rate": float(r["delay_rate"]),
        "total": int(r["total"]),
    })

# Heatmap: hodina × den v týdnu
heatmap_raw = df.groupby(["hodina_odletu", "day_of_week"]).agg(
    total=("delay", "count"), delayed=("delay", "sum")
).reset_index()
heatmap_raw["delay_rate"] = (heatmap_raw["delayed"] / heatmap_raw["total"] * 100).round(1)
heatmap = []
for _, r in heatmap_raw.iterrows():
    heatmap.append({
        "hour": int(r["hodina_odletu"]),
        "dow": int(r["day_of_week"]),
        "delay_rate": float(r["delay_rate"]),
        "total": int(r["total"]),
    })

# Top-10 nejhorších/nejlepších letišť (min 1000 letů)
ap_ranking = df.groupby("origin_key").agg(
    total=("delay", "count"), delayed=("delay", "sum"), avg_delay=("dep_delay", "mean")
).reset_index()
ap_ranking["delay_rate"] = (ap_ranking["delayed"] / ap_ranking["total"] * 100).round(1)
ap_ranking["avg_delay"] = ap_ranking["avg_delay"].round(1)
ap_ranking = ap_ranking[ap_ranking["total"] >= 1000]

top_worst = []
for _, r in ap_ranking.nlargest(10, "delay_rate").iterrows():
    code = str(r["origin_key"])
    top_worst.append({
        "code": code,
        "city": all_names.get(code, code),
        "delay_rate": float(r["delay_rate"]),
        "avg_delay": float(r["avg_delay"]),
        "total": int(r["total"]),
    })

top_best = []
for _, r in ap_ranking.nsmallest(10, "delay_rate").iterrows():
    code = str(r["origin_key"])
    top_best.append({
        "code": code,
        "city": all_names.get(code, code),
        "delay_rate": float(r["delay_rate"]),
        "avg_delay": float(r["avg_delay"]),
        "total": int(r["total"]),
    })

print(f"  Heatmap: {len(heatmap)} buněk, Top-10 worst: {top_worst[0]['city']} ({top_worst[0]['delay_rate']}%)")

chart_stats = {
    "by_carrier": stats_by_carrier,
    "by_month": stats_by_month,
    "by_dow": stats_by_dow,
    "by_hour": stats_by_hour,
    "heatmap": heatmap,
    "top_worst": top_worst,
    "top_best": top_best,
    "total_flights": int(len(df)),
    "total_delayed": int(df["delay"].sum()),
    "global_delay_rate": round(float(df["delay"].mean()) * 100, 1),
}

with open(f"{OUTPUT_DIR}/stats.json", "w", encoding="utf-8") as f:
    json.dump(chart_stats, f, ensure_ascii=False, indent=2)
print(f"  ✓ stats.json")

# =============================================
# 5c. IATA → NUMERICKÝ KÓD MAPPING
# =============================================
print("\n[5c] IATA mapování...")

IATA_TO_CITY = {
    "ATL":"Atlanta, GA","LAX":"Los Angeles, CA","ORD":"Chicago, IL","DFW":"Dallas/Fort Worth, TX",
    "DEN":"Denver, CO","JFK":"New York, NY","SFO":"San Francisco, CA","SEA":"Seattle, WA",
    "LAS":"Las Vegas, NV","MCO":"Orlando, FL","EWR":"Newark, NJ","MIA":"Miami, FL",
    "CLT":"Charlotte, NC","PHX":"Phoenix, AZ","IAH":"Houston, TX","BOS":"Boston, MA",
    "MSP":"Minneapolis, MN","DTW":"Detroit, MI","FLL":"Fort Lauderdale, FL","PHL":"Philadelphia, PA",
    "LGA":"New York, NY","BWI":"Baltimore, MD","SLC":"Salt Lake City, UT","DCA":"Washington, DC",
    "IAD":"Washington, DC","SAN":"San Diego, CA","TPA":"Tampa, FL","BNA":"Nashville, TN",
    "AUS":"Austin, TX","STL":"St. Louis, MO","MCI":"Kansas City, MO","RDU":"Raleigh/Durham, NC",
    "SJC":"San Jose, CA","PIT":"Pittsburgh, PA","IND":"Indianapolis, IN","CLE":"Cleveland, OH",
    "CMH":"Columbus, OH","CVG":"Cincinnati, OH","SMF":"Sacramento, CA","MKE":"Milwaukee, WI",
    "HNL":"Honolulu, HI","ANC":"Anchorage, AK","MSY":"New Orleans, LA","MEM":"Memphis, TN",
    "JAX":"Jacksonville, FL","SJU":"San Juan, PR","OGG":"Kahului, HI","KOA":"Kona, HI",
    "LIH":"Lihue, HI","RIC":"Richmond, VA","ORF":"Norfolk, VA","BUF":"Buffalo, NY",
    "BDL":"Hartford, CT","PVD":"Providence, RI","BUR":"Burbank, CA","LGB":"Long Beach, CA",
    "ONT":"Ontario, CA","ABQ":"Albuquerque, NM","ELP":"El Paso, TX","TUS":"Tucson, AZ",
    "SDF":"Louisville, KY","OKC":"Oklahoma City, OK","TUL":"Tulsa, OK","OMA":"Omaha, NE",
    "BOI":"Boise, ID","BHM":"Birmingham, AL","LIT":"Little Rock, AR","GEG":"Spokane, WA",
    "RNO":"Reno, NV","TYS":"Knoxville, TN","GSP":"Greenville, SC","DSM":"Des Moines, IA",
    "DAY":"Dayton, OH","COS":"Colorado Springs, CO","ICT":"Wichita, KS","SYR":"Syracuse, NY",
    "CHS":"Charleston, SC","SAV":"Savannah, GA","PSP":"Palm Springs, CA","PNS":"Pensacola, FL",
    "MYR":"Myrtle Beach, SC","ROC":"Rochester, NY","ALB":"Albany, NY","PBI":"West Palm Beach, FL",
    "FAT":"Fresno, CA","LEX":"Lexington, KY","MSN":"Madison, WI","BTR":"Baton Rouge, LA",
    "AVL":"Asheville, NC","HSV":"Huntsville, AL","EYW":"Key West, FL","SRQ":"Sarasota, FL",
    "EUG":"Eugene, OR","GRR":"Grand Rapids, MI","XNA":"Bentonville, AR","LBB":"Lubbock, TX",
    "MAF":"Midland/Odessa, TX","AMA":"Amarillo, TX","CRP":"Corpus Christi, TX",
    "HRL":"Harlingen, TX","LRD":"Laredo, TX","MFE":"McAllen, TX",
    "SBA":"Santa Barbara, CA","MRY":"Monterey, CA","RAP":"Rapid City, SD",
    "BIL":"Billings, MT","MSO":"Missoula, MT","GTF":"Great Falls, MT",
    "FCA":"Kalispell, MT","BZN":"Bozeman, MT","JAC":"Jackson, WY",
    "FAR":"Fargo, ND","FSD":"Sioux Falls, SD","GJT":"Grand Junction, CO",
    "HDN":"Hayden, CO","GUC":"Gunnison, CO","EGE":"Eagle, CO",
    "DRO":"Durango, CO","ASE":"Aspen, CO","MTJ":"Montrose, CO",
    "PWM":"Portland, ME","BTV":"Burlington, VT","MHT":"Manchester, NH",
    "RSW":"Fort Myers, FL","DAB":"Daytona Beach, FL","GNV":"Gainesville, FL",
    "TLH":"Tallahassee, FL","ECP":"Panama City, FL","VPS":"Valparaiso, FL",
    "HPN":"White Plains, NY","ISP":"Islip, NY","TVC":"Traverse City, MI",
    "GRB":"Green Bay, WI","DLH":"Duluth, MN","CID":"Cedar Rapids, IA",
    "FWA":"Fort Wayne, IN","SBN":"South Bend, IN","EVV":"Evansville, IN",
    "SPI":"Springfield, IL","PIA":"Peoria, IL","MLI":"Moline, IL",
    "SAF":"Santa Fe, NM","ITO":"Hilo, HI","JNU":"Juneau, AK","FAI":"Fairbanks, AK",
    "PDX":"Portland, OR","HOU":"Houston, TX","MDW":"Chicago, IL","DAL":"Dallas/Fort Worth, TX",
    "OAK":"San Francisco, CA","FNT":"Flint, MI","ABE":"Allentown/Bethlehem/Easton, PA",
    "ABI":"Abilene, TX","FAY":"Fayetteville, NC","FLG":"Flagstaff, AZ",
    "AUG":"Augusta, GA","FSM":"Fort Smith, AR",
}

# Build: IATA → numeric code
iata_to_code = {}
# city_name → list of numeric codes
city_to_codes = {}
for code, ap in airports.items():
    city = ap.get("city", "")
    if city not in city_to_codes:
        city_to_codes[city] = []
    city_to_codes[city].append(code)

for iata, city in IATA_TO_CITY.items():
    codes = city_to_codes.get(city, [])
    if codes:
        # Pokud město má více letišť, vezmeme to s nejvíce lety
        best = max(codes, key=lambda c: airports.get(c, {}).get("total_flights", 0))
        iata_to_code[iata] = best

# Speciální případy — města se dvěma letišti
# Druhé letiště (méně letů) pro města s více IATA kódy
multi_airport_cities = {}
for iata, city in IATA_TO_CITY.items():
    if city not in multi_airport_cities:
        multi_airport_cities[city] = []
    multi_airport_cities[city].append(iata)

for city, iatas in multi_airport_cities.items():
    if len(iatas) > 1 and city in city_to_codes:
        codes = sorted(city_to_codes[city], key=lambda c: airports.get(c, {}).get("total_flights", 0), reverse=True)
        for i, iata in enumerate(sorted(iatas)):
            if i < len(codes):
                iata_to_code[iata] = codes[min(i, len(codes)-1)]

with open(f"{OUTPUT_DIR}/iata_mapping.json", "w", encoding="utf-8") as f:
    json.dump(iata_to_code, f, ensure_ascii=False, indent=2)
print(f"  ✓ iata_mapping.json ({len(iata_to_code)} IATA kódů)")

# Reverse: code → IATA
code_to_iata = {}
for iata, code in iata_to_code.items():
    if code not in code_to_iata:
        code_to_iata[code] = iata
with open(f"{OUTPUT_DIR}/code_to_iata.json", "w", encoding="utf-8") as f:
    json.dump(code_to_iata, f, ensure_ascii=False, indent=2)
print(f"  ✓ code_to_iata.json")

# =============================================
# 6. ULOŽENÍ
# =============================================
print("\n[6/6] Ukládání...")

with open(f"{OUTPUT_DIR}/airports.json", "w", encoding="utf-8") as f:
    json.dump(airports, f, ensure_ascii=False)
print(f"  ✓ airports.json ({len(airports)} letišť, {found_coords} se souřadnicemi)")

with open(f"{OUTPUT_DIR}/routes.json", "w", encoding="utf-8") as f:
    json.dump(routes, f, ensure_ascii=False)
print(f"  ✓ routes.json ({len(routes)} tras)")

with open(f"{OUTPUT_DIR}/schedule.json", "w", encoding="utf-8") as f:
    json.dump(schedule, f, ensure_ascii=False)
print(f"  ✓ schedule.json ({len(schedule):,} položek)")

weather_medians = {}
for col in ["origin_temp", "origin_prcp", "origin_wspd", "origin_pres",
            "origin_cloud_cover", "dest_temp", "dest_prcp", "dest_wspd",
            "dest_pres", "dest_cloud_cover"]:
    weather_medians[col] = float(df[col].median()) if col in df.columns else 0.0

metadata = {
    "global_mean": global_mean,
    "carriers": sorted(carrier_codes),
    "carrier_names": carrier_names,
    "threshold": 0.61,
    "svatky": ["2024-01-01","2024-01-15","2024-02-19","2024-03-29","2024-05-27",
               "2024-06-19","2024-07-04","2024-09-02","2024-10-14","2024-11-11",
               "2024-11-28","2024-12-25"],
    "weather_medians": weather_medians,
    "traffic_medians": {"pocet_letu_hodina": 50.0, "pocet_letu_dest_hodina": 50.0},
}

with open(f"{OUTPUT_DIR}/metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
print(f"  ✓ metadata.json")

with open(f"{OUTPUT_DIR}/encoding_maps.pkl", "wb") as f:
    pickle.dump(encoding_maps, f)
print(f"  ✓ encoding_maps.pkl")

route_distances = {}
for key, val in routes.items():
    route_distances[key] = {"distance": val["distance"], "elapsed": val["elapsed"]}
with open(f"{OUTPUT_DIR}/route_distances.pkl", "wb") as f:
    pickle.dump(route_distances, f)
print(f"  ✓ route_distances.pkl")

import shutil
for src in ["../vysledky_v5/catboost_v5.cbm", "../catboost_v5.cbm",
            "../final_catboost_model.cbm", "vysledky_v5/catboost_v5.cbm"]:
    if os.path.exists(src):
        shutil.copy(src, f"{OUTPUT_DIR}/model.cbm")
        print(f"  ✓ model.cbm (z {src})")
        break
else:
    print(f"  ⚠ Model nenalezen — zkopírujte ručně do {OUTPUT_DIR}/model.cbm")

print(f"\n{'='*60}")
print(f"  ✓ HOTOVO!")
print(f"  Spusťte: python app.py")
print(f"{'='*60}")
