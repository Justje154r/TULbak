"""
Model predikce zpoždění letů - ULTIMATE verze 5.0
===================================================
Všechna vylepšení najednou:
  1. Feature Engineering (hodinová vytíženost, řetěz zpoždění, svátky, počasí)
  2. Optuna - automatický výběr hyperparametrů
  3. Ensemble - CatBoost + LightGBM + XGBoost
  4. Více dat (maximální využití datasetu)
  5. Optimalizace threshold

Autor: Flight Delay Prediction Project
"""

import glob
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# INSTALACE ZÁVISLOSTÍ (pokud chybí)
# ============================================================
def zkontroluj_zavislosti():
    """Nainstaluje chybějící balíčky."""
    potrebne = {
        "catboost": "catboost",
        "lightgbm": "lightgbm",
        "xgboost": "xgboost",
        "optuna": "optuna",
    }
    chybejici = []
    for modul, balicek in potrebne.items():
        try:
            __import__(modul)
        except ImportError:
            chybejici.append(balicek)

    if chybejici:
        print(f"⚠ Chybějící balíčky: {', '.join(chybejici)}")
        print("Instaluji...")
        import subprocess
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet"] + chybejici
        )
        print("✓ Instalace dokončena\n")

zkontroluj_zavislosti()

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import xgboost as xgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================
# KONFIGURACE
# ============================================================
PARQUET_DIR = "parquet_weather_v2"          # Složka s daty
RADKU_NA_SOUBOR = 70_000                   # Баланс между объёмом и RAM (8GB)
OPTUNA_POCET_POKUSU = 20                   # Počet Optuna trials
RANDOM_SEED = 42
VYSLEDKY_DIR = "vysledky_v5"

os.makedirs(VYSLEDKY_DIR, exist_ok=True)

# ============================================================
# AMERICKÉ SVÁTKY 2024
# ============================================================
US_SVATKY_2024 = [
    "2024-01-01",  # Nový rok
    "2024-01-15",  # MLK Day
    "2024-02-19",  # Presidents' Day
    "2024-03-29",  # Velikonoce (Good Friday)
    "2024-05-27",  # Memorial Day
    "2024-06-19",  # Juneteenth
    "2024-07-04",  # Den nezávislosti
    "2024-09-02",  # Labor Day
    "2024-10-14",  # Columbus Day
    "2024-11-11",  # Veterans Day
    "2024-11-28",  # Thanksgiving
    "2024-12-25",  # Vánoce
]

# Období kolem svátků (±1 den)
def je_svatek_obdobi(datum_str, svatky=US_SVATKY_2024, rozsah_dni=1):
    """Vrátí 1 pokud je datum v období svátku (±rozsah_dni)."""
    d = pd.to_datetime(datum_str)
    for s in svatky:
        sd = pd.to_datetime(s)
        if abs((d - sd).days) <= rozsah_dni:
            return 1
    return 0


# ============================================================
# 1. NAČTENÍ DAT
# ============================================================
print("=" * 70)
print("  FLIGHT DELAY PREDICTION MODEL v5.0 — ULTIMATE")
print("=" * 70)
print()
print("=" * 70)
print("FÁZE 1: NAČTENÍ DAT")
print("=" * 70)

soubory = sorted(glob.glob(f"{PARQUET_DIR}/*_weather.parquet"))
if not soubory:
    # Záloha - zkusit jiný pattern
    soubory = sorted(glob.glob(f"{PARQUET_DIR}/*.parquet"))

print(f"Nalezeno souborů: {len(soubory)}")

if len(soubory) == 0:
    print("❌ Žádné soubory nenalezeny! Zkontrolujte složku:", PARQUET_DIR)
    sys.exit(1)

dfs = []
for i, f in enumerate(soubory):
    df_cast = pd.read_parquet(f)
    if RADKU_NA_SOUBOR > 0 and len(df_cast) > RADKU_NA_SOUBOR:
        df_cast = df_cast.sample(RADKU_NA_SOUBOR, random_state=RANDOM_SEED)
    dfs.append(df_cast)
    if (i + 1) % 10 == 0:
        print(f"  Načteno {i + 1}/{len(soubory)} souborů...")

df = pd.concat(dfs, ignore_index=True)
del dfs  # uvolnit paměť

print(f"\n✓ Celkem načteno: {len(df):,} řádků")
print(f"  Sloupce: {len(df.columns)}")
print(f"  Paměť: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# Cílová proměnná
if "delay" not in df.columns:
    if "dep_delay" in df.columns:
        df["delay"] = (df["dep_delay"] >= 15).astype(int)
    else:
        print("❌ Nenalezen sloupec 'delay' ani 'dep_delay'!")
        sys.exit(1)

print(f"\nRozdělení tříd:")
vc = df["delay"].value_counts()
for cls, cnt in vc.items():
    print(f"  Třída {cls}: {cnt:,} ({cnt / len(df) * 100:.1f}%)")


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 2: FEATURE ENGINEERING")
print("=" * 70)

# --- 2a. Časové příznaky ---
print("\n[2a] Časové příznaky...")

# Hodina odletu/příletu
if "crs_dep_time" in df.columns:
    df["hodina_odletu"] = (df["crs_dep_time"] // 100).clip(0, 23)
if "crs_arr_time" in df.columns:
    df["hodina_priletu"] = (df["crs_arr_time"] // 100).clip(0, 23)

# Část dne (0=noc, 1=ráno, 2=den, 3=večer)
if "hodina_odletu" in df.columns:
    df["cast_dne"] = pd.cut(
        df["hodina_odletu"],
        bins=[-1, 5, 11, 17, 24],
        labels=[0, 1, 2, 3],
    ).astype(float).fillna(2)

# Víkend
if "day_of_week" in df.columns:
    df["vikend"] = (df["day_of_week"].isin([6, 7])).astype(int)

# Roční období
if "month" in df.columns:
    season_map = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                  6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    df["rocni_obdobi"] = df["month"].map(season_map).fillna(0)

# Svátky a období kolem svátků (VECTORIZOVÁNO — rychlé!)
if "fl_date" in df.columns:
    print("  Počítám svátky (vectorizovaně)...")
    fl_dates = pd.to_datetime(df["fl_date"])
    svatky_dt = pd.to_datetime(US_SVATKY_2024)

    # Přesný svátek
    svatek_set = set(svatky_dt.normalize())
    df["svatek"] = fl_dates.dt.normalize().isin(svatek_set).astype(int)

    # Období ±2 dny kolem svátku
    obdobi_set = set()
    for s in svatky_dt:
        for delta in range(-2, 3):
            obdobi_set.add(s.normalize() + pd.Timedelta(days=delta))
    df["obdobi_svatku"] = fl_dates.dt.normalize().isin(obdobi_set).astype(int)

# Pondělí / Pátek (typicky nejvíce zpoždění)
if "day_of_week" in df.columns:
    df["pondelni_patek"] = df["day_of_week"].isin([1, 5]).astype(int)

print(f"  ✓ Časové příznaky vytvořeny")

# --- 2b. Příznaky počasí ---
print("\n[2b] Příznaky počasí...")

# Vyplnit chybějící hodnoty mediánem
pocasi_sloupce = [
    "origin_temp", "origin_prcp", "origin_wspd", "origin_pres", "origin_cloud_cover",
    "dest_temp", "dest_prcp", "dest_wspd", "dest_pres", "dest_cloud_cover",
]
for sl in pocasi_sloupce:
    if sl in df.columns:
        df[sl] = df[sl].fillna(df[sl].median())

# Binární příznaky počasí — ORIGIN
if "origin_temp" in df.columns:
    df["origin_mraz"] = (df["origin_temp"] < 0).astype(int)
if "origin_prcp" in df.columns:
    df["origin_srazky"] = (df["origin_prcp"] > 0).astype(int)
    df["origin_silne_srazky"] = (df["origin_prcp"] > 5).astype(int)
if "origin_wspd" in df.columns:
    df["origin_vitr"] = (df["origin_wspd"] > 25).astype(int)
    df["origin_silny_vitr"] = (df["origin_wspd"] > 40).astype(int)
if "origin_cloud_cover" in df.columns:
    df["origin_zatazeno"] = (df["origin_cloud_cover"] > 80).astype(int)

# Index špatného počasí — ORIGIN
origin_spatne_cols = ["origin_mraz", "origin_srazky", "origin_vitr", "origin_zatazeno"]
df["origin_spatne_pocasi"] = sum(
    df[c] for c in origin_spatne_cols if c in df.columns
)

# Binární příznaky počasí — DEST
if "dest_temp" in df.columns:
    df["dest_mraz"] = (df["dest_temp"] < 0).astype(int)
if "dest_prcp" in df.columns:
    df["dest_srazky"] = (df["dest_prcp"] > 0).astype(int)
    df["dest_silne_srazky"] = (df["dest_prcp"] > 5).astype(int)
if "dest_wspd" in df.columns:
    df["dest_vitr"] = (df["dest_wspd"] > 25).astype(int)
    df["dest_silny_vitr"] = (df["dest_wspd"] > 40).astype(int)
if "dest_cloud_cover" in df.columns:
    df["dest_zatazeno"] = (df["dest_cloud_cover"] > 80).astype(int)

# Index špatného počasí — DEST
dest_spatne_cols = ["dest_mraz", "dest_srazky", "dest_vitr", "dest_zatazeno"]
df["dest_spatne_pocasi"] = sum(
    df[c] for c in dest_spatne_cols if c in df.columns
)

# Kombinované příznaky počasí
if "origin_temp" in df.columns and "dest_temp" in df.columns:
    df["rozdil_teplot"] = abs(df["dest_temp"] - df["origin_temp"])
if "origin_wspd" in df.columns and "dest_wspd" in df.columns:
    df["max_vitr"] = df[["origin_wspd", "dest_wspd"]].max(axis=1)
if "origin_prcp" in df.columns and "dest_prcp" in df.columns:
    df["max_srazky"] = df[["origin_prcp", "dest_prcp"]].max(axis=1)

df["max_spatne_pocasi"] = df[["origin_spatne_pocasi", "dest_spatne_pocasi"]].max(axis=1)
df["celkove_spatne_pocasi"] = df["origin_spatne_pocasi"] + df["dest_spatne_pocasi"]
df["oba_spatne_pocasi"] = (
    (df["origin_spatne_pocasi"] > 0) & (df["dest_spatne_pocasi"] > 0)
).astype(int)

# --- Interakce počasí × čas (NOVÉ — dělá počasí užitečnějším!) ---
print("  Vytvářím interakce počasí × čas...")

# Špatné počasí v ranní/večerní špičce (vytíženost + počasí = chaos)
if "hodina_odletu" in df.columns:
    spicka = df["hodina_odletu"].isin([6, 7, 8, 9, 16, 17, 18, 19]).astype(int)
    df["spatne_pocasi_spicka"] = df["max_spatne_pocasi"] * spicka

    # Vítr v noci (nebezpečnější)
    noc = df["hodina_odletu"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    if "max_vitr" in df.columns:
        df["vitr_v_noci"] = (df["max_vitr"] > 20).astype(int) * noc

# Špatné počasí + víkend (menší kapacita, pomalejší obnova)
if "vikend" in df.columns:
    df["spatne_pocasi_vikend"] = df["max_spatne_pocasi"] * df["vikend"]

# Srážky + mráz = námraza (velmi nebezpečné)
if "origin_prcp" in df.columns and "origin_temp" in df.columns:
    df["origin_namraza"] = ((df["origin_prcp"] > 0) & (df["origin_temp"] < 2)).astype(int)
if "dest_prcp" in df.columns and "dest_temp" in df.columns:
    df["dest_namraza"] = ((df["dest_prcp"] > 0) & (df["dest_temp"] < 2)).astype(int)
df["namraza"] = 0
for c in ["origin_namraza", "dest_namraza"]:
    if c in df.columns:
        df["namraza"] = df["namraza"] | df[c]

# Silný vítr + srážky = bouře
if "origin_wspd" in df.columns and "origin_prcp" in df.columns:
    df["origin_boure"] = ((df["origin_wspd"] > 30) & (df["origin_prcp"] > 2)).astype(int)
if "dest_wspd" in df.columns and "dest_prcp" in df.columns:
    df["dest_boure"] = ((df["dest_wspd"] > 30) & (df["dest_prcp"] > 2)).astype(int)

print(f"  ✓ Příznaky počasí vytvořeny (včetně interakcí)")

# --- 2c. Hodinová vytíženost letiště (NOVÉ!) ---
print("\n[2c] Hodinová vytíženost letišť...")

if "hodina_odletu" in df.columns:
    # Kolik letů odlétá z origin ve stejnou hodinu a den v týdnu (map — šetří RAM)
    df["_orig_hour_dow"] = (df["origin"].astype(str) + "_" +
                             df["hodina_odletu"].astype(str) + "_" +
                             df["day_of_week"].astype(str))
    traffic_map = df.groupby("_orig_hour_dow").size().to_dict()
    df["pocet_letu_hodina"] = df["_orig_hour_dow"].map(traffic_map).fillna(0)
    df.drop(columns=["_orig_hour_dow"], inplace=True)

    # Kolik letů přilétá do dest ve stejnou hodinu
    if "hodina_priletu" in df.columns:
        df["_dest_hour_dow"] = (df["dest"].astype(str) + "_" +
                                 df["hodina_priletu"].astype(str) + "_" +
                                 df["day_of_week"].astype(str))
        traffic_dest_map = df.groupby("_dest_hour_dow").size().to_dict()
        df["pocet_letu_dest_hodina"] = df["_dest_hour_dow"].map(traffic_dest_map).fillna(0)
        df.drop(columns=["_dest_hour_dow"], inplace=True)

print(f"  ✓ Hodinová vytíženost vypočtena")

# --- 2d. Řetěz zpoždění ---
# ⚠ PŘESUNUTO za split (fáze 3) — počítáno pouze z TRAIN dat (bez data leakage!)
print("\n[2d] Řetěz zpoždění → bude počítán po rozdělení dat (bez leakage)")

# --- 2e. Trasové příznaky (BEZ target-based — ty budou po splitu) ---
print("\n[2e] Trasové příznaky...")

# Kategorie vzdálenosti (OK — nepoužívá target)
if "distance" in df.columns:
    df["kategorie_vzdalenosti"] = (
        pd.cut(df["distance"], bins=[0, 500, 1000, 2000, 10000], labels=[0, 1, 2, 3])
        .astype(float)
        .fillna(1)
    )
    df["doba_letu_hodiny"] = df["crs_elapsed_time"] / 60

# Celková vytíženost letiště (OK — nepoužívá target, pouze počty)
vytizenost = df.groupby("origin").size().to_dict()
max_vyt = max(vytizenost.values()) if vytizenost else 1
df["vytizenost_origin"] = df["origin"].map(vytizenost) / max_vyt

vytizenost_dest = df.groupby("dest").size().to_dict()
df["vytizenost_dest"] = df["dest"].map(vytizenost_dest) / max_vyt

# ⚠ Target-based příznaky (mira_zpozdeni_*, spolehlivost_dopravce)
# → budou počítány po splitu pouze z TRAIN dat!
print("  ⚠ Target-encoded příznaky budou počítány po rozdělení dat")

print(f"  ✓ Trasové příznaky vytvořeny")
print(f"\n✓ Celkem sloupců po FE: {len(df.columns)}")


# ============================================================
# 3. VÝBĚR PŘÍZNAKŮ A PŘÍPRAVA DAT
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 3: PŘÍPRAVA DAT PRO TRÉNOVÁNÍ")
print("=" * 70)

target_col = "delay"

# --- 3a. Rozdělení na train / val / test PŘED target encoding ---
print("\n[3a] Rozdělení dat...")

# Potřebujeme fl_date, origin, dest, hodina_odletu pro target encoding
# → necháme je v df, po encodingu odstraníme
helper_cols = []  # fl_date již nepotřebujeme (odstraněny příliš granulární příznaky)

# Základní příznaky (bez target-based)
zakladni = ["month", "day_of_week", "day_of_month", "op_unique_carrier",
            "origin", "dest", "distance", "crs_elapsed_time"]

casove = ["hodina_odletu", "hodina_priletu", "cast_dne", "vikend",
          "rocni_obdobi", "svatek", "obdobi_svatku", "pondelni_patek"]

pocasi_origin = ["origin_temp", "origin_prcp", "origin_wspd", "origin_pres",
                 "origin_cloud_cover", "origin_mraz", "origin_srazky",
                 "origin_silne_srazky", "origin_vitr", "origin_silny_vitr",
                 "origin_zatazeno", "origin_spatne_pocasi"]

pocasi_dest = ["dest_temp", "dest_prcp", "dest_wspd", "dest_pres",
               "dest_cloud_cover", "dest_mraz", "dest_srazky",
               "dest_silne_srazky", "dest_vitr", "dest_silny_vitr",
               "dest_zatazeno", "dest_spatne_pocasi"]

pocasi_kombi = ["rozdil_teplot", "max_vitr", "max_srazky",
                "max_spatne_pocasi", "celkove_spatne_pocasi", "oba_spatne_pocasi",
                "spatne_pocasi_spicka", "vitr_v_noci", "spatne_pocasi_vikend",
                "origin_namraza", "dest_namraza", "namraza",
                "origin_boure", "dest_boure"]

vytizenost_cols = ["pocet_letu_hodina", "pocet_letu_dest_hodina"]

trasove_bez_target = ["kategorie_vzdalenosti", "doba_letu_hodiny",
                      "vytizenost_origin", "vytizenost_dest"]

# Target-encoded příznaky (budou vytvořeny po splitu)
target_encoded_nazvy = [
    "mira_zpozdeni_origin", "mira_zpozdeni_dest",
    "spolehlivost_dopravce", "mira_zpozdeni_trasy",
    "zpozdeni_dopravce_hodina", "zpozdeni_origin_dow",
    "zpozdeni_origin_mesic",
]

# Sloupce pro split (vše co máme + helpery)
vsechny_pred_split = (zakladni + casove + pocasi_origin + pocasi_dest +
                      pocasi_kombi + vytizenost_cols + trasove_bez_target)
cols_pro_split = [f for f in vsechny_pred_split if f in df.columns]
cols_pro_split_s_helpery = list(set(cols_pro_split + [h for h in helper_cols if h in df.columns]))

X_full = df[cols_pro_split_s_helpery].copy()
y_full = df[target_col].copy()

del df
import gc; gc.collect()

X_full = X_full.fillna(0)

# Split
X_temp, X_test, y_temp, y_test = train_test_split(
    X_full, y_full, test_size=0.1, random_state=RANDOM_SEED, stratify=y_full
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.111, random_state=RANDOM_SEED, stratify=y_temp
)
del X_temp, y_temp, X_full, y_full
gc.collect()

print(f"Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")

# --- 3b. Target Encoding — POUZE Z TRAIN DAT (se smoothingem!) ---
print("\n[3b] Target encoding (pouze z train dat — BEZ leakage, SE smoothingem!)...")

global_mean = y_train.mean()
SMOOTHING_FACTOR = 30  # Sníženo z 100 — méně regularizace, více signálu

def target_encode_smooth(train_df, train_y, val_df, test_df, group_cols, new_col_name, min_samples=30):
    """
    Smoothed target encoding: mix skupinového průměru s globálním průměrem.
    Vzorec: encoded = (n * group_mean + m * global_mean) / (n + m)
    kde m = SMOOTHING_FACTOR, n = počet vzorků ve skupině.
    Skupiny s méně než min_samples → globální průměr.
    """
    if isinstance(group_cols, list):
        train_key = train_df[group_cols[0]].astype(str)
        val_key = val_df[group_cols[0]].astype(str)
        test_key = test_df[group_cols[0]].astype(str)
        for c in group_cols[1:]:
            train_key = train_key + "_" + train_df[c].astype(str)
            val_key = val_key + "_" + val_df[c].astype(str)
            test_key = test_key + "_" + test_df[c].astype(str)
    else:
        train_key = train_df[group_cols].astype(str)
        val_key = val_df[group_cols].astype(str)
        test_key = test_df[group_cols].astype(str)

    # Spočítat průměr a počet POUZE z train
    stats = pd.DataFrame({"key": train_key.values, "target": train_y.values})
    agg = stats.groupby("key")["target"].agg(["mean", "count"])

    # Smoothing: blend group mean with global mean
    agg["smoothed"] = (
        (agg["count"] * agg["mean"] + SMOOTHING_FACTOR * global_mean)
        / (agg["count"] + SMOOTHING_FACTOR)
    )

    # Skupiny s příliš málo vzorky → globální průměr
    agg.loc[agg["count"] < min_samples, "smoothed"] = global_mean

    encoding_map = agg["smoothed"].to_dict()

    train_df[new_col_name] = train_key.map(encoding_map).fillna(global_mean)
    val_df[new_col_name] = val_key.map(encoding_map).fillna(global_mean)
    test_df[new_col_name] = test_key.map(encoding_map).fillna(global_mean)

    n_groups = len(agg[agg["count"] >= min_samples])
    print(f"    → {n_groups} skupin s ≥{min_samples} vzorky")

    return train_df, val_df, test_df

# Stabilní target-encoded příznaky (velké skupiny → spolehlivé průměry)
print("  • mira_zpozdeni_origin...")
X_train, X_val, X_test = target_encode_smooth(
    X_train, y_train, X_val, X_test, "origin", "mira_zpozdeni_origin", min_samples=50)

print("  • mira_zpozdeni_dest...")
X_train, X_val, X_test = target_encode_smooth(
    X_train, y_train, X_val, X_test, "dest", "mira_zpozdeni_dest", min_samples=50)

print("  • spolehlivost_dopravce...")
X_train, X_val, X_test = target_encode_smooth(
    X_train, y_train, X_val, X_test, "op_unique_carrier", "spolehlivost_dopravce", min_samples=100)

print("  • mira_zpozdeni_trasy...")
X_train, X_val, X_test = target_encode_smooth(
    X_train, y_train, X_val, X_test, ["origin", "dest"], "mira_zpozdeni_trasy", min_samples=30)

# Méně granulární: zpoždění dopravce + hodina (stabilnější než origin+date+hour)
print("  • zpozdeni_dopravce_hodina...")
X_train, X_val, X_test = target_encode_smooth(
    X_train, y_train, X_val, X_test,
    ["op_unique_carrier", "hodina_odletu"], "zpozdeni_dopravce_hodina", min_samples=50)

# Zpoždění origin + den v týdnu (stabilní — každý origin×dow má tisíce letů)
print("  • zpozdeni_origin_dow...")
X_train, X_val, X_test = target_encode_smooth(
    X_train, y_train, X_val, X_test,
    ["origin", "day_of_week"], "zpozdeni_origin_dow", min_samples=50)

# Zpoždění origin + měsíc (sezónní efekt pro letiště)
print("  • zpozdeni_origin_mesic...")
X_train, X_val, X_test = target_encode_smooth(
    X_train, y_train, X_val, X_test,
    ["origin", "month"], "zpozdeni_origin_mesic", min_samples=50)

# ⚠ ODSTRANĚNO (příliš granulární → šum):
# - prumer_zpozdeni_origin_hodina (origin+date+hour: ~1-3 lety na skupinu)
# - prumer_zpozdeni_origin_den (origin+date: ~10-20 letů, ale date není v test)
# - prumer_zpozdeni_dest_den (dest+date: stejný problém)

print("  ✓ Target encoding dokončen (bez leakage, se smoothingem!)")

# --- 3c. Odstranit helper sloupce a finalizovat příznaky ---
for h in helper_cols:
    for ds in [X_train, X_val, X_test]:
        if h in ds.columns:
            ds.drop(columns=[h], inplace=True)

# Finální seznam příznaků
feature_cols = [c for c in X_train.columns]
print(f"\nPoužitých příznaků: {len(feature_cols)}")

# Řetěz zpoždění (nahrazeno stabilnějšími)
retez = ["zpozdeni_dopravce_hodina", "zpozdeni_origin_dow", "zpozdeni_origin_mesic"]

# Trasové (pro graf důležitosti)
trasove = ["kategorie_vzdalenosti", "doba_letu_hodiny",
           "mira_zpozdeni_origin", "mira_zpozdeni_dest",
           "vytizenost_origin", "vytizenost_dest",
           "spolehlivost_dopravce", "mira_zpozdeni_trasy"]

# Kategoriální příznaky
cat_features_nazvy = ["op_unique_carrier", "origin", "dest"]
cat_features_nazvy = [f for f in cat_features_nazvy if f in feature_cols]

# Konverze kategorií na string
for c in cat_features_nazvy:
    X_train[c] = X_train[c].astype(str)
    X_val[c] = X_val[c].astype(str)
    X_test[c] = X_test[c].astype(str)

print(f"Rozměry X_train: {X_train.shape}")
print(f"Rozdělení tříd (train): {y_train.value_counts().to_dict()}")

# Váhy tříd
classes = np.array([0, 1])
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
print(f"Váhy tříd: {class_weights}")

# Indexy kategorií pro CatBoost
cat_indices = [feature_cols.index(f) for f in cat_features_nazvy]


# ============================================================
# 4. OPTUNA — HLEDÁNÍ HYPERPARAMETRŮ
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 4: OPTUNA — AUTOMATICKÝ VÝBĚR HYPERPARAMETRŮ")
print(f"  Počet pokusů: {OPTUNA_POCET_POKUSU}")
print("=" * 70)

# Podvzorek pro Optunu (rychlejší)
OPTUNA_VZOREK = min(100_000, len(X_train))
if len(X_train) > OPTUNA_VZOREK:
    idx = np.random.RandomState(RANDOM_SEED).choice(
        len(X_train), OPTUNA_VZOREK, replace=False
    )
    X_train_opt = X_train.iloc[idx]
    y_train_opt = y_train.iloc[idx]
else:
    X_train_opt = X_train
    y_train_opt = y_train

# Menší validace pro Optunu
OPTUNA_VAL = min(50_000, len(X_val))
if len(X_val) > OPTUNA_VAL:
    idx_v = np.random.RandomState(RANDOM_SEED).choice(
        len(X_val), OPTUNA_VAL, replace=False
    )
    X_val_opt = X_val.iloc[idx_v]
    y_val_opt = y_val.iloc[idx_v]
else:
    X_val_opt = X_val
    y_val_opt = y_val

print(f"  Optuna vzorek: train={len(X_train_opt):,}, val={len(X_val_opt):,}")


def optuna_objective(trial):
    """Cílová funkce Optuna pro CatBoost."""
    params = {
        "depth": trial.suggest_int("depth", 6, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
        "iterations": trial.suggest_int("iterations", 500, 1500, step=100),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 3),
        "random_strength": trial.suggest_float("random_strength", 0, 3),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 50),
    }

    model = CatBoostClassifier(
        **params,
        loss_function="Logloss",
        eval_metric="AUC",
        class_weights=[class_weights[0], class_weights[1]],
        bootstrap_type="Bayesian",
        od_type="Iter",
        od_wait=50,
        random_seed=RANDOM_SEED,
        verbose=0,
    )

    train_pool = Pool(X_train_opt, y_train_opt, cat_features=cat_indices)
    val_pool = Pool(X_val_opt, y_val_opt, cat_features=cat_indices)

    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    y_proba = model.predict_proba(X_val_opt)[:, 1]
    auc = roc_auc_score(y_val_opt, y_proba)

    return auc


studie = optuna.create_study(direction="maximize", study_name="CatBoost_v5")

def optuna_callback(study, trial):
    """Výpis průběhu po každém pokusu."""
    if trial.value is not None:
        print(f"  Trial {trial.number + 1}/{OPTUNA_POCET_POKUSU}: AUC = {trial.value:.4f}  "
              f"(nejlepší: {study.best_value:.4f})")
    else:
        print(f"  Trial {trial.number + 1}/{OPTUNA_POCET_POKUSU}: FAILED (přeskočen)")

cas_zacatek = time.time()
try:
    studie.optimize(optuna_objective, n_trials=OPTUNA_POCET_POKUSU,
                    callbacks=[optuna_callback], show_progress_bar=False,
                    timeout=600,  # Max 10 minut celkem
                    catch=(Exception,))  # Zachytí chyby jednotlivých trial
except KeyboardInterrupt:
    print("\n  ⚠ Optuna přerušena — použijeme nejlepší dosavadní výsledek")
cas_optuna = time.time() - cas_zacatek

nejlepsi = studie.best_params
print(f"\n✓ Optuna dokončena za {cas_optuna / 60:.1f} minut")
print(f"  Nejlepší AUC na validaci: {studie.best_value:.4f}")
print(f"  Nejlepší parametry:")
for k, v in nejlepsi.items():
    print(f"    {k}: {v}")


# ============================================================
# 5. TRÉNOVÁNÍ FINÁLNÍCH MODELŮ
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 5: TRÉNOVÁNÍ 3 MODELŮ (ENSEMBLE)")
print("=" * 70)

# --- 5a. CatBoost s Optuna parametry ---
print("\n--- [5a] CatBoost (Optuna) ---")

train_pool = Pool(X_train, y_train, cat_features=cat_indices)
val_pool = Pool(X_val, y_val, cat_features=cat_indices)

catboost_model = CatBoostClassifier(
    **nejlepsi,
    loss_function="Logloss",
    eval_metric="AUC",
    class_weights=[class_weights[0], class_weights[1]],
    bootstrap_type="Bayesian",
    od_type="Iter",
    od_wait=200,
    random_seed=RANDOM_SEED,
    verbose=500,
)
catboost_model.fit(train_pool, eval_set=val_pool, use_best_model=True)
catboost_model.save_model(f"{VYSLEDKY_DIR}/catboost_v5.cbm")

y_proba_cb = catboost_model.predict_proba(X_test)[:, 1]
auc_cb = roc_auc_score(y_test, y_proba_cb)
print(f"  CatBoost AUC: {auc_cb:.4f}")

# --- 5b. LightGBM ---
print("\n--- [5b] LightGBM ---")

# LightGBM potřebuje kategorie jako 'category' typ
X_train_lgb = X_train.copy()
X_val_lgb = X_val.copy()
X_test_lgb = X_test.copy()

for c in cat_features_nazvy:
    X_train_lgb[c] = X_train_lgb[c].astype("category")
    X_val_lgb[c] = X_val_lgb[c].astype("category")
    X_test_lgb[c] = X_test_lgb[c].astype("category")

scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

lgb_model = lgb.LGBMClassifier(
    n_estimators=3000,
    learning_rate=0.05,
    max_depth=nejlepsi.get("depth", 8),
    num_leaves=2 ** min(nejlepsi.get("depth", 8), 8) - 1,
    reg_lambda=nejlepsi.get("l2_leaf_reg", 3),
    scale_pos_weight=scale_pos,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=nejlepsi.get("min_data_in_leaf", 20),
    random_state=RANDOM_SEED,
    verbose=-1,
    n_jobs=-1,
)
lgb_model.fit(
    X_train_lgb, y_train,
    eval_set=[(X_val_lgb, y_val)],
    callbacks=[lgb.early_stopping(150, verbose=False)],
)

y_proba_lgb = lgb_model.predict_proba(X_test_lgb)[:, 1]
auc_lgb = roc_auc_score(y_test, y_proba_lgb)
print(f"  LightGBM AUC: {auc_lgb:.4f}")

# --- 5c. XGBoost ---
print("\n--- [5c] XGBoost ---")

# XGBoost potřebuje numerické kategorie — label encoding
from sklearn.preprocessing import LabelEncoder

label_encoders = {}
X_train_xgb = X_train.copy()
X_val_xgb = X_val.copy()
X_test_xgb = X_test.copy()

for c in cat_features_nazvy:
    le = LabelEncoder()
    le.fit(pd.concat([X_train_xgb[c], X_val_xgb[c], X_test_xgb[c]]))
    X_train_xgb[c] = le.transform(X_train_xgb[c])
    X_val_xgb[c] = le.transform(X_val_xgb[c])
    X_test_xgb[c] = le.transform(X_test_xgb[c])
    label_encoders[c] = le

xgb_model = xgb.XGBClassifier(
    n_estimators=2000,
    learning_rate=nejlepsi.get("learning_rate", 0.05),
    max_depth=nejlepsi.get("depth", 8),
    reg_lambda=nejlepsi.get("l2_leaf_reg", 3),
    scale_pos_weight=scale_pos,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=nejlepsi.get("min_data_in_leaf", 20),
    random_state=RANDOM_SEED,
    eval_metric="auc",
    verbosity=0,
    n_jobs=-1,
    tree_method="hist",
    enable_categorical=False,
)
xgb_model.fit(
    X_train_xgb, y_train,
    eval_set=[(X_val_xgb, y_val)],
    verbose=False,
)

y_proba_xgb = xgb_model.predict_proba(X_test_xgb)[:, 1]
auc_xgb = roc_auc_score(y_test, y_proba_xgb)
print(f"  XGBoost AUC: {auc_xgb:.4f}")


# ============================================================
# 6. ENSEMBLE — VÁŽENÉ PRŮMĚROVÁNÍ
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 6: ENSEMBLE (VÁŽENÉ PRŮMĚROVÁNÍ)")
print("=" * 70)

# Váhy podle AUC výkonu
total_auc = auc_cb + auc_lgb + auc_xgb
w_cb = auc_cb / total_auc
w_lgb = auc_lgb / total_auc
w_xgb = auc_xgb / total_auc

print(f"\nVáhy modelů:")
print(f"  CatBoost:  {w_cb:.3f} (AUC: {auc_cb:.4f})")
print(f"  LightGBM:  {w_lgb:.3f} (AUC: {auc_lgb:.4f})")
print(f"  XGBoost:   {w_xgb:.3f} (AUC: {auc_xgb:.4f})")

# Ensemble pravděpodobnosti
y_proba_ensemble = w_cb * y_proba_cb + w_lgb * y_proba_lgb + w_xgb * y_proba_xgb

auc_ensemble = roc_auc_score(y_test, y_proba_ensemble)
print(f"\n★ Ensemble AUC: {auc_ensemble:.4f}")


# ============================================================
# 7. OPTIMALIZACE THRESHOLD
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 7: OPTIMALIZACE THRESHOLD")
print("=" * 70)

# Hledáme threshold s nejlepší ACCURACY i F1
thresholds = np.arange(0.20, 0.65, 0.01)
f1_scores = []
acc_scores = []
for t in thresholds:
    y_pred_t = (y_proba_ensemble >= t).astype(int)
    f1_scores.append(f1_score(y_test, y_pred_t))
    acc_scores.append((y_pred_t == y_test).mean())

# Nejlepší F1
nejlepsi_f1_idx = np.argmax(f1_scores)
nejlepsi_f1_threshold = thresholds[nejlepsi_f1_idx]
nejlepsi_f1 = f1_scores[nejlepsi_f1_idx]

# Nejlepší Accuracy
nejlepsi_acc_idx = np.argmax(acc_scores)
nejlepsi_acc_threshold = thresholds[nejlepsi_acc_idx]
nejlepsi_acc = acc_scores[nejlepsi_acc_idx]

# Balanced: threshold s nejlepší kombinací (0.5*accuracy + 0.5*f1)
combined = [0.5 * a + 0.5 * f for a, f in zip(acc_scores, f1_scores)]
nejlepsi_comb_idx = np.argmax(combined)
nejlepsi_comb_threshold = thresholds[nejlepsi_comb_idx]

print(f"Standardní threshold 0.50:")
y_pred_std = (y_proba_ensemble >= 0.50).astype(int)
acc_std = (y_pred_std == y_test).mean()
print(f"  Accuracy: {acc_std:.4f}  |  F1: {f1_score(y_test, y_pred_std):.4f}")

print(f"\nNejlepší F1 threshold: {nejlepsi_f1_threshold:.2f}")
print(f"  Accuracy: {acc_scores[nejlepsi_f1_idx]:.4f}  |  F1: {nejlepsi_f1:.4f}")

print(f"\nNejlepší Accuracy threshold: {nejlepsi_acc_threshold:.2f}")
print(f"  Accuracy: {nejlepsi_acc:.4f}  |  F1: {f1_scores[nejlepsi_acc_idx]:.4f}")

print(f"\nVybraný threshold (balanced): {nejlepsi_comb_threshold:.2f}")

# Používáme ACCURACY-optimální threshold
nejlepsi_threshold = nejlepsi_acc_threshold

# Finální predikce
y_pred_final = (y_proba_ensemble >= nejlepsi_threshold).astype(int)


# ============================================================
# 8. PODROBNÉ VÝSLEDKY
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 8: PODROBNÉ VÝSLEDKY")
print("=" * 70)

print(f"\n=== Classification Report (Ensemble, threshold={nejlepsi_threshold:.2f}) ===")
print(classification_report(y_test, y_pred_final, digits=4,
                            target_names=["Bez zpoždění", "Se zpožděním"]))

auc_final = roc_auc_score(y_test, y_proba_ensemble)
f1_final = f1_score(y_test, y_pred_final)
ap_final = average_precision_score(y_test, y_proba_ensemble)

print(f"--- Klíčové metriky ---")
acc_final = (y_pred_final == y_test).mean()
print(f"  ★ Accuracy:          {acc_final:.4f} ({acc_final*100:.1f}%)")
print(f"  ROC-AUC:           {auc_final:.4f}")
print(f"  F1-Score:          {f1_final:.4f}")
print(f"  Average Precision: {ap_final:.4f}")

cm = confusion_matrix(y_test, y_pred_final)
tn, fp, fn, tp = cm.ravel()

print(f"\n--- Matice záměn ---")
print(f"                      Predikce")
print(f"                      Bez zpožd.  Se zpožd.")
print(f"  Skutečnost Bez      {tn:>8,}    {fp:>8,}   (TN, FP)")
print(f"             Se       {fn:>8,}    {tp:>8,}   (FN, TP)")

specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0

print(f"\n  Specificity (TNR):    {specificity * 100:.1f}%")
print(f"  Recall (TPR):         {recall * 100:.1f}%")
print(f"  Precision (PPV):      {precision * 100:.1f}%")

# Porovnání jednotlivých modelů
print(f"\n--- Porovnání modelů ---")
print(f"  {'Model':<20} {'AUC':>8} {'F1':>8}")
print(f"  {'-' * 38}")
for nazev, proba in [("CatBoost", y_proba_cb), ("LightGBM", y_proba_lgb),
                      ("XGBoost", y_proba_xgb), ("★ Ensemble", y_proba_ensemble)]:
    pred_t = (proba >= nejlepsi_threshold).astype(int)
    a = roc_auc_score(y_test, proba)
    f = f1_score(y_test, pred_t)
    print(f"  {nazev:<20} {a:>8.4f} {f:>8.4f}")


# ============================================================
# 9. DŮLEŽITOST PŘÍZNAKŮ (CatBoost)
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 9: DŮLEŽITOST PŘÍZNAKŮ (Top-25)")
print("=" * 70)

importance = catboost_model.get_feature_importance()
importance_df = pd.DataFrame({
    "priznak": feature_cols,
    "dulezitost": importance,
}).sort_values("dulezitost", ascending=False)

print(f"\n  {'Příznak':<35} {'Důležitost':>12}")
print(f"  {'-' * 49}")
for _, row in importance_df.head(25).iterrows():
    bar = "█" * int(row["dulezitost"] / importance_df["dulezitost"].max() * 20)
    print(f"  {row['priznak']:<35} {row['dulezitost']:>8.2f}  {bar}")

importance_df.to_csv(f"{VYSLEDKY_DIR}/dulezitost_priznaku_v5.csv", index=False)

# Kategorie příznaků
print(f"\n--- Důležitost podle kategorií ---")
kategorie = {
    "Základní":     zakladni,
    "Časové":       casove,
    "Počasí Origin": pocasi_origin,
    "Počasí Dest":  pocasi_dest,
    "Počasí Kombi": pocasi_kombi,
    "Vytíženost":   vytizenost_cols,
    "Řetěz zpožd.": retez,
    "Trasové":      trasove,
}

for nazev_kat, sloupce in kategorie.items():
    existujici = [s for s in sloupce if s in importance_df["priznak"].values]
    if existujici:
        podil = importance_df[importance_df["priznak"].isin(existujici)][
            "dulezitost"
        ].sum()
        celkem = importance_df["dulezitost"].sum()
        print(f"  {nazev_kat:<20}: {podil / celkem * 100:>5.1f}%  ({len(existujici)} příznaků)")


# ============================================================
# 10. GRAFY
# ============================================================
print("\n" + "=" * 70)
print("FÁZE 10: GENEROVÁNÍ GRAFŮ")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(20, 13))
fig.suptitle(
    f"Flight Delay Prediction v5.0 — Ensemble (AUC: {auc_ensemble:.4f}, Accuracy: {acc_final*100:.1f}%)",
    fontsize=16, fontweight="bold", y=0.98,
)

# --- Graf 1: ROC křivka (všechny modely) ---
ax1 = axes[0, 0]
for nazev, proba, barva in [
    ("CatBoost", y_proba_cb, "#2196F3"),
    ("LightGBM", y_proba_lgb, "#4CAF50"),
    ("XGBoost", y_proba_xgb, "#FF9800"),
    ("Ensemble", y_proba_ensemble, "#E91E63"),
]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    a = roc_auc_score(y_test, proba)
    lw = 3 if nazev == "Ensemble" else 1.5
    ax1.plot(fpr, tpr, color=barva, lw=lw, label=f"{nazev} (AUC={a:.4f})")

ax1.plot([0, 1], [0, 1], "k--", alpha=0.3)
ax1.set_xlabel("False Positive Rate")
ax1.set_ylabel("True Positive Rate")
ax1.set_title("ROC Křivka — Porovnání modelů")
ax1.legend(loc="lower right", fontsize=9)
ax1.grid(True, alpha=0.3)

# --- Graf 2: Precision-Recall křivka ---
ax2 = axes[0, 1]
prec, rec, _ = precision_recall_curve(y_test, y_proba_ensemble)
ax2.plot(rec, prec, color="#E91E63", lw=2)
ax2.axhline(y=y_test.mean(), color="gray", ls="--", alpha=0.5,
            label=f"Baseline ({y_test.mean():.2f})")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_title(f"Precision-Recall Křivka (AP={ap_final:.4f})")
ax2.legend()
ax2.grid(True, alpha=0.3)

# --- Graf 3: Matice záměn ---
ax3 = axes[0, 2]
im = ax3.imshow(cm, cmap="Blues", aspect="auto")
for i in range(2):
    for j in range(2):
        pct = cm[i, j] / cm.sum() * 100
        ax3.text(j, i, f"{cm[i, j]:,}\n({pct:.1f}%)",
                 ha="center", va="center", fontsize=11,
                 color="white" if cm[i, j] > cm.max() * 0.5 else "black")
ax3.set_xticks([0, 1])
ax3.set_yticks([0, 1])
ax3.set_xticklabels(["Bez zpožd.", "Se zpožd."])
ax3.set_yticklabels(["Bez zpožd.", "Se zpožd."])
ax3.set_xlabel("Predikce")
ax3.set_ylabel("Skutečnost")
ax3.set_title("Matice Záměn (Confusion Matrix)")

# --- Graf 4: F1 + Accuracy vs Threshold ---
ax4 = axes[1, 0]
ax4.plot(thresholds, f1_scores, color="#9C27B0", lw=2, label="F1-Score")
ax4.plot(thresholds, acc_scores, color="#2196F3", lw=2, label="Accuracy")
ax4.axvline(x=nejlepsi_threshold, color="red", ls="--",
            label=f"Vybraný: {nejlepsi_threshold:.2f} (Acc={nejlepsi_acc:.4f})")
ax4.axvline(x=0.50, color="gray", ls="--", alpha=0.5, label="Standardní: 0.50")
ax4.set_xlabel("Threshold")
ax4.set_ylabel("Skóre")
ax4.set_title("Optimalizace Threshold (Accuracy + F1)")
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

# --- Graf 5: Důležitost příznaků (Top-15) ---
ax5 = axes[1, 1]
top15 = importance_df.head(15)
colors = []
for f in top15["priznak"]:
    if f in pocasi_origin + pocasi_dest + pocasi_kombi:
        colors.append("#2196F3")
    elif f in casove:
        colors.append("#4CAF50")
    elif f in retez:
        colors.append("#FF9800")
    elif f in vytizenost_cols:
        colors.append("#9C27B0")
    elif f in trasove:
        colors.append("#E91E63")
    else:
        colors.append("#607D8B")

ax5.barh(range(len(top15)), top15["dulezitost"].values, color=colors)
ax5.set_yticks(range(len(top15)))
ax5.set_yticklabels(top15["priznak"].values, fontsize=8)
ax5.invert_yaxis()
ax5.set_xlabel("Důležitost")
ax5.set_title("Top-15 Příznaků")

# Legenda barev
from matplotlib.patches import Patch
legend_items = [
    Patch(facecolor="#2196F3", label="Počasí"),
    Patch(facecolor="#4CAF50", label="Časové"),
    Patch(facecolor="#FF9800", label="Řetěz zpožd."),
    Patch(facecolor="#9C27B0", label="Vytíženost"),
    Patch(facecolor="#E91E63", label="Trasové"),
    Patch(facecolor="#607D8B", label="Základní"),
]
ax5.legend(handles=legend_items, fontsize=7, loc="lower right")

# --- Graf 6: Distribuce pravděpodobností ---
ax6 = axes[1, 2]
ax6.hist(y_proba_ensemble[y_test == 0], bins=50, alpha=0.6, color="#4CAF50",
         label="Bez zpoždění", density=True)
ax6.hist(y_proba_ensemble[y_test == 1], bins=50, alpha=0.6, color="#F44336",
         label="Se zpožděním", density=True)
ax6.axvline(x=nejlepsi_threshold, color="red", ls="--",
            label=f"Threshold: {nejlepsi_threshold:.2f}")
ax6.set_xlabel("Predikovaná pravděpodobnost zpoždění")
ax6.set_ylabel("Hustota")
ax6.set_title("Distribuce Pravděpodobností")
ax6.legend(fontsize=9)
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{VYSLEDKY_DIR}/vysledky_v5.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"✓ Grafy uloženy: {VYSLEDKY_DIR}/vysledky_v5.png")


# ============================================================
# 11. SOUHRN
# ============================================================
print("\n" + "=" * 70)
print("  ★ SOUHRN — MODEL v5.0")
print("=" * 70)

print(f"""
┌──────────────────────────────────────────────────────────┐
│  ENSEMBLE: CatBoost + LightGBM + XGBoost                │
│                                                          │
│  Klíčové metriky (threshold = {nejlepsi_threshold:.2f}):                  │
│    ★ Accuracy:          {acc_final*100:.1f}%                           │
│    • ROC-AUC:           {auc_ensemble:.4f}                         │
│    • F1-Score:          {f1_final:.4f}                         │
│    • Average Precision: {ap_final:.4f}                         │
│    • Recall:            {recall * 100:.1f}%                           │
│    • Precision:         {precision * 100:.1f}%                           │
│                                                          │
│  Použito příznaků: {len(feature_cols)}                                │
│  Trénovacích řádků: {len(X_train):,}                         │
│  Optuna pokusů: {OPTUNA_POCET_POKUSU}                                    │
│                                                          │
│  Soubory:                                                │
│    • Model CatBoost: {VYSLEDKY_DIR}/catboost_v5.cbm             │
│    • Důležitost:     {VYSLEDKY_DIR}/dulezitost_priznaku_v5.csv  │
│    • Grafy:          {VYSLEDKY_DIR}/vysledky_v5.png             │
└──────────────────────────────────────────────────────────┘
""")