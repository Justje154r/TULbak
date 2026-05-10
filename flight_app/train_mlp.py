"""
Trénink neuronové sítě (MLP) pro predikci zpoždění letů.
Spusťte po prepare_web_data.py — používá stejná data.

Vytvoří: web_data/mlp_model.pkl + web_data/mlp_scaler.pkl
"""

import glob, json, pickle, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

PARQUET_DIR = "../parquet_weather_v2"
OUTPUT_DIR = "web_data"
RANDOM_SEED = 42
SMOOTHING_FACTOR = 30

print("=" * 60)
print("  TRÉNINK NEURONOVÉ SÍTĚ (MLP)")
print("=" * 60)

# =============================================
# 1. NAČTENÍ DAT
# =============================================
print("\n[1/5] Načítání dat...")
soubory = sorted(glob.glob(f"{PARQUET_DIR}/*.parquet"))
dfs = []
for f in soubory:
    df_cast = pd.read_parquet(f)
    if len(df_cast) > 70000:
        df_cast = df_cast.sample(70000, random_state=RANDOM_SEED)
    dfs.append(df_cast)

df = pd.concat(dfs, ignore_index=True)
print(f"  Načteno: {len(df):,} řádků")

if "delay" not in df.columns:
    df["delay"] = (df["dep_delay"] >= 15).astype(int)

if "crs_dep_time" in df.columns:
    df["hodina_odletu"] = (df["crs_dep_time"] // 100).clip(0, 23).astype(int)
if "crs_arr_time" in df.columns:
    df["hodina_priletu"] = (df["crs_arr_time"] // 100).clip(0, 23).astype(int)

# =============================================
# 2. FEATURE ENGINEERING (stejné jako CatBoost)
# =============================================
print("\n[2/5] Feature engineering...")

df["origin_key"] = df["origin"].astype(str)
df["dest_key"] = df["dest"].astype(str)
df["carrier_key"] = df["op_unique_carrier"].astype(str)

# Temporal
df["cast_dne"] = pd.cut(df["hodina_odletu"], bins=[-1,5,11,17,24], labels=[0,1,2,3]).astype(int)
df["vikend"] = df["day_of_week"].isin([6,7]).astype(int)
season_map = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}
df["rocni_obdobi"] = df["month"].map(season_map)
df["pondelni_patek"] = df["day_of_week"].isin([1,5]).astype(int)

# Weather binary
for prefix, loc in [("origin", "origin"), ("dest", "dest")]:
    df[f"{prefix}_mraz"] = (df[f"{loc}_temp"] < 0).astype(int)
    df[f"{prefix}_srazky"] = (df[f"{loc}_prcp"] > 0).astype(int)
    df[f"{prefix}_silne_srazky"] = (df[f"{loc}_prcp"] > 5).astype(int)
    df[f"{prefix}_vitr"] = (df[f"{loc}_wspd"] > 25).astype(int)
    df[f"{prefix}_silny_vitr"] = (df[f"{loc}_wspd"] > 40).astype(int)
    df[f"{prefix}_zatazeno"] = (df[f"{loc}_cloud_cover"] > 80).astype(int)
    df[f"{prefix}_spatne_pocasi"] = df[f"{prefix}_mraz"] + df[f"{prefix}_srazky"] + df[f"{prefix}_vitr"] + df[f"{prefix}_zatazeno"]

# Combined weather
df["rozdil_teplot"] = abs(df["dest_temp"] - df["origin_temp"])
df["max_vitr"] = df[["origin_wspd", "dest_wspd"]].max(axis=1)
df["max_srazky"] = df[["origin_prcp", "dest_prcp"]].max(axis=1)
df["max_spatne_pocasi"] = df[["origin_spatne_pocasi", "dest_spatne_pocasi"]].max(axis=1)
df["celkove_spatne_pocasi"] = df["origin_spatne_pocasi"] + df["dest_spatne_pocasi"]
df["oba_spatne_pocasi"] = ((df["origin_spatne_pocasi"] > 0) & (df["dest_spatne_pocasi"] > 0)).astype(int)

# Weather × time
df["spatne_pocasi_spicka"] = df["max_spatne_pocasi"] * df["hodina_odletu"].isin([6,7,8,9,16,17,18,19]).astype(int)
noc = df["hodina_odletu"].isin([22,23,0,1,2,3,4,5]).astype(int)
df["vitr_v_noci"] = (df["max_vitr"] > 20).astype(int) * noc
df["spatne_pocasi_vikend"] = df["max_spatne_pocasi"] * df["vikend"]
df["origin_namraza"] = ((df["origin_prcp"] > 0) & (df["origin_temp"] < 2)).astype(int)
df["dest_namraza"] = ((df["dest_prcp"] > 0) & (df["dest_temp"] < 2)).astype(int)
df["namraza"] = (df["origin_namraza"] | df["dest_namraza"]).astype(int)
df["origin_boure"] = ((df["origin_wspd"] > 30) & (df["origin_prcp"] > 2)).astype(int)
df["dest_boure"] = ((df["dest_wspd"] > 30) & (df["dest_prcp"] > 2)).astype(int)

# Route
df["kategorie_vzdalenosti"] = pd.cut(df["distance"], bins=[0,500,1000,2000,99999], labels=[0,1,2,3]).astype(int)
df["doba_letu_hodiny"] = df["crs_elapsed_time"] / 60

# Traffic (simplified)
traffic_o = df.groupby(["origin_key", "hodina_odletu"])["delay"].transform("count")
traffic_d = df.groupby(["dest_key", "hodina_odletu"])["delay"].transform("count")
df["pocet_letu_hodina"] = traffic_o
df["pocet_letu_dest_hodina"] = traffic_d

# =============================================
# 3. SPLIT + TARGET ENCODING
# =============================================
print("\n[3/5] Rozdělení dat a target encoding...")

feature_cols = [
    "month", "day_of_week", "day_of_month", "distance", "crs_elapsed_time",
    "hodina_odletu", "hodina_priletu", "cast_dne", "vikend", "rocni_obdobi", "pondelni_patek",
    "origin_temp", "origin_prcp", "origin_wspd", "origin_pres", "origin_cloud_cover",
    "origin_mraz", "origin_srazky", "origin_silne_srazky", "origin_vitr", "origin_silny_vitr",
    "origin_zatazeno", "origin_spatne_pocasi",
    "dest_temp", "dest_prcp", "dest_wspd", "dest_pres", "dest_cloud_cover",
    "dest_mraz", "dest_srazky", "dest_silne_srazky", "dest_vitr", "dest_silny_vitr",
    "dest_zatazeno", "dest_spatne_pocasi",
    "rozdil_teplot", "max_vitr", "max_srazky", "max_spatne_pocasi",
    "celkove_spatne_pocasi", "oba_spatne_pocasi",
    "spatne_pocasi_spicka", "vitr_v_noci", "spatne_pocasi_vikend",
    "origin_namraza", "dest_namraza", "namraza", "origin_boure", "dest_boure",
    "pocet_letu_hodina", "pocet_letu_dest_hodina",
    "kategorie_vzdalenosti", "doba_letu_hodiny",
]

X = df[feature_cols].copy()
y = df["delay"].copy()

# Split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, random_state=RANDOM_SEED, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.111, random_state=RANDOM_SEED, stratify=y_temp)

global_mean = float(y_train.mean())

# Target encoding pro kategorické (origin, dest, carrier) — z train split
def smoothed_encoding(df_full, train_idx, col, target, smoothing=30):
    train_data = df_full.loc[train_idx]
    stats = train_data.groupby(col)[target].agg(["mean", "count"])
    gm = train_data[target].mean()
    stats["smoothed"] = (stats["count"] * stats["mean"] + smoothing * gm) / (stats["count"] + smoothing)
    return df_full[col].map(stats["smoothed"]).fillna(gm)

train_idx = X_train.index

# Přidat target-encoded features
for enc_col, src_col in [("te_origin", "origin_key"), ("te_dest", "dest_key"), ("te_carrier", "carrier_key")]:
    encoded = smoothed_encoding(df, train_idx, src_col, "delay", 30)
    X_train[enc_col] = encoded.loc[X_train.index]
    X_val[enc_col] = encoded.loc[X_val.index]
    X_test[enc_col] = encoded.loc[X_test.index]
    feature_cols.append(enc_col)

# Route encoding
df["route_key"] = df["origin_key"] + "_" + df["dest_key"]
encoded_route = smoothed_encoding(df, train_idx, "route_key", "delay", 30)
X_train["te_route"] = encoded_route.loc[X_train.index]
X_val["te_route"] = encoded_route.loc[X_val.index]
X_test["te_route"] = encoded_route.loc[X_test.index]
feature_cols.append("te_route")

print(f"  Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
print(f"  Features: {len(feature_cols)}")
print(f"  Delay rate: {y_train.mean():.3f}")

# =============================================
# 4. TRÉNINK MLP
# =============================================
print("\n[4/5] Trénink neuronové sítě...")

# Standardizace — důležité pro neuronky!
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train[feature_cols].fillna(0))
X_val_scaled = scaler.transform(X_val[feature_cols].fillna(0))
X_test_scaled = scaler.transform(X_test[feature_cols].fillna(0))

print(f"  Architektura: 128 → 64 → 32 (ReLU, Adam)")
print(f"  Trénink...")

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    alpha=0.001,           # L2 regularizace
    batch_size=1024,
    learning_rate="adaptive",
    learning_rate_init=0.001,
    max_iter=100,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=RANDOM_SEED,
    verbose=False,
)

mlp.fit(X_train_scaled, y_train)
print(f"  Iterace: {mlp.n_iter_}")

# =============================================
# 5. EVALUACE
# =============================================
print("\n[5/5] Evaluace...")

# Threshold optimalizace
from sklearn.metrics import accuracy_score
probas_val = mlp.predict_proba(X_val_scaled)[:, 1]
best_thr, best_acc = 0.5, 0
for thr in np.arange(0.3, 0.8, 0.01):
    preds = (probas_val >= thr).astype(int)
    acc = accuracy_score(y_val, preds)
    if acc > best_acc:
        best_acc = acc
        best_thr = thr

print(f"  Optimální threshold: {best_thr:.2f}")

# Test metriky
probas_test = mlp.predict_proba(X_test_scaled)[:, 1]
preds_test = (probas_test >= best_thr).astype(int)

acc = accuracy_score(y_test, preds_test)
auc = roc_auc_score(y_test, probas_test)
f1 = f1_score(y_test, preds_test)
prec = precision_score(y_test, preds_test)
rec = recall_score(y_test, preds_test)

print(f"\n  {'='*40}")
print(f"  VÝSLEDKY MLP na testovací sadě:")
print(f"  {'='*40}")
print(f"  Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
print(f"  AUC:       {auc:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  Precision: {prec:.4f} ({prec*100:.1f}%)")
print(f"  Recall:    {rec:.4f} ({rec*100:.1f}%)")
print(f"  Threshold: {best_thr:.2f}")

cm = confusion_matrix(y_test, preds_test)
print(f"\n  Confusion Matrix:")
print(f"    TN={cm[0][0]:,}  FP={cm[0][1]:,}")
print(f"    FN={cm[1][0]:,}  TP={cm[1][1]:,}")

# Porovnání s CatBoost
print(f"\n  {'='*40}")
print(f"  POROVNÁNÍ:")
print(f"  {'='*40}")
print(f"  CatBoost Ensemble: 79.9% accuracy, AUC 0.7345")
print(f"  MLP Neural Network: {acc*100:.1f}% accuracy, AUC {auc:.4f}")
diff = 79.9 - acc*100
print(f"  Rozdíl: CatBoost je o {diff:.1f}% lepší")

# Uložení
mlp_data = {
    "model": mlp,
    "scaler": scaler,
    "feature_cols": feature_cols,
    "threshold": float(best_thr),
    "metrics": {
        "accuracy": round(acc*100, 1),
        "auc": round(auc, 4),
        "f1": round(f1, 4),
        "precision": round(prec*100, 1),
        "recall": round(rec*100, 1),
        "threshold": round(best_thr, 2),
    },
}

with open(f"{OUTPUT_DIR}/mlp_model.pkl", "wb") as f:
    pickle.dump(mlp_data, f)
print(f"\n  ✓ Uloženo do {OUTPUT_DIR}/mlp_model.pkl")

print(f"\n{'='*60}")
print(f"  ✓ HOTOVO! Spusťte python app.py")
print(f"{'='*60}")
