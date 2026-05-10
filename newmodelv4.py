"""
Model predikce zpoždění letů s meteorologickými daty.
Verze 4.0 - počasí pro ORIGIN i DEST, více dat, vylepšená přesnost.

Autor: Flight Delay Prediction Project
"""

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    f1_score, 
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight

from catboost import CatBoostClassifier, Pool

# Nastavení grafů
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

# ==========================
# 1. NAČTENÍ DAT
# ==========================

print("=" * 70)
print("NAČÍTÁNÍ DAT S POČASÍM (ORIGIN + DEST)")
print("=" * 70)

# NOVÝ DATASET s počasím pro origin i dest
soubory = sorted(glob.glob("parquet_weather_v2/*_weather.parquet"))

print(f"Nalezeno souborů: {len(soubory)}")

# ZVÝŠENÝ POČET ŘÁDKŮ - více dat = lepší model
RADKU_NA_SOUBOR = 50000  # Zvýšeno z 20000!

dfs = []
for i, f in enumerate(soubory):
    df_cast = pd.read_parquet(f)
    
    if len(df_cast) > RADKU_NA_SOUBOR:
        df_cast = df_cast.sample(RADKU_NA_SOUBOR, random_state=42)
    
    dfs.append(df_cast)
    
    if (i + 1) % 10 == 0:
        print(f"  Načteno {i+1}/{len(soubory)} souborů...")

df = pd.concat(dfs, ignore_index=True)
print(f"\n✓ Celkem načteno: {len(df):,} řádků")

# ==========================
# 2. FEATURE ENGINEERING
# ==========================

print("\n" + "=" * 70)
print("VYTVÁŘENÍ PŘÍZNAKŮ (FEATURE ENGINEERING)")
print("=" * 70)

# --- Časové příznaky ---
print("Vytvářím časové příznaky...")

df["hodina_odletu"] = (df["crs_dep_time"] // 100).astype(int).clip(0, 23)
df["hodina_priletu"] = (df["crs_arr_time"] // 100).astype(int).clip(0, 23)

def cast_dne(hodina):
    if 5 <= hodina < 12:
        return 0  # ráno
    elif 12 <= hodina < 17:
        return 1  # odpoledne
    elif 17 <= hodina < 21:
        return 2  # večer
    else:
        return 3  # noc

df["cast_dne_odlet"] = df["hodina_odletu"].apply(cast_dne)
df["cast_dne_prilet"] = df["hodina_priletu"].apply(cast_dne)

df["je_vikend"] = (df["day_of_week"] >= 6).astype(int)

def rocni_obdobi(mesic):
    if mesic in [12, 1, 2]:
        return 0  # zima
    elif mesic in [3, 4, 5]:
        return 1  # jaro
    elif mesic in [6, 7, 8]:
        return 2  # léto
    else:
        return 3  # podzim

df["rocni_obdobi"] = df["month"].apply(rocni_obdobi)

# Svátky
svatky = [
    (1, 1), (1, 2), (7, 4), (7, 5),
    (11, 23), (11, 24), (11, 25), (11, 26), (11, 27),
    (12, 23), (12, 24), (12, 25), (12, 26), (12, 27), (12, 31),
]
df["je_svatek"] = df.apply(
    lambda x: 1 if (x["month"], x["day_of_month"]) in svatky else 0, 
    axis=1
)

# --- Meteorologické příznaky ORIGIN ---
print("Zpracovávám meteorologické příznaky ORIGIN...")

origin_pocasi = ["origin_temp", "origin_prcp", "origin_wspd", "origin_pres", "origin_cloud_cover"]
for sl in origin_pocasi:
    if sl in df.columns:
        df[sl] = df[sl].fillna(df[sl].median())

# Extrémní počasí - ORIGIN
if "origin_temp" in df.columns:
    df["origin_mraz"] = (df["origin_temp"] < 0).astype(int)
    df["origin_silny_mraz"] = (df["origin_temp"] < -10).astype(int)
    df["origin_horko"] = (df["origin_temp"] > 30).astype(int)

if "origin_prcp" in df.columns:
    df["origin_srazky"] = (df["origin_prcp"] > 0).astype(int)
    df["origin_silne_srazky"] = (df["origin_prcp"] > 5).astype(int)

if "origin_wspd" in df.columns:
    df["origin_vitr"] = (df["origin_wspd"] > 25).astype(int)
    df["origin_silny_vitr"] = (df["origin_wspd"] > 40).astype(int)

if "origin_cloud_cover" in df.columns:
    df["origin_zatazeno"] = (df["origin_cloud_cover"] > 80).astype(int)

# Index špatného počasí - ORIGIN
df["origin_spatne_pocasi"] = 0
for sl in ["origin_mraz", "origin_srazky", "origin_vitr", "origin_zatazeno"]:
    if sl in df.columns:
        df["origin_spatne_pocasi"] += df[sl]

# --- Meteorologické příznaky DEST ---
print("Zpracovávám meteorologické příznaky DEST...")

dest_pocasi = ["dest_temp", "dest_prcp", "dest_wspd", "dest_pres", "dest_cloud_cover"]
for sl in dest_pocasi:
    if sl in df.columns:
        df[sl] = df[sl].fillna(df[sl].median())

# Extrémní počasí - DEST
if "dest_temp" in df.columns:
    df["dest_mraz"] = (df["dest_temp"] < 0).astype(int)
    df["dest_silny_mraz"] = (df["dest_temp"] < -10).astype(int)
    df["dest_horko"] = (df["dest_temp"] > 30).astype(int)

if "dest_prcp" in df.columns:
    df["dest_srazky"] = (df["dest_prcp"] > 0).astype(int)
    df["dest_silne_srazky"] = (df["dest_prcp"] > 5).astype(int)

if "dest_wspd" in df.columns:
    df["dest_vitr"] = (df["dest_wspd"] > 25).astype(int)
    df["dest_silny_vitr"] = (df["dest_wspd"] > 40).astype(int)

if "dest_cloud_cover" in df.columns:
    df["dest_zatazeno"] = (df["dest_cloud_cover"] > 80).astype(int)

# Index špatného počasí - DEST
df["dest_spatne_pocasi"] = 0
for sl in ["dest_mraz", "dest_srazky", "dest_vitr", "dest_zatazeno"]:
    if sl in df.columns:
        df["dest_spatne_pocasi"] += df[sl]

# --- KOMBINOVANÉ příznaky počasí ---
print("Vytvářím kombinované příznaky počasí...")

# Rozdíl teplot mezi origin a dest
if "origin_temp" in df.columns and "dest_temp" in df.columns:
    df["rozdil_teplot"] = df["dest_temp"] - df["origin_temp"]

# Maximální index špatného počasí (horší z obou)
df["max_spatne_pocasi"] = df[["origin_spatne_pocasi", "dest_spatne_pocasi"]].max(axis=1)

# Součet špatného počasí
df["celkove_spatne_pocasi"] = df["origin_spatne_pocasi"] + df["dest_spatne_pocasi"]

# Špatné počasí na obou koncích
df["oba_spatne_pocasi"] = ((df["origin_spatne_pocasi"] > 0) & (df["dest_spatne_pocasi"] > 0)).astype(int)

# --- Příznaky tras ---
print("Vytvářím příznaky tras...")

df["kategorie_vzdalenosti"] = pd.cut(
    df["distance"], 
    bins=[0, 500, 1000, 2000, 10000], 
    labels=[0, 1, 2, 3]
).astype(float).fillna(1)

df["doba_letu_hodiny"] = df["crs_elapsed_time"] / 60

# --- Agregované statistiky ---
print("Počítám agregované statistiky...")

mira_zpozdeni_origin = df.groupby("origin")["delay"].mean().to_dict()
df["mira_zpozdeni_origin"] = df["origin"].map(mira_zpozdeni_origin)

mira_zpozdeni_dest = df.groupby("dest")["delay"].mean().to_dict()
df["mira_zpozdeni_dest"] = df["dest"].map(mira_zpozdeni_dest)

vytizenost = df.groupby("origin").size().to_dict()
max_vytizenost = max(vytizenost.values())
df["vytizenost_origin"] = df["origin"].map(vytizenost) / max_vytizenost

vytizenost_dest = df.groupby("dest").size().to_dict()
df["vytizenost_dest"] = df["dest"].map(vytizenost_dest) / max_vytizenost

mira_zpozdeni_dopravce = df.groupby("op_unique_carrier")["delay"].mean().to_dict()
df["spolehlivost_dopravce"] = df["op_unique_carrier"].map(mira_zpozdeni_dopravce)

print(f"✓ Vytvořeno příznaků: {len(df.columns)}")

# ==========================
# 3. PŘÍPRAVA DAT
# ==========================

print("\n" + "=" * 70)
print("PŘÍPRAVA DAT PRO MODEL")
print("=" * 70)

cilova_promenna = "delay"

# Seznam všech příznaků
priznaky = [
    # Základní
    "month", "day_of_week", "day_of_month",
    "op_unique_carrier", "origin", "dest",
    "distance", "crs_elapsed_time",
    
    # Časové
    "hodina_odletu", "hodina_priletu", 
    "cast_dne_odlet", "cast_dne_prilet",
    "je_vikend", "rocni_obdobi", "je_svatek",
    
    # Meteorologické ORIGIN
    "origin_temp", "origin_prcp", "origin_wspd", "origin_pres", "origin_cloud_cover",
    "origin_mraz", "origin_srazky", "origin_vitr", "origin_zatazeno",
    "origin_spatne_pocasi",
    
    # Meteorologické DEST
    "dest_temp", "dest_prcp", "dest_wspd", "dest_pres", "dest_cloud_cover",
    "dest_mraz", "dest_srazky", "dest_vitr", "dest_zatazeno",
    "dest_spatne_pocasi",
    
    # Kombinované počasí
    "rozdil_teplot", "max_spatne_pocasi", "celkove_spatne_pocasi", "oba_spatne_pocasi",
    
    # Trasové a agregované
    "kategorie_vzdalenosti", "doba_letu_hodiny",
    "mira_zpozdeni_origin", "mira_zpozdeni_dest",
    "vytizenost_origin", "vytizenost_dest",
    "spolehlivost_dopravce",
]

priznaky = [p for p in priznaky if p in df.columns]

kategoricke = ["op_unique_carrier", "origin", "dest"]
kategoricke = [k for k in kategoricke if k in priznaky]

X = df[priznaky].copy()
y = df[cilova_promenna].copy()

X = X.fillna(0)

print(f"Počet příznaků: {len(priznaky)}")
print(f"  - Meteorologických ORIGIN: {len([p for p in priznaky if 'origin_' in p and 'mira' not in p and 'vytizenost' not in p])}")
print(f"  - Meteorologických DEST: {len([p for p in priznaky if 'dest_' in p and 'mira' not in p and 'vytizenost' not in p])}")
print(f"  - Kombinovaných počasí: 4")
print(f"Rozměr X: {X.shape}")
print(f"Rozložení tříd: 0={(y==0).sum():,}, 1={(y==1).sum():,}")
print(f"Poměr zpoždění: {y.mean()*100:.1f}%")

# ==========================
# 4. ROZDĚLENÍ DAT
# ==========================

print("\n" + "=" * 70)
print("ROZDĚLENÍ DAT")
print("=" * 70)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.10, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.056, random_state=42, stratify=y_temp
)

print(f"Trénovací sada: {len(X_train):,} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Validační sada: {len(X_val):,} ({len(X_val)/len(X)*100:.1f}%)")
print(f"Testovací sada: {len(X_test):,} ({len(X_test)/len(X)*100:.1f}%)")

# ==========================
# 5. VÁHY TŘÍD
# ==========================

tridy = np.array([0, 1])
vahy = compute_class_weight(class_weight="balanced", classes=tridy, y=y_train)
vahy_trid = {t: v for t, v in zip(tridy, vahy)}
print(f"\nVáhy tříd: {vahy_trid}")

# ==========================
# 6. TRÉNOVÁNÍ MODELU
# ==========================

print("\n" + "=" * 70)
print("TRÉNOVÁNÍ MODELU CATBOOST")
print("=" * 70)

kat_indexy = [priznaky.index(k) for k in kategoricke]

train_pool = Pool(X_train, y_train, cat_features=kat_indexy)
val_pool = Pool(X_val, y_val, cat_features=kat_indexy)

model = CatBoostClassifier(
    loss_function="Logloss",
    eval_metric="F1",
    
    # Architektura
    depth=10,
    l2_leaf_reg=1,
    min_data_in_leaf=50,
    
    # Učení
    learning_rate=0.03,
    iterations=3000,
    
    # Váhy
    class_weights=[vahy_trid[0], vahy_trid[1]],
    
    # Early stopping
    od_type="Iter",
    od_wait=150,
    
    # Ostatní
    random_seed=42,
    verbose=200,
    
    # Vylepšení
    bootstrap_type="Bayesian",
    bagging_temperature=0.5,
    grow_policy="Lossguide",
    max_leaves=64,
)

print("\nZahajuji trénování...\n")

model.fit(
    train_pool, 
    eval_set=val_pool, 
    use_best_model=True,
    plot=False
)

model.save_model("model_zpozdeni_letu_v4.cbm")
print("\n✓ Model uložen: model_zpozdeni_letu_v4.cbm")

# ==========================
# 7. VYHODNOCENÍ
# ==========================

print("\n" + "=" * 70)
print("VYHODNOCENÍ NA TESTOVACÍ SADĚ")
print("=" * 70)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n=== Classification report (CatBoost) ===")
print(classification_report(y_test, y_pred))

auc = roc_auc_score(y_test, y_proba)
print(f"AUC: {auc}")

f1 = f1_score(y_test, y_pred)
ap = average_precision_score(y_test, y_proba)

print(f"\n--- Další metriky ---")
print(f"F1-Score: {f1:.4f}")
print(f"Average Precision: {ap:.4f}")

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\n--- Matice záměn ---")
print(f"                 Predikce")
print(f"                 0        1")
print(f"Skutečnost 0    {tn:>6}   {fp:>6}  (TN, FP)")
print(f"           1    {fn:>6}   {tp:>6}  (FN, TP)")

print(f"\nTrue Negative Rate (Specificity): {tn/(tn+fp)*100:.1f}%")
print(f"True Positive Rate (Recall):      {tp/(tp+fn)*100:.1f}%")
print(f"Precision:                        {tp/(tp+fp)*100:.1f}%")

# ==========================
# 8. GRAFY
# ==========================

print("\n" + "=" * 70)
print("GENEROVÁNÍ GRAFŮ")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# ROC křivka
ax1 = axes[0, 0]
fpr, tpr, _ = roc_curve(y_test, y_proba)
ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'CatBoost (AUC = {auc:.4f})')
ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Náhodný model')
ax1.fill_between(fpr, tpr, alpha=0.3)
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.set_title('ROC Křivka')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)

# Precision-Recall
ax2 = axes[0, 1]
precision, recall, _ = precision_recall_curve(y_test, y_proba)
ax2.plot(recall, precision, 'g-', linewidth=2, label=f'CatBoost (AP = {ap:.4f})')
ax2.axhline(y=y_test.mean(), color='k', linestyle='--', label=f'Baseline ({y_test.mean():.2f})')
ax2.fill_between(recall, precision, alpha=0.3, color='green')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.set_title('Precision-Recall Křivka')
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

# Matice záměn
ax3 = axes[1, 0]
im = ax3.imshow(cm, cmap='Blues')
ax3.set_xticks([0, 1])
ax3.set_yticks([0, 1])
ax3.set_xticklabels(['Bez zpoždění (0)', 'Zpoždění (1)'])
ax3.set_yticklabels(['Bez zpoždění (0)', 'Zpoždění (1)'])
ax3.set_xlabel('Predikce')
ax3.set_ylabel('Skutečnost')
ax3.set_title('Matice Záměn')
for i in range(2):
    for j in range(2):
        ax3.text(j, i, f'{cm[i, j]:,}\n({cm[i,j]/cm.sum()*100:.1f}%)',
                ha="center", va="center", 
                color="white" if cm[i,j] > cm.max()/2 else "black",
                fontsize=12, fontweight='bold')

# Důležitost příznaků
ax4 = axes[1, 1]
dulezitost = model.get_feature_importance()
dulezitost_df = pd.DataFrame({
    'priznak': priznaky,
    'dulezitost': dulezitost
}).sort_values('dulezitost', ascending=True).tail(20)

# Barvy: zelená pro origin počasí, oranžová pro dest počasí, modrá pro ostatní
def get_color(p):
    if 'origin_' in p and 'mira' not in p and 'vytizenost' not in p:
        return '#2ecc71'  # zelená - origin počasí
    elif 'dest_' in p and 'mira' not in p and 'vytizenost' not in p:
        return '#e67e22'  # oranžová - dest počasí
    elif p in ['rozdil_teplot', 'max_spatne_pocasi', 'celkove_spatne_pocasi', 'oba_spatne_pocasi']:
        return '#9b59b6'  # fialová - kombinované
    else:
        return '#3498db'  # modrá - ostatní

barvy = [get_color(p) for p in dulezitost_df['priznak']]
ax4.barh(dulezitost_df['priznak'], dulezitost_df['dulezitost'], color=barvy)
ax4.set_xlabel('Důležitost')
ax4.set_title('Top 20 Nejdůležitějších Příznaků')

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2ecc71', label='Počasí ORIGIN'),
    Patch(facecolor='#e67e22', label='Počasí DEST'),
    Patch(facecolor='#9b59b6', label='Kombinované'),
    Patch(facecolor='#3498db', label='Ostatní')
]
ax4.legend(handles=legend_elements, loc='lower right')

plt.tight_layout()
plt.savefig('vysledky_modelu_v4.png', dpi=150, bbox_inches='tight')
print("✓ Graf uložen: vysledky_modelu_v4.png")
plt.show()

# ==========================
# 9. DŮLEŽITOST PŘÍZNAKŮ
# ==========================

print("\n" + "=" * 70)
print("DŮLEŽITOST PŘÍZNAKŮ (TOP 25)")
print("=" * 70)

dulezitost_df_full = pd.DataFrame({
    'Příznak': priznaky,
    'Důležitost': dulezitost
}).sort_values('Důležitost', ascending=False)

print(f"\n{'Příznak':<30} {'Důležitost':>12}")
print("-" * 44)
for _, radek in dulezitost_df_full.head(25).iterrows():
    print(f"{radek['Příznak']:<30} {radek['Důležitost']:>12.2f}")

dulezitost_df_full.to_csv("dulezitost_priznaku_v4.csv", index=False)

# ==========================
# 10. ANALÝZA POČASÍ
# ==========================

print("\n" + "=" * 70)
print("ANALÝZA VLIVU POČASÍ NA PREDIKCE")
print("=" * 70)

origin_priznaky = [p for p in priznaky if 'origin_' in p and 'mira' not in p and 'vytizenost' not in p]
dest_priznaky = [p for p in priznaky if 'dest_' in p and 'mira' not in p and 'vytizenost' not in p]
kombi_priznaky = ['rozdil_teplot', 'max_spatne_pocasi', 'celkove_spatne_pocasi', 'oba_spatne_pocasi']
kombi_priznaky = [p for p in kombi_priznaky if p in priznaky]

celkova = dulezitost_df_full['Důležitost'].sum()

origin_dul = dulezitost_df_full[dulezitost_df_full['Příznak'].isin(origin_priznaky)]['Důležitost'].sum()
dest_dul = dulezitost_df_full[dulezitost_df_full['Příznak'].isin(dest_priznaky)]['Důležitost'].sum()
kombi_dul = dulezitost_df_full[dulezitost_df_full['Příznak'].isin(kombi_priznaky)]['Důležitost'].sum()

print(f"\nPodíl meteorologických příznaků:")
print(f"  • Počasí ORIGIN:     {origin_dul/celkova*100:>5.1f}%")
print(f"  • Počasí DEST:       {dest_dul/celkova*100:>5.1f}%")
print(f"  • Kombinované:       {kombi_dul/celkova*100:>5.1f}%")
print(f"  • CELKEM POČASÍ:     {(origin_dul+dest_dul+kombi_dul)/celkova*100:>5.1f}%")

# ==========================
# 11. SHRNUTÍ
# ==========================

print("\n" + "=" * 70)
print("SHRNUTÍ VÝSLEDKŮ")
print("=" * 70)

print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                     VÝSLEDKY MODELU v4.0                             ║
╠══════════════════════════════════════════════════════════════════════╣
║  Metrika                          Hodnota                            ║
╠══════════════════════════════════════════════════════════════════════╣
║  ROC-AUC                          {auc:.4f}                             ║
║  F1-Score                         {f1:.4f}                             ║
║  Average Precision                {ap:.4f}                             ║
║  Accuracy                         {(y_pred == y_test).mean():.4f}                             ║
╠══════════════════════════════════════════════════════════════════════╣
║  Recall (zpoždění)                {tp/(tp+fn)*100:>5.1f}%                             ║
║  Precision (zpoždění)             {tp/(tp+fp)*100:>5.1f}%                             ║
║  Specificity (bez zpoždění)       {tn/(tn+fp)*100:>5.1f}%                             ║
╠══════════════════════════════════════════════════════════════════════╣
║  Trénovacích vzorků               {len(X_train):,}                           ║
║  Počet příznaků                   {len(priznaky)}                                ║
║  Podíl počasí (ORIGIN+DEST)       {(origin_dul+dest_dul+kombi_dul)/celkova*100:>5.1f}%                             ║
╚══════════════════════════════════════════════════════════════════════╝

Uložené soubory:
  • Model: model_zpozdeni_letu_v4.cbm
  • Grafy: vysledky_modelu_v4.png
  • Důležitost příznaků: dulezitost_priznaku_v4.csv
""")

print("=" * 70)
print("HOTOVO!")
print("=" * 70)