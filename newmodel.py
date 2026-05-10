"""
Model predikce zpoždění letů s meteorologickými daty.
Verze 3.0 - vylepšená přesnost, grafy a podrobná analýza.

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
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

# ==========================
# 1. NAČTENÍ DAT
# ==========================

print("=" * 70)
print("NAČÍTÁNÍ DAT S POČASÍM")
print("=" * 70)

# Používáme soubory s počasím
soubory = sorted(glob.glob("parquet_weather/*_weather.parquet"))
soubory = [f for f in soubory if "_weather_weather" not in f]

print(f"Nalezeno souborů: {len(soubory)}")

# Počet řádků z každého souboru (zvýšit pokud máte dost RAM)
RADKU_NA_SOUBOR = 20000

dfs = []
for f in soubory:
    df_cast = pd.read_parquet(f)
    
    if len(df_cast) > RADKU_NA_SOUBOR:
        df_cast = df_cast.sample(RADKU_NA_SOUBOR, random_state=42)
    
    dfs.append(df_cast)

df = pd.concat(dfs, ignore_index=True)
print(f"✓ Celkem načteno: {len(df):,} řádků")

# ==========================
# 2. FEATURE ENGINEERING
# ==========================

print("\n" + "=" * 70)
print("VYTVÁŘENÍ PŘÍZNAKŮ (FEATURE ENGINEERING)")
print("=" * 70)

# --- Časové příznaky ---
print("Vytvářím časové příznaky...")

# Hodina odletu
df["hodina_odletu"] = (df["crs_dep_time"] // 100).astype(int).clip(0, 23)

# Hodina příletu
df["hodina_priletu"] = (df["crs_arr_time"] // 100).astype(int).clip(0, 23)

# Část dne
def cast_dne(hodina):
    if 5 <= hodina < 12:
        return 0  # ráno
    elif 12 <= hodina < 17:
        return 1  # odpoledne
    elif 17 <= hodina < 21:
        return 2  # večer
    else:
        return 3  # noc

df["cast_dne"] = df["hodina_odletu"].apply(cast_dne)

# Víkend
df["je_vikend"] = (df["day_of_week"] >= 6).astype(int)

# Roční období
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

# Svátky a prázdniny
svatky = [
    (1, 1), (1, 2),  # Nový rok
    (7, 4), (7, 5),  # Den nezávislosti
    (11, 23), (11, 24), (11, 25), (11, 26), (11, 27),  # Thanksgiving
    (12, 23), (12, 24), (12, 25), (12, 26), (12, 27),  # Vánoce
    (12, 31),  # Silvestr
]
df["je_svatek"] = df.apply(
    lambda x: 1 if (x["month"], x["day_of_month"]) in svatky else 0, 
    axis=1
)

# --- Meteorologické příznaky ---
print("Zpracovávám meteorologické příznaky...")

pocasi_sloupce = ["temp", "prcp", "wspd", "pres", "cloud_cover"]
for sloupec in pocasi_sloupce:
    if sloupec in df.columns:
        df[sloupec] = df[sloupec].fillna(df[sloupec].median())

# Extrémní počasí
if "temp" in df.columns:
    df["je_mraz"] = (df["temp"] < 0).astype(int)
    df["silny_mraz"] = (df["temp"] < -10).astype(int)
    df["je_horko"] = (df["temp"] > 30).astype(int)

if "prcp" in df.columns:
    df["jsou_srazky"] = (df["prcp"] > 0).astype(int)
    df["silne_srazky"] = (df["prcp"] > 5).astype(int)

if "wspd" in df.columns:
    df["je_vitr"] = (df["wspd"] > 25).astype(int)
    df["silny_vitr"] = (df["wspd"] > 40).astype(int)

if "cloud_cover" in df.columns:
    df["je_zatazeno"] = (df["cloud_cover"] > 80).astype(int)

# Index špatného počasí
df["index_spatneho_pocasi"] = 0
for sl in ["je_mraz", "jsou_srazky", "je_vitr", "je_zatazeno"]:
    if sl in df.columns:
        df["index_spatneho_pocasi"] += df[sl]

# --- Příznaky tras ---
print("Vytvářím příznaky tras...")

# Kategorie vzdálenosti
df["kategorie_vzdalenosti"] = pd.cut(
    df["distance"], 
    bins=[0, 500, 1000, 2000, 10000], 
    labels=[0, 1, 2, 3]
).astype(float).fillna(1)

# Doba letu v hodinách
df["doba_letu_hodiny"] = df["crs_elapsed_time"] / 60

# --- Agregované statistiky ---
print("Počítám agregované statistiky...")

# Historická míra zpoždění podle letiště odletu
mira_zpozdeni_origin = df.groupby("origin")["delay"].mean().to_dict()
df["mira_zpozdeni_origin"] = df["origin"].map(mira_zpozdeni_origin)

# Historická míra zpoždění podle cílového letiště
mira_zpozdeni_dest = df.groupby("dest")["delay"].mean().to_dict()
df["mira_zpozdeni_dest"] = df["dest"].map(mira_zpozdeni_dest)

# Vytíženost letiště
vytizenost = df.groupby("origin").size().to_dict()
max_vytizenost = max(vytizenost.values())
df["vytizenost_letiste"] = df["origin"].map(vytizenost) / max_vytizenost

# Spolehlivost dopravce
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

# Seznam příznaků
priznaky = [
    # Základní
    "month", "day_of_week", "day_of_month",
    "op_unique_carrier", "origin", "dest",
    "distance", "crs_elapsed_time",
    
    # Časové
    "hodina_odletu", "hodina_priletu", "cast_dne",
    "je_vikend", "rocni_obdobi", "je_svatek",
    
    # Meteorologické
    "temp", "prcp", "wspd", "pres", "cloud_cover",
    "je_mraz", "jsou_srazky", "je_vitr", "je_zatazeno",
    "index_spatneho_pocasi",
    
    # Trasové a agregované
    "kategorie_vzdalenosti", "doba_letu_hodiny",
    "mira_zpozdeni_origin", "mira_zpozdeni_dest",
    "vytizenost_letiste", "spolehlivost_dopravce",
]

# Filtrujeme jen existující sloupce
priznaky = [p for p in priznaky if p in df.columns]

# Kategorické příznaky
kategoricke = ["op_unique_carrier", "origin", "dest"]
kategoricke = [k for k in kategoricke if k in priznaky]

X = df[priznaky].copy()
y = df[cilova_promenna].copy()

# Vyplnění chybějících hodnot
X = X.fillna(0)

print(f"Počet příznaků: {len(priznaky)}")
print(f"Rozměr X: {X.shape}")
print(f"Rozložení tříd: 0 (bez zpoždění): {(y==0).sum():,}, 1 (zpoždění): {(y==1).sum():,}")
print(f"Poměr zpoždění: {y.mean()*100:.1f}%")

# ==========================
# 4. ROZDĚLENÍ DAT
# ==========================

print("\n" + "=" * 70)
print("ROZDĚLENÍ DAT NA TRÉNOVACÍ/VALIDAČNÍ/TESTOVACÍ")
print("=" * 70)

# Train 85% / Val 5% / Test 10%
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

# Indexy kategorických příznaků
kat_indexy = [priznaky.index(k) for k in kategoricke]

train_pool = Pool(X_train, y_train, cat_features=kat_indexy)
val_pool = Pool(X_val, y_val, cat_features=kat_indexy)

model = CatBoostClassifier(
    # Ztrátová funkce a metrika
    loss_function="Logloss",
    eval_metric="F1",
    
    # Architektura modelu
    depth=10,                    # Hlubší stromy
    l2_leaf_reg=1,               # Menší regularizace
    min_data_in_leaf=50,         # Minimum vzorků v listu
    
    # Parametry učení
    learning_rate=0.03,          # Pomalejší učení = lepší výsledky
    iterations=3000,             # Více iterací
    
    # Vyvážení tříd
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

# Uložení modelu
model.save_model("model_zpozdeni_letu_v3.cbm")
print("\n✓ Model uložen: model_zpozdeni_letu_v3.cbm")

# ==========================
# 7. VYHODNOCENÍ NA TESTU
# ==========================

print("\n" + "=" * 70)
print("VYHODNOCENÍ NA TESTOVACÍ SADĚ")
print("=" * 70)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Klasický výstup
print("\n=== Classification report (CatBoost) ===")
print(classification_report(y_test, y_pred))

# AUC
auc = roc_auc_score(y_test, y_proba)
print(f"AUC: {auc}")

# Další metriky
f1 = f1_score(y_test, y_pred)
ap = average_precision_score(y_test, y_proba)

print(f"\n--- Další metriky ---")
print(f"F1-Score: {f1:.4f}")
print(f"Average Precision: {ap:.4f}")

# Matice záměn
print("\n--- Matice záměn ---")
cm = confusion_matrix(y_test, y_pred)
print(f"                 Predikce")
print(f"                 0        1")
print(f"Skutečnost 0    {cm[0,0]:>6}   {cm[0,1]:>6}  (TN, FP)")
print(f"           1    {cm[1,0]:>6}   {cm[1,1]:>6}  (FN, TP)")

# Procenta
tn, fp, fn, tp = cm.ravel()
print(f"\nTrue Negative Rate (Specificity): {tn/(tn+fp)*100:.1f}%")
print(f"True Positive Rate (Recall):      {tp/(tp+fn)*100:.1f}%")
print(f"Positive Predictive Value (Precision): {tp/(tp+fp)*100:.1f}%")

# ==========================
# 8. GRAFY
# ==========================

print("\n" + "=" * 70)
print("GENEROVÁNÍ GRAFŮ")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Graf 1: ROC křivka
ax1 = axes[0, 0]
fpr, tpr, _ = roc_curve(y_test, y_proba)
ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'CatBoost (AUC = {auc:.4f})')
ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Náhodný model')
ax1.fill_between(fpr, tpr, alpha=0.3)
ax1.set_xlabel('False Positive Rate (1 - Specificity)')
ax1.set_ylabel('True Positive Rate (Recall)')
ax1.set_title('ROC Křivka')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)

# Graf 2: Precision-Recall křivka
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

# Graf 3: Matice záměn
ax3 = axes[1, 0]
im = ax3.imshow(cm, cmap='Blues')
ax3.set_xticks([0, 1])
ax3.set_yticks([0, 1])
ax3.set_xticklabels(['Bez zpoždění (0)', 'Zpoždění (1)'])
ax3.set_yticklabels(['Bez zpoždění (0)', 'Zpoždění (1)'])
ax3.set_xlabel('Predikce')
ax3.set_ylabel('Skutečnost')
ax3.set_title('Matice Záměn')

# Přidání hodnot do buněk
for i in range(2):
    for j in range(2):
        text = ax3.text(j, i, f'{cm[i, j]:,}\n({cm[i,j]/cm.sum()*100:.1f}%)',
                       ha="center", va="center", color="white" if cm[i,j] > cm.max()/2 else "black",
                       fontsize=12, fontweight='bold')

# Graf 4: Důležitost příznaků (Top 15)
ax4 = axes[1, 1]
dulezitost = model.get_feature_importance()
dulezitost_df = pd.DataFrame({
    'priznak': priznaky,
    'dulezitost': dulezitost
}).sort_values('dulezitost', ascending=True).tail(15)

barvy = ['#2ecc71' if 'temp' in p or 'prcp' in p or 'wspd' in p or 'pres' in p or 
         'cloud' in p or 'mraz' in p or 'srazky' in p or 'vitr' in p or 
         'zatazeno' in p or 'pocasi' in p else '#3498db' 
         for p in dulezitost_df['priznak']]

ax4.barh(dulezitost_df['priznak'], dulezitost_df['dulezitost'], color=barvy)
ax4.set_xlabel('Důležitost')
ax4.set_title('Top 15 Nejdůležitějších Příznaků')
ax4.axvline(x=dulezitost_df['dulezitost'].mean(), color='red', linestyle='--', label='Průměr')

# Legenda pro barvy
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#2ecc71', label='Meteorologické'),
                   Patch(facecolor='#3498db', label='Ostatní')]
ax4.legend(handles=legend_elements, loc='lower right')

plt.tight_layout()
plt.savefig('vysledky_modelu.png', dpi=150, bbox_inches='tight')
print("✓ Graf uložen: vysledky_modelu.png")
plt.show()

# ==========================
# 9. DŮLEŽITOST PŘÍZNAKŮ
# ==========================

print("\n" + "=" * 70)
print("DŮLEŽITOST PŘÍZNAKŮ (FEATURE IMPORTANCE)")
print("=" * 70)

dulezitost_df_full = pd.DataFrame({
    'Příznak': priznaky,
    'Důležitost': dulezitost
}).sort_values('Důležitost', ascending=False)

print(f"\n{'Příznak':<30} {'Důležitost':>12}")
print("-" * 44)
for _, radek in dulezitost_df_full.head(20).iterrows():
    print(f"{radek['Příznak']:<30} {radek['Důležitost']:>12.2f}")

# Uložení
dulezitost_df_full.to_csv("dulezitost_priznaku.csv", index=False)
print("\n✓ Důležitost příznaků uložena: dulezitost_priznaku.csv")

# ==========================
# 10. ANALÝZA VLIVU POČASÍ
# ==========================

print("\n" + "=" * 70)
print("ANALÝZA VLIVU POČASÍ NA PREDIKCE")
print("=" * 70)

pocasi_priznaky = [
    "temp", "prcp", "wspd", "pres", "cloud_cover",
    "je_mraz", "jsou_srazky", "je_vitr", "je_zatazeno",
    "index_spatneho_pocasi", "silny_mraz", "je_horko",
    "silne_srazky", "silny_vitr"
]
pocasi_priznaky = [p for p in pocasi_priznaky if p in priznaky]

pocasi_dulezitost = dulezitost_df_full[dulezitost_df_full['Příznak'].isin(pocasi_priznaky)]
celkova_dulezitost = dulezitost_df_full['Důležitost'].sum()
pocasi_celkem = pocasi_dulezitost['Důležitost'].sum()

print(f"\nCelkový podíl meteorologických příznaků: {pocasi_celkem/celkova_dulezitost*100:.1f}%")
print(f"\nMeteorologické příznaky podle důležitosti:")
print(f"{'Příznak':<25} {'Důležitost':>10} {'Podíl':>10}")
print("-" * 47)
for _, radek in pocasi_dulezitost.sort_values('Důležitost', ascending=False).iterrows():
    podil = radek['Důležitost'] / celkova_dulezitost * 100
    print(f"{radek['Příznak']:<25} {radek['Důležitost']:>10.2f} {podil:>9.1f}%")

# ==========================
# 11. SHRNUTÍ
# ==========================

print("\n" + "=" * 70)
print("SHRNUTÍ VÝSLEDKŮ")
print("=" * 70)

print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                        VÝSLEDKY MODELU                               ║
╠══════════════════════════════════════════════════════════════════════╣
║  Metrika                          Hodnota                            ║
╠══════════════════════════════════════════════════════════════════════╣
║  ROC-AUC                          {auc:.4f}                             ║
║  F1-Score                         {f1:.4f}                             ║
║  Average Precision                {ap:.4f}                             ║
║  Accuracy                         {(y_pred == y_test).mean():.4f}                             ║
╠══════════════════════════════════════════════════════════════════════╣
║  True Positive Rate (Recall)      {tp/(tp+fn)*100:.1f}%                              ║
║  True Negative Rate (Specificity) {tn/(tn+fp)*100:.1f}%                              ║
║  Precision                        {tp/(tp+fp)*100:.1f}%                              ║
╠══════════════════════════════════════════════════════════════════════╣
║  Počet trénovacích vzorků         {len(X_train):,}                            ║
║  Počet příznaků                   {len(priznaky)}                                ║
║  Podíl meteorologických příznaků  {pocasi_celkem/celkova_dulezitost*100:.1f}%                             ║
╚══════════════════════════════════════════════════════════════════════╝

Uložené soubory:
  • Model: model_zpozdeni_letu_v3.cbm
  • Grafy: vysledky_modelu.png
  • Důležitost příznaků: dulezitost_priznaku.csv
""")

print("=" * 70)
print("HOTOVO!")
print("=" * 70)