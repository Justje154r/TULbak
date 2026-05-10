import pandas as pd
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from catboost import CatBoostClassifier
import numpy as np

# --------------------------
# 1. NAČTENÍ VŠECH SOUBORŮ
# --------------------------

files = sorted(glob.glob("parquet_weather/part_*_weather.parquet"))
print("Nalezeno souborů:", len(files))

df_list = []
for f in files:
    print("Čtu:", f)
    df_list.append(pd.read_parquet(f))

df = pd.concat(df_list, ignore_index=True)
print("Celkový počet řádků:", len(df))

# --------------------------
# 2. FEATURE LIST
# --------------------------

num_cols = [
    "month", "day_of_week",
    "op_unique_carrier", "origin", "dest",
    "crs_dep_time", "crs_arr_time",
    "distance",

    # Počasí:
    "temp", "wspd", "pres", "prcp"
]

# --------------------------
# 3. ČIŠTĚNÍ DAT
# --------------------------

df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=num_cols + ["delay"])

print("Po vyčištění:", len(df))

# --------------------------
# 4. TRAIN / VAL / TEST
# --------------------------

X = df[num_cols]
y = df["delay"]

# 90% train, 10% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.10, random_state=42, stratify=y
)

# val = 5%, test = 5%
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("Train:", len(X_train), 
      "Val:", len(X_val), 
      "Test:", len(X_test))

# --------------------------
# 5. CLASS WEIGHTS
# --------------------------

weights = {
    0: (len(y) / (2 * (y == 0).sum())),
    1: (len(y) / (2 * (y == 1).sum()))
}

print("Váhy tříd:", weights)

# --------------------------
# 6. CATBOOST MODEL
# --------------------------

model = CatBoostClassifier(
    iterations=500,
    depth=8,
    learning_rate=0.05,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
    verbose=50,
    class_weights=weights,
)

model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    use_best_model=True
)

# --------------------------
# 7. TESTOVÁNÍ
# --------------------------

pred = model.predict(X_test)

report = classification_report(y_test, pred)
acc = accuracy_score(y_test, pred)

print("\n=== Classification report ===")
print(report)
print("Accuracy:", acc)

# --------------------------
# 8. ULOŽENÍ MODELU
# --------------------------

model.save_model("final_catboost_model.cbm")
print("\nModel uložen jako final_catboost_model.cbm")
