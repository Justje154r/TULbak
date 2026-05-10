import pandas as pd
import glob
import xgboost as xgb

files = sorted(glob.glob("parquet_parts/part_*.parquet"))

params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "eta": 0.2,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 4.0
}

model = None

for f in files[:-1]:  # кроме последнего — он будет тестовым
    print("Training on:", f)
    df = pd.read_parquet(f)

    X = df[[
        "month","day_of_week","op_unique_carrier",
        "origin","dest","crs_dep_time",
        "crs_arr_time","distance"
    ]]

    y = df["delay"]

    dtrain = xgb.DMatrix(X, label=y)

    if model is None:
        model = xgb.train(params, dtrain, num_boost_round=100)
    else:
        model = xgb.train(params, dtrain, num_boost_round=50, xgb_model=model)

print("Training finished!")

# ---- TEST ----
df_test = pd.read_parquet(files[-1])
X_test = df_test[[
    "month","day_of_week","op_unique_carrier",
    "origin","dest","crs_dep_time",
    "crs_arr_time","distance"
]]
y_test = df_test["delay"]

dtest = xgb.DMatrix(X_test)
pred = (model.predict(dtest) > 0.5).astype(int)

from sklearn.metrics import classification_report
print(classification_report(y_test, pred))
