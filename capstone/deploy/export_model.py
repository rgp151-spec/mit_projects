"""Train a CatBoost price model on used_cars.csv and save it for the web app.

Run locally (not on GoDaddy):  python deploy/export_model.py
Produces deploy/model.cbm and deploy/model_meta.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE.parent / "used_cars.csv")

# --- feature engineering (must match app.py::build_row) ---
df = df.dropna(subset=["Price"])
df["Brand"] = df["Name"].str.split().str[0].str.lower()
df["Model"] = df["Name"].str.split().str[1].str.lower()
df["Car_Age"] = 2026 - df["Year"]
df["Km_log"] = np.log1p(df["Kilometers_Driven"])

CAT = ["Brand", "Model", "Location", "Fuel_Type", "Transmission", "Owner_Type"]
NUM = ["Year", "Car_Age", "Km_log", "Mileage", "Engine", "Power", "Seats"]
FEATURES = CAT + NUM

for c in CAT:
    df[c] = df[c].fillna("unknown").astype(str)
X, y = df[FEATURES], np.log(df["Price"])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model = CatBoostRegressor(iterations=1500, learning_rate=0.05, depth=6,
                          loss_function="RMSE", random_seed=42, verbose=200)
model.fit(X_tr, y_tr, cat_features=CAT, eval_set=(X_te, y_te), early_stopping_rounds=100)

pred = np.exp(model.predict(X_te))
print(f"Test R2 (price): {r2_score(np.exp(y_te), pred):.3f}  MAE: {mean_absolute_error(np.exp(y_te), pred):.2f} lakh")

model.save_model(HERE / "model.cbm")
meta = {
    "features": FEATURES, "cat": CAT, "num": NUM,
    "choices": {c: sorted(df[c].unique().tolist()) for c in
                ["Location", "Fuel_Type", "Transmission", "Owner_Type"]},
    "brands": sorted(df["Brand"].unique().tolist()),
}
(HERE / "model_meta.json").write_text(json.dumps(meta, indent=2))
print("Saved model.cbm and model_meta.json")
