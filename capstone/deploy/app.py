"""Flask app serving the CatBoost used-car price model.

Routes:
  GET  /             HTML form
  POST /api/predict  JSON in -> {"price_lakh": float}
  GET  /health       "ok"
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from flask import Flask, jsonify, render_template, request

HERE = Path(__file__).resolve().parent
MODEL = CatBoostRegressor()
MODEL.load_model(str(HERE / "model.cbm"))
META = json.loads((HERE / "model_meta.json").read_text())

app = Flask(__name__, template_folder=str(HERE / "templates"))

# If the form lives on a different domain (e.g. GoDaddy Website Builder),
# list that origin here so browsers allow the call.
ALLOWED_ORIGINS = {"https://www.yourdomain.com", "https://yourdomain.com"}


@app.after_request
def cors(resp):
    origin = request.headers.get("Origin")
    if origin in ALLOWED_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    return resp


def build_row(d: dict) -> pd.DataFrame:
    """Same feature engineering as export_model.py."""
    name = str(d.get("name", "")).strip().lower().split()
    year = int(d["year"])
    row = {
        "Brand": name[0] if name else "unknown",
        "Model": name[1] if len(name) > 1 else "unknown",
        "Location": str(d.get("location", "unknown")),
        "Fuel_Type": str(d.get("fuel_type", "unknown")),
        "Transmission": str(d.get("transmission", "unknown")),
        "Owner_Type": str(d.get("owner_type", "unknown")),
        "Year": year,
        "Car_Age": 2026 - year,
        "Km_log": np.log1p(float(d["kilometers_driven"])),
        "Mileage": float(d["mileage"]) if d.get("mileage") not in (None, "") else np.nan,
        "Engine": float(d["engine"]) if d.get("engine") not in (None, "") else np.nan,
        "Power": float(d["power"]) if d.get("power") not in (None, "") else np.nan,
        "Seats": float(d["seats"]) if d.get("seats") not in (None, "") else np.nan,
    }
    return pd.DataFrame([row], columns=META["features"])


@app.get("/")
def index():
    return render_template("index.html", choices=META["choices"])


@app.get("/health")
def health():
    return "ok"


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        X = build_row(data)
    except (KeyError, ValueError) as e:
        return jsonify(error=f"Bad input: {e}"), 400
    price = float(np.exp(MODEL.predict(X)[0]))
    return jsonify(price_lakh=round(price, 2))


if __name__ == "__main__":  # local testing
    app.run(debug=True, port=5000)
