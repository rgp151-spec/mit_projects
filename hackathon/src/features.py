"""Feature building. Three levels, chosen with --fe on train.py:

    none    raw columns only (categoricals as pandas category)
    basic   + generic features that work on any tabular data (missing counts, frequency encoding)
    domain  + basic + domain_features() below, which you write once you've seen the real data

Trees handle NaN natively, so nothing is imputed.
"""
import numpy as np
import pandas as pd

import config

# The "reduced" feature set = --fe domain minus these 10 features, which had near-zero
# permutation importance on the synthetic data (notebooks/03_feature_importance.ipynb).
# Dropping them didn't change accuracy but made training 15-38% faster.
# Use with: train.py --drop reduced   (re-check the list on the real data)
REDUCED_DROP = [
    "site_id_freq", "robot_model_freq", "firmware_version_freq",
    "hours_per_day", "cycle_count", "operating_hours", "comm_latency_ms",
    "motor_temp_mean", "motor_temp_max", "motor_temp_spread",
]


def apply_drop(X, X_test, cat_cols, drop):
    """Remove features by name; drop == ["reduced"] means REDUCED_DROP.
    Names that don't exist are skipped with a warning when using the preset, an error otherwise."""
    if not drop:
        return X, X_test, cat_cols
    preset = drop == ["reduced"]
    names = REDUCED_DROP if preset else drop
    unknown = sorted(set(names) - set(X.columns))
    if unknown and not preset:
        raise SystemExit(f"--drop: no such feature(s): {unknown}")
    if unknown:
        print(f"[features] reduced preset: not present, skipped: {', '.join(unknown)}")
    names = [n for n in names if n in X.columns]
    print(f"[features] dropped {len(names)}: {', '.join(names)} -> {X.shape[1] - len(names)} columns")
    return X.drop(columns=names), X_test.drop(columns=names), [c for c in cat_cols if c not in names]


# Real-data health sensors, oriented so that +1 = healthier (direction from the data dictionary,
# not from the target). Used for the combined health score suggested in the participant guide.
HEALTH_UP = ["battery_health_pct", "vision_accuracy", "task_completion_rate", "sensor_calibration_score",
             "load_capacity_pct", "self_diagnostic_score"]
HEALTH_DOWN = ["joint_torque_variance", "error_count_7d", "avg_cycle_time_sec", "motor_temperature_c"]


def clean(df):
    """Fix values the data dictionary says are impossible. battery_health_pct > 100 (up to 130,
    ~3.8% of rows in both train and test, class mix identical to overall) -> missing."""
    df = df.copy()
    if "battery_health_pct" in df:
        df.loc[df["battery_health_pct"] > 100, "battery_health_pct"] = np.nan
    return df


def domain_features(df):
    """Hand-made features. Each block only runs if its columns exist, so the same code works on
    both the real and the synthetic data."""
    out = {}
    cols = set(df.columns)

    # ---- real data -------------------------------------------------------------------------
    up, down = [c for c in HEALTH_UP if c in cols], [c for c in HEALTH_DOWN if c in cols]
    if len(up) + len(down) >= 4:
        z = pd.concat([(df[up] - df[up].mean()) / df[up].std(),
                       -(df[down] - df[down].mean()) / df[down].std()], axis=1)
        out["health_score"] = z.mean(axis=1)          # combined health across sensors
        out["health_min"] = z.min(axis=1)             # weakest sensor ("serious fault" = Not Ready)
        out["health_spread"] = z.std(axis=1)          # one bad sensor vs. uniformly average
        # Tried and removed (Nov 29): n_bad_sensors = number of sensors in the fleet's worst 15%.
        # Separates Caution from Standard in EDA, but LightGBM got worse: 0.8536 -> 0.8524,
        # McNemar z = -2.2, all 5 folds negative. The information is already in health_score/min/spread.
        if "self_diagnostic_score" in z:
            # does the robot's own check disagree with the other sensors?
            out["diag_vs_health"] = z["self_diagnostic_score"] - z.drop(columns="self_diagnostic_score").mean(axis=1)
    if {"error_count_7d", "shift_hours_last_7d"} <= cols:
        out["errors_per_shift_hour"] = df["error_count_7d"] / df["shift_hours_last_7d"].replace(0, np.nan)
    if {"uptime_hrs", "shift_hours_last_7d"} <= cols:
        # today's hours vs. the robot's average day over the last week
        out["uptime_vs_typical"] = df["uptime_hrs"] / (df["shift_hours_last_7d"] / 7).replace(0, np.nan)
    if {"last_maintenance_days", "uptime_hrs"} <= cols:
        # Under Maintenance (class 1): every class-1 robot in train has last_maintenance_days 0-4 and
        # uptime_hrs 0-3.5. This box catches 100% of class 1 with 96.9% precision (the looser
        # <= 5 days / <= 4 h version had 93.1%).
        out["recently_serviced_idle"] = ((df["last_maintenance_days"] <= 4) & (df["uptime_hrs"] <= 3.5)).astype(int)
    if {"sensor_calibration_score", "vision_accuracy"} <= cols:
        out["calib_x_vision"] = df["sensor_calibration_score"] * df["vision_accuracy"]

    # ---- synthetic practice data ------------------------------------------------------------
    # Ratio: load-normalized effort (synthetic: torque per kg is the real signal)
    if {"joint_torque_nm", "payload_kg"} <= cols:
        out["torque_per_kg"] = df["joint_torque_nm"] / df["payload_kg"].replace(0, np.nan)

    # Aggregate over a sensor family: max/mean/spread, and how far above ambient
    motor = [c for c in df.columns if c.startswith("motor_temp_")]
    if motor:
        m = df[motor]
        out["motor_temp_max"] = m.max(axis=1)
        out["motor_temp_mean"] = m.mean(axis=1)
        out["motor_temp_spread"] = m.max(axis=1) - m.min(axis=1)
        if "ambient_temp_c" in cols:
            out["motor_temp_over_ambient"] = m.mean(axis=1) - df["ambient_temp_c"]

    # Usage intensity
    if {"operating_hours", "age_days"} <= cols:
        out["hours_per_day"] = df["operating_hours"] / df["age_days"].replace(0, np.nan)
    if {"error_count_24h"} <= cols:
        out["log_errors"] = np.log1p(df["error_count_24h"])

    return pd.DataFrame(out, index=df.index)


def build(train, test, target, id_col, level="basic"):
    """Returns X, X_test (same columns) and the list of categorical column names."""
    drop = [c for c in (target, id_col) if c in train.columns]
    full = pd.concat([train.drop(columns=drop), test.drop(columns=[c for c in drop if c in test.columns])],
                     keys=["tr", "te"])
    excluded = [c for c in config.EXCLUDE if c in full.columns]
    if excluded:
        full = full.drop(columns=excluded)
        print(f"[features] excluded (config.EXCLUDE): {', '.join(excluded)}")
    full = clean(full)

    cat_cols = [c for c in full.columns if full[c].dtype == object or str(full[c].dtype) in ("category", "string", "str")]
    num_cols = [c for c in full.columns if c not in cat_cols]

    if level in ("basic", "domain"):
        extra = {"n_missing": full.isna().sum(axis=1)}
        for c in cat_cols:
            extra[f"{c}_freq"] = full[c].map(full[c].value_counts(normalize=True))
        full = pd.concat([full, pd.DataFrame(extra, index=full.index)], axis=1)
    if level == "domain":
        full = pd.concat([full, domain_features(full)], axis=1)

    # Drop constant columns
    const = [c for c in full.columns if full[c].nunique(dropna=False) <= 1]
    full = full.drop(columns=const)
    cat_cols = [c for c in cat_cols if c not in const]

    for c in cat_cols:
        full[c] = full[c].astype("category")

    X, X_test = full.loc["tr"].reset_index(drop=True), full.loc["te"].reset_index(drop=True)
    print(f"[features] level={level}: {X.shape[1]} columns ({len(cat_cols)} categorical, "
          f"{len(num_cols)} raw numeric)")
    return X, X_test, cat_cols
