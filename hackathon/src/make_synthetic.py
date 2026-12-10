"""Generate a fake robot health-check dataset shaped like the competition data.

80,000 labeled train rows, 20,000 test rows, 7 ordered status levels, imbalanced classes,
correlated sensors, missing values (some of them informative), categorical columns,
label noise, and one class (L5_in_service) that isn't purely ordinal.

Writes data/synthetic/{train,test,sample_submission,test_labels}.csv.
test_labels.csv is the hidden truth, used by src/score.py as a stand-in leaderboard.

    python src/make_synthetic.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
N_TRAIN, N_TEST = 80_000, 20_000
CLASSES = ["L0_ready", "L1_ready_limited", "L2_monitor", "L3_degraded",
           "L4_maint_due", "L5_in_service", "L6_out_of_service"]
PROPS = [0.30, 0.22, 0.16, 0.12, 0.09, 0.07, 0.04]


def z(x):
    return (x - np.nanmean(x)) / np.nanstd(x)


def main(seed=7):
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_TEST

    models = np.array(["HX-1", "HX-2", "Atlas-Lite", "Atlas-Pro", "Unit-7", "Unit-9"])
    model_effect = dict(zip(models, [0.0, -0.2, 0.3, -0.4, 0.2, 0.5]))
    robot_model = rng.choice(models, n, p=[.25, .20, .20, .15, .12, .08])
    sites = np.array([f"WH-{i:02d}" for i in range(1, 13)])
    site = rng.choice(sites, n)
    site_ambient = dict(zip(sites, rng.uniform(16, 30, len(sites))))
    firmwares = np.array(["v2.8.4", "v3.0.1", "v3.1.0", "v3.2.2", "v3.3.0", "v4.0.0b"])
    firmware = rng.choice(firmwares, n, p=[.08, .15, .25, .30, .17, .05])
    fw_effect = dict(zip(firmwares, [0.35, 0.15, 0.0, -0.05, -0.1, 0.25]))

    age_days = rng.gamma(2.0, 200, n).round()
    # Hidden "true fault level": drives both the sensors and the label
    wear = (0.6 * z(np.log1p(age_days)) + np.vectorize(model_effect.get)(robot_model)
            + np.vectorize(fw_effect.get)(firmware) + rng.normal(0, 1, n))
    fault = wear + rng.normal(0, 0.45, n)

    ambient = np.vectorize(site_ambient.get)(site) + rng.normal(0, 1.5, n)
    operating_hours = (age_days * rng.uniform(6, 20, n)).round()
    payload_kg = rng.uniform(5, 25, n).round(1)

    df = pd.DataFrame({
        "robot_model": robot_model,
        "site_id": site,
        "firmware_version": firmware,
        "age_days": age_days,
        "operating_hours": operating_hours,
        "cycle_count": (operating_hours * rng.normal(28, 4, n)).clip(0).round(),
        "ambient_temp_c": ambient.round(1),
        "battery_health_pct": (92 - 7 * wear + rng.normal(0, 4, n)).clip(15, 100).round(1),
        "battery_temp_c": (ambient + 8 + 2.5 * fault + rng.normal(0, 2.5, n)).round(1),
        "payload_kg": payload_kg,
        # Torque per kg of payload is the informative quantity -> rewards a ratio feature
        "joint_torque_nm": (payload_kg * (3.0 + 0.35 * fault) + rng.normal(0, 2.5, n)).round(2),
        "vibration_rms": np.exp(0.35 * fault + rng.normal(0, 0.35, n)).round(3),
        "error_count_24h": rng.poisson(np.exp(0.7 * fault - 0.3)),
        "calibration_drift_mm": np.abs(rng.normal(0, 0.2 + 0.12 * np.clip(fault, 0, None), n)).round(3),
        "comm_latency_ms": rng.gamma(3, 12, n).round(1),   # pure noise feature
        "cpu_temp_c": (ambient + 30 + 1.5 * fault + rng.normal(0, 4, n)).round(1),
        "days_since_maintenance": rng.gamma(2, 30, n).round(),
    })
    for j in range(1, 5):
        sens = rng.uniform(1.5, 5)
        df[f"motor_temp_{j}_c"] = (ambient + 32 + sens * fault + rng.normal(0, 3, n)).round(1)

    # Label from quantiles of the fault level
    cuts = np.quantile(fault, np.cumsum(PROPS)[:-1])
    y = np.digitize(fault, cuts)
    # Non-ordinal twist: some robots are pulled in for service regardless of fault level
    # (recently maintained, mid-range fault). They're L5 and their maintenance clock is ~0.
    pulled = (rng.random(n) < 0.04) & (y >= 2) & (y <= 4)
    y[pulled] = 5
    l5 = y == 5
    df.loc[l5, "days_since_maintenance"] = np.where(
        rng.random(l5.sum()) < 0.8, rng.integers(0, 4, l5.sum()), df.loc[l5, "days_since_maintenance"])
    # Label noise: 5% shifted to an adjacent level
    noisy = rng.random(n) < 0.05
    y[noisy] = np.clip(y[noisy] + rng.choice([-1, 1], noisy.sum()), 0, 6)

    # Missing values: 2% at random everywhere, plus offline sensors on out-of-service robots
    num_cols = [c for c in df.columns if df[c].dtype != object]
    for c in num_cols:
        df.loc[rng.random(n) < 0.02, c] = np.nan
    for c in ["vibration_rms", "motor_temp_3_c", "cpu_temp_c"]:
        df.loc[(y == 6) & (rng.random(n) < 0.35), c] = np.nan
    df.loc[rng.random(n) < 0.01, "firmware_version"] = np.nan

    df.insert(0, "row_id", rng.permutation(n) + 1)
    df["deployment_status"] = np.array(CLASSES)[y]
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    train, test = df.iloc[:N_TRAIN], df.iloc[N_TRAIN:]
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.drop(columns="deployment_status").to_csv(OUT / "test.csv", index=False)
    test[["row_id", "deployment_status"]].rename(columns={"deployment_status": "target"}) \
        .to_csv(OUT / "test_labels.csv", index=False)
    pd.DataFrame({"row_id": test.row_id, "target": CLASSES[0]}).to_csv(OUT / "sample_submission.csv", index=False)
    print(f"wrote {OUT}: train {train.shape}, test {test.shape}")
    print(train.deployment_status.value_counts(normalize=True).sort_index().round(3).to_string())


if __name__ == "__main__":
    main()
