"""Sample robots from the Caution (4) / Standard (5) boundary for manual inspection.

    python src/examples45.py                      # 10 per group from ens_final, seed 0
    python src/examples45.py --run ens_stack --n 25 --seed 1

Groups come from a saved run's out-of-fold predictions: 4 called 5, 5 called 4, true 5 (called 5) and
true 4 (called 4). Writes reports/caution_standard_examples.csv with the run's P(Caution) and
P(Standard), the raw features (config.EXCLUDE left out) and the engineered "domain" features.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
import features


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="ens_final", help="saved run whose OOF predictions define the groups")
    p.add_argument("--n", type=int, default=10, help="robots per group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="reports/caution_standard_examples.csv")
    args = p.parse_args()

    train = pd.read_csv(ROOT / config.DATA_DIR / "train.csv")
    test = pd.read_csv(ROOT / config.DATA_DIR / "test.csv")
    y = train[config.TARGET].to_numpy()
    classes = sorted(np.unique(y))

    oof = np.load(ROOT / "oof" / f"{args.run}_oof.npy")
    pred = np.array(classes)[oof.argmax(1)]

    groups = {"4 called 5": (y == 4) & (pred == 5), "5 called 4": (y == 5) & (pred == 4),
              "true 5 (called 5)": (y == 5) & (pred == 5), "true 4 (called 4)": (y == 4) & (pred == 4)}

    X, _, _ = features.build(train, test, config.TARGET, config.ID_COL, "domain")   # cleaned raw + engineered
    eng = [c for c in X.columns if c not in train.columns]
    raw = [c for c in train.columns if c not in (config.ID_COL, config.TARGET) and c not in config.EXCLUDE]

    rng = np.random.default_rng(args.seed)
    parts = []
    for name, m in groups.items():
        idx = rng.choice(np.flatnonzero(m), min(args.n, m.sum()), replace=False)
        d = pd.DataFrame({"group": name, "row_id": train[config.ID_COL].iloc[idx].to_numpy(),
                          "true_class": y[idx], "predicted_class": pred[idx],
                          "p_caution": oof[idx, classes.index(4)].round(3),
                          "p_standard": oof[idx, classes.index(5)].round(3)})
        d = pd.concat([d, train[raw].iloc[idx].reset_index(drop=True),
                       X[eng].iloc[idx].round(4).reset_index(drop=True)], axis=1)
        parts.append(d)
        print(f"{name}: {m.sum()} robots, sampled {len(idx)}")

    out = ROOT / args.out
    out.parent.mkdir(exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out} ({len(raw)} raw + {len(eng)} engineered features)")


if __name__ == "__main__":
    main()
