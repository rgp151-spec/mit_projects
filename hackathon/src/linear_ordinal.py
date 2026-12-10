"""Rule for class 1, then a linear model that predicts the class number 2..7 as a single score.

    python src/linear_ordinal.py                    # spline features + ridge (default)
    python src/linear_ordinal.py --basis linear     # plain standardized features + ridge

Steps, inside each CV fold:
  1. Rule: last_maintenance_days <= 4 and uptime_hrs <= 3.5  ->  class 1 (catches all of class 1,
     ~3% of the rows it flags are other classes).
  2. On training rows of classes 2-7: impute medians, expand each raw feature (splines by default,
     so each feature can bend but features still add up), fit ridge regression on the class number.
  3. Cut-offs turning the score into classes 2..7 are tuned for accuracy on the other folds'
     scores (cross-fitted), so the reported OOF score is honest.

Saved as kind "score" (stackable): the score is the regression output for robots outside the rule,
and 0 (= class 1's index) for robots inside it.
"""
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

import common
import features


def gate(X):
    return ((X["last_maintenance_days"] <= 4) & (X["uptime_hrs"] <= 3.5)).to_numpy()


def make(basis, alpha):
    steps = [SimpleImputer(strategy="median")]
    steps += [SplineTransformer(n_knots=8, degree=3, knots="quantile", extrapolation="constant")] \
        if basis == "spline" else [StandardScaler()]
    return make_pipeline(*steps, Ridge(alpha=alpha))


def main():
    p = common.base_parser(__doc__)
    p.add_argument("--basis", choices=["spline", "linear"], default="spline")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--name", default=None)
    args = p.parse_args()

    train, test, target, classes, y = common.load(args)
    X, X_test, _ = features.build(train, test, target, args.id, "none")      # raw features minus EXCLUDE
    folds = common.get_folds(y, args)
    k = len(classes)
    name = args.name or f"linord_{args.basis}"
    g, g_test = gate(X), gate(X_test)
    print(f"[rule] flags {g.sum()} train rows: {np.mean(y[g] == 0):.1%} are class {classes[0]}, "
          f"catching {np.mean(g[y == 0]):.1%} of it; {g_test.sum()} test rows")

    s = np.zeros(len(X))                 # regression score for every row (class number index 1..6)
    s_test = np.zeros(len(X_test))
    t0 = time.time()
    for f in range(args.folds):
        tr, va = (folds != f) & (y > 0), folds == f
        m = make(args.basis, args.alpha).fit(X[tr], y[tr])
        s[va] = m.predict(X[va])
        s_test += m.predict(X_test) / args.folds
        print(f"  fold {f}: ({time.time() - t0:.0f}s)")

    # Cut-offs for classes 2..7 on robots outside the rule, cross-fitted; inside the rule -> class 1
    out = ~g
    yo = y[out] - 1                                   # 0..5
    honest = np.zeros(len(y), dtype=int)
    honest[out] = 1 + common.cross_fit(lambda a, b: common.tune_thresholds(a - 1, b, k - 1, args.metric),
                                       lambda a, t: np.digitize(a - 1, t), s[out], yo, folds[out])
    t = common.tune_thresholds(s[out] - 1, yo, k - 1, args.metric)
    test_label = np.where(g_test, 0, 1 + np.digitize(s_test - 1, t))
    naive = np.where(g, 0, np.clip(np.rint(s), 1, k - 1).astype(int))
    print(f"\n[cut-offs] {np.round(t + 1, 3).tolist()}   naive rounding acc={common.accuracy(y, naive):.4f}")
    print(f"[classes 2-7, outside the rule] acc={common.accuracy(y[out], honest[out]):.4f}")

    oof_score, test_score = np.where(g, 0.0, s), np.where(g_test, 0.0, s_test)
    common.report(y, honest, classes, f"{name} OOF")
    common.save_run(args, name, "score", oof_score[:, None], test_score[:, None], honest, test_label,
                    classes, y, test[args.id].to_numpy(),
                    dict(model="ridge", mode=f"ordinal_{args.basis}", fe="none", alpha=args.alpha,
                         n_features=X.shape[1], thresholds=(t + 1).tolist(),
                         minutes=round((time.time() - t0) / 60, 2)))


if __name__ == "__main__":
    main()
