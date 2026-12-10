"""Combine saved runs, tune per-class weights, write a submission.

    python src/ensemble.py                         # stack every saved run
    python src/ensemble.py --method mean           # plain average of the probability runs
    python src/ensemble.py --runs lgbm_multiclass_domain cat_multiclass_domain
    python src/ensemble.py --metric f1             # tune class weights for macro F1 instead

mean   averages the probability runs (ordinal score runs are ignored)
stack  fits a logistic regression on all runs' OOF outputs (log-probabilities + ordinal
       scores), using the same folds, so its OOF score is honest

Then per-class probability multipliers are tuned for --metric. The score printed as
"honest" tunes them on 4 folds and applies them to the 5th; trust that one.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common


def main():
    p = common.base_parser(__doc__)
    p.add_argument("--runs", nargs="*", default=None, help="run names (default: all non-ensemble runs)")
    p.add_argument("--method", choices=["mean", "stack"], default="stack")
    p.add_argument("--no-weights", action="store_true", help="skip per-class weight tuning")
    p.add_argument("--C", type=float, default=0.5, help="stacker regularization (smaller = stronger)")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    d = common.out_dir(args)
    train, test, target, classes, y = common.load(args)
    folds = common.get_folds(y, args)
    k = len(classes)

    metas = [json.loads(f.read_text()) for f in sorted((d / "oof").glob("*_meta.json"))]
    metas = [m for m in metas if (m["name"] in args.runs if args.runs else not m["name"].startswith("ens_"))]
    metas = [m for m in metas if m["folds"] == args.folds and m["fold_seed"] == args.fold_seed
             and m["classes"] == [str(c) for c in classes]]
    if args.runs:
        missing = set(args.runs) - {m["name"] for m in metas}
        if missing:
            raise SystemExit(f"runs not found (or made with different folds/classes): {missing}")
    if not metas:
        raise SystemExit("no runs to ensemble")

    print(f"\n{'run':45s} {'kind':6s} {'acc':>7s} {'macroF1':>8s}")
    runs = []
    for m in metas:
        oof, te = np.load(d / "oof" / f"{m['name']}_oof.npy"), np.load(d / "oof" / f"{m['name']}_test.npy")
        runs.append((m, oof, te))
        print(f"{m['name']:45s} {m['kind']:6s} {m['oof_acc']:7.4f} {m['oof_macro_f1']:8.4f}")

    probas = [(o, t) for m, o, t in runs if m["kind"] == "proba"]
    if args.method == "mean":
        if not probas:
            raise SystemExit("mean needs at least one probability run")
        P = np.mean([o for o, _ in probas], 0)
        PT = np.mean([t for _, t in probas], 0)
    else:
        def feats(i):
            return np.hstack([np.log(np.clip(r[i], 1e-6, 1)) if m["kind"] == "proba" else r[i]
                              for m, *r in runs])
        F, FT = feats(0), feats(1)
        P = np.zeros((len(y), k))
        for f in range(args.folds):
            tr, va = folds != f, folds == f
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000))
            P[va] = lr.fit(F[tr], y[tr]).predict_proba(F[va])
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000))
        PT = lr.fit(F, y).predict_proba(FT)

    base = P.argmax(1)
    print(f"\n[{args.method}] OOF acc={common.accuracy(y, base):.4f}  macroF1={common.macro_f1(y, base, k):.4f}")

    oof_label, test_label, w = base, PT.argmax(1), np.ones(k)
    if not args.no_weights:
        honest = common.cross_fit(lambda a, b: common.tune_class_weights(a, b, args.metric),
                                  lambda a, w: (a * w).argmax(1), P, y, folds)
        w = common.tune_class_weights(P, y, args.metric)
        print(f"[class weights, tuned for {args.metric}] honest OOF acc={common.accuracy(y, honest):.4f}  "
              f"macroF1={common.macro_f1(y, honest, k):.4f}")
        print("  weights: " + ", ".join(f"{c}={v:.2f}" for c, v in zip(classes, w)))
        oof_label, test_label = honest, (PT * w).argmax(1)

    name = args.name or f"ens_{args.method}" + ("" if args.no_weights else f"_w{args.metric}")
    common.report(y, oof_label, classes, f"{name} OOF")
    common.save_run(args, name, "proba", P, PT, oof_label, test_label, classes, y, test[args.id].to_numpy(),
                    dict(method=args.method, runs="|".join(m["name"] for m, *_ in runs),
                         class_weights=w.round(3).tolist()))


if __name__ == "__main__":
    main()
