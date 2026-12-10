"""Small neural network (scikit-learn MLP), K-fold CV, saved like any other run (stackable).

    python src/mlp.py                 # raw features (the 14 columns minus config.EXCLUDE)
    python src/mlp.py --fe domain     # + engineered features
    python src/mlp.py --seeds 3 --hidden 128 64

Inputs: median imputation, then QuantileTransformer to a normal shape (handles capped values,
counts and skew). Early stopping uses 10% of each training fold, never the validation fold,
so the OOF score is honest.
"""
import time

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

import common
import features


def main():
    p = common.base_parser(__doc__)
    p.add_argument("--fe", choices=["none", "basic", "domain"], default="none")
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--alpha", type=float, default=1e-4, help="L2 penalty")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--name", default=None)
    args = p.parse_args()

    train, test, target, classes, y = common.load(args)
    X, X_test, _ = features.build(train, test, target, args.id, args.fe)
    folds = common.get_folds(y, args)
    k = len(classes)
    name = args.name or f"mlp_{args.fe}" + (f"_s{args.seeds}" if args.seeds > 1 else "")
    oof, test_pred = np.zeros((len(X), k)), np.zeros((len(X_test), k))
    t0 = time.time()
    for s in range(args.seeds):
        for f in range(args.folds):
            tr, va = folds != f, folds == f
            m = make_pipeline(
                SimpleImputer(strategy="median"),
                QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0),
                MLPClassifier(hidden_layer_sizes=tuple(args.hidden), alpha=args.alpha, batch_size=256,
                              learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                              validation_fraction=0.1, n_iter_no_change=10, random_state=1000 * s + f))
            m.fit(X[tr], y[tr])
            oof[va] += m.predict_proba(X[va]) / args.seeds
            test_pred += m.predict_proba(X_test) / (args.seeds * args.folds)
            print(f"  seed {s} fold {f}: epochs={m[-1].n_iter_}  ({time.time() - t0:.0f}s)")

    common.report(y, oof.argmax(1), classes, f"{name} OOF")
    common.save_run(args, name, "proba", oof, test_pred, oof.argmax(1), test_pred.argmax(1), classes, y,
                    test[args.id].to_numpy(),
                    dict(model="mlp", mode="multiclass", fe=args.fe, hidden="x".join(map(str, args.hidden)),
                         alpha=args.alpha, seeds=args.seeds, n_features=X.shape[1],
                         minutes=round((time.time() - t0) / 60, 2)))


if __name__ == "__main__":
    main()
