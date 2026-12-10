"""Train one GBDT model with K-fold CV and save OOF + test predictions.

Examples (from the project root, with the venv active):
    python src/train.py --model lgbm
    python src/train.py --model cat --fe domain
    python src/train.py --model xgb --mode ordinal --seeds 3
    python src/train.py --model lgbm --class-weight sqrt --data data/synthetic

--mode multiclass   predicts 7 probabilities (saved for ensembling), class = argmax
--mode ordinal      regresses the class index, then tunes 6 cut-offs on OOF to get classes
"""
import time

import numpy as np
import pandas as pd

import common
import features

DEFAULTS = {"lgbm": 0.05, "xgb": 0.05, "cat": 0.08}


def make_model(model, mode, k, lr, seed, cat_cols):
    if model == "lgbm":
        import lightgbm as lgb
        p = dict(learning_rate=lr, n_estimators=10000, num_leaves=63, min_child_samples=30,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                 importance_type="gain", random_state=seed, verbose=-1, n_jobs=-1)
        return lgb.LGBMClassifier(objective="multiclass", num_class=k, **p) if mode == "multiclass" \
            else lgb.LGBMRegressor(objective="regression", **p)
    if model == "xgb":
        import xgboost as xgb
        p = dict(learning_rate=lr, n_estimators=10000, max_depth=7, min_child_weight=3, subsample=0.8,
                 colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist", enable_categorical=True,
                 max_cat_to_onehot=1, early_stopping_rounds=150, random_state=seed, n_jobs=-1)
        return xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", **p) if mode == "multiclass" \
            else xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **p)
    if model == "cat":
        from catboost import CatBoostClassifier, CatBoostRegressor
        p = dict(learning_rate=lr, iterations=10000, depth=6, l2_leaf_reg=3, random_seed=seed,
                 od_type="Iter", od_wait=150, cat_features=cat_cols, verbose=0, thread_count=-1,
                 allow_writing_files=False)
        return CatBoostClassifier(loss_function="MultiClass", **p) if mode == "multiclass" \
            else CatBoostRegressor(loss_function="RMSE", **p)
    raise ValueError(model)


def fit(m, model, Xtr, ytr, Xva, yva, w):
    if model == "lgbm":
        import lightgbm as lgb
        m.fit(Xtr, ytr, sample_weight=w, eval_X=(Xva,), eval_y=(yva,),
              callbacks=[lgb.early_stopping(150, verbose=False)])
        return m.best_iteration_
    if model == "xgb":
        m.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], verbose=False)
        return m.best_iteration
    m.fit(Xtr, ytr, sample_weight=w, eval_set=(Xva, yva), use_best_model=True)
    return m.get_best_iteration()


def nb_features(X, X_test, y, tr, va, k, raw_cols, seed):
    """Naive Bayes log-posteriors as extra columns, without leakage.
    Validation and test rows: NB fitted on this fold's training rows.
    Training rows: out-of-fold NB from an inner 5-fold split of the training rows,
    so no row ever gets a score from a model that saw its label."""
    from sklearn.model_selection import StratifiedKFold
    from naive_bayes import BinnedNB

    def logpost(m, A):
        L = m.log_joint(A)
        L = L - L.max(1, keepdims=True)
        return np.maximum(L - np.log(np.exp(L).sum(1, keepdims=True)), -30)   # log P(class | x), clipped

    cols = [f"nb_logp_{c}" for c in range(k)]
    R, Rt = X[raw_cols].to_numpy(float), X_test[raw_cols].to_numpy(float)
    idx_tr = np.flatnonzero(tr)
    F_tr = np.zeros((len(idx_tr), k))
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    for a, b in inner.split(idx_tr, y[idx_tr]):
        F_tr[b] = logpost(BinnedNB().fit(R[idx_tr[a]], y[idx_tr[a]], k), R[idx_tr[b]])
    m = BinnedNB().fit(R[idx_tr], y[idx_tr], k)
    add = lambda D, F: pd.concat([D.reset_index(drop=True), pd.DataFrame(F, columns=cols)], axis=1)
    return (add(X[tr], F_tr), add(X[va], logpost(m, R[va])), add(X_test, logpost(m, Rt)))


def to_catboost(X, cat_cols):
    X = X.copy()
    for c in cat_cols:
        # CatBoost wants plain strings; missing becomes its own "__NA__" category.
        # (pandas 3 keeps NaN through astype(str), so fill explicitly.)
        X[c] = X[c].astype(object).fillna("__NA__").map(str).astype(object)
    return X


def main():
    p = common.base_parser(__doc__)
    p.add_argument("--model", choices=["lgbm", "xgb", "cat"], default="lgbm")
    p.add_argument("--mode", choices=["multiclass", "ordinal"], default="multiclass")
    p.add_argument("--fe", choices=["none", "basic", "domain"], default="basic")
    p.add_argument("--class-weight", choices=["none", "sqrt", "balanced"], default="none")
    p.add_argument("--seeds", type=int, default=1, help="average this many model seeds (same folds)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--name", default=None, help="run name; default built from the options")
    p.add_argument("--no-perm", action="store_true",
                   help="skip permutation importance (saves a few minutes per run)")
    p.add_argument("--drop", nargs="*", default=[],
                   help="feature names to remove after building features, e.g. --drop site_id_freq comm_latency_ms; "
                        "--drop reduced = the 10-feature preset in features.REDUCED_DROP")
    p.add_argument("--nb-features", action="store_true",
                   help="add binned naive Bayes log-posteriors (computed per fold, nested, no leakage) as 7 extra features")
    args = p.parse_args()

    train, test, target, classes, y = common.load(args)
    X, X_test, cat_cols = features.build(train, test, target, args.id, args.fe)
    X, X_test, cat_cols = features.apply_drop(X, X_test, cat_cols, args.drop)
    if args.model == "cat":
        X, X_test = to_catboost(X, cat_cols), to_catboost(X_test, cat_cols)
    folds = common.get_folds(y, args)
    k = len(classes)
    lr = args.lr or DEFAULTS[args.model]
    name = args.name or f"{args.model}_{args.mode}_{args.fe}" + \
        (f"_cw{args.class_weight}" if args.class_weight != "none" else "") + \
        (f"_nbf" if args.nb_features else "") + \
        (f"_s{args.seeds}" if args.seeds > 1 else "")
    width = k if args.mode == "multiclass" else 1
    oof = np.zeros((len(X), width))
    test_pred = np.zeros((len(X_test), width))
    raw_cols = [c for c in X.columns if c in train.columns and c not in cat_cols]
    all_cols = list(X.columns) + ([f"nb_logp_{c}" for c in range(k)] if args.nb_features else [])
    imp = pd.Series(0.0, index=all_cols)
    perm = pd.Series(0.0, index=all_cols)
    rng = np.random.default_rng(0)
    t0 = time.time()

    def predict_label(m, Xp):
        if args.mode == "multiclass":
            return m.predict_proba(Xp).argmax(1)
        return np.digitize(m.predict(Xp), np.arange(k - 1) + 0.5)   # fixed cut-offs, comparable across folds

    for seed in range(args.seeds):
        for f in range(args.folds):
            tr, va = folds != f, folds == f
            w = common.class_sample_weight(y[tr], args.class_weight)
            if args.nb_features:
                Xtr, Xva, Xte = nb_features(X, X_test, y, tr, va, k, raw_cols, 1000 * seed + f)
            else:
                Xtr, Xva, Xte = X[tr], X[va], X_test
            m = make_model(args.model, args.mode, k, lr, 1000 * seed + f, cat_cols)
            it = fit(m, args.model, Xtr, y[tr], Xva, y[va], w)
            if args.mode == "multiclass":
                oof[va] += m.predict_proba(Xva) / args.seeds
                test_pred += m.predict_proba(Xte) / (args.seeds * args.folds)
            else:
                oof[va, 0] += m.predict(Xva) / args.seeds
                test_pred[:, 0] += m.predict(Xte) / (args.seeds * args.folds)
            fi = pd.Series(m.feature_importances_, index=all_cols, dtype=float)
            imp += fi / fi.sum()
            if not args.no_perm:
                # Permutation importance: accuracy drop on this fold when one column is shuffled
                Xv, yv = Xva.reset_index(drop=True), y[va]
                base = common.accuracy(yv, predict_label(m, Xv))
                for c in all_cols:
                    Xp = Xv.copy()
                    Xp[c] = Xp[c].to_numpy()[rng.permutation(len(Xp))]
                    if str(Xv[c].dtype) == "category":
                        Xp[c] = pd.Categorical(Xp[c], categories=Xv[c].cat.categories)
                    perm[c] += base - common.accuracy(yv, predict_label(m, Xp))
            print(f"  seed {seed} fold {f}: best_iter={it}  ({time.time() - t0:.0f}s)")

    extra = dict(model=args.model, mode=args.mode, fe=args.fe, class_weight=args.class_weight,
                 seeds=args.seeds, lr=lr, n_features=len(all_cols), nb_features=args.nb_features, dropped="|".join(args.drop), minutes=round((time.time() - t0) / 60, 2))
    if args.mode == "multiclass":
        oof_label, test_label = oof.argmax(1), test_pred.argmax(1)
    else:
        s, st = oof[:, 0], test_pred[:, 0]
        honest = common.cross_fit(lambda a, b: common.tune_thresholds(a, b, k, args.metric),
                                  lambda a, t: np.digitize(a, t), s, y, folds)
        t = common.tune_thresholds(s, y, k, args.metric)
        oof_label, test_label = honest, np.digitize(st, t)
        print(f"\n[ordinal] cut-offs tuned for {args.metric}: {np.round(t, 3).tolist()}")
        print(f"[ordinal] naive rounding: acc={common.accuracy(y, np.clip(np.rint(s), 0, k - 1).astype(int)):.4f}")
        extra["thresholds"] = t.tolist()

    common.report(y, oof_label, classes, f"{name} OOF")
    n_fits = args.seeds * args.folds
    imp_df = pd.DataFrame({"native": imp / n_fits,
                           "perm_acc_drop": perm / n_fits if not args.no_perm else np.nan})
    imp_df.index.name = "feature"
    imp_df.sort_values("native", ascending=False).to_csv(common.out_dir(args) / "oof" / f"{name}_importance.csv")
    print("\ntop 20 features (native = model's own importance share; perm = accuracy lost when shuffled):")
    print(imp_df.sort_values("native", ascending=False).head(20).round(4).to_string())
    common.save_run(args, name, "proba" if args.mode == "multiclass" else "score",
                    oof, test_pred, oof_label, test_label, classes, y, test[args.id].to_numpy(), extra)


if __name__ == "__main__":
    main()
