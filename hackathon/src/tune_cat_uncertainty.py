"""CatBoost with RMSEWithUncertainty + posterior_sampling, tuned with Optuna, on the reduced feature set.

What it does
------------
The status levels are treated as an ordered scale (class index 0..K-1), like `train.py --mode ordinal`.
CatBoost's RMSEWithUncertainty loss predicts two things per robot: the expected level (mean) and how
noisy that level is for robots like it (data uncertainty, a variance). posterior_sampling=True switches on
Langevin boosting with settings that make the model's trees behave like samples from a posterior, so a
"virtual ensemble" of sub-models from one trained model also gives knowledge uncertainty (how unsure the
model itself is, high on unusual robots). The mean is turned into classes with cut-offs tuned on OOF,
exactly as in train.py.

Phases
------
1. tune:  Optuna searches CatBoost hyperparameters. Each trial trains on the first --tune-folds folds of
          the shared 5-fold split and is scored by honest accuracy (or macro F1 with --metric f1): the
          cut-offs are tuned on one fold's predictions and applied to the other. Bad trials are pruned
          after their first fold. The study is stored in SQLite, so you can stop it (Ctrl+C) and resume
          later with the same command; finished trials are kept.
2. final: retrains the best parameters on all 5 folds and saves a normal run (OOF + test + submission +
          experiments.csv line) named cat_unc_reduced, which ensemble.py can stack. Its saved OOF has 3
          columns: [mean level, data uncertainty, knowledge uncertainty]; the stacker uses all three.

Usage (from the project root, venv active)
------------------------------------------
    python src/tune_cat_uncertainty.py --data data/synthetic                 # tune 40 trials, then final
    python src/tune_cat_uncertainty.py --trials 100 --timeout-hours 6        # stops at whichever comes first
    python src/tune_cat_uncertainty.py --final-only                          # skip tuning, use the stored best
    python src/tune_cat_uncertainty.py --no-final                            # tune only
    python src/tune_cat_uncertainty.py --smoke                               # 1-2 minute check that it runs

Rough cost: each trial trains --tune-folds CatBoost regressors on 64k rows (single output, so much cheaper
than the 7-class CatBoost in train.py); expect very roughly 2-6 minutes per trial on this laptop, more for
deep trees. Pruning cuts weak trials short. --timeout-hours caps the tuning phase.
"""
import json
import time

import numpy as np
import optuna
from catboost import CatBoostRegressor

import common
import features
from train import to_catboost

NAME = "cat_unc_reduced"


def base_params(args):
    return dict(
        loss_function="RMSEWithUncertainty",
        posterior_sampling=True,      # sets Langevin + diffusion temperature + model shrinkage for uncertainty
        iterations=args.iterations,
        od_type="Iter", od_wait=args.od_wait,
        eval_metric="RMSE",           # early-stop on the error of the mean prediction
        thread_count=-1, verbose=0, allow_writing_files=False,
    )


def suggest(trial):
    return dict(
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
        depth=trial.suggest_int("depth", 4, 10),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
        random_strength=trial.suggest_float("random_strength", 0.05, 10, log=True),
        bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
        border_count=trial.suggest_categorical("border_count", [64, 128, 254]),
        one_hot_max_size=trial.suggest_categorical("one_hot_max_size", [2, 4, 10]),
    )


def mean_of(pred):
    """RMSEWithUncertainty predict() returns [mean, variance] per row; keep the mean."""
    pred = np.asarray(pred)
    return pred[:, 0] if pred.ndim == 2 else pred


def fit_fold(params, X, y, tr, va, cat_cols, seed):
    m = CatBoostRegressor(**params, cat_features=cat_cols, random_seed=seed)
    m.fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
    return m


def honest_score(s, yy, ff, k, metric):
    """Cut-offs tuned on the other folds' predictions, applied to each fold."""
    if len(np.unique(ff)) < 2:                      # a single fold: in-sample cut-offs (optimistic)
        return common.score(yy, np.digitize(s, common.tune_thresholds(s, yy, k, metric)), metric)
    lab = common.cross_fit(lambda a, b: common.tune_thresholds(a, b, k, metric),
                           lambda a, t: np.digitize(a, t), s, yy, ff)
    return common.score(yy, lab, metric)


def main():
    p = common.base_parser(__doc__)
    p.add_argument("--fe", choices=["none", "basic", "domain"], default="domain")
    p.add_argument("--drop", nargs="*", default=["reduced"],
                   help="features to remove; default 'reduced' = features.REDUCED_DROP")
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--timeout-hours", type=float, default=None)
    p.add_argument("--tune-folds", type=int, default=2, help="folds used per trial (of --folds)")
    p.add_argument("--iterations", type=int, default=8000)
    p.add_argument("--od-wait", type=int, default=200)
    p.add_argument("--virtual-ensembles", type=int, default=10)
    p.add_argument("--study-name", default=NAME)
    p.add_argument("--name", default=NAME)
    p.add_argument("--final-only", action="store_true")
    p.add_argument("--no-final", action="store_true")
    p.add_argument("--no-tune", action="store_true",
                   help="skip Optuna entirely: one 5-fold run with CatBoost's default settings")
    p.add_argument("--smoke", action="store_true", help="tiny run to check the code: 8k rows, 2 trials")
    args = p.parse_args()

    if args.smoke:
        args.trials, args.iterations, args.od_wait, args.timeout_hours = 2, 150, 30, None
        args.study_name, args.name = f"{args.study_name}_smoke", f"{args.name}_smoke"

    train, test, target, classes, y = common.load(args)
    X, X_test, cat_cols = features.build(train, test, target, args.id, args.fe)
    X, X_test, cat_cols = features.apply_drop(X, X_test, cat_cols, args.drop)
    X, X_test = to_catboost(X, cat_cols), to_catboost(X_test, cat_cols)
    folds = common.get_folds(y, args)
    k = len(classes)
    yf = y.astype(float)

    if args.smoke:                                  # subsample rows but keep the real folds
        keep = np.random.default_rng(0).random(len(y)) < 0.1
        X, yf, y, folds = X[keep].reset_index(drop=True), yf[keep], y[keep], folds[keep]
        X_test = X_test.iloc[:2000]
        test = test.iloc[:2000]

    out = common.out_dir(args)
    if args.no_tune:
        run_final(args, {}, 0, X, X_test, y, yf, folds, k, cat_cols, classes, test)
        return
    storage = None if args.smoke else f"sqlite:///{(out / 'optuna.db').as_posix()}"   # smoke: in memory
    study = optuna.create_study(study_name=args.study_name, storage=storage, direction="maximize",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    tune_folds = list(range(min(args.tune_folds, args.folds)))

    # ------------------------------------------------------------------ tuning
    if not args.final_only:
        done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        print(f"[tune] study '{args.study_name}' in {storage}: {done} completed trials so far; "
              f"running up to {args.trials} more on folds {tune_folds}, metric={args.metric}")

        def objective(trial):
            params = {**base_params(args), **suggest(trial)}
            rows, preds, fids, iters = [], [], [], []
            t0 = time.time()
            for step, f in enumerate(tune_folds):
                tr, va = folds != f, folds == f
                m = fit_fold(params, X, yf, tr, va, cat_cols, seed=f)
                rows.append(np.where(va)[0]); preds.append(mean_of(m.predict(X[va])))
                fids.append(np.full(va.sum(), f)); iters.append(m.get_best_iteration())
                idx = np.concatenate(rows)
                val = honest_score(np.concatenate(preds), y[idx], np.concatenate(fids), k, args.metric)
                trial.report(val, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("best_iterations", iters)
            trial.set_user_attr("minutes", round((time.time() - t0) / 60, 2))
            return val

        def log(study, trial):
            if trial.state == optuna.trial.TrialState.COMPLETE:
                print(f"  trial {trial.number}: {args.metric}={trial.value:.4f} "
                      f"({trial.user_attrs.get('minutes')} min, iters {trial.user_attrs.get('best_iterations')})  "
                      f"best so far {study.best_value:.4f} (trial {study.best_trial.number})")
            elif trial.state == optuna.trial.TrialState.PRUNED:
                print(f"  trial {trial.number}: pruned")

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        try:
            study.optimize(objective, n_trials=args.trials,
                           timeout=args.timeout_hours * 3600 if args.timeout_hours else None, callbacks=[log])
        except KeyboardInterrupt:
            print("\n[tune] interrupted; completed trials are saved, rerun the same command to resume")

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise SystemExit("no completed trials yet; run the tuning phase first")
    best = study.best_trial
    print(f"\n[tune] best trial {best.number}: {args.metric}={best.value:.4f}")
    print("  " + json.dumps(best.params))
    if not args.smoke:
        (out / f"{args.name}_best_params.json").write_text(
            json.dumps({"value": best.value, "metric": args.metric, "trial": best.number, "params": best.params,
                        "n_completed_trials": len(completed)}, indent=2))
    try:
        imp = optuna.importance.get_param_importances(study)
        print("  hyperparameter importance: " + ", ".join(f"{k}={v:.2f}" for k, v in imp.items()))
    except Exception:
        pass                                        # needs several completed trials

    if args.no_final:
        return
    run_final(args, best.params, len(completed), X, X_test, y, yf, folds, k, cat_cols, classes, test)


def run_final(args, best_params, n_trials, X, X_test, y, yf, folds, k, cat_cols, classes, test):
    """5-fold run with the given parameters (empty = CatBoost defaults), saved as a stackable run."""
    params = {**base_params(args), **best_params}
    print(f"\n[final] training {'best' if best_params else 'default'} params on all {args.folds} folds")
    oof = np.zeros((len(y), 3))                     # mean, data uncertainty, knowledge uncertainty
    test_pred = np.zeros((len(X_test), 3))
    t0 = time.time()
    for f in range(args.folds):
        tr, va = folds != f, folds == f
        m = fit_fold(params, X, yf, tr, va, cat_cols, seed=f)
        for target_arr, data, w in ((oof, X[va], None), (test_pred, X_test, 1 / args.folds)):
            # Virtual ensemble from the posterior-sampled model: columns [mean, knowledge unc, data unc]
            ve = np.asarray(m.virtual_ensembles_predict(data, prediction_type="TotalUncertainty",
                                                     virtual_ensembles_count=args.virtual_ensembles))
            block = np.column_stack([mean_of(m.predict(data)), ve[:, 2], ve[:, 1]])
            if w is None:
                target_arr[va] = block
            else:
                target_arr += w * block
        print(f"  fold {f}: best_iter={m.get_best_iteration()}  ({time.time() - t0:.0f}s)")

    s, st = oof[:, 0], test_pred[:, 0]
    oof_label = common.cross_fit(lambda a, b: common.tune_thresholds(a, b, k, args.metric),
                                 lambda a, t: np.digitize(a, t), s, y, folds)
    t = common.tune_thresholds(s, y, k, args.metric)
    test_label = np.digitize(st, t)
    print(f"\n[final] cut-offs: {np.round(t, 3).tolist()}")

    # Does uncertainty mean anything? Error rate by knowledge-uncertainty quintile.
    wrong = oof_label != y
    q = np.quantile(oof[:, 2], [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(oof[:, 2], q)
    print("[final] error rate by knowledge-uncertainty quintile (low -> high): " +
          ", ".join(f"{wrong[bins == b].mean():.3f}" for b in range(5)))

    print(f"[final] mean OOF data uncertainty={oof[:, 1].mean():.4f}, knowledge uncertainty={oof[:, 2].mean():.4f}")
    common.report(y, oof_label, classes, f"{args.name} OOF")
    if args.smoke:
        print("\n[smoke] OK: nothing saved (smoke runs use 10% of rows and would break ensemble.py)")
        return
    common.save_run(args, args.name, "score", oof, test_pred, oof_label, test_label, classes, y,
                    test[args.id].to_numpy(),
                    dict(model="cat", mode="ordinal_uncertainty", fe=args.fe, dropped="|".join(args.drop),
                         n_features=X.shape[1], thresholds=t.tolist(), tuned_trials=n_trials,
                         best_params=best_params, minutes=round((time.time() - t0) / 60, 2)))


if __name__ == "__main__":
    main()
