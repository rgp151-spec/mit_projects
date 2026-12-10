"""Shared helpers: loading, fixed CV folds, metrics, tuning, and saving runs.

Every model writes its out-of-fold (OOF) and test predictions through save_run(), so
ensemble.py can combine any set of runs later. All runs on the same dataset share the
same folds (cached in <out>/oof/folds_*.npy), which is what makes stacking valid.

Outputs go to the project root for the real data (oof/, submissions/, experiments.csv)
and to runs/<dataset>/ for anything else (e.g. runs/synthetic/), so practice runs never
mix with real ones.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

import config

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- args / paths
def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--data", default=config.DATA_DIR, help="folder with train.csv/test.csv, relative to project root")
    p.add_argument("--target", default=config.TARGET)
    p.add_argument("--id", default=config.ID_COL)
    p.add_argument("--metric", choices=["acc", "f1"], default=config.METRIC)
    p.add_argument("--folds", type=int, default=config.N_FOLDS)
    p.add_argument("--fold-seed", type=int, default=config.FOLD_SEED)
    p.add_argument("--note", default="", help="free text saved to experiments.csv")
    return p


def out_dir(args):
    d = ROOT if Path(args.data).as_posix().strip("/") == "data" else ROOT / "runs" / Path(args.data).name
    for sub in ("oof", "submissions"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- data
def load(args):
    """Returns train, test, target name, ordered class labels, y (int 0..K-1)."""
    d = ROOT / args.data
    train = pd.read_csv(d / "train.csv")
    test = pd.read_csv(d / "test.csv")
    target = args.target
    if target is not None and target not in train.columns:
        target = None          # e.g. config says "target" but this is the synthetic data
    if target is None:
        extra = [c for c in train.columns if c not in test.columns]
        if len(extra) != 1:
            raise SystemExit(f"Can't infer target; columns only in train: {extra}. Pass --target.")
        target = extra[0]
    labels = train[target].unique()
    if config.CLASS_ORDER is not None and set(labels) <= set(config.CLASS_ORDER):
        classes = np.array(config.CLASS_ORDER, dtype=object)
    else:
        classes = np.sort(labels)
    idx = {c: i for i, c in enumerate(classes)}
    y = train[target].map(idx).to_numpy()
    print(f"[data] {d.relative_to(ROOT)}: train {train.shape}, test {test.shape}, "
          f"target='{target}', {len(classes)} classes")
    return train, test, target, classes, y


def id_as_number(s):
    """IDs like 'RBT_000123' -> 123 (for ordering/leak checks); numeric IDs pass through."""
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy()
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)\D*$")[0], errors="coerce").to_numpy()


def get_folds(y, args):
    """Fold index per training row, identical across every script for this dataset."""
    path = out_dir(args) / "oof" / f"folds_k{args.folds}_s{args.fold_seed}.npy"
    if path.exists():
        f = np.load(path)
        if len(f) == len(y):
            return f
    f = np.zeros(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.fold_seed)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        f[va] = k
    np.save(path, f)
    return f


def class_sample_weight(y, mode):
    """Per-row weights: none, balanced (1/freq), or sqrt (halfway, often the sweet spot)."""
    if mode == "none":
        return None
    counts = np.bincount(y)
    w = len(y) / (len(counts) * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    return w[y]


# ---------------------------------------------------------------- metrics
def macro_f1(y, p, k=None):
    k = k or max(y.max(), p.max()) + 1
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0)))


def accuracy(y, p):
    return float(np.mean(y == p))


def score(y, p, metric):
    return accuracy(y, p) if metric == "acc" else macro_f1(y, p)


def report(y, p, classes, title=""):
    print(f"\n=== {title}  accuracy={accuracy(y, p):.4f}  macro F1={macro_f1(y, p, len(classes)):.4f}")
    print(classification_report(y, p, labels=range(len(classes)),
                                target_names=[str(c) for c in classes], digits=4, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(y, p, labels=range(len(classes))),
                      index=[f"T:{c}" for c in classes], columns=[f"P{i}" for i in range(len(classes))])
    print("confusion matrix (rows = true, columns = predicted class index):")
    print(cm.to_string())


# ---------------------------------------------------------------- tuning
def tune_thresholds(s, y, k, metric, passes=3, grid=60):
    """Cut-offs that turn a continuous ordinal score into classes 0..k-1."""
    t = np.arange(k - 1) + 0.5
    best = score(y, np.digitize(s, t), metric)
    for _ in range(passes):
        for i in range(k - 1):
            lo = t[i - 1] if i > 0 else s.min()
            hi = t[i + 1] if i < k - 2 else s.max()
            for c in np.linspace(lo, hi, grid)[1:-1]:
                t2 = t.copy()
                t2[i] = c
                v = score(y, np.digitize(s, t2), metric)
                if v > best:
                    best, t = v, t2
    return t


def tune_class_weights(P, y, metric, passes=3, grid=np.geomspace(0.4, 2.5, 25)):
    """Per-class multipliers on predicted probabilities, chosen to maximize the metric."""
    w = np.ones(P.shape[1])
    best = score(y, P.argmax(1), metric)
    for _ in range(passes):
        for k in range(P.shape[1]):
            for g in grid:
                w2 = w.copy()
                w2[k] = g
                v = score(y, (P * w2).argmax(1), metric)
                if v > best:
                    best, w = v, w2
    return w


def cross_fit(fit, apply, X, y, folds):
    """Honest estimate of a tuning step: tune on 4 folds of OOF, apply to the 5th."""
    out = np.zeros(len(y), dtype=int)
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        out[va] = apply(X[va], fit(X[tr], y[tr]))
    return out


# ---------------------------------------------------------------- saving
def save_run(args, name, kind, oof, test_pred, oof_label, test_label, classes, y, test_ids, extra=None):
    """kind: 'proba' (n x K probabilities) or 'score' (n x 1 ordinal score)."""
    d = out_dir(args)
    np.save(d / "oof" / f"{name}_oof.npy", oof)
    np.save(d / "oof" / f"{name}_test.npy", test_pred)
    acc, f1 = accuracy(y, oof_label), macro_f1(y, oof_label, len(classes))
    meta = dict(name=name, kind=kind, classes=[str(c) for c in classes], oof_acc=acc, oof_macro_f1=f1,
                folds=args.folds, fold_seed=args.fold_seed, **(extra or {}))
    (d / "oof" / f"{name}_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    sub = pd.DataFrame({args.id: test_ids, config.SUBMISSION_COL: classes[np.asarray(test_label, dtype=int)]})
    sub_path = d / "submissions" / f"{name}_{stamp}.csv"
    sub.to_csv(sub_path, index=False)

    log = d / "experiments.csv"
    row = {"time": stamp, "name": name, "oof_acc": round(acc, 5), "oof_macro_f1": round(f1, 5),
           "submission": sub_path.name, "note": args.note}
    row.update({k: v for k, v in (extra or {}).items() if np.isscalar(v)})
    # Rewrite the whole log so columns stay aligned when runs record different fields
    # (ensembles vs. models, new options added later). Union of columns, in first-seen order.
    new = pd.DataFrame([row])
    log_df = pd.concat([pd.read_csv(log, dtype=str), new.astype(str)], ignore_index=True) if log.exists() else new
    log_df.to_csv(log, index=False)
    print(f"\n[saved] {name}: OOF acc={acc:.4f} macroF1={f1:.4f}")
    print(f"        submission -> {sub_path.relative_to(ROOT)}")
    return sub_path
