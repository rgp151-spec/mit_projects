"""Naive Bayes on the raw features, K-fold CV, saved like any other run (stackable).

    python src/naive_bayes.py                  # binned NB (40 quantile bins)
    python src/naive_bayes.py --kind gaussian  # sklearn GaussianNB, for comparison
    python src/naive_bayes.py --kind grid      # per-class densities on each feature's rounding grid (best)

Why: the EDA (01_eda.ipynb, correlation section) showed the raw features are independent within
each class (largest within-class correlation 0.02), which is exactly Naive Bayes' assumption. With
independent features, NB with the *true* per-class densities is the best possible classifier, so
the work is in estimating those densities well.

Binned NB: each feature is cut into quantile bins (edges from the training folds only); per class,
P(bin | class) is estimated with Laplace smoothing. A missing value contributes nothing (its
feature is skipped for that row).

Grid NB: each feature is put on its own rounding grid (step 1, 0.1, 0.01 or 0.001, inferred from
the data; bounds = min/max over train+test), so every observed value is one cell, and the values
piled up at the range limits are their own cells. For each (feature, class) several candidate
distributions are fitted, and a 2-fold split of that class's training rows picks the one with the
best held-out log-likelihood:
  normal    normal(mu, sigma), rounded to the grid, everything beyond a limit piled on that limit
            (fitted by maximum likelihood; this is how almost every column looks generated)
  poisson   integer counts starting at 0 (error_count_7d: variance / mean = 1.0 in every class)
  hist      histogram on the grid, Gaussian-smoothed (Silverman bandwidth x --bw), limit cells kept
            as point masses (wins where the shape is not normal, e.g. class 1 uptime_hrs, uniform)
Columns with <= 10 levels (software_version) are categorical.
"""
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import gammaln, log_ndtr

import common
import features


# ---------------------------------------------------------------- binned NB
class BinnedNB:
    def __init__(self, n_bins=40, alpha=1.0):
        self.n_bins, self.alpha = n_bins, alpha

    def _bin(self, X):
        out = np.full(X.shape, -1, dtype=int)
        for j, e in enumerate(self.edges_):
            x = X[:, j]
            ok = ~np.isnan(x)
            out[ok, j] = np.searchsorted(e, x[ok], side="right")
        return out

    def fit(self, X, y, k):
        X = np.asarray(X, dtype=float)
        self.k = k
        self.edges_ = [np.unique(np.nanquantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                       for j in range(X.shape[1])]
        B = self._bin(X)
        self.prior_ = np.log(np.bincount(y, minlength=k) / len(y))
        self.logp_ = []
        for j, e in enumerate(self.edges_):
            nb = len(e) + 1
            cnt = np.zeros((k, nb))
            ok = B[:, j] >= 0
            np.add.at(cnt, (y[ok], B[ok, j]), 1)
            p = (cnt + self.alpha) / (cnt.sum(1, keepdims=True) + self.alpha * nb)
            self.logp_.append(np.log(p))
        return self

    def log_joint(self, X):
        B = self._bin(np.asarray(X, dtype=float))
        L = np.tile(self.prior_, (len(B), 1))
        for j, lp in enumerate(self.logp_):
            ok = B[:, j] >= 0
            L[ok] += lp[:, B[ok, j]].T
        return L

    def predict_proba(self, X):
        L = self.log_joint(X)
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)


# ---------------------------------------------------------------- grid NB
def infer_step(x):
    """Largest of 1, 0.1, 0.01, 0.001, 0.0001 that 99% of the values are whole multiples of."""
    x = x[~np.isnan(x)]
    for s in (1, 0.1, 0.01, 0.001, 0.0001):
        if np.mean(np.abs(x / s - np.round(x / s)) > 1e-6) < 0.01:
            return s
    return 0.0001


class Grid:
    """Maps each column to integer cells 0..n-1 on its rounding grid; bounds from train+test."""
    def __init__(self, X_all):
        self.cols = list(X_all.columns)
        self.step = {c: infer_step(X_all[c].to_numpy(float)) for c in self.cols}
        self.lo = {c: X_all[c].min() for c in self.cols}
        self.hi = {c: X_all[c].max() for c in self.cols}
        self.n = {c: int(round((self.hi[c] - self.lo[c]) / self.step[c])) + 1 for c in self.cols}
        self.levels = {c: X_all[c].nunique() for c in self.cols}

    def cells(self, X):
        out = {}
        for c in self.cols:
            x = X[c].to_numpy(float)
            i = np.full(len(x), -1)
            ok = ~np.isnan(x)
            i[ok] = np.clip(np.round((x[ok] - self.lo[c]) / self.step[c]).astype(int), 0, self.n[c] - 1)
            out[c] = i
        return out


def lp_categorical(cnt):
    return np.log((cnt + 0.5) / (cnt.sum() + 0.5 * len(cnt)))


def lp_hist(cnt, bw_mult):
    n, N = len(cnt), cnt.sum()
    p_lo, p_hi = (cnt[0] + 0.5) / (N + 1), (cnt[-1] + 0.5) / (N + 1)
    inner = cnt[1:-1]
    pos = np.arange(1, n - 1)
    w = inner.sum()
    if w > 1:
        mean = (inner * pos).sum() / w
        sd = np.sqrt((inner * (pos - mean) ** 2).sum() / w)
        cdf = np.cumsum(inner) / w
        iqr = pos[np.searchsorted(cdf, 0.75)] - pos[np.searchsorted(cdf, 0.25)]
        spread = min(sd, iqr / 1.34) if iqr > 0 else sd
        bw = bw_mult * 0.9 * spread * w ** -0.2
    else:
        bw = 1.0
    sm = gaussian_filter1d(inner, max(bw, 0.5), mode="reflect") + 1e-3
    sm = sm / sm.sum() * (1 - p_lo - p_hi)
    return np.log(np.r_[p_lo, sm, p_hi])


def lp_poisson(cnt, vals):
    lam = max((cnt * vals).sum() / cnt.sum(), 1e-3)
    lp = vals * np.log(lam) - lam - gammaln(vals + 1)
    lp[-1] = np.log(max(1 - np.exp(lp[:-1]).sum(), 1e-12))     # upper tail piles on the last cell
    return np.maximum(lp, np.log(1e-12))


def lp_normal(cnt, vals, step):
    h = step / 2

    def logp(theta):
        mu, s = theta[0], np.exp(theta[1])
        a, b = (vals - h - mu) / s, (vals + h - mu) / s
        la, lb = log_ndtr(a), log_ndtr(b)
        inner = lb + np.log1p(-np.exp(np.clip(la - lb, None, -1e-12)))   # log(Phi(b) - Phi(a))
        inner[0] = lb[0]                                  # everything below lo + h piles on lo
        inner[-1] = log_ndtr(-a[-1])                      # everything above hi - h piles on hi
        return inner

    m = (cnt * vals).sum() / cnt.sum()
    s0 = max(np.sqrt((cnt * (vals - m) ** 2).sum() / cnt.sum()), step)
    res = minimize(lambda t: -(cnt * logp(t)).sum(), [m, np.log(s0)], method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2000})
    return np.maximum(logp(res.x), np.log(1e-12))


class GridNB:
    def __init__(self, grid, bw_mult=2.0, seed=0):
        self.g, self.bw, self.seed = grid, bw_mult, seed

    def _candidates(self, c):
        g = self.g
        vals = g.lo[c] + g.step[c] * np.arange(g.n[c])
        if g.levels[c] <= 10:
            return {"categorical": lp_categorical}
        cand = {"normal": lambda cnt: lp_normal(cnt, vals, g.step[c]),
                "hist": lambda cnt: lp_hist(cnt, self.bw)}
        if g.step[c] == 1 and g.lo[c] == 0:
            cand["poisson"] = lambda cnt: lp_poisson(cnt, vals)
        return cand

    def fit(self, X, y, k):
        C = self.g.cells(X)
        self.prior = np.log(np.bincount(y, minlength=k) / len(y))
        self.lp, self.choice = {}, {}
        for c in self.g.cols:
            cand, n, rows = self._candidates(c), self.g.n[c], []
            for cl in range(k):
                i = C[c][(y == cl) & (C[c] >= 0)]
                if len(cand) == 1:
                    best = next(iter(cand))
                else:                              # 2-fold held-out log-likelihood picks the family
                    r = np.random.default_rng(self.seed + cl).permutation(len(i))
                    a, b = i[r[: len(i) // 2]], i[r[len(i) // 2:]]
                    ca, cb = np.bincount(a, minlength=n).astype(float), np.bincount(b, minlength=n).astype(float)
                    score = {nm: f(ca)[b].sum() + f(cb)[a].sum() for nm, f in cand.items()}
                    best = max(score, key=score.get)
                self.choice[(c, cl)] = best
                rows.append(cand[best](np.bincount(i, minlength=n).astype(float)))
            self.lp[c] = np.array(rows)            # (k, n_cells)
        return self

    def log_joint(self, X):
        C = self.g.cells(X)
        L = np.tile(self.prior, (len(X), 1))
        for c in self.g.cols:
            ok = C[c] >= 0
            L[ok] += self.lp[c][:, C[c][ok]].T
        return L

    def predict_proba(self, X):
        L = self.log_joint(X)
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)


# ---------------------------------------------------------------- run
def main():
    p = common.base_parser(__doc__)
    p.add_argument("--kind", choices=["binned", "gaussian", "grid"], default="binned")
    p.add_argument("--bins", type=int, default=40, help="binned: quantile bins per feature")
    p.add_argument("--bw", type=float, default=2.0, help="grid: histogram bandwidth multiplier")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    train, test, target, classes, y = common.load(args)
    X, X_test, _ = features.build(train, test, target, args.id, "none")   # raw features minus config.EXCLUDE
    folds = common.get_folds(y, args)
    k = len(classes)
    name = args.name or f"nb_{args.kind}"
    grid = Grid(pd.concat([X, X_test]))
    if args.kind == "grid":
        print("[grid] step per column:", {c: grid.step[c] for c in grid.cols})
    oof, test_pred = np.zeros((len(X), k)), np.zeros((len(X_test), k))
    t0 = time.time()
    for f in range(args.folds):
        tr, va = folds != f, folds == f
        if args.kind == "binned":
            m = BinnedNB(n_bins=args.bins).fit(X[tr], y[tr], k)
        elif args.kind == "grid":
            m = GridNB(grid, bw_mult=args.bw).fit(X[tr], y[tr], k)
        else:
            from sklearn.naive_bayes import GaussianNB
            med = X[tr].median()
            m = GaussianNB().fit(X[tr].fillna(med), y[tr])
            X_va, X_te = X[va].fillna(med), X_test.fillna(med)
        oof[va] = m.predict_proba(X_va if args.kind == "gaussian" else X[va])
        test_pred += m.predict_proba(X_te if args.kind == "gaussian" else X_test) / args.folds
        print(f"  fold {f}: acc={common.accuracy(y[va], oof[va].argmax(1)):.4f}  ({time.time() - t0:.0f}s)")
        if args.kind == "grid" and f == 0:
            other = sorted(f"{c}/{classes[cl]}={ch}" for (c, cl), ch in m.choice.items()
                           if ch not in ("normal", "categorical"))
            print(f"    not normal: {other}")

    common.report(y, oof.argmax(1), classes, f"{name} OOF")
    common.save_run(args, name, "proba", oof, test_pred, oof.argmax(1), test_pred.argmax(1), classes, y,
                    test[args.id].to_numpy(),
                    dict(model="naive_bayes", mode=args.kind, fe="none", n_features=X.shape[1],
                         bins=args.bins if args.kind == "binned" else "", bw=args.bw if args.kind == "grid" else "",
                         minutes=round((time.time() - t0) / 60, 2)))


if __name__ == "__main__":
    main()
