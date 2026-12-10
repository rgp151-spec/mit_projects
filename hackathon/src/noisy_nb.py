"""Grid Naive Bayes with a label-noise model, K-fold CV, saved like any other run (stackable).

    python src/noisy_nb.py                   # 20 EM iterations, run name nb_noisy
    python src/noisy_nb.py --iters 40 --name nb_noisy40

Model: each robot has a hidden clean class z; its label y may have been moved to another class:
    p(x, y) = sum_z pi_z * T[z, y] * prod_f p_f(x_f | z)
The per-feature densities p_f(. | z) use the same families as naive_bayes.py --kind grid (normal on
the rounding grid, Poisson, smoothed histogram, categorical; the family per (feature, class) is
chosen once by GridNB on the labels). EM on the training fold alternates:
    E-step  P(z | x, y) for every row
    M-step  pi = mean of P(z | x, y); T[z, y] = share of class-z weight carrying label y;
            each density refitted to the counts weighted by P(z | x, y)
Prediction is the probability of the observed label: P(y | x) = sum_z P(z | x) T[z, y].

Findings (real data, Dec 2): T is about 4% between 2<->3 and 4<->5 and about 0 elsewhere, so the
labels carry neighbour swaps that no model can predict. OOF accuracy 0.85835 (nb_grid 0.85840);
log loss 0.357 (nb_grid 0.370). Better calibrated, not more accurate. Leaderboard 0.86295 vs
nb_grid 0.86315. Its test probabilities rank the probing candidates (probes/noisy_test.npy).
"""
import time

import numpy as np
import pandas as pd

import common
import features
from naive_bayes import Grid, GridNB


class NoisyNB:
    def __init__(self, grid, iters=20, init_stay=0.97, bw_mult=2.0):
        self.g, self.iters, self.init_stay, self.bw = grid, iters, init_stay, bw_mult

    def _comp_loglik(self, C):
        L = np.zeros((len(next(iter(C.values()))), self.k))
        for c in self.g.cols:
            ok = C[c] >= 0
            L[ok] += self.lp[c][:, C[c][ok]].T
        return L

    def fit(self, X, y, k):
        self.k = k
        base = GridNB(self.g, bw_mult=self.bw).fit(X, y, k)   # family choice + starting densities
        self.fam, self.lp = base.choice, dict(base.lp)
        cand = {c: base._candidates(c) for c in self.g.cols}
        C = self.g.cells(X)
        T = np.zeros((k, k))                                  # start: small swaps with neighbours
        for z in range(k):
            T[z, z] = self.init_stay
            nb = [j for j in (z - 1, z + 1) if 0 <= j < k]
            for j in nb:
                T[z, j] = (1 - self.init_stay) / len(nb)
        pi = np.bincount(y, minlength=k) / len(y)
        Y = np.eye(k)[y]
        self.loglik = []
        for _ in range(self.iters):
            Lz = self._comp_loglik(C) + np.log(pi) + np.log(np.clip(T[:, y].T, 1e-12, None))
            mx = Lz.max(1, keepdims=True)
            R = np.exp(Lz - mx)
            self.loglik.append((np.log(R.sum(1)) + mx[:, 0]).sum())
            R /= R.sum(1, keepdims=True)                      # P(z | x, y)
            pi = R.mean(0)
            T = R.T @ Y
            T /= T.sum(1, keepdims=True)
            for c in self.g.cols:
                ok = C[c] >= 0
                n = self.g.n[c]
                self.lp[c] = np.array([cand[c][self.fam[(c, z)]](
                    np.bincount(C[c][ok], weights=R[ok, z], minlength=n)) for z in range(k)])
        self.pi, self.T = pi, T
        return self

    def predict_proba(self, X):
        Lz = self._comp_loglik(self.g.cells(X)) + np.log(self.pi)
        Pz = np.exp(Lz - Lz.max(1, keepdims=True))
        Pz /= Pz.sum(1, keepdims=True)
        return Pz @ self.T


def main():
    p = common.base_parser(__doc__)
    p.add_argument("--iters", type=int, default=20, help="EM iterations per fold")
    p.add_argument("--bw", type=float, default=2.0, help="histogram bandwidth multiplier (as naive_bayes.py)")
    p.add_argument("--name", default="nb_noisy")
    args = p.parse_args()

    train, test, target, classes, y = common.load(args)
    X, X_test, _ = features.build(train, test, target, args.id, "none")   # raw features minus config.EXCLUDE
    folds = common.get_folds(y, args)
    k = len(classes)
    grid = Grid(pd.concat([X, X_test]))
    oof, test_pred = np.zeros((len(X), k)), np.zeros((len(X_test), k))
    t0 = time.time()
    for f in range(args.folds):
        tr, va = folds != f, folds == f
        m = NoisyNB(grid, iters=args.iters, bw_mult=args.bw).fit(X[tr], y[tr], k)
        oof[va] = m.predict_proba(X[va])
        test_pred += m.predict_proba(X_test) / args.folds
        print(f"  fold {f}: acc={common.accuracy(y[va], oof[va].argmax(1)):.4f}  "
              f"loglik {m.loglik[0]:.0f} -> {m.loglik[-1]:.0f}  ({time.time() - t0:.0f}s)")
        if f == 0:
            print("    T, % (rows = clean class, columns = label):")
            print(pd.DataFrame(np.round(m.T * 100, 2), index=classes, columns=classes).to_string())

    ll = -np.mean(np.log(np.clip(oof[np.arange(len(y)), y], 1e-15, 1)))
    print(f"\nOOF log loss {ll:.4f}")
    common.report(y, oof.argmax(1), classes, f"{args.name} OOF")
    common.save_run(args, args.name, "proba", oof, test_pred, oof.argmax(1), test_pred.argmax(1), classes, y,
                    test[args.id].to_numpy(),
                    dict(model="naive_bayes_label_noise", fe="none", n_features=X.shape[1], iters=args.iters,
                         bw=args.bw, logloss=round(ll, 4), minutes=round((time.time() - t0) / 60, 2)))


if __name__ == "__main__":
    main()
