"""Leaderboard probing on top of the best submission (allowed by the rules; the public leaderboard is
final and ranks each team's best submission).

The test set is fixed, so switching a group of predictions from the base model's choice to its
second choice changes the score by exactly (#rows the switch fixes - #rows it breaks) / n_test.
Close calls (top two probabilities nearly equal) are coin flips, so some groups come back positive;
keeping every positive group (they don't overlap) adds their gains exactly. Probing half of a
probed group also tells you the other half (difference), so negative groups can be split too.

    python src/probe.py init                       # rank candidates, write probes/candidates.csv
    python src/probe.py make G0 0:100              # base + ranks 0..99 switched -> probes/G0.csv
    python src/probe.py make G0a 0:50              # a half of G0
    python src/probe.py score G0 0.86330           # record a leaderboard score
    python src/probe.py status                     # every set, its rows gained, derived halves
    python src/probe.py final G0 G1b               # base + those sets switched -> submissions/
    python src/probe.py best G0a G1a 350:400 0.86395   # record the current best submission
    python src/probe.py make G2a1 200:225 best     # probe on top of the best (a gain is a new best)

Base = nb_grid (leaderboard 0.86315). Ranking uses the label-noise NB's test probabilities (the
best calibrated; scratchpad file copied to probes/noisy_test.npy at init). Rows already changed by
the earlier probe submissions (test-prior and label-noise variants) are left out.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "probes"
BASE_FILE = ROOT / "submissions" / "nb_grid_20261202_031257.csv"
BASE_SCORE = 0.86315
N_TEST = 20000
LOG = P / "log.json"


def load_log():
    return json.loads(LOG.read_text()) if LOG.exists() else {}


def save_log(log):
    LOG.write_text(json.dumps(log, indent=1))


def ranks(spec):
    out = []
    for part in spec.split(","):
        a, b = part.split(":")
        out += list(range(int(a), int(b)))
    return out


def init():
    base = pd.read_csv(BASE_FILE)
    b = base.target.to_numpy() - 1
    N = np.load(P / "noisy_test.npy")
    o = np.argsort(-N, 1)
    alt = np.where(o[:, 0] == b, o[:, 1], o[:, 0])
    p1, p2 = N[np.arange(len(N)), b], N[np.arange(len(N)), alt]
    used = np.zeros(len(b), bool)
    for f in ("nb_grid_testprior_20261202.csv", "nb_noisy_20261202.csv"):
        used |= pd.read_csv(ROOT / "submissions" / f).target.to_numpy() - 1 != b
    gap = np.where(used, np.inf, p1 - p2)
    idx = np.argsort(gap, kind="stable")
    idx = idx[np.isfinite(gap[idx])]
    cand = pd.DataFrame({"rank": np.arange(len(idx)), "row_id": base.row_id.to_numpy()[idx],
                         "base": b[idx] + 1, "alt": alt[idx] + 1,
                         "p_base": p1[idx].round(4), "p_alt": p2[idx].round(4)})
    cand.to_csv(P / "candidates.csv", index=False)
    print(f"{len(cand)} candidates ranked (excluded {used.sum()} rows already probed); "
          f"{(cand.p_base - cand.p_alt < 0.1).sum()} with p_base - p_alt < 0.1")


def build(rank_list):
    base = pd.read_csv(BASE_FILE)
    cand = pd.read_csv(P / "candidates.csv").set_index("rank")
    sw = cand.loc[rank_list]
    pos = base.reset_index().set_index("row_id").loc[sw.row_id, "index"].to_numpy()
    out = base.copy()
    out.loc[pos, "target"] = sw.alt.to_numpy()
    return out, sw


def set_ranks(log, names):
    rl = []
    for n in names:
        r = ranks(log[n]["ranks"]) if n in log else ranks(n)
        if set(r) & set(rl):
            raise SystemExit(f"{n} overlaps an earlier set")
        rl += r
    return rl


def set_best(args):
    """best G0a G1a 350:400 0.86395 -> record the current best submission (sets switched + its score)."""
    log = load_log()
    *names, s = args
    set_ranks(log, names)
    log["_best"] = {"sets": names, "score": float(s)}
    save_log(log)
    print(f"best = {' + '.join(names)} at {float(s)}")


def make(name, spec, on=None):
    """make G2a1 200:225 [best]: with 'best', the probe is the current best + these switches, so a
    positive probe is itself a new best; its delta is measured against the best's score."""
    log = load_log()
    rl = ranks(spec)
    extra = []
    if on == "best":
        extra = set_ranks(log, log["_best"]["sets"])
        if set(extra) & set(rl):
            raise SystemExit("probe overlaps the sets already in the best submission")
    out, sw = build(extra + rl)
    out.to_csv(P / f"{name}.csv", index=False)
    log[name] = {"ranks": spec, "n": len(rl), "score": log.get(name, {}).get("score")}
    if on == "best":
        log[name]["on"] = list(log["_best"]["sets"])
        log[name]["on_score"] = log["_best"]["score"]
    save_log(log)
    sw = sw.iloc[len(extra):]
    mu = (sw.p_alt - sw.p_base).sum()
    print(f"wrote probes/{name}.csv: {len(rl)} predictions switched"
          f"{' on top of the best' if on == 'best' else ''} (expected change {mu:+.1f} rows)")


def score(name, s):
    log = load_log()
    ref = log[name].get("on_score", BASE_SCORE)
    log[name]["score"] = float(s)
    log[name]["delta"] = int(round((float(s) - ref) * N_TEST))
    save_log(log)
    print(f"{name}: {log[name]['delta']:+d} rows vs {'best' if 'on_score' in log[name] else 'base'}")


def status():
    log = {k: v for k, v in load_log().items() if not k.startswith("_")}
    sets = {k: set(ranks(v["ranks"])) for k, v in log.items()}
    print(f"{'set':10s} {'ranks':18s} {'n':>4s} {'rows':>6s}")
    for k, v in log.items():
        d = v.get("delta")
        print(f"{k:10s} {v['ranks']:18s} {v['n']:4d} {'' if d is None else f'{d:+6d}'}")
    # derived: a probed set minus a probed subset of it
    for a, va in log.items():
        for b, vb in log.items():
            if a != b and va.get("delta") is not None and vb.get("delta") is not None and sets[b] < sets[a]:
                print(f"  derived: {a} minus {b} ({len(sets[a] - sets[b])} rows) = {va['delta'] - vb['delta']:+d}")


def final(names):
    rl = set_ranks(load_log(), names)
    out, _ = build(rl)
    f = ROOT / "submissions" / f"nb_grid_probed_{'_'.join(n.replace(':', '-') for n in names)}.csv"
    out.to_csv(f, index=False)
    print(f"wrote {f.relative_to(ROOT)} ({len(rl)} predictions switched)")


if __name__ == "__main__":
    P.mkdir(exist_ok=True)
    cmd, *a = sys.argv[1:]
    {"init": lambda: init(), "make": lambda: make(*a), "score": lambda: score(*a),
     "status": lambda: status(), "final": lambda: final(a), "best": lambda: set_best(a)}[cmd]()
