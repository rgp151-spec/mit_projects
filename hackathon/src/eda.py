"""First look at the data. Prints everything that matters for the day-1 decisions.

    python src/eda.py > eda_report.txt

Answers: what are the columns and types, how imbalanced are the classes, where are the
missing values and does missingness depend on the class, are there duplicates or
train/test overlap, do features move steadily across the classes (are the levels
ordered?), are there unseen categories in test, and does row_id leak the label?
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def h(t):
    print(f"\n{'=' * 80}\n{t}\n{'=' * 80}")


def main():
    args = common.base_parser(__doc__).parse_args()
    train, test, target, classes, y = common.load(args)
    feats = [c for c in train.columns if c not in (target, args.id)]
    cats = [c for c in feats if train[c].dtype == object or str(train[c].dtype) in ("string", "str", "category")]
    nums = [c for c in feats if c not in cats]

    h("COLUMNS")
    info = pd.DataFrame({
        "dtype": train[feats].dtypes.astype(str),
        "n_unique": train[feats].nunique(),
        "miss_train_%": (train[feats].isna().mean() * 100).round(2),
        "miss_test_%": (test[feats].isna().mean() * 100).round(2),
    })
    print(info.to_string())
    print(f"\n{len(nums)} numeric, {len(cats)} categorical")
    print("\nfirst rows:\n", train.head(5).to_string())

    h("TARGET")
    vc = train[target].value_counts().reindex(classes)
    print(pd.DataFrame({"count": vc, "pct": (vc / len(train) * 100).round(2)}).to_string())
    print(f"\nmajority-class accuracy = {vc.max() / len(train):.4f}  (the floor any model must beat)")

    h("MISSINGNESS BY CLASS  (% missing; big differences = missingness is a signal)")
    miss_cols = info.index[info["miss_train_%"] > 0].tolist()
    if miss_cols:
        t = train[miss_cols].isna().groupby(train[target]).mean().reindex(classes).T * 100
        print(t.round(1).to_string())
        print("\nrows by number of missing values per class:")
        print(pd.crosstab(train[feats].isna().sum(axis=1).clip(upper=5), train[target]).reindex(columns=classes).to_string())
    else:
        print("no missing values")

    h("DUPLICATES / OVERLAP")
    print(f"duplicate feature rows in train: {train.duplicated(feats).sum()}")
    dup = train[train.duplicated(feats, keep=False)]
    if len(dup):
        conflict = dup.groupby(feats, dropna=False)[target].nunique().gt(1).sum()
        print(f"  ...of which groups with conflicting labels: {conflict}")
    print(f"duplicate feature rows in test: {test.duplicated(feats).sum()}")
    overlap = pd.merge(train[feats].drop_duplicates(), test[feats].drop_duplicates(), how="inner")
    print(f"test rows identical to a train row: {len(overlap)}")

    h("NUMERIC FEATURES vs CLASS INDEX  (are the levels ordered?)")
    rows = []
    for c in nums:
        v = train[c]
        ok = v.notna()
        rho = spearmanr(v[ok], y[ok]).statistic if ok.sum() > 10 else np.nan
        med = v.groupby(y).median()
        d = np.sign(np.diff(med.values))
        mono = abs(d[d != 0].sum()) == len(d[d != 0]) if (d != 0).any() else False
        rows.append((c, rho, mono, *med.round(3).values))
    t = pd.DataFrame(rows, columns=["feature", "spearman", "monotonic"] + [f"med_{i}" for i in range(len(classes))])
    t = t.reindex(t.spearman.abs().sort_values(ascending=False).index)
    print(t.to_string(index=False))
    print(f"\n{t.monotonic.sum()}/{len(t)} features have class medians that move in one direction.")
    print("Many monotonic, strongly correlated features -> ordered levels; try --mode ordinal.")
    print("Classes that break the pattern in the medians are the non-ordinal ones (watch them in the confusion matrix).")

    h("CATEGORICAL FEATURES")
    for c in cats:
        unseen = set(test[c].dropna()) - set(train[c].dropna())
        print(f"\n{c}: {train[c].nunique()} values, {len(unseen)} unseen in test"
              + (f" e.g. {list(unseen)[:5]}" if unseen else ""))
        if train[c].nunique() <= 30:
            ct = pd.crosstab(train[c].fillna("<NA>"), train[target], normalize="index").reindex(columns=classes)
            print((ct * 100).round(1).to_string())

    h("ID LEAKAGE CHECK")
    if args.id in train.columns:
        rho = spearmanr(common.id_as_number(train[args.id]), y).statistic
        print(f"spearman({args.id} number, class) = {rho:.4f}  (|rho| > 0.05 means the id carries signal; investigate)")
        print(f"train id range {train[args.id].min()}..{train[args.id].max()}, "
              f"test id range {test[args.id].min()}..{test[args.id].max()}")


if __name__ == "__main__":
    main()
