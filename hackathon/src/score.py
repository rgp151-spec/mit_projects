"""Check a submission file before uploading it, and score it if true labels are available.

    python src/score.py submissions/ens_stack_wacc_20261129_101500.csv
    python src/score.py runs/synthetic/submissions/<file>.csv --data data/synthetic

Checks (from the participant guide): exactly the columns row_id,target (lowercase); one row per
test row_id (20,000), no duplicates or missing ids; every value is a label that appears in train
(real data: whole numbers 1-7). If <data>/test_labels.csv exists (synthetic data only), also prints
accuracy and macro F1, a stand-in leaderboard.
"""
import sys

import numpy as np
import pandas as pd

import common
import config


def main():
    p = common.base_parser(__doc__)
    p.add_argument("submission")
    args = p.parse_args()
    d = common.ROOT / args.data
    col = config.SUBMISSION_COL
    sub = pd.read_csv(args.submission)
    test = pd.read_csv(d / "test.csv", usecols=[args.id])
    train, target = pd.read_csv(d / "train.csv"), args.target
    if target is None or target not in train.columns:
        target = [c for c in train.columns if c not in pd.read_csv(d / "test.csv", nrows=1).columns][0]
    labels = set(train[target].unique())

    problems = []
    if list(sub.columns) != [args.id, col]:
        problems.append(f"columns are {list(sub.columns)}, expected {[args.id, col]}")
    if len(sub) != len(test):
        problems.append(f"{len(sub)} data rows, expected {len(test)}")
    if args.id in sub:
        if sub[args.id].duplicated().any():
            problems.append(f"{sub[args.id].duplicated().sum()} duplicate {args.id}s")
        miss = set(test[args.id]) - set(sub[args.id])
        if miss:
            problems.append(f"{len(miss)} test {args.id}s missing from submission")
    if col in sub:
        if sub[col].isna().any():
            problems.append(f"empty values in '{col}'")
        bad = set(sub[col].dropna().unique()) - labels
        if bad:
            problems.append(f"values not seen in train labels: {sorted(bad, key=str)[:5]}")
        if pd.api.types.is_numeric_dtype(train[target]) and not pd.api.types.is_integer_dtype(sub[col]):
            problems.append(f"'{col}' must be whole numbers (file has dtype {sub[col].dtype}, e.g. 5.0 instead of 5)")

    if problems:
        print("SUBMISSION INVALID:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print(f"submission OK: {len(sub)} rows, columns {args.id},{col}")
    print("predicted class mix (%):")
    print((sub[col].value_counts(normalize=True).sort_index() * 100).round(2).to_string())

    truth_path = d / "test_labels.csv"
    if truth_path.exists():
        truth = pd.read_csv(truth_path)
        truth = truth.rename(columns={truth.columns[1]: "y_true"}).merge(
            sub.rename(columns={col: "y_pred"}), on=args.id)
        classes = np.sort(truth.y_true.unique())
        idx = {c: i for i, c in enumerate(classes)}
        yt, yp = truth.y_true.map(idx).to_numpy(), truth.y_pred.map(idx).to_numpy()
        print(f"\n[test labels] accuracy={common.accuracy(yt, yp):.4f}  macro F1={common.macro_f1(yt, yp, len(classes)):.4f}")


if __name__ == "__main__":
    main()
