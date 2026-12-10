"""Adversarial validation: can a model tell train rows from test rows?

    python src/adv_val.py

AUC ~0.50  train and test come from the same distribution; plain stratified CV is fine.
AUC >0.55  something differs. The top features show what. Consider dropping or fixing
           them, or validating on the training rows that look most like test.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import common
import features


def main():
    p = common.base_parser(__doc__)
    p.add_argument("--fe", choices=["none", "basic", "domain"], default="none")
    args = p.parse_args()
    train, test, target, classes, y = common.load(args)
    X, X_test, _ = features.build(train, test, target, args.id, args.fe)
    A = pd.concat([X, X_test], ignore_index=True)
    t = np.r_[np.zeros(len(X)), np.ones(len(X_test))]

    pred = np.zeros(len(A))
    imp = pd.Series(0.0, index=A.columns)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(A, t):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                               importance_type="gain", verbose=-1)
        m.fit(A.iloc[tr], t[tr])
        pred[va] = m.predict_proba(A.iloc[va])[:, 1]
        imp += pd.Series(m.feature_importances_, index=A.columns)
    auc = roc_auc_score(t, pred)
    print(f"\nadversarial AUC = {auc:.4f}  ->  " +
          ("train/test look alike" if auc < 0.55 else "train and test DIFFER; look at the features below"))
    print("\nfeatures that best separate train from test:")
    print((imp / imp.sum()).sort_values(ascending=False).head(15).round(4).to_string())

    # Also check the ID column on its own (ordering leaks are common)
    if args.id in train.columns:
        ids = np.r_[common.id_as_number(train[args.id]), common.id_as_number(test[args.id])]
        print(f"\nAUC of {args.id} alone for train-vs-test: {roc_auc_score(t, ids):.4f} "
              "(far from 0.5 = ids were assigned in order, e.g. test = later ids)")


if __name__ == "__main__":
    main()
