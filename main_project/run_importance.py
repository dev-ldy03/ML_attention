"""Feature-group importance of the final Random Forest (closed-world, CUT 14, 306 features).

Trains one RF (200 trees, max_features=0.1 = the setting picked most often by nested CV)
on all monitored traces and sums the impurity-based importance per feature group.
Importance shows what the model *uses*, not the independent contribution of a group
(for that, see the ablation steps in run_feature_steps.py).

Usage: python3 -u run_importance.py   -> results/importance.json
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import data
import features
from run_baseline import load_features
from run_feature_steps import fine_group


def main():
    X, names, site, url = load_features()
    keep = np.array([features.group_of(n) not in features.DROP_GROUPS for n in names])
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    mon = site != data.UNMON_LABEL
    m = RandomForestClassifier(n_estimators=200, max_features=0.1, n_jobs=-1, random_state=0)
    m.fit(X[mon], site[mon])
    grp = np.array([fine_group(n) for n in names])
    res = {}
    for g in sorted(set(grp), key=lambda g: -m.feature_importances_[grp == g].sum()):
        imp = m.feature_importances_[grp == g]
        res[g] = {"n_features": int(len(imp)), "total": float(imp.sum()), "per_feature": float(imp.mean())}
        print(f"{g:12s} n={len(imp):3d}  total={imp.sum()*100:5.1f}%  per-feature={imp.mean()*100:.3f}%")
    top = np.argsort(-m.feature_importances_)[:15]
    res["_top15"] = [[names[i], float(m.feature_importances_[i])] for i in top]
    with open("results/importance.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
