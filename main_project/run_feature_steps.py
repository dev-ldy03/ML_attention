"""Feature improvement steps (exploration, CUT 14, URL-level 5-fold, non-nested).

Reproduces how the feature set evolved, using one fixed model so that only the
features change between steps:

  Step 1  statistics only            basic, time, burst, burstseq, conc, concseq, pps, ppsseq, cumul
  Step 2  + early loading pattern     + early_dir, early_burst, early_t
  Step 3  group cleanup (ablation)    - cumul, basic, ppsseq   (removing them raised closed acc)
  Step 4  + early timing (= v4)       + earlyiat               -> final 306 features

Model: Random Forest, 200 trees, max_features="sqrt", random_state=0.
The final number in the slides comes from run_final.py (nested CV); these steps are the
exploration that led to it, so the same 5 folds are used for both choosing and scoring.

Usage: python3 -u run_feature_steps.py   -> results/feature_steps.json
"""
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

import data
import evaluate
from run_baseline import load_features

OUT = "results/feature_steps.json"

STATS = ["basic", "time", "burst", "burstseq", "conc", "concseq", "pps", "ppsseq", "cumul"]
EARLY = ["early_dir", "early_burst", "early_t"]
DROPPED = ["cumul", "basic", "ppsseq"]
STEPS = {
    "1. Statistics only": STATS,
    "2. + Early direction/burst": STATS + EARLY,
    "3. Group cleanup (-cumul, -basic, -ppsseq)": [g for g in STATS if g not in DROPPED] + EARLY,
    "4. + Early inter-arrival times (v4)": [g for g in STATS if g not in DROPPED] + EARLY + ["earlyiat"],
}


def fine_group(name):
    p = name.split("_")
    return "_".join(p[:2]) if p[0] == "early" else p[0]


def rf():
    return RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=-1, random_state=0)


def closed_cv(X, y, fold):
    accs, f1s = [], []
    classes = np.unique(y)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        pred = rf().fit(X[tr], y[tr]).predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, labels=classes, average="macro", zero_division=0))
    return accs, f1s


def main():
    os.makedirs("results", exist_ok=True)
    X, names, site, url = load_features()
    grp = np.array([fine_group(n) for n in names])
    fold = data.make_folds(site, url)
    mon = site != data.UNMON_LABEL
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}

    for tag, groups in STEPS.items():
        if tag not in res:
            t0 = time.time()
            cols = np.isin(grp, groups)
            Xs = X[:, cols]
            accs, f1s = closed_cv(Xs[mon], site[mon], fold[mon])
            o = evaluate.cv_open(rf, Xs, site, fold)
            res[tag] = {
                "n_features": int(cols.sum()), "groups": groups,
                "closed_acc": float(np.mean(accs)), "closed_acc_std": float(np.std(accs, ddof=1)),
                "closed_macro_f1": float(np.mean(f1s)), "closed_folds": [float(a) for a in accs],
                **{f"open_{k}": o[k + "_mean"] for k in ("f1", "precision", "tpr", "fpr", "roc_auc")},
                "sec": time.time() - t0,
            }
            with open(OUT, "w") as f:
                json.dump(res, f, indent=2)
        r = res[tag]
        print(f"{tag:45s} feat={r['n_features']:3d}  closed acc={r['closed_acc']*100:.2f} "
              f"(±{r['closed_acc_std']*100:.2f})  macro-F1={r['closed_macro_f1']*100:.2f} | "
              f"open F1={r['open_f1']*100:.2f} P={r['open_precision']*100:.2f} "
              f"TPR={r['open_tpr']*100:.2f} FPR={r['open_fpr']*100:.2f}", flush=True)


if __name__ == "__main__":
    main()
