"""Feature extraction + cache helper (load_features), used by every run_*.py script.

load_features() extracts all 444 candidate features once and caches them in cache/.
Running this file directly evaluates RF on all 444 features (not a reported result;
the reported feature steps are in run_feature_steps.py).
"""
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import data
import evaluate
import features

FEAT_CACHE = os.path.join(data.CACHE_DIR, f"features_cut{data.CUT}_{features.FEATURE_VERSION}.npz")


def load_features():
    if os.path.exists(FEAT_CACHE):
        z = np.load(FEAT_CACHE, allow_pickle=True)
        return z["X"], list(z["names"]), z["site"], z["url"]
    traces, site, url = data.load_traces()
    t0 = time.time()
    X, names = features.extract_all(traces, data.preprocess)
    print(f"feature 추출 {time.time() - t0:.0f}s, shape={X.shape}")
    np.savez(FEAT_CACHE, X=X, names=np.array(names), site=site, url=url)
    return X, names, site, url


def rf():
    return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)


def main():
    X, names, site, url = load_features()
    fold = data.make_folds(site, url)
    mon = site != data.UNMON_LABEL
    groups = sorted({features.group_of(n) for n in names})
    print(f"X={X.shape}, groups={groups}")
    results = {}

    t0 = time.time()
    results["closed"] = evaluate.cv_closed(rf, X[mon], site[mon], fold[mon])
    print(f"[closed] acc = {results['closed']['acc_mean']:.4f} ± {results['closed']['acc_std']:.4f}"
          f"  ({time.time() - t0:.0f}s)")

    t0 = time.time()
    results["open"] = evaluate.cv_open(rf, X, site, fold)
    o = results["open"]
    print(f"[open ] P={o['precision_mean']:.4f} R={o['recall_mean']:.4f} F1={o['f1_mean']:.4f} "
          f"AUC={o['roc_auc_mean']:.4f} | TPR={o['tpr_mean']:.4f} WPR={o['wpr_mean']:.4f} "
          f"FPR={o['fpr_mean']:.4f}  ({time.time() - t0:.0f}s)")

    os.makedirs("results", exist_ok=True)
    with open("results/baseline.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
