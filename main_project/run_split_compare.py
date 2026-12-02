"""[Leakage check] Random trace-level split vs URL-level split (closed-world, CUT 14, 306 features).

Same Random Forest (200 trees, max_features=0.1), same number of folds; only the split changes.
- URL-level : all 20 visits of a subpage in the same fold (our protocol) -> test on unseen subpages
- random    : traces shuffled into 5 folds -> other visits of the same subpage are in training

Also reports how the URLs that get 0% accuracy under the URL-level split do under the random split.

Usage: python3 -u run_split_compare.py   -> results/split_compare.json
"""
import json
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import data
import features
from run_baseline import load_features


def oof_pred(X, y, fold):
    pred = np.empty_like(y)
    accs = []
    for k in range(5):
        tr, te = fold != k, fold == k
        m = RandomForestClassifier(n_estimators=200, max_features=0.1, n_jobs=-1, random_state=0)
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
        accs.append(float(np.mean(pred[te] == y[te])))
    return pred, accs


def main():
    X, names, site, url = load_features()
    keep = np.array([features.group_of(n) not in features.DROP_GROUPS for n in names])
    mon = site != data.UNMON_LABEL
    X, y, u = X[mon][:, keep], site[mon], url[mon]
    fold_url = data.make_folds(site, url)[mon]
    fold_rand = np.random.default_rng(42).permutation(np.arange(len(y)) % 5)

    res = {}
    preds = {}
    for tag, fold in (("url_level", fold_url), ("random", fold_rand)):
        t0 = time.time()
        preds[tag], accs = oof_pred(X, y, fold)
        res[tag] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs, ddof=1)), "acc_folds": accs}
        print(f"{tag:10s} closed acc = {np.mean(accs)*100:.2f} ± {np.std(accs, ddof=1)*100:.2f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)

    url_acc = {x: float(np.mean(preds["url_level"][u == x] == y[u == x])) for x in np.unique(u)}
    zero = np.isin(u, [x for x, a in url_acc.items() if a == 0])
    res["zero_urls"] = {
        "n_urls": int(sum(a == 0 for a in url_acc.values())),
        "acc_url_level": 0.0,
        "acc_random": float(np.mean(preds["random"][zero] == y[zero])),
    }
    print(f"URLs with 0% accuracy under URL-level split: {res['zero_urls']['n_urls']} -> "
          f"{res['zero_urls']['acc_random']*100:.1f}% under random split")
    with open("results/split_compare.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
