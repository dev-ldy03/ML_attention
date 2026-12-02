"""실험 3: feature 그룹 ablation + 모델 튜닝 (closed-world 기준).

[Exploration] Feature-group ablation on the feature set of that time (395 features =
all candidates except `earlyiat`, which was added later). Output results/tune.json also
stores the kept feature list used by run_explore.py.

주의: 같은 5-fold로 선택과 평가를 함께 하므로 수치가 약간 낙관적일 수 있다.
최종 보고 때는 nested CV(inner fold에서 선택)로 다시 확인한다.
"""
import json
import os
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

import data
import evaluate
from run_baseline import load_features

LOG = {}


def fine_group(name):
    p = name.split("_")
    return "_".join(p[:2]) if p[0] == "early" else p[0]


def run(tag, make_model, X, y, fold):
    t0 = time.time()
    r = evaluate.cv_closed(make_model, X, y, fold)
    LOG[tag] = {"acc": r["acc_mean"], "std": r["acc_std"], "n_feat": X.shape[1]}
    print(f"  {tag:40s} acc={r['acc_mean']:.4f} ± {r['acc_std']:.4f}  "
          f"(feat {X.shape[1]}, {time.time() - t0:.0f}s)", flush=True)
    with open("results/tune.json", "w") as f:
        json.dump(LOG, f, indent=2)
    return r["acc_mean"]


def main():
    os.makedirs("results", exist_ok=True)
    X, names, site, url = load_features()
    # earlyiat는 이 실험 이후에 추가된 그룹 → 당시 feature 구성(395개)으로 재현
    old = np.array([not n.startswith("earlyiat") for n in names])
    X, names = X[:, old], [n for n, k in zip(names, old) if k]
    fold = data.make_folds(site, url)
    mon = site != data.UNMON_LABEL
    X, y, fold = X[mon], site[mon], fold[mon]
    grp = np.array([fine_group(n) for n in names])
    groups = sorted(set(grp))

    rf100 = lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0)

    print("[1] 그룹 하나씩 제거 (RF 100 trees)")
    full = run("full", rf100, X, y, fold)
    gain = {}
    for g in groups:
        acc = run(f"drop {g}", rf100, X[:, grp != g], y, fold)
        gain[g] = acc - full  # 양수 = 빼니까 좋아짐 → 불필요한 그룹
    drop = [g for g, v in gain.items() if v > 0.003]
    keep = grp != grp  # all False
    for g in groups:
        if g not in drop:
            keep |= grp == g
    print(f"\n제거할 그룹: {drop}")
    run("pruned", rf100, X[:, keep], y, fold)
    Xp = X[:, keep]

    print("\n[2] 모델 · max_features 튜닝 (200 trees)")
    for mf in ("sqrt", "log2", 0.1, 0.2):
        run(f"RF  max_features={mf}",
            lambda mf=mf: RandomForestClassifier(n_estimators=200, max_features=mf, n_jobs=-1, random_state=0),
            Xp, y, fold)
    for mf in ("sqrt", 0.1, 0.2, 0.3):
        run(f"ET  max_features={mf}",
            lambda mf=mf: ExtraTreesClassifier(n_estimators=200, max_features=mf, n_jobs=-1, random_state=0),
            Xp, y, fold)

    LOG["_pruned_groups"] = drop
    LOG["_kept_features"] = [n for n, k in zip(names, keep) if k]
    with open("results/tune.json", "w") as f:
        json.dump(LOG, f, indent=2)


if __name__ == "__main__":
    main()
