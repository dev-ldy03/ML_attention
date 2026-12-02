"""수업에서 배운 모델 비교 (v4 feature, URL 단위 5-fold).

평가 절차 (강의 'Steps for model assessment': train / validation / test):
  outer fold k마다
    - validation = 학습 fold 4개 중 1개 ((k+1) % 5), train = 나머지 3개
    - 하이퍼파라미터 후보를 train으로 학습 → validation 성능으로 선택
      (closed: accuracy, open: macro-F1)
    - 선택한 설정으로 학습 fold 4개 전체 재학습 → test fold 예측
결과는 (모델, 시나리오, fold)마다 체크포인트로 저장 → 중단 후 재실행하면 이어서 진행.

사용법: python3 -u run_models.py            # 전체
        python3 -u run_models.py "k-NN" ...  # 일부 모델만
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import data
import evaluate
import features
from run_baseline import load_features
from run_final import macro_f1

CKPT = os.path.join(data.CACHE_DIR, f"models_{features.FEATURE_VERSION}")
OUT = "results/models.json"
SVM_TUNE_N = 5000  # 프로포절: RBF SVM은 5,000개 subsample로 탐색


def scaled(est):
    return make_pipeline(StandardScaler(), est)


# 모델 이름 → (만드는 함수(params), 후보 params 목록). 빠른 모델부터.
MODELS = {
    "Decision Tree": (lambda p: DecisionTreeClassifier(random_state=0, **p),
                      [{"max_depth": None}, {"max_depth": 20}, {"min_samples_leaf": 5}]),
    "k-NN": (lambda p: scaled(KNeighborsClassifier(weights="distance", n_jobs=-1, **p)),
             [{"n_neighbors": 1}, {"n_neighbors": 5}, {"n_neighbors": 15}]),
    "Logistic Regression": (lambda p: scaled(LogisticRegression(max_iter=2000, **p)),
                            [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}]),
    "Random Forest": (lambda p: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0, **p),
                      [{"max_features": "sqrt"}, {"max_features": 0.1}, {"max_features": 0.2}]),
    "MLP": (lambda p: scaled(MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                                           max_iter=300, random_state=0, **p)),
            [{"alpha": 1e-4}, {"alpha": 1e-2}]),
    "Bagging": (lambda p: BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, n_jobs=-1,
                                            random_state=0, **p),
                [{}]),
    "AdaBoost": (lambda p: AdaBoostClassifier(DecisionTreeClassifier(max_depth=p["depth"]), n_estimators=200,
                                              learning_rate=0.5, random_state=0),
                 [{"depth": 3}, {"depth": 8}]),
    "SVM (RBF)": (lambda p: scaled(SVC(kernel="rbf", gamma="scale", decision_function_shape="ovr", **p)),
                  [{"C": 1.0}, {"C": 10.0}, {"C": 100.0}]),
    "Gradient Boosting": (lambda p: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1,
                                                                   early_stopping=False, random_state=0),
                          [{}]),
}


def scores(model, X):
    """클래스별 점수 (행 합 = 1). SVM은 decision_function에 softmax."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    d = model.decision_function(X)
    d = d - d.max(1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(1, keepdims=True)


def fit_eval(name, scenario, X, y, fold, k):
    path = os.path.join(CKPT, f"{name.replace(' ', '_')}_{scenario}_fold{k}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z["S"], json.loads(str(z["info"]))
    make, grid = MODELS[name]
    test, val = fold == k, fold == (k + 1) % 5
    train_all = ~test
    train = train_all & ~val
    t0 = time.time()
    if len(grid) > 1:
        tr_idx = np.flatnonzero(train)
        if name == "SVM (RBF)" and len(tr_idx) > SVM_TUNE_N:
            tr_idx = np.random.default_rng(0).choice(tr_idx, SVM_TUNE_N, replace=False)
        val_score = {}
        for i, p in enumerate(grid):
            m = make(p).fit(X[tr_idx], y[tr_idx])
            pred = m.predict(X[val])
            val_score[i] = accuracy_score(y[val], pred) if scenario == "closed" \
                else macro_f1(y[val], pred, np.unique(y))
        best = grid[max(val_score, key=val_score.get)]
    else:
        val_score, best = {}, grid[0]
    m = make(best).fit(X[train_all], y[train_all])
    S = scores(m, X[test])
    info = {"params": best, "val": {str(grid[i]): v for i, v in val_score.items()},
            "classes": [int(c) for c in m.classes_], "sec": time.time() - t0}
    os.makedirs(CKPT, exist_ok=True)
    np.savez(path, S=S, info=json.dumps(info))
    return S, info


def run_model(name, X, site, fold):
    mon = site != data.UNMON_LABEL
    out = {}
    for scenario in ("closed", "open"):
        Xs, ys, fs = (X[mon], site[mon], fold[mon]) if scenario == "closed" else (X, site, fold)
        classes = np.unique(ys)
        rows, picks, secs = [], [], 0.0
        for k in range(5):
            S, info = fit_eval(name, scenario, Xs, ys, fs, k)
            te = fs == k
            pred = classes[S.argmax(1)]
            if scenario == "closed":
                rows.append({"acc": accuracy_score(ys[te], pred),
                             "macro_f1": macro_f1(ys[te], pred, classes)})
            else:
                rows.append(evaluate.open_metrics(ys[te], pred, S, classes))
            picks.append(info["params"])
            secs += info["sec"]
            print(f"    {name:20s} {scenario:6s} fold {k}: {info['params']}  ({info['sec']:.0f}s)", flush=True)
        out[scenario] = {m: {"mean": float(np.mean([r[m] for r in rows])),
                             "std": float(np.std([r[m] for r in rows]))} for m in rows[0]}
        out[scenario]["picks"] = picks
        out[scenario]["sec_total"] = secs
    return out


def main():
    X, names, site, url = load_features()
    cols = np.array([features.group_of(n) not in features.DROP_GROUPS for n in names])
    X = X[:, cols]
    fold = data.make_folds(site, url)
    todo = sys.argv[1:] or list(MODELS)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print(f"feature {X.shape[1]}개, 모델 {todo}\n")
    for name in todo:
        t0 = time.time()
        res[name] = run_model(name, X, site, fold)
        c, o = res[name]["closed"], res[name]["open"]
        print(f"  ▶ {name}: closed acc={c['acc']['mean']:.4f}±{c['acc']['std']:.4f} | open "
              f"P={o['precision']['mean']:.4f} R={o['recall']['mean']:.4f} F1={o['f1']['mean']:.4f} "
              f"AUC={o['roc_auc']['mean']:.4f} FPR={o['fpr']['mean']:.4f}  ({time.time() - t0:.0f}s)\n",
              flush=True)
        with open(OUT, "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
