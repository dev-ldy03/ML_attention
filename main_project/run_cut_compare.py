"""앞 14개 패킷 처리 방식 비교 (교수님 공지 대응).

A. CUT14 (현재 v4)      : raw index 0~13 제거
B. CUT1 (자르지 않음)    : 맨 앞 0.0만 제거하고 나머지는 모두 사용 (앞 14개의 방향+시간 포함)
C. CUT14 + 앞 14개 시간 : A에 앞 14개 구간의 시간 정보만 추가 (방향 패턴은 제외)

같은 Random Forest, 같은 URL 단위 5-fold로 closed / open / 편향 검사를 비교한다.
탐색 단계이므로 non-nested (채택 시 run_final.py로 다시 검증).
"""
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import data
import evaluate
import features
from run_baseline import load_features

OUT = "results/cut_compare.json"


def head_timing(trace):
    """raw index 1~14 구간(맨 앞 0.0 제외)의 시간 정보만: 패킷 간격 13개(ms 로그) + 14번째까지 걸린 시간."""
    t = np.abs(trace[1:15]).astype(np.float64)
    t = t - t[0]
    gaps = np.zeros(13)
    g = np.diff(t)
    gaps[:len(g)] = np.log1p(g * 1000)
    return np.concatenate([gaps, [t[-1] if len(t) else 0.0]])


def extract_cut1(traces):
    cache = os.path.join(data.CACHE_DIR, f"features_cut1_{features.FEATURE_VERSION}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["X"], list(z["names"])
    X, names = features.extract_all(traces, lambda tr: data.preprocess(tr, cut=1))
    np.savez(cache, X=X, names=np.array(names))
    return X, names


def select(X, names):
    cols = np.array([features.group_of(n) not in features.DROP_GROUPS for n in names])
    return X[:, cols]


def binary_auc(X, is_mon, fold):
    aucs = []
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        m = RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=-1, random_state=0)
        m.fit(X[tr], is_mon[tr])
        aucs.append(roc_auc_score(is_mon[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def main():
    X4, n4, site, url = load_features()
    traces, _, _ = data.load_traces()
    t0 = time.time()
    X1, n1 = extract_cut1(traces)
    H = np.array([head_timing(tr) for tr in traces], dtype=np.float32)
    del traces
    print(f"feature 준비 {time.time() - t0:.0f}s", flush=True)

    fold = data.make_folds(site, url)
    mon = site != data.UNMON_LABEL
    variants = {
        "A. CUT14 (현재 v4)": select(X4, n4),
        "B. CUT1 (자르지 않음)": select(X1, n1),
        "C. CUT14 + 앞14 시간": np.hstack([select(X4, n4), H]),
    }
    rf_c = lambda: RandomForestClassifier(n_estimators=200, max_features=0.1, n_jobs=-1, random_state=0)
    rf_o = lambda: RandomForestClassifier(n_estimators=200, max_features=0.2, n_jobs=-1, random_state=0)

    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print("\n[편향 검사] 추가된 정보만으로 mon/unmon 이진 분류 AUC (공지 패턴 0.9999, 통계 feature 0.960)")
    if "bias_head_timing" not in res:
        res["bias_head_timing"] = binary_auc(H, mon.astype(int), fold)
    print(f"  앞 14개 시간 정보만: AUC={res['bias_head_timing']:.4f}", flush=True)

    base = None
    for tag, X in variants.items():
        if tag not in res:
            t0 = time.time()
            c = evaluate.cv_closed(rf_c, X[mon], site[mon], fold[mon])
            o = evaluate.cv_open(rf_o, X, site, fold)
            res[tag] = {"closed": c["acc_mean"], "closed_folds": c["acc_folds"],
                        **{k: o[k + "_mean"] for k in ("precision", "recall", "f1", "roc_auc", "tpr", "fpr")},
                        "binary_auc_full": binary_auc(X, mon.astype(int), fold), "sec": time.time() - t0}
            json.dump(res, open(OUT, "w"), indent=2, ensure_ascii=False)
        r = res[tag]
        diff = "" if base is None else \
            f"  fold별 closed 차이 {np.round((np.array(r['closed_folds']) - np.array(base)) * 100, 1)}%p"
        base = base or r["closed_folds"]
        print(f"\n  {tag}\n    closed={r['closed']:.4f}{diff}\n"
              f"    open P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} AUC={r['roc_auc']:.4f} "
              f"TPR={r['tpr']:.4f} FPR={r['fpr']:.4f}\n"
              f"    전체 feature로 mon/unmon 이진 AUC={r['binary_auc_full']:.4f}", flush=True)


if __name__ == "__main__":
    main()
