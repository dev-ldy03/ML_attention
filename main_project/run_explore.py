"""[Exploration, ExtraTrees] Requires results/tune.json from run_tune.py.

탐색 실험: '처음 보는 서브페이지' 일반화를 돕는 아이디어 빠른 비교 (closed-world).

아이디어
  1) early 구간 확장: 방향 100→300개, burst 20→60개  (사이트 공통 리소스 로딩 구간을 더 길게)
  2) early 시간 간격: CUT 직후 첫 50개 패킷 간격 (같은 서버/CDN → 응답 지연 패턴 공유)
  3) 트리 정규화: min_samples_leaf (특정 URL의 세부 패턴 과적합 완화)

주의: 같은 5-fold로 비교하는 탐색 단계. 채택안은 run_final.py(nested CV)로 다시 검증한다.
"""
import json
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

import data
import evaluate
import features
from run_baseline import load_features

EXTRA_DIR, EXTRA_BURST, IAT_N = 300, 60, 50


def extra_features(t, d):
    f = {}
    ed = np.zeros(EXTRA_DIR - features.EARLY_N)
    seg = d[features.EARLY_N:EXTRA_DIR]
    ed[:len(seg)] = seg
    for i, v in enumerate(ed):
        f[f"early2_dir_{i}"] = v
    rd, rl = features._runs(d)
    signed = (rd * rl)[features.EARLY_BURSTS:EXTRA_BURST]
    eb = np.zeros(EXTRA_BURST - features.EARLY_BURSTS)
    eb[:len(signed)] = signed
    for i, v in enumerate(eb):
        f[f"early2_burst_{i}"] = v
    iat = np.zeros(IAT_N)
    x = np.diff(t[:IAT_N + 1])
    iat[:len(x)] = np.log1p(x * 1000)  # ms 단위 로그
    for i, v in enumerate(iat):
        f[f"earlyiat_{i}"] = v
    return f


def main():
    X, names, site, url = load_features()
    keep = set(json.load(open("results/tune.json"))["_kept_features"])
    cols = np.array([n in keep for n in names])
    mon = site != data.UNMON_LABEL
    fold = data.make_folds(site, url)[mon]
    y = site[mon]
    Xb = X[mon][:, cols]

    t0 = time.time()
    traces, _, _ = data.load_traces()
    rows = [extra_features(*data.preprocess(tr)) for tr, m in zip(traces, mon) if m]
    del traces
    en = list(rows[0].keys())
    E = np.array([[r[k] for k in en] for r in rows], dtype=np.float32)
    eg = np.array([n.split("_")[0] for n in en])
    print(f"추가 feature 추출 {time.time() - t0:.0f}s: {E.shape[1]}개", flush=True)

    et = lambda **kw: (lambda: ExtraTreesClassifier(n_estimators=200, max_features=0.1, n_jobs=-1,
                                                    random_state=0, **kw))
    res = {}

    def run(tag, Xs, make=et()):
        t0 = time.time()
        r = evaluate.cv_closed(make, Xs, y, fold)
        res[tag] = {"acc": r["acc_mean"], "std": r["acc_std"], "n_feat": Xs.shape[1]}
        print(f"  {tag:34s} acc={r['acc_mean']:.4f} ± {r['acc_std']:.4f}  (feat {Xs.shape[1]}, "
              f"{time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open("results/explore.json", "w"), indent=2)

    run("기준 (현재 최종)", Xb)
    run("+ early 방향 확장 (100→300)", np.hstack([Xb, E[:, eg == "early2"][:, :EXTRA_DIR - features.EARLY_N]]))
    run("+ early burst 확장 (20→60)", np.hstack([Xb, E[:, [n.startswith("early2_burst") for n in en]]]))
    run("+ early 시간 간격 50개", np.hstack([Xb, E[:, eg == "earlyiat"]]))
    run("+ 위 3개 모두", np.hstack([Xb, E]))
    for leaf in (2, 3, 5):
        run(f"기준 + min_samples_leaf={leaf}", Xb, et(min_samples_leaf=leaf))


if __name__ == "__main__":
    main()
