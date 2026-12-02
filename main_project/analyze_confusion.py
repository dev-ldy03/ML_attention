"""[Analysis] Confused site pairs and per-URL accuracy of the final RF.
Requires results/oof_proba_rf.npz from run_final.py.

헷갈리는 사이트 쌍 분석 (closed-world, nested CV의 out-of-fold 예측 사용).

A. 대칭 혼동 쌍 순위: (a→b) + (b→a)
B. 혼동이 특정 URL(서브페이지)에 몰려 있는지
C. 두 사이트만 놓고 이진 분류하면 구분되는지 (정보 부재 vs 모델이 못 씀)
D. 두 사이트를 가장 잘 가르는 feature (현재 사용 중 / 제외된 것 포함)
"""
import json
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import data
import features
from run_baseline import load_features

N_PAIRS = 8


def main():
    X, names, site, url = load_features()
    names = np.array(names)
    used = np.array([features.group_of(n) not in features.DROP_GROUPS for n in names])
    z = np.load("results/oof_proba_rf.npz")
    mon = site != data.UNMON_LABEL
    y, u, Xm = site[mon], url[mon], X[mon]
    fold = z["fold"][mon]
    pred = np.unique(y)[z["closed"].argmax(1)]

    # A. 대칭 혼동 쌍
    c = Counter()
    for t, p in zip(y, pred):
        if t != p:
            c[tuple(sorted((t, p)))] += 1
    pairs = c.most_common(N_PAIRS)
    print(f"전체 오분류 {int((y != pred).sum())}개 / {len(y)}")
    print(f"상위 {N_PAIRS}쌍이 차지하는 오분류 비율: {sum(v for _, v in pairs) / (y != pred).sum():.1%}\n")

    # 사이트별 정확도, 사이트 내 URL별 정확도 편차
    site_acc = {s: float((pred[y == s] == s).mean()) for s in np.unique(y)}

    out = []
    for (a, b), cnt in pairs:
        ab = (y == a) | (y == b)
        info = {"pair": [int(a), int(b)], "confusions": cnt,
                "a_to_b": int(((y == a) & (pred == b)).sum()), "b_to_a": int(((y == b) & (pred == a)).sum()),
                "acc_a": site_acc[a], "acc_b": site_acc[b]}

        # B. URL별: 이 쌍으로 넘어간 오분류가 어떤 URL에서 나왔나
        url_err = {}
        for s, o in ((a, b), (b, a)):
            for uu in np.unique(u[y == s]):
                m = u == uu
                url_err[int(uu)] = int((pred[m] == o).sum())
        top_urls = sorted(url_err.items(), key=lambda kv: -kv[1])[:3]
        info["top_urls"] = top_urls
        info["share_top2_urls"] = sum(v for _, v in top_urls[:2]) / cnt

        # C. 두 사이트만 이진 분류 (URL 단위 fold 그대로)
        accs = []
        for k in np.unique(fold[ab]):
            tr, te = ab & (fold != k), ab & (fold == k)
            m = RandomForestClassifier(n_estimators=200, max_features=0.1, n_jobs=-1, random_state=0)
            m.fit(Xm[tr][:, used], y[tr])
            accs.append((m.predict(Xm[te][:, used]) == y[te]).mean())
        info["pair_binary_acc"] = float(np.mean(accs))

        # D. 효과 크기(Cohen's d): 두 사이트 평균 차 / 합동 표준편차
        xa, xb = Xm[y == a], Xm[y == b]
        sd = np.sqrt((xa.var(0) + xb.var(0)) / 2) + 1e-9
        d = np.abs(xa.mean(0) - xb.mean(0)) / sd
        order = np.argsort(-d)[:6]
        info["top_features"] = [(str(names[i]), round(float(d[i]), 2), bool(used[i])) for i in order]

        # 원시 trace 요약 비교
        tr_len = {s: Xm[y == s][:, list(names).index("basic_n")] for s in (a, b)}
        dur = {s: Xm[y == s][:, list(names).index("time_duration")] for s in (a, b)}
        info["len_median"] = [float(np.median(tr_len[a])), float(np.median(tr_len[b]))]
        info["dur_median"] = [float(np.median(dur[a])), float(np.median(dur[b]))]
        out.append(info)

        print(f"■ {a} ↔ {b}: 혼동 {cnt}회 ({a}→{b} {info['a_to_b']}, {b}→{a} {info['b_to_a']}) | "
              f"사이트 정확도 {info['acc_a']:.2f} / {info['acc_b']:.2f}")
        print(f"   길이 중앙값 {info['len_median'][0]:.0f} vs {info['len_median'][1]:.0f} | "
              f"시간 중앙값 {info['dur_median'][0]:.1f}s vs {info['dur_median'][1]:.1f}s")
        print(f"   혼동 상위 URL {top_urls} → 상위 2개 URL 비중 {info['share_top2_urls']:.0%}")
        print(f"   두 사이트만 이진 분류 정확도: {info['pair_binary_acc']:.3f}")
        print(f"   가르는 feature (Cohen's d, 사용중?): {info['top_features']}\n")

    # 사이트 내부 이질성: 사이트별 URL 정확도의 표준편차
    het = []
    for s in np.unique(y):
        accs = [float((pred[u == uu] == s).mean()) for uu in np.unique(u[y == s])]
        het.append((int(s), site_acc[s], float(np.std(accs)), float(np.min(accs))))
    het.sort(key=lambda r: r[1])
    print("정확도 하위 사이트: (site, 정확도, URL별 정확도 표준편차, 최저 URL 정확도)")
    for r in het[:8]:
        print(f"   {r[0]:3d}  acc={r[1]:.2f}  url_std={r[2]:.2f}  url_min={r[3]:.2f}")
    url_accs = np.array([float((pred[u == uu] == y[u == uu][0]).mean()) for uu in np.unique(u)])
    print(f"\nURL 950개 정확도 분포: 0% {np.mean(url_accs == 0):.1%}, <30% {np.mean(url_accs < .3):.1%}, "
          f"≥90% {np.mean(url_accs >= .9):.1%}")

    top_share = sum(v for _, v in pairs) / (y != pred).sum()
    with open("results/confusion_analysis.json", "w") as f:
        json.dump({"top_pairs_error_share": float(top_share),
                   "url_acc": {"zero": float(np.mean(url_accs == 0)), "n_zero": int(np.sum(url_accs == 0)),
                               "below30": float(np.mean(url_accs < .3)), "above90": float(np.mean(url_accs >= .9))},
                   "pairs": out, "low_sites": het[:15]}, f, indent=2)


if __name__ == "__main__":
    main()
