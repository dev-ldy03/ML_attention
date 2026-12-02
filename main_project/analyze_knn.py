"""[Analysis] Requires results/oof_proba_rf.npz from run_final.py.

k-NN이 트리 모델이 0%인 서브페이지(URL)를 맞힐 수 있는지 확인 (closed-world, URL 단위 5-fold)."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

import data
import features
from run_baseline import load_features


def main():
    X, names, site, url = load_features()
    names = np.array(names)
    grp = np.array([features.group_of(n) for n in names])
    cols = ~np.isin(grp, features.DROP_GROUPS)
    mon = site != data.UNMON_LABEL
    y, u, Xm = site[mon], url[mon], X[mon][:, cols]
    fold = data.make_folds(site, url)[mon]

    z = np.load("results/oof_proba_rf.npz")  # 최종 RF nested 예측
    pred_t = np.unique(y)[z["closed"].argmax(1)]
    uacc = {x: (pred_t[u == x] == y[u == x][0]).mean() for x in np.unique(u)}
    fail = np.isin(u, [x for x in uacc if uacc[x] == 0])
    print(f"대상: 트리 모델이 0%인 URL {len(set(u[fail]))}개 ({fail.sum()} trace)\n")

    for tag, n_pca in (("표준화", None),):  # PCA 변형은 이 환경에서 segfault가 나서 제외
        P1 = np.zeros(len(y), int)
        P5 = np.zeros(len(y), int)
        rank = np.zeros(len(y))
        for k in range(5):
            tr, te = fold != k, fold == k
            sc = StandardScaler().fit(Xm[tr])
            A, B = sc.transform(Xm[tr]), sc.transform(Xm[te])
            if n_pca:
                p = PCA(n_pca, random_state=0).fit(A)
                A, B = p.transform(A), p.transform(B)
            P1[te] = KNeighborsClassifier(1, n_jobs=2).fit(A, y[tr]).predict(B)
            P5[te] = KNeighborsClassifier(5, n_jobs=2).fit(A, y[tr]).predict(B)
            # 같은 사이트 trace가 이웃 중 처음 나오는 순위
            _, idx = NearestNeighbors(n_neighbors=200, n_jobs=2).fit(A).kneighbors(B)
            hit = y[tr][idx] == y[te][:, None]
            rank[te] = np.where(hit.any(1), hit.argmax(1) + 1, 201)

        t_ok, k_ok = pred_t == y, P1 == y
        print(f"[{tag}]")
        print(f"  전체 closed acc: 1-NN {(P1 == y).mean():.4f}, 5-NN {(P5 == y).mean():.4f}"
              f"  (RF: {(pred_t == y).mean():.4f})")
        print(f"  0% URL에서 정확도: 1-NN {(P1[fail] == y[fail]).mean():.3f}, 5-NN {(P5[fail] == y[fail]).mean():.3f}")
        print(f"  같은 사이트 trace가 처음 나오는 이웃 순위(중앙값): 0% URL {np.median(rank[fail]):.0f}위"
              f" vs 나머지 {np.median(rank[~fail]):.0f}위 | 200위 안에 없음: {np.mean(rank[fail] > 200):.0%}")
        print(f"  트리만 맞힘 {np.mean(t_ok & ~k_ok):.3f}, 1-NN만 맞힘 {np.mean(~t_ok & k_ok):.3f},"
              f" 둘 다 틀림 {np.mean(~t_ok & ~k_ok):.3f}\n", flush=True)


if __name__ == "__main__":
    main()
