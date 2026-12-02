"""데이터 로드 · 전처리 · fold 분할.

원본 pkl(파이썬 리스트)은 메모리를 많이 써서, 최초 1회만 읽어 float32 numpy 캐시로 저장한다.
"""
import os
import pickle

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "datasets")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
TRACE_CACHE = os.path.join(CACHE_DIR, "traces.npz")

N_SITES = 95
URL_PER_SITE = 10
N_MON_URLS = N_SITES * URL_PER_SITE  # 950
# 강사 공지: 원본 index 0~13 (14개) 방향 패턴이 monitored 전체에서 동일 → 기본은 14개 제거.
# 팀 기준 통일(2026-11-24): CUT 10 / 14 두 가지로 보고 → 환경변수 WF_CUT 으로 변경 가능.
CUT = int(os.environ.get("WF_CUT", 14))
UNMON_LABEL = -1


def build_cache(unmon_file="unmon_standard10.pkl"):
    """pkl → (flat 배열, 각 trace 길이, site 라벨, url id) 저장."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    seqs, site, url = [], [], []

    with open(os.path.join(DATA_DIR, "mon_standard.pkl"), "rb") as f:
        mon = pickle.load(f)
    for i in range(N_MON_URLS):
        for s in mon[i]:
            seqs.append(np.asarray(s, dtype=np.float32))
            site.append(i // URL_PER_SITE)
            url.append(i)
        mon[i] = None
    del mon

    with open(os.path.join(DATA_DIR, unmon_file), "rb") as f:
        un = pickle.load(f)
    for j in range(len(un)):
        seqs.append(np.asarray(un[j], dtype=np.float32))
        site.append(UNMON_LABEL)
        url.append(N_MON_URLS + j)  # unmon은 trace마다 서로 다른 사이트
        un[j] = None
    del un

    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    np.savez(TRACE_CACHE, flat=np.concatenate(seqs), lengths=lengths,
             site=np.array(site, dtype=np.int64), url=np.array(url, dtype=np.int64))


def load_traces():
    """returns: list[np.ndarray] (원본 부호 포함 timestamp), site, url"""
    if not os.path.exists(TRACE_CACHE):
        build_cache()
    z = np.load(TRACE_CACHE)
    traces = np.split(z["flat"], np.cumsum(z["lengths"])[:-1])
    return traces, z["site"], z["url"]


def preprocess(trace, cut=CUT):
    """원본 index 0~cut-1 제거 후 (시간, 방향) 반환.

    시간: 절댓값, 잘린 지점을 0초로 재기준.
    방향: +1 = outgoing(양수), -1 = incoming(음수).
    """
    x = trace[cut:]
    t = np.abs(x).astype(np.float64)
    if len(t):
        t = t - t[0]
    d = np.where(x > 0, 1, -1).astype(np.int8)
    return t, d


def make_folds(site, url, n_folds=5, seed=42):
    """URL 단위 fold.

    monitored: 사이트마다 URL 10개를 섞어서 fold당 2개씩 배정 → 같은 URL의 반복 방문은 같은 fold.
    unmonitored: trace 단위로 균등 배정.
    """
    rng = np.random.default_rng(seed)
    url_fold = {}
    for s in range(N_SITES):
        urls = rng.permutation(np.arange(s * URL_PER_SITE, (s + 1) * URL_PER_SITE))
        for k, u in enumerate(urls):
            url_fold[u] = k % n_folds
    fold = np.empty(len(site), dtype=np.int64)
    mon = site != UNMON_LABEL
    fold[mon] = [url_fold[u] for u in url[mon]]
    n_un = int((~mon).sum())
    fold[~mon] = rng.permutation(np.arange(n_un) % n_folds)
    return fold
