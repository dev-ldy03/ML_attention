"""trace → 고정 길이 feature 벡터.

규칙: "N번째 패킷의 방향"처럼 특정 위치를 직접 가리키는 feature는 쓰지 않는다.
모든 feature는 CUT 이후 trace 전체(또는 상대적 구간)를 요약한 통계다.
그룹 이름을 붙여두면 그룹별 성능 비교(ablation)를 쉽게 할 수 있다.
"""
import numpy as np

CUMUL_POINTS = 100
CHUNK = 20          # k-FP: 20패킷 단위 구간
SERIES_POINTS = 30  # 가변 길이 시계열을 상대 위치 기준 고정 길이로 리샘플
BURST_BINS = [1, 2, 3, 6, 11, 21, 51, np.inf]
EARLY_N = 100        # CUT 이후 첫 100개 패킷 방향
EARLY_BURSTS = 20    # CUT 이후 첫 20개 burst 길이
EARLY_T_AT = (10, 20, 30, 50, 75, 100, 150, 200, 300, 500)
EARLY_IAT_N = 50     # CUT 이후 첫 50개 패킷 간격
FEATURE_VERSION = "v4"  # feature 정의를 바꾸면 올려서 캐시를 새로 만든다

# ablation(run_tune.py) 결과 제거한 그룹: 빼면 closed-world 성능이 올랐음
DROP_GROUPS = ("basic", "cumul", "ppsseq")


def _stats(a, prefix):
    """빈 배열에도 안전한 요약 통계 6개."""
    if len(a) == 0:
        v = [0.0] * 6
    else:
        v = [a.mean(), a.std(), a.max(), a.min(), np.median(a), np.percentile(a, 90)]
    return {f"{prefix}_{k}": x for k, x in zip(["mean", "std", "max", "min", "med", "p90"], v)}


def _resample(a, n):
    """길이가 제각각인 1D 배열을 상대 위치 기준 n개 점으로 보간."""
    if len(a) == 0:
        return np.zeros(n)
    if len(a) == 1:
        return np.full(n, float(a[0]))
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)


def _runs(d):
    """연속된 같은 방향 묶음(burst)의 방향과 길이."""
    if len(d) == 0:
        return np.array([], dtype=np.int8), np.array([], dtype=np.int64)
    change = np.flatnonzero(np.diff(d)) + 1
    starts = np.concatenate([[0], change])
    lens = np.diff(np.concatenate([starts, [len(d)]]))
    return d[starts], lens


def extract(t, d):
    """(시간, 방향) → {feature 이름: 값}. 이름 앞부분이 그룹명."""
    f = {}
    n = len(d)
    out, inc = d == 1, d == -1
    n_out, n_in = int(out.sum()), int(inc.sum())
    dur = float(t[-1]) if n else 0.0

    # --- basic: 패킷 개수 ---
    f["basic_n"] = n
    f["basic_n_out"] = n_out
    f["basic_n_in"] = n_in
    f["basic_frac_out"] = n_out / n if n else 0.0
    f["basic_log_n"] = np.log1p(n)

    # --- time: 소요 시간 · 패킷 간격 ---
    f["time_duration"] = dur
    f["time_pps"] = n / dur if dur > 0 else 0.0
    iat = np.diff(t)
    f.update(_stats(iat, "time_iat"))
    f.update(_stats(np.diff(t[out]), "time_iat_out"))
    f.update(_stats(np.diff(t[inc]), "time_iat_in"))
    for name, mask in (("out", out), ("in", inc)):
        tt = t[mask]
        for q in (25, 50, 75, 100):  # 해당 방향 패킷의 q%가 도착한 시점
            f[f"time_{name}_q{q}"] = np.percentile(tt, q) if len(tt) else 0.0

    # --- burst: 같은 방향 연속 묶음 ---
    rd, rl = _runs(d)
    f["burst_count"] = len(rl)
    for name, sign in (("out", 1), ("in", -1)):
        bl = rl[rd == sign].astype(np.float64)
        f.update(_stats(bl, f"burst_{name}"))
        hist, _ = np.histogram(bl, bins=BURST_BINS)
        for i, h in enumerate(hist):
            f[f"burst_{name}_hist{i}"] = h / max(len(bl), 1)
    in_b = rl[rd == -1].astype(np.float64)
    for i, v in enumerate(_resample(in_b, SERIES_POINTS)):
        f[f"burstseq_in_{i}"] = v

    # --- conc: 20패킷 구간별 outgoing 수 (k-FP concentration) ---
    nchunk = int(np.ceil(n / CHUNK)) if n else 0
    conc = np.array([out[i * CHUNK:(i + 1) * CHUNK].sum() for i in range(nchunk)], dtype=np.float64)
    f.update(_stats(conc, "conc"))
    for i, v in enumerate(_resample(conc, SERIES_POINTS)):
        f[f"concseq_{i}"] = v

    # --- pps: 1초 구간별 패킷 수 ---
    if n and dur > 0:
        pps = np.bincount(t.astype(np.int64)).astype(np.float64)
    else:
        pps = np.array([float(n)])
    f.update(_stats(pps, "pps"))
    for i, v in enumerate(_resample(pps, SERIES_POINTS)):
        f[f"ppsseq_{i}"] = v

    # --- early: CUT 직후 초반부를 압축 없이 (페이지 로딩 초반의 요청·응답 순서) ---
    # CUT(index 0~13) 이후 구간이므로 공지의 우연한 패턴은 포함되지 않음.
    ed = np.zeros(EARLY_N)
    ed[:min(n, EARLY_N)] = d[:EARLY_N]
    for i, v in enumerate(ed):
        f[f"early_dir_{i}"] = v
    eb = np.zeros(EARLY_BURSTS)
    signed = (rd * rl)[:EARLY_BURSTS]  # +길이 = outgoing burst, -길이 = incoming burst
    eb[:len(signed)] = signed
    for i, v in enumerate(eb):
        f[f"early_burst_{i}"] = v
    for k in EARLY_T_AT:  # k번째 패킷까지 걸린 시간
        f[f"early_t_{k}"] = t[k - 1] if n >= k else (dur if n else 0.0)

    # --- earlyiat: CUT 직후 패킷 사이 시간 간격 49개 (로딩 초반의 시간 리듬, ms 로그) ---
    # 같은 사이트의 서브페이지끼리 공유되는 패턴 → 처음 보는 서브페이지 일반화에 도움 (탐색 실험 +1.1%p, 5/5 fold)
    # 첫 간격(CUT 경계, raw idx 14→15)은 제외: 공지된 패턴 구간과 맞닿아 있고
    # mon/unmon 구분력(AUC 0.80)이 유독 높아 수집 편향일 위험이 있음.
    iat0 = np.zeros(EARLY_IAT_N - 1)
    x = np.diff(t[1:EARLY_IAT_N + 1])
    iat0[:len(x)] = np.log1p(x * 1000)
    for i, v in enumerate(iat0):
        f[f"earlyiat_{i}"] = v

    # --- cumul: 방향 누적합 곡선 (CUMUL) ---
    cs = np.cumsum(d, dtype=np.float64)
    f["cumul_final"] = cs[-1] if n else 0.0
    f["cumul_min"] = cs.min() if n else 0.0
    f["cumul_max"] = cs.max() if n else 0.0
    for i, v in enumerate(_resample(cs, CUMUL_POINTS)):
        f[f"cumul_{i}"] = v

    return f


def group_of(name):
    return name.split("_")[0]


def extract_all(traces, preprocess):
    rows = [extract(*preprocess(tr)) for tr in traces]
    names = list(rows[0].keys())
    X = np.array([[r[k] for k in names] for r in rows], dtype=np.float32)
    return X, names
