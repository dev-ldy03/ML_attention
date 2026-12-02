"""[Bias check] The first 14 packets (raw indices 0-13) and the packet gap right after the cut.

1. Direction pattern of the first 14 packets: share of monitored / unmonitored traces with the
   most common monitored pattern, and the best single-position rule ("packet i is outgoing").
2. Timing of the first 14 packets: time from raw index 1 to 14 (median, mon vs unmon).
3. First inter-arrival gap after CUT 14 (raw index 14 -> 15): mon/unmon AUC of this single value.
4. mon/unmon binary ROC-AUC (RF, URL-level 5-fold) of the early gaps with vs without that first gap
   (50 gaps vs the 49 used in features.py).

Usage: python3 -u analyze_bias.py   -> results/bias_check.json
"""
import json
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import data


def sym_auc(y, s):
    a = roc_auc_score(y, s)
    return float(max(a, 1 - a))


def main():
    traces, site, url = data.load_traces()
    mon = site != data.UNMON_LABEL
    res = {}

    # 1. direction pattern of raw indices 0-13
    D = np.array([np.where(tr[:14] > 0, 1, -1) for tr in traces])
    pat = Counter(map(bytes, D[mon].astype(np.int8)))
    top = np.frombuffer(pat.most_common(1)[0][0], dtype=np.int8)
    same = (D == top).all(1)
    res["head_pattern_share_mon"] = float(same[mon].mean())
    res["head_pattern_count_unmon"] = int(same[~mon].sum())
    rule = {i: float(np.mean((D[:, i] == top[i]) == mon)) for i in range(14)}
    best = max(rule, key=rule.get)
    res["best_position_rule"] = {"index": best, "accuracy": rule[best]}
    print(f"[1] same first-14 direction pattern: monitored {same[mon].mean()*100:.2f}%, "
          f"unmonitored {same[~mon].sum()} of {(~mon).sum()}")
    print(f"    rule 'packet at index {best} has the monitored direction' -> mon/unmon accuracy {rule[best]*100:.2f}%")

    # 2. timing of the first 14 packets
    head_t = np.array([abs(tr[14]) - abs(tr[1]) for tr in traces])
    res["head_time_median_mon"] = float(np.median(head_t[mon]))
    res["head_time_median_unmon"] = float(np.median(head_t[~mon]))
    res["head_time_auc"] = sym_auc(mon, head_t)
    print(f"[2] time from index 1 to 14: median monitored {res['head_time_median_mon']:.2f}s, "
          f"unmonitored {res['head_time_median_unmon']:.2f}s (single-value AUC {res['head_time_auc']:.3f})")

    # 3. first gap after CUT 14
    G = np.zeros((len(traces), 50))
    for i, tr in enumerate(traces):
        t, _ = data.preprocess(tr, cut=14)
        g = np.diff(t[:51])
        G[i, :len(g)] = np.log1p(g * 1000)
    res["first_gap_auc"] = sym_auc(mon, G[:, 0])
    other = [sym_auc(mon, G[:, j]) for j in range(1, 50)]
    res["other_gaps_auc_median"] = float(np.median(other))
    print(f"[3] first gap after the cut: AUC {res['first_gap_auc']:.3f} "
          f"(other 49 gaps: median {np.median(other):.3f}, max {max(other):.3f})")

    # 4. binary AUC with / without the first gap
    fold = data.make_folds(site, url)
    for tag, cols in (("gaps_50", slice(0, 50)), ("gaps_49_used", slice(1, 50))):
        aucs = []
        for k in range(5):
            tr, te = fold != k, fold == k
            m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0).fit(G[tr, cols], mon[tr])
            aucs.append(roc_auc_score(mon[te], m.predict_proba(G[te, cols])[:, 1]))
        res[f"binary_auc_{tag}"] = float(np.mean(aucs))
        print(f"[4] mon/unmon binary AUC with {tag}: {np.mean(aucs):.3f}", flush=True)

    with open("results/bias_check.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
