"""팀 기준 통일안(2026-11-24) 형식의 결과표.

- 평가: nested CV (run_final.py)의 outer-fold test 예측 사용
- F1 / Precision: macro (closed = 95개 클래스, open = 96개 클래스: monitored 95 + unmonitored 1)
- TPR: monitored trace를 정확한 사이트로 맞힌 비율 / FPR: unmonitored를 monitored로 판정한 비율
- 판정: argmax (기본 판정)
- 표준편차: 표본 표준편차 (ddof=1), 5개 fold 기준
"""
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score

UNMON = -1
RUNS = [  # (모델, feature, CUT, oof 파일)
    ("Random Forest", "v4 (306개)", 14, "results/oof_proba_rf.npz"),
    ("Random Forest", "v4 (306개)", 10, "results/oof_proba_rf_cut10.npz"),
]


def ms(v):
    v = np.asarray(v) * 100
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


def row(model, feat, cut, path):
    z = np.load(path)
    site, fold = z["site"], z["fold"]
    mon = site != UNMON
    yc, fc = site[mon], fold[mon]
    cc = np.unique(yc)
    pc = cc[z["closed"].argmax(1)]
    co = z["open_classes"]
    po = co[z["open"].argmax(1)]
    m = {k: [] for k in ("cacc", "cf1", "cprec", "oacc", "of1", "prec", "tpr", "fpr")}
    for k in np.unique(fold):
        c, o = fc == k, fold == k
        m["cacc"].append(accuracy_score(yc[c], pc[c]))
        m["cf1"].append(f1_score(yc[c], pc[c], labels=cc, average="macro", zero_division=0))
        m["cprec"].append(precision_score(yc[c], pc[c], labels=cc, average="macro", zero_division=0))
        y, p = site[o], po[o]
        m["oacc"].append(accuracy_score(y, p))
        m["of1"].append(f1_score(y, p, labels=co, average="macro", zero_division=0))
        m["prec"].append(precision_score(y, p, labels=co, average="macro", zero_division=0))
        ym = y != UNMON
        m["tpr"].append(np.mean(p[ym] == y[ym]))
        m["fpr"].append(np.mean(p[~ym] != UNMON))
    return [model, feat, ms(m["cacc"]), ms(m["cf1"]), ms(m["cprec"]), str(cut), ms(m["oacc"]), ms(m["of1"]),
            ms(m["prec"]), ms(m["tpr"]), ms(m["fpr"])]


def main():
    head = ["모델", "Feature", "Closed Acc", "Closed Macro-F1", "Closed Precision", "Open CUT", "Open Acc", "Open F1",
            "Precision", "TPR", "FPR"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in RUNS:
        if os.path.exists(r[3]):
            lines.append("| " + " | ".join(row(*r)) + " |")
        else:
            print(f"(아직 없음: {r[3]})", file=sys.stderr)
    table = "\n".join(lines)
    print(table)
    with open("results/table_unified.md", "w") as f:
        f.write(table + "\n\n단위: %, 평균 ± 표본 표준편차(ddof=1), URL 단위 nested 5-fold\n")


if __name__ == "__main__":
    main()
