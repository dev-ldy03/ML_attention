"""실험 4: 최종 설정 nested CV 검증 + ROC/PR curve.

강의 'Steps for model assessment' 원칙:
  선택(모델·하이퍼파라미터·threshold)은 validation(inner CV)에서만,
  평가는 한 번도 선택에 쓰지 않은 test(outer fold)에서만.

outer 5-fold (URL 단위) 각각에 대해
  1) outer-train 안에서 inner 4-fold로 후보 모델 비교 → 최고 후보 선택
  2) (open) inner 예측으로 '기타(-1)' 판정 threshold τ 선택 (macro-F1 최대)
  3) outer-train 전체로 재학습 → outer-test 예측 저장
모든 outer-test 예측을 모아 지표와 ROC/PR curve를 만든다.

한계: feature 그룹 정리(run_tune.py)는 전체 5-fold 결과로 정했으므로 nested 밖에 있다.
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, auc, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

import data
import features
import evaluate
from run_baseline import load_features

TAUS = np.round(np.arange(0.02, 0.99, 0.02), 2)

ET = lambda mf: (lambda: ExtraTreesClassifier(n_estimators=200, max_features=mf, n_jobs=-1, random_state=0))
RF = lambda mf: (lambda: RandomForestClassifier(n_estimators=200, max_features=mf, n_jobs=-1, random_state=0))

# 후보 모델 세트: 환경변수 WF_MODELS 로 선택 (기본 rf)
#   et : ExtraTrees 위주 (수업 범위 밖 → 참고용)
#   rf : Random Forest만 (수업 'Tree Ensembles'에서 배운 모델)
MODEL_SET = os.environ.get("WF_MODELS", "rf")
if MODEL_SET == "rf":
    CANDS_CLOSED = {"RF sqrt": RF("sqrt"), "RF 0.1": RF(0.1), "RF 0.2": RF(0.2)}
    CANDS_OPEN = {"RF sqrt": RF("sqrt"), "RF 0.1": RF(0.1), "RF 0.2": RF(0.2)}
else:
    CANDS_CLOSED = {"ET sqrt": ET("sqrt"), "ET 0.1": ET(0.1), "ET 0.2": ET(0.2), "ET 0.3": ET(0.3),
                    "RF sqrt": RF("sqrt"), "RF 0.1": RF(0.1)}
    CANDS_OPEN = {"ET sqrt": ET("sqrt"), "ET 0.1": ET(0.1), "ET 0.2": ET(0.2), "RF sqrt": RF("sqrt")}
SUFFIX = "" if MODEL_SET == "et" else f"_{MODEL_SET}"  # 결과 파일 이름 구분
if data.CUT != 14:  # CUT 14가 기본. 다른 CUT은 결과·체크포인트 이름에 표시
    SUFFIX += f"_cut{data.CUT}"

OUT = "results"
FIG = os.path.join(OUT, "figures" + SUFFIX)

# 차트 색 (dataviz 기본 팔레트, light surface)
C1, C2, INK, INK2, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.family": ["AppleGothic", "Malgun Gothic", "NanumGothic", "DejaVu Sans"], "axes.unicode_minus": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})


# ---------------------------------------------------------------- 공통
def oof_proba(make, X, y, f):
    """fold 값 f로 나눈 out-of-fold 확률. 열 순서 = np.unique(y)."""
    classes = np.unique(y)
    P = np.zeros((len(y), len(classes)))
    for k in np.unique(f):
        tr, te = f != k, f == k
        m = make().fit(X[tr], y[tr])
        assert np.array_equal(m.classes_, classes)
        P[te] = m.predict_proba(X[te])
    return P, classes


def open_decide(P, classes, tau):
    """s = 1 - P(unmon) ≥ τ 이면 monitored 중 최고 확률 사이트, 아니면 -1."""
    u = np.flatnonzero(classes == data.UNMON_LABEL)[0]
    mon_cols = np.flatnonzero(classes != data.UNMON_LABEL)
    s = 1.0 - P[:, u]
    site = classes[mon_cols][P[:, mon_cols].argmax(1)]
    return np.where(s >= tau, site, data.UNMON_LABEL), s, site


def macro_f1(y, pred, classes):
    return f1_score(y, pred, labels=classes, average="macro", zero_division=0)


# ---------------------------------------------------------------- 체크포인트
# fold 하나가 끝날 때마다 저장 → 중간에 멈춰도 다음 실행에서 끝난 fold는 건너뛴다.
CKPT_DIR = os.path.join(data.CACHE_DIR, f"final_ckpt_{features.FEATURE_VERSION}{SUFFIX}")


def _ckpt_path(scenario, k):
    return os.path.join(CKPT_DIR, f"{scenario}_fold{k}.npz")


def ckpt_load(scenario, k):
    p = _ckpt_path(scenario, k)
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    return z["P"], json.loads(str(z["pick"]))


def ckpt_save(scenario, k, P, pick):
    os.makedirs(CKPT_DIR, exist_ok=True)
    np.savez(_ckpt_path(scenario, k), P=P, pick=json.dumps(pick))


# ---------------------------------------------------------------- nested CV
def nested_closed(X, y, fold):
    P_out = np.zeros((len(y), len(np.unique(y))))
    picks = []
    for k in np.unique(fold):
        t0 = time.time()
        tr, te = fold != k, fold == k
        saved = ckpt_load("closed", k)
        if saved is not None:
            P_out[te], pick = saved
            picks.append(pick)
            print(f"  [closed] fold {k}: 저장된 결과 사용 (pick={pick['pick']}, test acc={pick['test_acc']:.4f})")
            continue
        inner = {}
        for name, make in CANDS_CLOSED.items():
            P, cl = oof_proba(make, X[tr], y[tr], fold[tr])
            inner[name] = accuracy_score(y[tr], cl[P.argmax(1)])
        best = max(inner, key=inner.get)
        m = CANDS_CLOSED[best]().fit(X[tr], y[tr])
        P_out[te] = m.predict_proba(X[te])
        acc = accuracy_score(y[te], m.classes_[P_out[te].argmax(1)])
        picks.append({"fold": int(k), "pick": best, "inner": inner, "test_acc": acc})
        ckpt_save("closed", k, P_out[te], picks[-1])
        print(f"  [closed] fold {k}: pick={best:8s} inner={inner[best]:.4f}  test acc={acc:.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    return P_out, picks


def nested_open(X, y, fold):
    classes = np.unique(y)
    P_out = np.zeros((len(y), len(classes)))
    picks = []
    for k in np.unique(fold):
        t0 = time.time()
        tr, te = fold != k, fold == k
        saved = ckpt_load("open", k)
        if saved is not None:
            P_out[te], pick = saved
            picks.append(pick)
            print(f"  [open  ] fold {k}: 저장된 결과 사용 (pick={pick['pick']}, τ={pick['tau']:.2f})")
            continue
        inner, inner_P = {}, {}
        for name, make in CANDS_OPEN.items():
            P, cl = oof_proba(make, X[tr], y[tr], fold[tr])
            inner_P[name] = P
            inner[name] = macro_f1(y[tr], cl[P.argmax(1)], cl)
        best = max(inner, key=inner.get)
        f1_tau = [macro_f1(y[tr], open_decide(inner_P[best], classes, t)[0], classes) for t in TAUS]
        tau = float(TAUS[int(np.argmax(f1_tau))])
        m = CANDS_OPEN[best]().fit(X[tr], y[tr])
        P_out[te] = m.predict_proba(X[te])
        picks.append({"fold": int(k), "pick": best, "inner_f1": inner, "tau": tau,
                      "inner_f1_at_tau": float(max(f1_tau))})
        ckpt_save("open", k, P_out[te], picks[-1])
        print(f"  [open  ] fold {k}: pick={best:8s} τ={tau:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    return P_out, classes, picks


# ---------------------------------------------------------------- 지표
def summarize_open(y, P, classes, fold, picks):
    rows = {"argmax": [], "tau": []}
    for p in picks:
        te = fold == p["fold"]
        Pt = P[te]
        pred_arg = classes[Pt.argmax(1)]
        pred_tau = open_decide(Pt, classes, p["tau"])[0]
        for key, pred in (("argmax", pred_arg), ("tau", pred_tau)):
            rows[key].append(evaluate.open_metrics(y[te], pred, Pt, classes))
    out = {}
    for key, rs in rows.items():
        out[key] = {m: {"mean": float(np.mean([r[m] for r in rs])), "std": float(np.std([r[m] for r in rs]))}
                    for m in rs[0]}
    return out


def strict_curves(y, s, site):
    """threshold를 내려가며: TP = monitored를 정확한 사이트로, 분모 규칙은 WF 관례.

    precision = TP / (monitored로 판정한 수), recall(TPR) = TP / (monitored 수),
    FPR = unmon 중 monitored로 판정된 비율.
    """
    order = np.argsort(-s)
    mon = (y != data.UNMON_LABEL)[order]
    correct = (site == y)[order] & mon
    tp = np.cumsum(correct)
    fp_un = np.cumsum(~mon)
    n_pred = np.arange(1, len(s) + 1)
    return tp / n_pred, tp / mon.sum(), fp_un / (~mon).sum()


# ---------------------------------------------------------------- 그림
def _finish(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)


def plot_open(y, P, classes, taus):
    pred_tau_med = float(np.median(taus))
    _, s, site = open_decide(P, classes, 0.5)
    is_mon = (y != data.UNMON_LABEL).astype(int)

    fpr, tpr, thr = roc_curve(is_mon, s)
    prec, rec, _ = precision_recall_curve(is_mon, s)
    sp, sr, sf = strict_curves(y, s, site)
    res = {"detect_roc_auc": float(auc(fpr, tpr)), "detect_ap": float(average_precision_score(is_mon, s)),
           "strict_roc_auc_partial": float(np.trapezoid(sr, sf)), "tau_median": pred_tau_med}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ax.plot(fpr, tpr, color=C1, lw=2, label=f"감시 대상 감지 (AUC {res['detect_roc_auc']:.3f})")
    ax.plot(sf, sr, color=C2, lw=2, label="사이트까지 정확히 맞힘")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
    i = np.argmin(np.abs(thr - pred_tau_med))
    ax.plot(fpr[i], tpr[i], "o", ms=8, color=C1, mec=SURF, mew=2)
    ax.annotate(f"τ={pred_tau_med:.2f}", (fpr[i], tpr[i]), xytext=(10, -14), textcoords="offset points",
                color=INK2, fontsize=9)
    _finish(ax, "False Positive Rate (unmon → monitored 오판)", "True Positive Rate (Recall)",
            "ROC curve — open-world")
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    ax = axes[1]
    ax.plot(rec, prec, color=C1, lw=2, label=f"감시 대상 감지 (AP {res['detect_ap']:.3f})")
    ax.plot(sr, sp, color=C2, lw=2, label="사이트까지 정확히 맞힘")
    base = is_mon.mean()
    ax.axhline(base, ls="--", lw=1, color=INK2)
    ax.text(0.98, base + 0.015, f"무작위 기준 {base:.2f}", color=INK2, fontsize=9, ha="right")
    j = np.argmin(np.abs(np.sort(s)[::-1] - pred_tau_med))
    ax.plot(sr[j], sp[j], "o", ms=8, color=C2, mec=SURF, mew=2)
    ax.annotate(f"τ={pred_tau_med:.2f}", (sr[j], sp[j]), xytext=(-46, -16), textcoords="offset points",
                color=INK2, fontsize=9)
    _finish(ax, "Recall (TPR)", "Precision", "PR curve — open-world")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "open_roc_pr.png"), dpi=160)
    plt.close(fig)
    return res


def plot_closed(y, P):
    classes = np.unique(y)
    Y = label_binarize(y, classes=classes)
    fpr, tpr, _ = roc_curve(Y.ravel(), P.ravel())
    prec, rec, _ = precision_recall_curve(Y.ravel(), P.ravel())
    res = {"micro_roc_auc": float(auc(fpr, tpr)),
           "macro_roc_auc": float(roc_auc_score(Y, P, average="macro")),
           "micro_ap": float(average_precision_score(Y, P, average="micro"))}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ax.plot(fpr, tpr, color=C1, lw=2)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
    _finish(ax, "False Positive Rate", "True Positive Rate",
            f"ROC curve — closed-world (95개 사이트, micro 평균, AUC {res['micro_roc_auc']:.3f})")
    ax = axes[1]
    ax.plot(rec, prec, color=C1, lw=2)
    _finish(ax, "Recall", "Precision", f"PR curve — closed-world (micro 평균, AP {res['micro_ap']:.3f})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "closed_roc_pr.png"), dpi=160)
    plt.close(fig)

    pred = classes[P.argmax(1)]
    cm = confusion_matrix(y, pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", [SURF, "#9ec5f4", "#2a78d6", "#0d366b"])
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xlabel("예측한 사이트")
    ax.set_ylabel("실제 사이트")
    ax.set_title("Confusion matrix — closed-world (행 기준 비율)", loc="left", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "closed_confusion.png"), dpi=160)
    plt.close(fig)

    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:10], off.shape))[0]
    res["top_confusions"] = [{"true": int(classes[a]), "pred": int(classes[b]), "rate": float(off[a, b])}
                             for a, b in top]
    per_site = np.diag(cm)
    res["worst_sites"] = [{"site": int(classes[i]), "acc": float(per_site[i])} for i in np.argsort(per_site)[:10]]
    return res


# ---------------------------------------------------------------- main
def main():
    os.makedirs(FIG, exist_ok=True)
    X, names, site, url = load_features()
    cols = np.array([features.group_of(n) not in features.DROP_GROUPS for n in names])
    X = X[:, cols]
    fold = data.make_folds(site, url)
    mon = site != data.UNMON_LABEL
    print(f"feature {X.shape[1]}개 사용")
    res = {}

    print("\n[1] closed-world nested CV")
    Pc, picks_c = nested_closed(X[mon], site[mon], fold[mon])
    accs = [p["test_acc"] for p in picks_c]
    res["closed"] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)), "folds": picks_c}
    res["closed"].update(plot_closed(site[mon], Pc))
    print(f"  → closed acc = {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    print("\n[2] open-world nested CV")
    Po, classes, picks_o = nested_open(X, site, fold)
    res["open"] = {"folds": picks_o, "metrics": summarize_open(site, Po, classes, fold, picks_o)}
    res["open"].update(plot_open(site, Po, classes, [p["tau"] for p in picks_o]))
    for key in ("argmax", "tau"):
        m = res["open"]["metrics"][key]
        print(f"  → open ({key:6s}) P={m['precision']['mean']:.4f} R={m['recall']['mean']:.4f} "
              f"F1={m['f1']['mean']:.4f} AUC={m['roc_auc']['mean']:.4f} | TPR={m['tpr']['mean']:.4f} "
              f"WPR={m['wpr']['mean']:.4f} FPR={m['fpr']['mean']:.4f}")

    np.savez(os.path.join(OUT, f"oof_proba{SUFFIX}.npz"), closed=Pc, open=Po, open_classes=classes,
             site=site, fold=fold)
    with open(os.path.join(OUT, f"final{SUFFIX}.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\n저장: results/final{SUFFIX}.json, results/oof_proba{SUFFIX}.npz, {FIG}/*.png")


if __name__ == "__main__":
    main()
