"""URL 단위 5-fold 평가 (closed-world / open-world multi)."""
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from data import UNMON_LABEL


def cv_closed(make_model, X, y, fold):
    """monitored만 사용, 95-class. 지표: accuracy."""
    accs = []
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        m = make_model().fit(X[tr], y[tr])
        accs.append(accuracy_score(y[te], m.predict(X[te])))
    return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)), "acc_folds": accs}


def open_metrics(y_true, y_pred, proba, classes):
    """open-world multi(96-class) 지표.

    - precision/recall/F1: 96개 클래스(unmon 포함) macro 평균
    - ROC-AUC: one-vs-rest macro
    - 참고용 WF 지표: TPR(monitored를 정확한 사이트로), WPR(monitored를 다른 사이트로),
      FPR(unmonitored를 monitored로 오판)
    """
    mon = y_true != UNMON_LABEL
    pred_mon = y_pred != UNMON_LABEL
    return {
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes),
        "tpr": float(np.mean(y_pred[mon] == y_true[mon])),
        "wpr": float(np.mean(pred_mon[mon] & (y_pred[mon] != y_true[mon]))),
        "fpr": float(np.mean(pred_mon[~mon])),
    }


def cv_open(make_model, X, y, fold):
    res = []
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        m = make_model().fit(X[tr], y[tr])
        proba = m.predict_proba(X[te])
        pred = m.classes_[proba.argmax(1)]
        res.append(open_metrics(y[te], pred, proba, m.classes_))
    keys = res[0].keys()
    return {k + "_mean": float(np.mean([r[k] for r in res])) for k in keys} | \
           {k + "_std": float(np.std([r[k] for r in res])) for k in keys}
