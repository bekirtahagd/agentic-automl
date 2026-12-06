"""Sample-weighted classification metrics (weights reflect the real class distribution)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def _w(y: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    return np.ones(len(y)) if w is None else np.asarray(w, dtype="float64")


def confusion(y: np.ndarray, p: np.ndarray, k: int, w: np.ndarray | None = None) -> np.ndarray:
    cm = np.zeros((k, k))
    np.add.at(cm, (y, p), _w(y, w))
    return cm


def per_class(y: np.ndarray, p: np.ndarray, k: int, w: np.ndarray | None = None) -> dict[str, np.ndarray]:
    cm = confusion(y, p, k, w)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
        fpr = np.where(fp + tn > 0, fp / (fp + tn), 0.0)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    return {"precision": prec, "recall": rec, "f1": f1, "fpr": fpr, "support": support,
            "predicted": predicted, "cm": cm}


def macro_f1(y: np.ndarray, p: np.ndarray, k: int, w: np.ndarray | None = None) -> float:
    pc = per_class(y, p, k, w)
    labels = (pc["support"] > 0) | (pc["predicted"] > 0)  # like sklearn: union of true and predicted
    return float(pc["f1"][labels].mean()) if labels.any() else 0.0


def balanced_accuracy(y: np.ndarray, p: np.ndarray, k: int, w: np.ndarray | None = None) -> float:
    pc = per_class(y, p, k, w)
    m = pc["support"] > 0
    return float(pc["recall"][m].mean()) if m.any() else 0.0


def weighted_log_loss(y: np.ndarray, proba: np.ndarray, w: np.ndarray | None = None) -> float:
    k = proba.shape[1]
    pr = np.clip(proba, 1e-15, 1.0)
    pr = pr / pr.sum(axis=1, keepdims=True)
    return float(log_loss(y, pr, sample_weight=_w(y, w), labels=list(range(k))))


def macro_auc(y: np.ndarray, proba: np.ndarray, w: np.ndarray | None = None) -> float | None:
    aucs = []
    for c in range(proba.shape[1]):
        t = (y == c).astype(int)
        if 0 < t.sum() < len(t):
            try:
                aucs.append(roc_auc_score(t, proba[:, c], sample_weight=_w(y, w)))
            except ValueError:
                pass
    return float(np.mean(aucs)) if aucs else None


def summary(y: np.ndarray, p: np.ndarray, k: int, w: np.ndarray | None = None,
            proba: np.ndarray | None = None) -> dict[str, Any]:
    """Headline metrics; per-class arrays as lists."""
    pc = per_class(y, p, k, w)
    present = pc["support"] > 0
    labels = present | (pc["predicted"] > 0)
    ww = _w(y, w)
    out: dict[str, Any] = {
        "balanced_accuracy": float(pc["recall"][present].mean()) if present.any() else 0.0,
        "macro_f1": float(pc["f1"][labels].mean()) if labels.any() else 0.0,
        "accuracy": float((ww * (y == p)).sum() / ww.sum()) if len(y) else 0.0,
        "macro_precision": float(pc["precision"][labels].mean()) if labels.any() else 0.0,
        "macro_recall": float(pc["recall"][present].mean()) if present.any() else 0.0,
        "macro_fpr": float(pc["fpr"][present].mean()) if present.any() else 0.0,
        "per_class": {key: pc[key].round(6).tolist() for key in
                      ("precision", "recall", "f1", "fpr", "support")},
        "n_rows": int(len(y)),
    }
    if proba is not None:
        out["log_loss"] = weighted_log_loss(y, proba, w)
        out["roc_auc"] = macro_auc(y, proba, w)
    return out


def baseline(y: np.ndarray, k: int, majority: int, w: np.ndarray | None = None,
             prior: np.ndarray | None = None) -> dict[str, Any]:
    """Guessing baseline: always predict the most frequent (training) class."""
    p = np.full(len(y), majority)
    proba = None
    if prior is not None:
        proba = np.tile(np.clip(prior, 1e-9, 1), (len(y), 1))
    return summary(y, p, k, w, proba)
