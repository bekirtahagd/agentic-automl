"""Decision rule on validation probabilities: per-class weights w_k, prediction argmax p_k w_k.

`fit_decision_weights` starts from the best of w_k = prior_k^-alpha for alpha in
DECISION_START_ALPHAS (alpha = 0 is plain argmax), then runs coordinate ascent on log w_k
(3 passes, steps +-0.25, +-0.5). A step is accepted only if sample-weighted macro-F1 improves
by more than 0.002 and that class's false-positive rate stays <= 0.05. Because plain argmax is
one of the starting points, the result never scores below argmax on the rows it was fitted on.

`cross_fit_decision_weights` is what callers should use when the same rows would otherwise be
used to fit the weights and to report the score (CV mode, out-of-fold probabilities): it fits
the weights on k-1 parts and predicts the held-out part, so the reported score is honest, and
falls back to plain argmax if the weights do not help on held-out rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from .. import config
from ..report.metrics import macro_f1, per_class
from ..runtime.predictor import apply_weights


def fit_decision_weights(proba: np.ndarray, y: np.ndarray, prior: np.ndarray,
                         w: np.ndarray | None = None, passes: int = config.DECISION_PASSES,
                         steps: tuple[float, ...] = config.DECISION_STEPS,
                         min_gain: float = config.DECISION_MIN_GAIN,
                         max_fpr: float = config.DECISION_MAX_FPR,
                         start_alphas: tuple[float, ...] = config.DECISION_START_ALPHAS
                         ) -> tuple[np.ndarray, dict[str, Any]]:
    k = proba.shape[1]
    neg_log_prior = -np.log(np.clip(prior, 1e-12, None))

    def score(lw: np.ndarray) -> tuple[float, np.ndarray]:
        p = apply_weights(proba, np.exp(lw))
        pc = per_class(y, p, k, w)
        labels = (pc["support"] > 0) | (pc["predicted"] > 0)
        return (float(pc["f1"][labels].mean()) if labels.any() else 0.0), pc["fpr"]

    argmax_f1 = macro_f1(y, proba.argmax(axis=1), k, w)
    starts = {a: score(a * neg_log_prior)[0] for a in sorted(set(start_alphas) | {0.0})}
    alpha = max(starts, key=lambda a: (starts[a], -a))  # ties -> smaller alpha (closer to argmax)
    logw = alpha * neg_log_prior
    best = start = starts[alpha]
    accepted = 0
    for _ in range(passes):
        improved = False
        for c in range(k):
            for st in steps:
                trial = logw.copy()
                trial[c] += st
                f, fpr = score(trial)
                if f > best + min_gain and fpr[c] <= max_fpr:
                    logw, best = trial, f
                    accepted += 1
                    improved = True
        if not improved:
            break
    info = {"macro_f1_argmax": argmax_f1, "start_alpha": alpha, "macro_f1_start": start,
            "macro_f1_final": best, "accepted_steps": accepted}
    return np.exp(logw - logw.max()), info


def cross_fit_decision_weights(proba: np.ndarray, y: np.ndarray, prior: np.ndarray,
                               w: np.ndarray | None = None, n_splits: int = config.CV_FOLDS,
                               seed: int = 42, **fit_kw: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Weights for deployment plus an honest estimate of what they are worth.

    Each part of the rows is predicted with weights fitted on the other parts. The weights are
    kept only if these held-out predictions beat plain argmax by more than DECISION_MIN_GAIN;
    otherwise all weights are 1 (plain argmax). Returns (weights, info); info["pred"] holds the
    held-out predictions of the chosen rule, for the report.
    """
    k = proba.shape[1]
    n = len(y)
    _, counts = np.unique(y, return_counts=True)
    splitter = (StratifiedKFold(n_splits, shuffle=True, random_state=seed) if counts.min() >= n_splits
                else KFold(n_splits, shuffle=True, random_state=seed))
    held_out = np.empty(n, dtype=int)
    for fit_idx, pred_idx in splitter.split(np.zeros(n), y):
        wk, _ = fit_decision_weights(proba[fit_idx], y[fit_idx], prior,
                                     None if w is None else w[fit_idx], **fit_kw)
        held_out[pred_idx] = apply_weights(proba[pred_idx], wk)

    argmax_pred = proba.argmax(axis=1)
    f1_argmax = macro_f1(y, argmax_pred, k, w)
    f1_weighted = macro_f1(y, held_out, k, w)
    min_gain = fit_kw.get("min_gain", config.DECISION_MIN_GAIN)
    use = f1_weighted > f1_argmax + min_gain
    weights_all, fit_info = fit_decision_weights(proba, y, prior, w, **fit_kw)
    info = {"rule": "weights" if use else "argmax",
            "macro_f1_argmax_heldout": f1_argmax,       # argmax has nothing fitted: always honest
            "macro_f1_weights_heldout": f1_weighted,
            "macro_f1_chosen_heldout": f1_weighted if use else f1_argmax,
            "fit_on_all_rows": fit_info,               # in-sample, optimistic: do not report as score
            "pred": held_out if use else argmax_pred,
            # always present, for callers that compare both rules themselves:
            "pred_weights_heldout": held_out, "weights_fit_all": weights_all}
    return (weights_all if use else np.ones(k)), info
