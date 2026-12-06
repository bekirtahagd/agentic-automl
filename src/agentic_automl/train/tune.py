"""Optuna tuning of one candidate (TPE, objective: sample-weighted validation log-loss).

Works on a list of folds: one fold for the holdout split, several for cross-validation.
Trial 0 is always the defaults (or the agent's init_params), so tuning never ends below them.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd

from .. import config
from ..report import metrics as M
from ..runtime.catalog import CatalogEntry
from ..runtime.custom import CustomCode
from ..runtime.spaces import SPACES, to_param_value
from ..runtime.views import FittedModel, fit_model

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class Fold:
    X_tr: pd.DataFrame
    y_tr: np.ndarray
    w_tr: np.ndarray
    X_va: pd.DataFrame
    y_va: np.ndarray
    w_va: np.ndarray
    cat_features: list[str]
    categories: dict[str, list[str]]
    scaling: dict[str, Any]


@dataclass
class CandidateSpec:
    entry: CatalogEntry
    reason: str = ""
    init_params: dict[str, Any] = field(default_factory=dict)
    space: dict[str, dict[str, Any]] = field(default_factory=dict)
    custom: CustomCode | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.entry.name


def validate_space(entry: CatalogEntry, space: dict[str, dict[str, Any]] | None) -> tuple[dict, list[str]]:
    """Agent search space -> checked space. Any malformed entry -> default space."""
    default = SPACES.get(entry.name, {})
    if not space:
        return dict(default), []
    valid = entry.param_names()
    problems = []
    for name, sp in space.items():
        t = sp.get("type")
        if name not in valid:
            problems.append(f"{name}: not a parameter of {entry.name}")
        elif t in ("int", "float"):
            lo, hi = sp.get("low"), sp.get("high")
            if lo is None or hi is None or not lo < hi or (sp.get("log") and lo <= 0):
                problems.append(f"{name}: bad range")
        elif t == "categorical":
            if not sp.get("choices"):
                problems.append(f"{name}: no choices")
        else:
            problems.append(f"{name}: unknown type")
    if problems:
        return dict(default), [f"search space rejected ({'; '.join(problems)}); default space used"]
    return dict(space), []


def validate_init(entry: CatalogEntry, init: dict[str, Any] | None) -> tuple[dict, list[str]]:
    valid = entry.param_names()
    ok = {k: to_param_value(v) for k, v in (init or {}).items() if k in valid}
    bad = sorted(set(init or {}) - set(ok))
    if ok:
        try:
            entry.make(ok)
        except Exception as e:  # noqa: BLE001
            return {}, [f"init_params rejected ({type(e).__name__}: {str(e)[:80]})"]
    return ok, ([f"unknown init_params dropped: {bad}"] if bad else [])


def _suggest(trial: optuna.Trial, space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for name, sp in space.items():
        if sp["type"] == "int":
            out[name] = trial.suggest_int(name, int(sp["low"]), int(sp["high"]), log=bool(sp.get("log")))
        elif sp["type"] == "float":
            out[name] = trial.suggest_float(name, float(sp["low"]), float(sp["high"]), log=bool(sp.get("log")))
        else:
            raw = trial.suggest_categorical(name, [json.dumps(c) for c in sp["choices"]])
            out[name] = to_param_value(json.loads(raw))
    return out


def _interruptible(spec: CandidateSpec) -> bool:
    return (spec.custom is None and spec.name in ("LGBMClassifier", "XGBClassifier", "CatBoostClassifier")
            and not (spec.entry.use_gpu and spec.name == "CatBoostClassifier"))


def _scores(y: np.ndarray, proba: np.ndarray, w: np.ndarray, k: int) -> dict[str, float]:
    s = M.summary(y, proba.argmax(axis=1), k, w, proba)
    return {key: round(float(s[key]), 5) for key in
            ("balanced_accuracy", "macro_f1", "accuracy", "macro_fpr", "log_loss")}


def check_proba(p: np.ndarray, n: int, k: int) -> None:
    if p.shape != (n, k) or not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("predict_proba is not a valid probability matrix")


def tune_candidate(spec: CandidateSpec, folds: list[Fold], n_classes: int, *, seed: int,
                   time_budget: float | None, patience: int, max_trials: int,
                   progress: Callable[[str], None] | None = None,
                   on_event: Callable[..., Any] | None = None) -> dict[str, Any]:
    t_start = time.time()
    y_all = np.concatenate([f.y_va for f in folds])
    w_all = np.concatenate([f.w_va for f in folds])
    best: dict[str, Any] = {"loss": np.inf}
    default: dict[str, Any] = {}
    deadline = t_start + time_budget if time_budget else None

    def evaluate(params: dict[str, Any], trial: optuna.Trial | None, use_custom: bool) -> float:
        probas, models, fit_s, pred_s = [], [], 0.0, 0.0
        for i, f in enumerate(folds):
            if on_event:
                on_event("fold_start", estimator=spec.name, trial=trial.number + 1 if trial else None,
                         fold=i + 1, n_folds=len(folds))
            fold_deadline = None
            if deadline is not None:  # the remaining time is shared by the folds still to fit
                fold_deadline = time.time() + max(2.0, (deadline - time.time()) / (len(folds) - i))
            model, secs = fit_model(
                spec.entry, params, f.X_tr, f.y_tr, f.w_tr, n_classes, f.cat_features, f.categories,
                f.scaling, f.X_va, f.y_va, f.w_va, seed=seed,
                build_model=spec.custom.build_model if (use_custom and spec.custom) else None,
                prepare=spec.custom if (use_custom and spec.custom and spec.custom.has_prepare) else None,
                deadline=fold_deadline)
            t0 = time.time()
            p = model.predict_proba(f.X_va)
            pred_s += time.time() - t0
            check_proba(p, len(f.y_va), n_classes)
            probas.append(p)
            models.append(model)
            fit_s += secs
            if trial is not None and len(folds) > 1 and i < len(folds) - 1:
                done = np.concatenate(probas)
                nn = len(done)
                trial.report(M.weighted_log_loss(y_all[:nn], done, w_all[:nn]), i)
                if trial.number > 0 and trial.should_prune():
                    raise optuna.TrialPruned()
        proba = np.concatenate(probas)
        loss = M.weighted_log_loss(y_all, proba, w_all)
        rec = {"loss": loss, "proba": proba, "models": models, "params": params, "fit_s": fit_s,
               "pred_s": pred_s}
        if loss < best["loss"]:
            best.update(rec)
        if trial is None or trial.number == 0:
            default.update(rec)
        return loss

    # custom code must work once on the validation part, else the catalog template is used
    use_custom = spec.custom is not None
    if use_custom:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                evaluate(dict(spec.init_params), None, True)
        except Exception as e:  # noqa: BLE001
            spec.notes.append(f"custom_code failed ({type(e).__name__}: {str(e)[:100]}); catalog template used")
            use_custom = False
            spec.custom = None
            best.clear()
            best["loss"] = np.inf
            default.clear()

    def objective(trial: optuna.Trial) -> float:
        params = dict(spec.init_params)
        if trial.number > 0:
            params.update(_suggest(trial, spec.space))
        if on_event:
            on_event("trial_start", estimator=spec.name, trial=trial.number + 1,
                     max_trials=max_trials, n_folds=len(folds))
        try:
            return evaluate(params, trial, use_custom)
        except optuna.TrialPruned:
            raise
        except Exception as e:  # noqa: BLE001
            if trial.number == 0:
                raise
            trial.set_user_attr("error", f"{type(e).__name__}: {str(e)[:100]}")
            raise optuna.TrialPruned() from e

    state = {"since_best": 0, "best": np.inf}

    def stopper(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        loss = trial.value if trial.state == optuna.trial.TrialState.COMPLETE else None
        is_best = loss is not None and loss < state["best"] - 1e-6
        if is_best:
            state["best"], state["since_best"] = loss, 0
        else:
            state["since_best"] += 1
        if on_event:
            on_event("trial", estimator=spec.name, trial=trial.number + 1, max_trials=max_trials,
                     state=trial.state.name, loss=loss, best_loss=state["best"], is_best=is_best,
                     params={**spec.init_params, **trial.params},
                     duration_s=trial.duration.total_seconds() if trial.duration else None,
                     error=trial.user_attrs.get("error"))
        if progress:
            progress(f"{spec.name}: trial {trial.number + 1}, best log-loss {state['best']:.4f}")
        if state["since_best"] >= patience or trial.number + 1 >= max_trials or not spec.space:
            study.stop()
        # do not start a trial that cannot finish in the remaining time (fits that cannot be interrupted)
        took = (trial.datetime_complete - trial.datetime_start).total_seconds() if trial.datetime_complete else 0.0
        if deadline is not None and not _interruptible(spec) and time.time() + took > deadline:
            study.stop()

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3) if len(folds) > 1 else optuna.pruners.NopPruner())
    study.enqueue_trial({}, user_attrs={"default": True})
    error = None
    try:
        study.optimize(objective, n_trials=max_trials, timeout=time_budget, callbacks=[stopper],
                       catch=())
    except Exception as e:  # noqa: BLE001 - trial 0 failed: the candidate is unusable
        error = f"{type(e).__name__}: {str(e)[:160]}"
    res: dict[str, Any] = {"estimator": spec.name, "reason": spec.reason, "notes": spec.notes,
                           "n_trials": len(study.trials), "tuning_seconds": round(time.time() - t_start, 1),
                           "used_custom_code": use_custom, "error": error}
    if error or "proba" not in best:
        res["error"] = error or "no successful trial"
        return res
    f0 = folds[0]
    m0: FittedModel = best["models"][0]
    cap = min(len(f0.y_tr), 20_000)
    ptr = m0.predict_proba(f0.X_tr.iloc[:cap])
    train_ba = M.balanced_accuracy(f0.y_tr[:cap], ptr.argmax(axis=1), n_classes, f0.w_tr[:cap])
    best_scores = _scores(y_all, best["proba"], w_all, n_classes)
    iters = [m.best_iteration for m in best["models"] if m.best_iteration]
    res.update({
        "default": _scores(y_all, default["proba"], w_all, n_classes),
        "best": best_scores,
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best["params"].items()},
        "per_class_recall": M.per_class(y_all, best["proba"].argmax(axis=1), n_classes, w_all)["recall"].round(4).tolist(),
        "train_val_gap": round(float(train_ba - best_scores["balanced_accuracy"]), 4),
        "fit_time_s": round(best["fit_s"] / len(folds), 2),
        "predict_ms_per_1k": round(1000 * best["pred_s"] / max(len(y_all), 1) * 1000, 2),
        "best_iteration": int(np.mean(iters)) if iters else None,
        "n_fit_rows": int(np.mean([len(f.y_tr) for f in folds])),
    })
    res["_proba"] = best["proba"]
    res["_models"] = best["models"]
    res["_y"], res["_w"] = y_all, w_all
    return res
