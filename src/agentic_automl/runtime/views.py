"""Data views (tree / dense) and the fitted-model wrapper used everywhere.

Tree view: ordinal codes, NaN kept where allowed; native categoricals for LightGBM/CatBoost.
Dense view: imputation where NaN is not allowed, one-hot (<= 30 levels) or frequency
encoding, scaling for scale-sensitive models. Fitted on training data only.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from .catalog import CatalogEntry

MISSING = "__missing__"
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Category -> share of training rows (unseen -> 0)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FrequencyEncoder":
        self.maps_ = {c: X[c].astype(object).value_counts(normalize=True).to_dict() for c in X.columns}
        self.cols_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X, columns=self.cols_)
        return np.column_stack([
            X[c].astype(object).map(self.maps_[c]).astype("float64").fillna(0.0).to_numpy()
            for c in self.cols_
        ]) if self.cols_ else np.empty((len(X), 0))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array([f"{c}__freq" for c in self.cols_])


class View:
    """Turns the Cleaner output into the matrix one estimator expects."""

    def __init__(self, entry: CatalogEntry, cat_features: list[str], categories: dict[str, list[str]],
                 scaling: dict[str, Any] | None = None, onehot_max: int = 30):
        self.name = entry.name
        self.native = entry.native_cat
        self.tree = entry.tree_view
        self.allow_nan = entry.allow_nan
        self.scale = entry.scale_sensitive
        self.cat_features = list(cat_features)
        self.categories = {c: categories.get(c, []) for c in cat_features}
        self.scaling = scaling or {"strategy": "standard", "overrides": {}}
        self.onehot_max = onehot_max
        self.ct: ColumnTransformer | None = None
        self.medians: dict[str, float] = {}

    # tree view ------------------------------------------------------------
    def _tree(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        X = X.copy()
        if self.native == "lightgbm":
            return X
        if self.native == "catboost":
            for c in self.cat_features:
                X[c] = X[c].astype(object).where(X[c].notna(), MISSING).astype(str)
            return X
        for c in self.cat_features:
            codes = X[c].cat.codes.astype("float32")
            X[c] = codes.where(codes >= 0, np.nan if self.allow_nan else -1.0)
        if not self.allow_nan:
            if fit:
                self.medians = {c: float(X[c].median()) if X[c].notna().any() else 0.0
                                for c in X.columns}
            X = X.fillna(self.medians).fillna(0.0)
        return X

    # dense view -----------------------------------------------------------
    def _build_ct(self, X: pd.DataFrame) -> ColumnTransformer:
        num = [c for c in X.columns if c not in self.cat_features]
        small = [c for c in self.cat_features if len(self.categories[c]) <= self.onehot_max]
        big = [c for c in self.cat_features if len(self.categories[c]) > self.onehot_max]
        parts = []
        strat = self.scaling.get("strategy", "standard") if self.scale else "none"
        overrides = self.scaling.get("overrides") or {}
        groups: dict[str, list[str]] = {}
        for c in num:
            groups.setdefault(overrides.get(c, strat) if self.scale else "none", []).append(c)
        for s, cols in groups.items():
            steps: list[tuple[str, Any]] = []
            if not self.allow_nan:
                steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True,
                                                      keep_empty_features=True)))
            if s in SCALERS:
                steps.append(("scale", SCALERS[s]()))
            parts.append((f"num_{s}", Pipeline(steps) if steps else "passthrough", cols))
        if small:
            parts.append(("onehot", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value=MISSING)),
                ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
            ]), small))
        if big:
            freq: list[tuple[str, Any]] = [("freq", FrequencyEncoder())]
            if self.scale and strat in SCALERS:
                freq.append(("scale", SCALERS[strat]()))
            parts.append(("freq", Pipeline(freq), big))
        return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)

    def _dense_input(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.cat_features:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        return X

    def fit_transform(self, X: pd.DataFrame) -> Any:
        if self.tree:
            return self._tree(X, fit=True)
        Xd = self._dense_input(X)
        self.ct = self._build_ct(Xd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.ct.fit_transform(Xd).astype("float32")

    def transform(self, X: pd.DataFrame) -> Any:
        if self.tree:
            return self._tree(X, fit=False)
        assert self.ct is not None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.ct.transform(self._dense_input(X)).astype("float32")


class FittedModel:
    """View + estimator; predict_proba always returns all K classes in a fixed order."""

    def __init__(self, entry: CatalogEntry, view: View, estimator: Any, n_classes: int,
                 present: np.ndarray, prepare: Any = None, best_iteration: int | None = None):
        self.prepare = prepare  # first, so custom code is re-registered before the estimator unpickles
        self.entry_name = entry.name
        self.view, self.estimator = view, estimator
        self.n_classes, self.present = n_classes, present
        self.best_iteration = best_iteration

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.prepare is not None:
            X = self.prepare(X)
        Z = self.view.transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = np.asarray(self.estimator.predict_proba(Z), dtype="float64")
        out = np.zeros((len(X), self.n_classes))
        out[:, self.present] = p
        s = out.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return out / s


def fit_model(entry: CatalogEntry, params: dict[str, Any], X: pd.DataFrame, y: np.ndarray,
              w: np.ndarray | None, n_classes: int, cat_features: list[str],
              categories: dict[str, list[str]], scaling: dict[str, Any] | None = None,
              X_val: pd.DataFrame | None = None, y_val: np.ndarray | None = None,
              w_val: np.ndarray | None = None, seed: int = 42, early_stopping: int = 50,
              build_model: Any = None, prepare: Any = None, deadline: float | None = None
              ) -> tuple[FittedModel, float]:
    """Fit one estimator (with booster early stopping when validation data is given).

    Labels are remapped to the classes present in this training part, so every estimator
    sees 0..m-1. Returns the fitted model and the fit time in seconds.
    `deadline` (epoch seconds) stops a booster after the current round once it has passed.
    """
    t0 = time.time()
    if prepare is not None:
        X = prepare(X)
        X_val = prepare(X_val) if X_val is not None else None
    present = np.unique(y)
    remap = {c: i for i, c in enumerate(present)}
    yy = np.array([remap[c] for c in y])
    view = View(entry, [c for c in cat_features if c in X.columns], categories, scaling)
    Z = view.fit_transform(X)
    est = build_model(params) if build_model is not None else entry.make(params, seed)
    fit_kw: dict[str, Any] = {}
    if w is not None and entry.sample_weight:
        fit_kw["sample_weight"] = w
    use_val = X_val is not None and y_val is not None and entry.name in (
        "LGBMClassifier", "XGBClassifier", "CatBoostClassifier") and build_model is None
    if use_val:
        assert X_val is not None and y_val is not None
        mask = np.isin(y_val, present)
        Zv = view.transform(X_val[mask])
        yv = np.array([remap[c] for c in y_val[mask]])
        wv = w_val[mask] if w_val is not None else None
        if entry.name == "LGBMClassifier":
            import lightgbm as lgb

            fit_kw.update(eval_set=[(Zv, yv)], callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
            if wv is not None:
                fit_kw["eval_sample_weight"] = [wv]
        elif entry.name == "XGBClassifier":
            est.set_params(early_stopping_rounds=early_stopping)
            fit_kw.update(eval_set=[(Zv, yv)], verbose=False)
            if wv is not None:
                fit_kw["sample_weight_eval_set"] = [wv]
        else:
            from catboost import Pool

            fit_kw.update(eval_set=Pool(Zv, yv, cat_features=view.cat_features, weight=wv),
                          early_stopping_rounds=early_stopping)
    if entry.name == "CatBoostClassifier":
        fit_kw["cat_features"] = view.cat_features
    # CatBoost supports early stopping on GPU but its Python callbacks require the CPU.
    if deadline is not None and build_model is None and not (entry.use_gpu and entry.name == "CatBoostClassifier"):
        _add_deadline(entry.name, est, fit_kw, deadline)
    if len(present) == 1:
        raise ValueError("only one class in the training part")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(Z, yy, **fit_kw)
    if entry.name == "XGBClassifier" and build_model is None:
        if deadline is not None:
            est.set_params(callbacks=None)  # keep the saved model free of the timer
        if entry.use_gpu:
            # Validation data lives on the CPU, and the exported model runs on the laptop.
            est.set_params(device="cpu")
    best = None
    if use_val:
        if entry.name == "LGBMClassifier":
            best = int(getattr(est, "best_iteration_", 0) or est.booster_.current_iteration())
        elif entry.name == "XGBClassifier":
            try:
                best = int(est.best_iteration) + 1
            except AttributeError:  # stopped by the deadline before any early-stopping record
                best = int(est.get_booster().num_boosted_rounds())
        else:
            best = min(int(est.get_best_iteration() or 0) + 1, int(est.tree_count_ or 1))
    model = FittedModel(entry, view, est, n_classes, present, prepare, best)
    return model, time.time() - t0


def _add_deadline(name: str, est: Any, fit_kw: dict[str, Any], deadline: float) -> None:
    """Make a booster stop after the current round once the deadline has passed."""
    if name == "LGBMClassifier":
        import lightgbm as lgb

        def stop(env: Any) -> None:
            if time.time() > deadline:
                raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list or [])
        stop.order = 99  # type: ignore[attr-defined]
        fit_kw["callbacks"] = list(fit_kw.get("callbacks", [])) + [stop]
    elif name == "XGBClassifier":
        import xgboost as xgb

        class Stop(xgb.callback.TrainingCallback):
            def after_iteration(self, model: Any, epoch: int, evals_log: Any) -> bool:
                return time.time() > deadline
        est.set_params(callbacks=[Stop()])
    elif name == "CatBoostClassifier":
        class CbStop:
            def after_iteration(self, info: Any) -> bool:
                return time.time() <= deadline
        fit_kw["callbacks"] = [CbStop()]


def final_params(entry_name: str, params: dict[str, Any], best_iteration: int | None) -> dict[str, Any]:
    """Booster iteration count from validation for the final refit."""
    p = dict(params)
    if best_iteration:
        key = "iterations" if entry_name == "CatBoostClassifier" else "n_estimators"
        p[key] = max(int(best_iteration), 10)
    return p
