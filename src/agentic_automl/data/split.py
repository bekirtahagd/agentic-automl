"""Test part reserved first (10 %), then 70/20 holdout or CV on the remaining 90 %; class-aware subsets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split

from .ingest import water_fill


@dataclass
class SplitPlan:
    mode: str                                  # "holdout" | "cv"
    order: str                                 # "time" | "random"
    train: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    val: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    test: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    folds: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    pool: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))  # CV rows
    train_sub: np.ndarray | None = None        # tuning subsets (None = no subset)
    val_sub: np.ndarray | None = None
    weight_factor: np.ndarray | None = None    # extra sample-weight factor for subset rows
    time_column: str | None = None
    reason: str = ""

    def describe(self) -> dict[str, Any]:
        d: dict[str, Any] = {"mode": self.mode, "order": self.order, "time_column": self.time_column,
                             "reason": self.reason}
        if self.mode == "holdout":
            d.update(n_train=len(self.train), n_val=len(self.val), n_test=len(self.test))
        else:
            d.update(n_folds=len(self.folds), n_pool=len(self.pool), n_test=len(self.test),
                     note="Cross-validation runs only on the rows outside the test part; "
                          "out-of-fold predictions are used for tuning and selection.")
        if self.train_sub is not None:
            d["subset_train"] = len(self.train_sub)
            d["subset_val"] = len(self.val_sub) if self.val_sub is not None else None
        return d


def class_subset(idx: np.ndarray, y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Class-aware subset of `idx` with at most `cap` rows; rare classes are kept whole."""
    if len(idx) <= cap:
        return idx
    rng = np.random.default_rng(seed)
    ys = y[idx]
    classes, counts = np.unique(ys, return_counts=True)
    quotas = water_fill({int(c): int(n) for c, n in zip(classes, counts)}, cap)
    keep = []
    for c in classes:
        members = idx[ys == c]
        q = quotas[int(c)]
        keep.append(members if q >= len(members) else rng.choice(members, q, replace=False))
    return np.sort(np.concatenate(keep))


def make_split(y: np.ndarray, time_values: pd.Series | None, *, seed: int,
               fractions: tuple[float, float, float] = (0.7, 0.2, 0.1),
               min_rows: int = 20, n_folds: int = 5, subset_threshold: int = 100_000,
               time_column: str | None = None) -> SplitPlan:
    """Reserve the test part first (newest 10 % or stratified 10 %), then split the remaining
    90 % into train/validation, or into CV folds when the smallest class is too small."""
    n = len(y)
    idx = np.arange(n)
    use_time = time_values is not None and time_values.notna().mean() > 0.5
    order = "time" if use_time else "random"
    f_tr, f_va, f_te = fractions
    if use_time:
        assert time_values is not None
        if pd.api.types.is_numeric_dtype(time_values):
            key = time_values.astype("float64").fillna(-np.inf).to_numpy()
        else:  # NaT -> int64 min, i.e. rows without a time go to the oldest side
            key = pd.to_datetime(time_values, errors="coerce").to_numpy().astype(
                "datetime64[ns]").astype("int64")
        sorted_idx = idx[np.argsort(key, kind="stable")]
        a = int(round(n * f_tr))
        b = int(round(n * (f_tr + f_va)))
        tr, va, te = sorted_idx[:a], sorted_idx[a:b], sorted_idx[b:]
        dev_sorted = sorted_idx[:b]
    else:
        dev, te = train_test_split(idx, test_size=f_te, random_state=seed, stratify=_strat(y))
        tr, va = train_test_split(dev, train_size=f_tr / (f_tr + f_va), random_state=seed,
                                  stratify=_strat(y[dev]))
        dev_sorted = np.sort(dev)
    te = np.sort(te)
    dev_classes = np.unique(y[dev_sorted])
    min_val = min(int((y[va] == c).sum()) for c in dev_classes)
    tcol = time_column if use_time else None
    if min_val >= min_rows:
        plan = SplitPlan("holdout", order, np.sort(tr), np.sort(va), te, time_column=tcol,
                         reason="every class has enough rows in the validation part")
        if len(plan.train) > subset_threshold:
            plan.train_sub = class_subset(plan.train, y, subset_threshold, seed)
            plan.val_sub = class_subset(plan.val, y, subset_threshold, seed + 1)
            plan.weight_factor = _subset_factor(y, [(plan.train, plan.train_sub),
                                                    (plan.val, plan.val_sub)], n)
        return plan

    reason = (f"smallest class would have {min_val} rows in the validation part (< {min_rows}); "
              f"using {n_folds}-fold cross-validation on the 90 % outside the test part")
    pool = np.sort(dev_sorted)
    factor = None
    if len(pool) > subset_threshold:
        full = pool
        pool = class_subset(full, y, subset_threshold, seed)
        factor = _subset_factor(y, [(full, pool)], n)
    if use_time:
        pool_sorted = dev_sorted[np.isin(dev_sorted, pool)]
        splitter = TimeSeriesSplit(n_splits=n_folds)
        folds = [(pool_sorted[a], pool_sorted[b]) for a, b in splitter.split(pool_sorted)]
    else:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            folds = [(pool[a], pool[b]) for a, b in skf.split(pool, y[pool])]
    return SplitPlan("cv", order, test=te, folds=folds, pool=pool, weight_factor=factor,
                     time_column=tcol, reason=reason)


def _strat(y: np.ndarray) -> np.ndarray | None:
    _, counts = np.unique(y, return_counts=True)
    return y if counts.min() >= 2 else None


def _subset_factor(y: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]], n: int) -> np.ndarray:
    """Weight factor n_k(part) / n_k(subset) so subset metrics still reflect the real mix."""
    f = np.ones(n)
    for full, sub in pairs:
        cf = pd.Series(y[full]).value_counts()
        cs = pd.Series(y[sub]).value_counts()
        ratio = (cf / cs).to_dict()
        f[sub] = [ratio[c] for c in y[sub]]
    return f
