"""Model catalog, built automatically: all sklearn classifiers + LightGBM/XGBoost/CatBoost,
filtered (meta, semi-supervised, no predict_proba, Dummy, failing smoke test)."""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import threading
import time
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from .spaces import DEFAULT_INIT, SPACES

log = logging.getLogger(__name__)

EXCLUDE_PATTERNS = ("Voting", "Stacking", "OneVsRest", "OneVsOne", "OutputCode", "Calibrated",
                    "MultiOutput", "ClassifierChain", "SelfTraining", "LabelPropagation",
                    "LabelSpreading", "Dummy")
SCALE_SENSITIVE = ("Logistic", "Ridge", "SGD", "Perceptron", "PassiveAggressive", "SVC",
                   "KNeighbors", "RadiusNeighbors", "NearestCentroid", "MLP", "GaussianProcess",
                   "Discriminant")
TREE_LIKE = ("Tree", "Forest", "Boost", "LGBM", "XGB", "CatBoost", "Bagging")
NATIVE_CAT = {"LGBMClassifier": "lightgbm", "CatBoostClassifier": "catboost"}
BOOSTERS = ("LGBMClassifier", "XGBClassifier", "CatBoostClassifier")
GPU_PARAMS = {
    "XGBClassifier": {"device": "cuda", "tree_method": "hist"},
    "CatBoostClassifier": {"task_type": "GPU", "devices": "0", "max_ctr_complexity": 1},
}


@dataclass
class CatalogEntry:
    name: str
    import_path: str
    doc: str
    allow_nan: bool
    scale_sensitive: bool
    sample_weight: bool
    native_cat: str | None
    tree_view: bool
    has_space: bool
    cls: Any = field(repr=False, default=None)
    use_gpu: bool = False

    def param_names(self) -> set[str]:
        """Constructor parameters. CatBoost's get_params() lists only the ones that were set,
        so the signature is read as well."""
        names = set(self.cls().get_params())
        try:
            names |= {p.name for p in inspect.signature(self.cls.__init__).parameters.values()
                      if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
        except (TypeError, ValueError):
            pass
        return names

    def make(self, params: dict[str, Any] | None = None, seed: int = 42) -> Any:
        p = dict(DEFAULT_INIT.get(self.name, {}))
        p.update(params or {})
        if self.use_gpu:
            p.update(GPU_PARAMS[self.name])
        sig = self.param_names()
        if "random_state" in sig and "random_state" not in p:
            p["random_state"] = seed
        if self.name == "CatBoostClassifier":
            p.setdefault("random_seed", seed)
            p.setdefault("thread_count", -1)
            p.pop("random_state", None)
        elif "n_jobs" in sig and "n_jobs" not in p:
            p["n_jobs"] = -1
        return self.cls(**p)

    def flags(self) -> str:
        f = []
        if self.allow_nan:
            f.append("nan_ok")
        if self.scale_sensitive:
            f.append("scale_sensitive")
        if not self.sample_weight:
            f.append("no_sample_weight")
        if self.native_cat:
            f.append("native_categoricals")
        if self.has_space:
            f.append("default_space")
        return ",".join(f)


def _candidates(use_gpu: bool = False) -> list[tuple[str, Any]]:
    out = []
    if not use_gpu:
        from sklearn.utils import all_estimators

        out = list(all_estimators(type_filter="classifier"))
    for mod, name in (("lightgbm", "LGBMClassifier"), ("xgboost", "XGBClassifier"),
                      ("catboost", "CatBoostClassifier")):
        if use_gpu and name not in GPU_PARAMS:
            continue
        try:
            out.append((name, getattr(importlib.import_module(mod), name)))
        except Exception:  # noqa: BLE001 - optional dependency
            log.info("%s not importable", name)
    return out


def _required_args(cls: Any) -> list[str]:
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return []
    return [p.name for p in sig.parameters.values()
            if p.name != "self" and p.default is inspect.Parameter.empty
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _allow_nan(name: str, est: Any) -> bool:
    if name in BOOSTERS:
        return True
    try:
        from sklearn.utils import get_tags

        return bool(get_tags(est).input_tags.allow_nan)
    except Exception:  # noqa: BLE001
        return False


def _smoke(entry: CatalogEntry, seed: int) -> None:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(90, 4)).astype("float32")
    y = np.repeat([0, 1, 2], 30)
    X[:, 0] += y
    est = entry.make({"n_estimators": 20} if entry.name in BOOSTERS[:2] else
                     {"iterations": 20} if entry.name == "CatBoostClassifier" else None, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(X, y)
        if entry.use_gpu and entry.name == "XGBClassifier":
            device = json.loads(est.get_booster().save_config())["learner"]["generic_param"]["device"]
            if not device.startswith("cuda"):
                raise RuntimeError("XGBoost fell back to the CPU")
            est.set_params(device="cpu")
        p = est.predict_proba(X)
    if p.shape != (90, 3) or not np.isfinite(p).all():
        raise ValueError("bad predict_proba")


def _smoke_with_timeout(entry: CatalogEntry, seed: int, timeout: float) -> str | None:
    """Run the smoke test in its own daemon thread: None if it passed, "timeout", or an error.

    Each test gets a fresh thread, so one that hangs cannot make the following tests time out
    (with one shared worker, a single slow model used to reject every model after it), and a
    daemon thread does not keep the process alive at exit.
    """
    box: dict[str, BaseException | None] = {}

    def target() -> None:
        try:
            _smoke(entry, seed)
            box["error"] = None
        except BaseException as e:  # noqa: BLE001 - reported to the caller
            box["error"] = e

    th = threading.Thread(target=target, name=f"smoke-{entry.name}", daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive() or "error" not in box:
        return "timeout"
    err = box["error"]
    return None if err is None else f"smoke test failed: {type(err).__name__}"


@lru_cache(maxsize=2)
def build_catalog(seed: int = 42, timeout: float = 10.0, *, use_gpu: bool = False) -> dict[str, CatalogEntry]:
    from sklearn.utils.validation import has_fit_parameter

    catalog: dict[str, CatalogEntry] = {}
    rejected: dict[str, str] = {}
    timed_out: list[CatalogEntry] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        candidates = _candidates(use_gpu)
    for name, cls in candidates:
        if any(p in name for p in EXCLUDE_PATTERNS):
            rejected[name] = "meta/semi-supervised/dummy"
            continue
        if _required_args(cls):
            rejected[name] = "needs another estimator"
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = cls(**DEFAULT_INIT.get(name, {}))
        except Exception as e:  # noqa: BLE001
            rejected[name] = f"init failed: {e}"
            continue
        if not hasattr(est, "predict_proba"):
            rejected[name] = "no predict_proba"
            continue
        doc = (inspect.getdoc(cls) or name).strip().splitlines()[0][:100]
        entry = CatalogEntry(
            name=name, import_path=f"{cls.__module__}.{name}", doc=doc,
            allow_nan=_allow_nan(name, est),
            scale_sensitive=any(p in name for p in SCALE_SENSITIVE),
            sample_weight=has_fit_parameter(est, "sample_weight"),
            native_cat=NATIVE_CAT.get(name), tree_view=any(p in name for p in TREE_LIKE),
            has_space=name in SPACES, cls=cls, use_gpu=use_gpu,
        )
        t0 = time.time()
        err = _smoke_with_timeout(entry, seed, timeout)
        if err == "timeout":
            timed_out.append(entry)
        elif err:
            rejected[name] = err
        else:
            log.debug("%s ok in %.2fs", name, time.time() - t0)
            catalog[name] = entry
    # A timeout is usually a busy machine, not a broken model: try those once more, slower.
    for entry in timed_out:
        err = _smoke_with_timeout(entry, seed, 3 * timeout)
        if err:
            rejected[entry.name] = "smoke test timeout" if err == "timeout" else err
        else:
            catalog[entry.name] = entry
    catalog = {name: catalog[name] for name in sorted(catalog)}
    log.info("model catalog: %s", ", ".join(catalog))
    log.debug("rejected: %s", rejected)
    build_catalog.rejected = rejected  # type: ignore[attr-defined]
    return catalog
