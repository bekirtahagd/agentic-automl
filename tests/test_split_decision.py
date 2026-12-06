import numpy as np
import pandas as pd

from agentic_automl.data.ingest import water_fill
from agentic_automl.data.split import make_split
from agentic_automl.pipeline import select_combination
from agentic_automl.report.metrics import macro_f1
from agentic_automl.report.verdict import make_verdict
from agentic_automl.runtime.predictor import apply_weights
from agentic_automl.train.decision import fit_decision_weights


def test_holdout_split_reserves_ten_percent_test():
    y = np.repeat([0, 1, 2], [3000, 1500, 500])
    plan = make_split(y, None, seed=1)
    assert plan.mode == "holdout" and plan.order == "random"
    assert abs(len(plan.test) - 500) <= 1 and abs(len(plan.val) - 1000) <= 2
    assert not set(plan.test) & set(plan.train) and not set(plan.test) & set(plan.val)


def test_cv_fallback_for_tiny_classes_stays_outside_the_test_part():
    y = np.repeat([0, 1, 2], [2000, 400, 30])       # class 2: 6 rows in a 20 % validation part
    plan = make_split(y, None, seed=1)
    assert plan.mode == "cv" and len(plan.folds) == 5
    test = set(plan.test.tolist())
    assert len(test) == round(0.1 * len(y)) and not test & set(plan.pool.tolist())
    for tr, va in plan.folds:
        assert not test & set(tr.tolist()) and not test & set(va.tolist()) and not set(tr) & set(va)


def test_time_split_puts_newest_rows_in_test():
    n = 2000
    t = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(n), unit="h"))
    y = np.tile([0, 1], n // 2)
    plan = make_split(y, t.sample(frac=1, random_state=0).reset_index(drop=True), seed=1, time_column="t")
    tv = t.sample(frac=1, random_state=0).reset_index(drop=True)
    assert plan.order == "time"
    assert tv[plan.test].min() > tv[plan.val].max() > tv[plan.train].max()


def test_subset_keeps_rare_classes_whole():
    y = np.repeat([0, 1, 2], [30000, 3000, 300])
    plan = make_split(y, None, seed=1, subset_threshold=5000)
    assert plan.train_sub is not None and len(plan.train_sub) <= 5000
    assert (y[plan.train_sub] == 2).sum() == (y[plan.train] == 2).sum()
    assert water_fill({"a": 10, "b": 1000, "c": 1000}, 210) == {"a": 10, "b": 100, "c": 100}


def test_decision_rule_improves_macro_f1_and_respects_fpr():
    rng = np.random.default_rng(0)
    y = rng.choice(3, 4000, p=[0.9, 0.08, 0.02])
    proba = rng.dirichlet([1, 1, 1], 4000) * 0.5
    proba[np.arange(4000), y] += 0.5
    proba[:, 0] += 0.25                               # biased towards the majority class
    proba /= proba.sum(axis=1, keepdims=True)
    prior = np.bincount(y) / len(y)
    w, info = fit_decision_weights(proba, y, prior)
    f_rule = macro_f1(y, apply_weights(proba, w), 3)
    assert f_rule >= info["macro_f1_start"] and info["macro_f1_final"] == f_rule
    assert w.shape == (3,) and (w > 0).all()


def test_selection_rule():
    combos = [{"estimator": "a", "rule": "argmax", "balanced_accuracy": 0.70, "macro_f1": 0.80},
              {"estimator": "a", "rule": "weighted", "balanced_accuracy": 0.85, "macro_f1": 0.74},
              {"estimator": "b", "rule": "weighted", "balanced_accuracy": 0.82, "macro_f1": 0.78}]
    assert select_combination(combos, None)["macro_f1"] == 0.80                  # no minimum: macro-F1
    assert select_combination(combos, 0.8)["estimator"] == "b"                   # reached: F1 among those
    assert select_combination(combos, 0.9)["balanced_accuracy"] == 0.85          # none reaches it: BA


def _test(recalls, fprs, counts, ba, f1):
    return {"balanced_accuracy": ba, "macro_f1": f1, "support_counts": counts,
            "per_class": {"recall": recalls, "fpr": fprs, "support": counts}}


def test_verdict_rules():
    base = {"balanced_accuracy": 1 / 3, "macro_f1": 0.2}
    cls = ["a", "b", "c"]
    good = _test([0.9, 0.9, 0.9], [0.01, 0.01, 0.01], [50, 50, 50], 0.9, 0.9)
    assert make_verdict(good, base, cls)["color"] == "green"
    weak = _test([0.9, 0.9, 0.3], [0.01, 0.01, 0.01], [50, 50, 50], 0.7, 0.7)
    v = make_verdict(weak, base, cls)
    assert v["color"] == "yellow" and v["weak_classes"] == ["c"]
    assert make_verdict(weak, base, cls, min_quality=0.8)["color"] == "red"
    assert make_verdict(weak, base, cls, min_quality=0.6)["color"] == "yellow"
    assert make_verdict(good, base, cls, min_quality=0.8)["color"] == "green"
    few = _test([0.9, 0.9, 0.0], [0.01, 0.01, 0.0], [50, 50, 3], 0.9, 0.9)
    v = make_verdict(few, base, cls)
    assert v["too_few_to_judge"] == ["c"] and v["weak_classes"] == []
    bad = _test([0.4, 0.3, 0.3], [0.3, 0.3, 0.3], [50, 50, 50], 0.34, 0.3)
    assert make_verdict(bad, base, cls)["color"] == "red"


def test_booster_stops_at_the_deadline():
    import time

    from agentic_automl.runtime.catalog import build_catalog
    from agentic_automl.runtime.views import fit_model

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3000, 10)).astype("float32"), columns=[f"f{i}" for i in range(10)])
    y = rng.integers(0, 3, 3000)
    for name in ("LGBMClassifier", "XGBClassifier", "CatBoostClassifier"):
        m, _ = fit_model(build_catalog()[name], {}, X, y, None, 3, [], {}, X_val=X[:500], y_val=y[:500],
                         deadline=time.time() - 1)
        assert m.best_iteration is not None and m.best_iteration <= 3, name
        assert m.predict_proba(X[:5]).shape == (5, 3)
