"""End-to-end runs on a small messy dataset with a scripted LLM."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import DEFAULT_SCRIPT, FakeLLM, make_dataset

from agentic_automl.pipeline import classify_csv, run_pipeline, save_comment
from agentic_automl.runtime.predictor import Predictor


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from agentic_automl.config import Settings

    tmp = tmp_path_factory.mktemp("run")
    path = tmp / "train.csv"
    make_dataset().to_csv(path, index=False)
    s = Settings(train_path=str(path), target="label", api_key="test", llm_cache=False,
                 runs_dir=str(tmp / "runs"), memory_dir=str(tmp / "memory"), tuning_max_trials=3,
                 tuning_patience=2, use_case="route customer requests to departments")
    fake = FakeLLM()
    stages = []
    res = run_pipeline(s, lambda st, fr, d: stages.append(st), llm_client=fake)
    return s, fake, res, stages, tmp


def test_run_writes_all_outputs(run):
    s, fake, res, stages, tmp = run
    for name in ("profile.json", "decisions.json", "cleaning_log.json", "split.json", "candidates.json",
                 "tuning.json", "metrics.json", "model.joblib", "llm_log.jsonl", "report.json"):
        assert (res.run_dir / name).exists(), name
    r = res.report
    assert r["verdict"]["color"] in ("green", "yellow", "red") and "Guessing would get" in r["verdict"]["sentence"]
    assert r["chosen"]["estimator"] == "LGBMClassifier" and r["chosen"]["chosen_by"] == "agent"
    assert r["headline"]["balanced_accuracy"] > r["headline"]["baseline_balanced_accuracy"] + 0.3
    assert [x for i, x in enumerate(stages) if i == 0 or stages[i - 1] != x][:5] == [
        "Analysing data", "Cleaning data", "Choosing models", "Tuning models", "Final training"]
    assert fake.calls == ["split", "a", "b", "c", "d"]              # one conversation, empty memory
    assert r["usage"]["tokens_in"] == 500 and len(r["combinations"]) == 4
    assert r["id_column"] == "id" and r["validation_scheme"]["n_test"] == 150


def test_agent_commands_are_applied_and_failing_ones_dropped(run):
    _, fake, res, _, _ = run
    dec = json.loads((res.run_dir / "decisions.json").read_text())
    assert [c["command"] for c in dec["commands"]] == ["replace_values"]
    turn_b = fake.prompts[fake.calls.index("b")]
    assert "FAILED" in turn_b and "nonexistent" in turn_b
    log = json.loads((res.run_dir / "cleaning_log.json").read_text())
    assert any(e["action"] == "drop_column" and e["column"] == "const" for e in log)


def test_test_rows_never_reach_the_agent_or_the_statistics(run):
    s, fake, res, _, _ = run
    df = pd.read_csv(s.train_path, dtype=str, keep_default_na=False)
    split = json.loads((res.run_dir / "split.json").read_text())
    profile = json.loads((res.run_dir / "profile.json").read_text())
    assert profile["dataset"]["profile_rows"] == len(df) - split["n_test"]
    assert profile["columns"]["id"]["unique"] == len(df) - split["n_test"]
    assert len(profile["examples"]) == 10


def test_chunked_and_one_shot_prediction_are_identical(run):
    s, _, res, _, tmp = run
    new = make_dataset(700, seed=5).drop(columns="label")
    path = tmp / "new.csv"
    new.to_csv(path, index=False)
    out = classify_csv(res.model_path, path, chunksize=97)
    assert out["output_path"].endswith("new_predictions.csv") and out["rows"] == 700
    pred = pd.read_csv(out["output_path"], dtype=str)
    assert list(pred.columns) == ["id", "label"] and pred["id"].tolist() == new["id"].tolist()
    one_shot = Predictor.load(res.model_path).predict(pd.read_csv(path, dtype=str, keep_default_na=False))
    assert pred["label"].tolist() == list(one_shot)
    assert sum(out["distribution"].values()) == 700
    truth = make_dataset(700, seed=5)["label"]
    assert (pred["label"] == truth).mean() > 0.8


def test_memory_file_comment_and_retrieval_in_a_later_run(run):
    s, _, res, _, tmp = run
    files = list((tmp / "memory").glob("*.csv"))
    assert len(files) == 1 and files[0].stem == res.run_id
    assert save_comment(s, res.run_id, "users were happy")
    path2 = tmp / "other.csv"
    make_dataset(1200, seed=9).to_csv(path2, index=False)
    s2 = type(s)(**{**s.__dict__, "train_path": str(path2), "use_case": "send customer requests to the right team"})
    fake2 = FakeLLM()
    res2 = run_pipeline(s2, llm_client=fake2)
    assert fake2.calls[:3] == ["split", "terms", "a"]
    turn_a = fake2.prompts[fake2.calls.index("a")]
    assert "Route customer requests to departments." in turn_a and "users were happy" in turn_a
    assert len(res2.report["memory"]["lines_used"]) == 1
    assert len(list((tmp / "memory").glob("*.csv"))) == 2
    # same file again -> same test part -> its earlier test results are hidden from the agent
    fake3 = FakeLLM()
    run_pipeline(s, llm_client=fake3)
    turn_a3 = fake3.prompts[fake3.calls.index("a")]
    assert "test results hidden" in turn_a3 and "users were happy" not in turn_a3


def test_failing_llm_completes_with_defaults(settings):
    res = run_pipeline(settings, llm_client=FakeLLM(fail=True))
    r = res.report
    assert r["verdict"]["color"] in ("green", "yellow", "red")
    assert r["chosen"]["chosen_by"] == "selection rule"
    assert {c["estimator"] for c in r["candidates"]} == {"LGBMClassifier", "CatBoostClassifier", "LogisticRegression"}
    assert any("LLM step failed, defaults used" in n for n in r["notes"]) and r["llm_failed_steps"]


def test_invalid_api_key_completes_with_defaults(settings):
    settings.base_url, settings.api_key = "http://127.0.0.1:9/v1", "invalid"   # nothing listens there
    res = run_pipeline(settings)
    assert any("LLM step failed" in n for n in res.report["notes"])
    assert res.model_path.exists()


def test_cost_limit_falls_back_to_defaults(settings):
    settings.max_cost_usd, settings.price_in_per_m = 0.01, 500.0
    fake = FakeLLM()
    res = run_pipeline(settings, llm_client=fake)
    assert res.report["usage"]["cost_usd"] <= 0.01
    assert any("cost limit" in n for n in res.report["notes"])
    assert "a" not in fake.calls


def test_missing_key_and_bad_inputs_stop_early(settings):
    settings.api_key = ""
    with pytest.raises(ValueError, match="API key"):
        run_pipeline(settings)
    settings.api_key, settings.target = "k", "nope"
    with pytest.raises(ValueError, match="Target column"):
        run_pipeline(settings, llm_client=FakeLLM())


def test_custom_code_falls_back_to_the_template_when_it_fails(settings):
    script = dict(DEFAULT_SCRIPT)
    script["c"] = {"candidates": [
        {"estimator": "DecisionTreeClassifier", "reason": "r", "init_params": {"bogus": 1},
         "search_space": {"max_depth": {"type": "int", "low": 9, "high": 3}},
         "custom_code": "def build_model(params):\n    raise RuntimeError('broken')\n"},
        {"estimator": "ExtraTreesClassifier", "reason": "r", "init_params": {"n_estimators": 30},
         "search_space": None,
         "custom_code": "def prepare(X):\n    X['amount_sq'] = X['amount'] ** 2\n    return X\n"}]}
    script["d"] = {"chosen": "ExtraTreesClassifier", "rule": "weighted", "reason": "r", "concerns": [],
                   "memory_note": "n", "use_case_summary": "u"}
    res = run_pipeline(settings, llm_client=FakeLLM(script))
    notes = " ".join(res.report["notes"])
    assert "custom_code failed" in notes and "search space rejected" in notes and "bogus" in notes
    assert res.report["chosen"]["rule"] == "weighted"
    p = Predictor.load(res.model_path)                  # custom prepare survives save/load
    new = make_dataset(50, seed=3).drop(columns="label")
    assert len(p.predict(new)) == 50 and p.model.prepare is not None


def test_time_split_and_invalid_final_choice(settings):
    script = dict(DEFAULT_SCRIPT)
    script["split"] = {"time_column": "start", "reason": "start orders the records"}
    script["d"] = {"chosen": "NotAModel", "rule": "argmax"}
    script["retry"] = {"chosen": "NotAModel", "rule": "argmax"}
    res = run_pipeline(settings, llm_client=FakeLLM(script))
    assert res.report["validation_scheme"]["order"] == "time"
    assert res.report["chosen"]["chosen_by"] == "selection rule"
    pick = json.loads((res.run_dir / "tuning.json").read_text())["selection_rule_pick"]
    assert (res.report["chosen"]["estimator"], res.report["chosen"]["rule"]) == (pick["estimator"], pick["rule"])


def test_large_file_sampling_keeps_rare_classes_and_weights(tmp_path):
    from agentic_automl.data.ingest import ingest

    rng = np.random.default_rng(0)
    n = 20000
    y = rng.choice(["a", "b", "c"], n, p=[0.9, 0.095, 0.005])
    path = tmp_path / "big.csv"
    pd.DataFrame({"x": rng.normal(size=n).round(3), "y": y}).to_csv(path, index=False)
    ing = ingest(str(path), "y", max_train_rows=3000, profile_rows=1000, chunksize=3000, seed=1)
    kept = ing.y.value_counts()
    assert len(ing.y) == 3000 and kept["c"] == (y == "c").sum()
    assert len(ing.profile_raw) == 1000 and ing.n_rows_seen == n
    est = pd.Series(ing.weights).groupby(ing.y.to_numpy()).sum()
    assert np.allclose(est.sort_index().to_numpy(), pd.Series(y).value_counts().sort_index().to_numpy())
