import json

from conftest import FakeLLM

from agentic_automl.config import Settings
from agentic_automl.llm.client import LLMClient
from agentic_automl.memory.store import RunStore, memory_line
from agentic_automl.runtime.catalog import build_catalog
from agentic_automl.schemas import RunRecord, SearchTerms


def test_catalog_filter():
    cat = build_catalog()
    names = set(cat)
    assert {"LGBMClassifier", "XGBClassifier", "CatBoostClassifier", "LogisticRegression",
            "RandomForestClassifier", "SVC", "KNeighborsClassifier"} <= names
    for bad in ("VotingClassifier", "StackingClassifier", "OneVsRestClassifier", "CalibratedClassifierCV",
                "LabelPropagation", "DummyClassifier", "LinearSVC", "SelfTrainingClassifier"):
        assert bad not in names
    assert cat["LGBMClassifier"].allow_nan and cat["LGBMClassifier"].native_cat == "lightgbm"
    assert cat["LogisticRegression"].scale_sensitive and not cat["LogisticRegression"].allow_nan
    assert not cat["KNeighborsClassifier"].sample_weight


def client(tmp_path, fake, **kw):
    s = Settings(api_key="k", llm_cache=False, **kw)
    return LLMClient(s, tmp_path, client=fake)


def test_retry_feeds_back_the_error_then_succeeds(tmp_path):
    answers = iter(["not json", '```json\n{"terms": ["a", "b"]}\n```'])
    fake = FakeLLM({"terms": lambda t, f: next(answers), "retry": lambda t, f: next(answers)})
    llm = client(tmp_path, fake)
    msgs = [{"role": "user", "content": "search terms please"}]
    out = llm.complete_json("search_terms", SearchTerms, msgs)
    assert out.terms == ["a", "b"] and fake.calls == ["terms", "retry"]
    assert msgs[-1]["role"] == "assistant" and len(msgs) == 2
    lines = [json.loads(x) for x in (tmp_path / "llm_log.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["tokens_in"] == 100 and "cost_usd" in lines[0]


def test_gives_up_after_two_retries(tmp_path):
    fake = FakeLLM({"terms": "nope", "retry": "nope"})
    llm = client(tmp_path, fake)
    assert llm.complete_json("search_terms", SearchTerms, [{"role": "user", "content": "search terms"}]) is None
    assert len(fake.calls) == 3 and "defaults used" in llm.notes[0]


def test_cost_limit_skips_the_call(tmp_path):
    fake = FakeLLM()
    llm = client(tmp_path, fake, max_cost_usd=0.01, price_in_per_m=1000.0)
    big = [{"role": "user", "content": "search terms " + "x" * 4000}]
    assert llm.complete_json("search_terms", SearchTerms, big) is None
    assert fake.calls == [] and "cost limit" in llm.notes[0] and llm.cost == 0.0


def test_provider_error_becomes_default(tmp_path):
    llm = client(tmp_path, FakeLLM(fail=True))
    assert llm.complete_json("x", SearchTerms, [{"role": "user", "content": "search terms"}]) is None
    assert "LLM step failed, defaults used" in llm.notes[0]


def rec(run_id, use_case, note, **kw):
    base = dict(run_id=run_id, timestamp="2026-01-01T00:00:00", data_file="f.csv", target="t",
                use_case=use_case, use_case_summary=use_case, agent_note=note, n_rows_used=1000, n_cols=10,
                n_categorical=5, n_classes=3, imbalance_ratio=5.0, missing_share=0.1,
                chosen_model="LGBMClassifier", test_balanced_accuracy=0.9, best_params={"a": 1},
                candidates=[{"estimator": "LGBMClassifier"}], cleaning_summary={"drop_column": 2})
    base.update(kw)
    return RunRecord(**base)


def test_memory_one_file_per_run_search_and_comment(tmp_path):
    store = RunStore(tmp_path / "mem")
    store.append(rec("r1", "route customer requests to departments", "Boosting beat linear models."))
    store.append(rec("r2", "predict machine failure from sensor data", "Scaling mattered.", n_rows_used=10**6))
    store.append(rec("r3", "Kundenanfragen an Abteilungen weiterleiten", "CatBoost was best.",
                     test_fingerprint="same"))
    assert len(list((tmp_path / "mem").glob("*.csv"))) == 3
    assert store.update_comment("r1", "worked well in production")
    props = {"n_rows_used": 1200, "n_cols": 10, "n_categorical": 5, "n_classes": 3, "imbalance_ratio": 4,
             "missing_share": 0.1}
    hits = store.search(["customer", "requests", "Kundenanfragen", "departments"], props, top_k=2,
                        test_fingerprint="same")
    assert {h["run_id"] for h in hits} == {"r1", "r3"}
    assert hits[0]["best_params"] == {"a": 1}                     # JSON cells are decoded
    lines = {h["run_id"]: memory_line(h) for h in hits}
    assert "worked well in production" in lines["r1"] and "test BA 0.900" in lines["r1"]
    assert "test results hidden" in lines["r3"] and "test BA" not in lines["r3"]


def test_catboost_parameters_are_accepted_and_unknown_ones_dropped():
    from agentic_automl.train.tune import validate_init, validate_space

    cat = build_catalog()
    init, notes = validate_init(cat["CatBoostClassifier"], {"depth": 6, "iterations": 300, "bogus": 1})
    assert init == {"depth": 6, "iterations": 300} and "bogus" in notes[0]
    space, notes = validate_space(cat["CatBoostClassifier"], {"depth": {"type": "int", "low": 4, "high": 8}})
    assert "depth" in space and notes == []
    init, notes = validate_init(cat["XGBClassifier"], {"class_weight": "balanced", "max_depth": 5})
    assert init == {"max_depth": 5} and "class_weight" in notes[0]


def test_answer_length_is_capped(tmp_path):
    seen = {}
    fake = FakeLLM()
    orig = fake.chat.completions.create
    fake.chat.completions.create = lambda **kw: (seen.update(kw), orig(**kw))[1]
    llm = client(tmp_path, fake)
    llm.complete_json("search_terms", SearchTerms, [{"role": "user", "content": "search terms"}])
    assert seen["max_tokens"] == 6000 and seen["extra_body"]["reasoning"] == {"effort": "low"}
