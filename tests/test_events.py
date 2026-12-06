"""Live event log (events.jsonl) and its reading API."""

import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd

import pytest
from conftest import FakeLLM, make_dataset

from agentic_automl.cli import format_event
from agentic_automl.config import Settings
from agentic_automl.events import (EVENT_TYPES, summarize, EventLog, EventReader, latest_run, list_runs, read_events,
                                   run_status)
from agentic_automl.pipeline import run_pipeline
from agentic_automl.llm.client import LLMClient
from agentic_automl.schemas import DataDecisions
from agentic_automl.train import tune

COMMON = {"v", "seq", "ts", "elapsed_s", "run_id", "type", "stage"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from agentic_automl.config import Settings

    tmp = tmp_path_factory.mktemp("ev")
    path = tmp / "train.csv"
    make_dataset().to_csv(path, index=False)
    s = Settings(train_path=str(path), target="label", api_key="sk-secret-key-123", llm_cache=False,
                 runs_dir=str(tmp / "runs"), memory_dir=str(tmp / "memory"), tuning_max_trials=3,
                 tuning_patience=2, use_case="route customer requests")
    live: list[dict] = []
    res = run_pipeline(s, None, llm_client=FakeLLM(), event_cb=live.append)
    return s, res, live, tmp


def test_events_file_follows_the_schema(run):
    s, res, live, _ = run
    ev = read_events(res.run_dir)
    assert ev == live                                   # file and in-process callback agree
    assert [e["seq"] for e in ev] == list(range(1, len(ev) + 1))
    for e in ev:
        assert e["type"] in EVENT_TYPES and e["v"] == 1 and e["run_id"] == res.run_id
        assert set(e) == COMMON | set(EVENT_TYPES[e["type"]]), e["type"]
    assert ev[0]["type"] == "run_started" and ev[-1]["type"] == "run_finished"
    stages = [e["stage"] for e in ev if e["type"] == "stage"]
    assert stages == ["Analysing data", "Cleaning data", "Choosing models", "Tuning models", "Final training", "Done"]
    assert "sk-secret-key-123" not in (res.run_dir / "events.jsonl").read_text()


def test_llm_calls_carry_answers_tokens_and_costs(run):
    _, res, _, _ = run
    calls = read_events(res.run_dir, types=["llm_call"])
    assert [c["step"] for c in calls] == ["split", "turn_a", "turn_b", "turn_c", "turn_d"]
    assert all(c["tokens_in"] == 100 and c["tokens_out"] == 100 and c["response"] for c in calls)
    assert json.loads(calls[-1]["response"])["chosen"] == "LGBMClassifier"
    assert calls[-1]["totals"]["tokens_in"] == res.report["usage"]["tokens_in"] == 500
    assert len(read_events(res.run_dir, types=["llm_start"])) == 5


def test_tuning_trials_and_decisions_are_logged(run):
    _, res, _, _ = run
    trials = read_events(res.run_dir, types=["trial"])
    assert {t["estimator"] for t in trials} == {"LGBMClassifier", "LogisticRegression"}
    assert all(t["max_trials"] == 3 and 1 <= t["trial"] <= 3 for t in trials)
    starts = read_events(res.run_dir, types=["trial_start", "fold_start"])
    assert starts[0]["type"] == "trial_start" and starts[0]["trial"] == 1
    assert starts[1]["type"] == "fold_start" and starts[1]["fold"] == 1
    done = read_events(res.run_dir, types=["candidate_done"])
    assert all(d["best"]["macro_f1"] > 0 for d in done)
    steps = [d["step"] for d in read_events(res.run_dir, types=["decision"])]
    assert steps == ["split", "data", "models", "final"]


def test_status_summary_and_run_listing(run):
    _, res, _, tmp = run
    st = run_status(res.run_dir)
    assert st["state"] == "done" and st["progress"] == 1.0 and st["stage"] == "Done"
    assert st["llm"]["calls"] == 5 and st["llm"]["tokens_out"] == 500 and st["llm"]["running"] is None
    assert st["tuning"]["LGBMClassifier"]["status"] == "done"
    assert st["result"]["chosen"]["estimator"] == "LGBMClassifier"
    assert set(st["stage_times_s"]) >= {"Analysing data", "Tuning models"}
    assert latest_run(tmp / "runs") == res.run_dir and list_runs(tmp / "runs")[0]["state"] == "done"
    assert all(format_event(e) is None or isinstance(format_event(e), str) for e in read_events(res.run_dir))


def test_reader_is_incremental_and_skips_partial_lines(tmp_path):
    log = EventLog(tmp_path, "r1")
    log.emit("note", message="a")
    rd = EventReader(tmp_path)
    assert [e["message"] for e in rd.poll()] == ["a"] and rd.poll() == []
    with log.path.open("a") as f:
        f.write('{"v": 1, "seq": 2, "type": "no')           # being written right now
    assert rd.poll() == [] and len(read_events(tmp_path)) == 1
    with log.path.open("a") as f:
        f.write('te", "message": "b"}\n')
    assert [e["message"] for e in rd.poll()] == ["b"]


def test_failed_run_writes_run_failed(tmp_path, dataset_path):
    from agentic_automl.config import Settings

    s = Settings(train_path=str(dataset_path), target="label", api_key="x", llm_cache=False,
                 runs_dir=str(tmp_path / "runs"), memory_dir=str(tmp_path / "m"), tuning_max_trials=2)

    def boom(stage, frac, detail):
        if stage == "Choosing models":
            raise RuntimeError("stopped by test")
    with pytest.raises(RuntimeError):
        run_pipeline(s, boom, llm_client=FakeLLM())
    st = run_status(latest_run(tmp_path / "runs"))
    assert st["state"] == "failed" and "stopped by test" in st["error"]


def test_llm_failure_is_visible(tmp_path, settings):
    res = run_pipeline(settings, None, llm_client=FakeLLM(fail=True))
    st = run_status(res.run_dir)
    assert st["llm"]["errors"] >= 1 and st["warnings"] and st["state"] == "done"
    assert any("defaults used" in n for n in st["notes"])


def test_eta_during_tuning_and_after_the_run(run):
    _, res, _, _ = run
    ev = read_events(res.run_dir)
    assert run_status(res.run_dir)["eta"]["remaining_s"] == 0.0
    first_trial = next(i for i, e in enumerate(ev) if e["type"] == "trial")
    assert summarize(ev[: first_trial + 1])["eta"] is None
    second_trial = next(i for i, e in enumerate(ev) if i > first_trial and e["type"] == "trial")
    eta = summarize(ev[: second_trial + 1])["eta"]
    assert eta["method"] == "tuning" and eta["remaining_s"] > 0 and eta["finish_at"]
    early = summarize(ev[:3])
    assert early["state"] == "running" and early["eta"] is None


def test_clock_advances_without_new_events_and_budget_is_separate_from_eta():
    ev = [{"type": "run_started", "elapsed_s": 0, "ts": "2026-12-05T17:00:00+01:00",
           "settings": {"max_minutes": 10}, "stage": ""},
          {"type": "stage", "elapsed_s": 60, "ts": "2026-12-05T17:01:00+01:00", "stage": "Cleaning data",
           "progress": 0.2}]
    st = summarize(ev, now=datetime.fromisoformat("2026-12-05T17:02:30+01:00"))
    assert st["elapsed_s"] == 150
    assert st["seconds_since_update"] == 90
    assert st["budget_remaining_s"] == 450
    assert st["eta"] is None


def test_provider_error_redacts_the_key_before_truncation(tmp_path):
    key = "synthetic-api-key-for-redaction"

    def fail(**kwargs):
        raise RuntimeError(f"{'x' * 110}{key}")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
    seen = []
    events = EventLog(tmp_path, "credentials", seen.append, api_key=key)
    llm = LLMClient(Settings(api_key=key, llm_cache=False), tmp_path, client=client, events=events)
    assert llm.complete_json("turn_a", DataDecisions, [{"role": "user", "content": "test"}]) is None
    assert "[redacted]" in next(e["error"] for e in seen if e["type"] == "llm_error")
    for path in (events.path, llm.log_path):
        assert key[:8] not in path.read_text(encoding="utf-8")


def test_same_input_in_the_same_second_gets_distinct_run_ids(tmp_path, monkeypatch):
    from agentic_automl import pipeline

    fixed = datetime.fromisoformat("2026-12-05T17:00:00")
    monkeypatch.setattr(pipeline, "datetime", SimpleNamespace(now=lambda: fixed))
    settings = Settings(train_path="input.csv", target="target", api_key="x", runs_dir=str(tmp_path))

    def interrupt(*args):
        raise KeyboardInterrupt

    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            pipeline.run_pipeline(settings, interrupt, llm_client=FakeLLM())
    logs = [read_events(folder) for folder in tmp_path.iterdir()]
    assert len(logs) == 2
    assert all([e["seq"] for e in log] == [1, 2, 3] for log in logs)
    assert len({log[0]["run_id"] for log in logs}) == 2


def test_pruned_trial_cannot_be_reported_as_best(monkeypatch):
    y = np.array([0, 1])
    weights = np.ones(2)
    folds = [
        tune.Fold(frame, y, weights, frame, y, weights, [], {}, {})
        for frame in (pd.DataFrame({"fold": [0, 0]}), pd.DataFrame({"fold": [1, 1]}))
    ]

    def fit(entry, params, X, *args, **kwargs):
        probability = 0.9 if "tuned" in params else (0.99 if X.iloc[0, 0] == 0 else 0.51)
        proba = np.array([[probability, 1 - probability], [1 - probability, probability]])
        return SimpleNamespace(best_iteration=None, predict_proba=lambda frame: proba), 0.01

    monkeypatch.setattr(tune, "fit_model", fit)
    monkeypatch.setattr(tune.optuna.pruners, "MedianPruner",
                        lambda **_: optuna.pruners.ThresholdPruner(upper=0.05))
    spec = tune.CandidateSpec(SimpleNamespace(name="SyntheticClassifier"), "synthetic", {},
                              {"tuned": {"type": "int", "low": 1, "high": 2}})
    trials = []

    def event(kind, **fields):
        if kind == "trial":
            trials.append(fields)

    tune.tune_candidate(spec, folds, 2, seed=42, time_budget=None, patience=2, max_trials=2, on_event=event)
    assert trials[1]["state"] == "PRUNED" and trials[1]["loss"] is None
    assert not trials[1]["is_best"] and trials[1]["best_loss"] == trials[0]["loss"]
