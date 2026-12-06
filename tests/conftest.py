"""Shared fixtures: a small messy dataset and a scripted fake LLM (OpenAI-compatible shape)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def make_dataset(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    kind = rng.choice(["A", "B", "C"], n, p=[0.6, 0.3, 0.1])
    amount = rng.gamma(2.0, 50.0, n) + (kind == "B") * 150
    age = rng.integers(18, 80, n).astype(float)
    age[rng.random(n) < 0.05] = -999                       # sentinel
    start = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    label = np.where(kind == "B", "high", np.where(amount > 120, "mid", "low"))
    flip = rng.random(n) < 0.05
    label[flip] = rng.choice(["low", "mid", "high"], flip.sum())
    df = pd.DataFrame({
        "id": [f"R{i:06d}" for i in range(n)],
        "kind": kind,
        "amount": [f"{v:.2f}".replace(".", ",") for v in amount],      # decimal comma
        "zip": [f"{z:05d}" for z in rng.integers(100, 99999, n)],      # leading zeros
        "age": [str(int(a)) for a in age],
        "active": rng.choice(["yes", "no"], n),
        "start": [d.strftime("%d.%m.%Y") if i % 2 else d.strftime("%Y-%m-%d") for i, d in enumerate(start)],
        "const": "x",
        "label": label,
    })
    df.loc[rng.random(n) < 0.03, "kind"] = ""
    return df


@pytest.fixture()
def dataset_path(tmp_path):
    p = tmp_path / "train.csv"
    make_dataset().to_csv(p, index=False)
    return p


class FakeLLM:
    """Answers by turn. `script` maps a step keyword to a JSON-able answer or a callable."""

    def __init__(self, script: dict | None = None, fail: bool = False, tokens: int = 100):
        self.script = script or {}
        self.fail = fail
        self.tokens = tokens
        self.calls: list[str] = []
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _step(self, text: str) -> str:
        for key, name in (("TURN A", "a"), ("TURN B", "b"), ("TURN C", "c"), ("TURN D", "d"),
                          ("First decision", "split"), ("search terms", "terms"),
                          ("Your answer was invalid", "retry")):
            if key in text[:400]:
                return name
        return "?"

    def _create(self, **kw):
        if self.fail:
            raise RuntimeError("provider down")
        text = kw["messages"][-1]["content"]
        step = self._step(text)
        self.calls.append(step)
        self.prompts.append(text)
        ans = self.script.get(step, DEFAULT_SCRIPT.get(step, {}))
        if callable(ans):
            ans = ans(text, self)
        content = ans if isinstance(ans, str) else json.dumps(ans)
        usage = SimpleNamespace(prompt_tokens=self.tokens, completion_tokens=self.tokens, model_extra={})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage)


DEFAULT_SCRIPT = {
    "split": {"time_column": None, "reason": "no event time"},
    "terms": {"terms": ["routing", "Weiterleitung", "customer", "Kunde", "requests"]},
    "a": {"column_roles": {"id_columns": ["id"], "ignore_columns": [], "keep_columns": []},
          "commands": [
              {"command": "replace_values", "column": "age", "values": [-999], "replacement": None,
               "reason": "-999 is a sentinel (5% of rows, below p1)"},
              {"command": "drop_column", "column": "nonexistent", "reason": "test of a failing command"}],
          "notes": ["age uses -999 for unknown"]},
    "b": {"column_roles": {"id_columns": ["id"], "ignore_columns": [], "keep_columns": []},
          "commands": [
              {"command": "replace_values", "column": "age", "values": [-999], "replacement": None,
               "reason": "-999 is a sentinel"}],
          "notes": ["age uses -999 for unknown"]},
    "c": {"candidates": [
        {"estimator": "LGBMClassifier", "reason": "mixed types", "init_params": {"n_estimators": 60},
         "search_space": {"num_leaves": {"type": "int", "low": 4, "high": 16}}, "custom_code": None},
        {"estimator": "LogisticRegression", "reason": "linear baseline", "init_params": {},
         "search_space": None, "custom_code": None}]},
    "d": {"chosen": "LGBMClassifier", "rule": "argmax", "reason": "best macro-F1", "concerns": [],
          "memory_note": "Gradient boosting beat the linear model on a small mixed-type table.",
          "use_case_summary": "Route customer requests to departments."},
}


@pytest.fixture()
def fake_llm():
    return FakeLLM()


@pytest.fixture()
def settings(tmp_path, dataset_path):
    from agentic_automl.config import Settings

    return Settings(train_path=str(dataset_path), target="label", api_key="test", llm_cache=False,
                    runs_dir=str(tmp_path / "runs"), memory_dir=str(tmp_path / "memory"),
                    tuning_max_trials=3, tuning_patience=2, use_case="route customer requests to departments")
