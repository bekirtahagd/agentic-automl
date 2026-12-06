"""The single LLM agent: one conversation per run (search terms, turns A-D).

The agent only decides; code validates (pydantic + checks) and executes. Between turns code
adds compact summaries as user messages, never raw tables.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from ..llm.client import LLMClient
from ..schemas import DataDecisions, FinalChoice, ModelChoice, SearchTerms, SplitDecision

SYSTEM = """You are an experienced data scientist preparing tabular data for a classifier and choosing models.
Rules:
- Justify every action with evidence from the statistics you are given (cite the numbers).
- Only use the commands and estimators offered to you. Never invent columns, commands or estimators.
- Prefer few, well-founded actions; default rules already handle the routine cases.
- Avoid target leakage: drop columns that are only known after the outcome or that encode the target.
- Memory lines from earlier runs come from other datasets and use cases: transfer only lessons that plausibly apply.
- Be brief: every "reason" is one short sentence, and you do not think aloud. Long answers cost time.
- Answer with one JSON object matching the schema in the latest message. No prose, no code fences."""

COMMANDS = """COMMANDS (fitted on training rows only; executed by code):
- drop_column {column}
- drop_rows {column, op: ==|!=|<|<=|>|>=|isna|in, value} training rows only; rejected if > 5% of rows
- set_type {column, type: numeric|categorical|datetime|boolean|text, decimal?: dot|comma, format?: strptime, unit?}
- replace_values {column, values: [...], replacement: null|value}  e.g. sentinels -> null
- map_values {column, mapping: {old: new}}  merge spellings/categories
- handle_missing {column, strategy: keep_nan|median|mean|mode|constant|indicator|drop_rows, value?}
- handle_outliers {column, strategy: none|clip|drop_rows, lower?: 0.01, upper?: 0.99} (quantiles)
- ordinal {column, order: [...]}
- scaling {strategy: none|standard|minmax|robust, overrides?: {column: strategy}} (scale-sensitive models only)
DEFAULT RULES (always applied first): drop constant, duplicate and row-ID columns; >=98% missing -> missing
indicator only; rare categories (<10 rows or beyond top 200) -> __other__; NaN kept for models that allow it,
else median/__missing__ + indicator; no outlier handling; standard scaling; date parts (year, month,
day-of-week, days since epoch) + pairwise date differences; text -> length and word count.
To stop a default from dropping a column, list it in column_roles.keep_columns."""

SCHEMA_A = """SCHEMA DataDecisions:
{"column_roles": {"id_columns": [str], "ignore_columns": [str], "keep_columns": [str]},
 "commands": [{"command": str, "column": str, "reason": str, ...params}],
 "notes": [str] (<= 5 short lines)}
EXAMPLE:
{"column_roles": {"id_columns": ["order_id"], "ignore_columns": [], "keep_columns": []},
 "commands": [{"command": "replace_values", "column": "age", "values": [-999], "replacement": null,
   "reason": "-999 is 4.1% of values and far below p1=18: a sentinel"}],
 "notes": ["created_at spans 2019-2023 and orders the records"]}"""

SCHEMA_C = """SCHEMA ModelChoice:
{"candidates": [{"estimator": catalog name, "reason": str, "init_params": {},
  "search_space": {param: {"type": "int"|"float"|"categorical", "low": num, "high": num, "log": bool, "choices": [...]}} | null,
  "custom_code": str|null}]}  1-3 candidates. search_space null = default space.
init_params and search_space keys must be constructor parameters of that estimator. Sample weights
for the class imbalance are already passed to fit, so do not set class weights. Boosters use early stopping.
custom_code only if the data format requires it: Python defining build_model(params) -> estimator and/or
prepare(X: pandas.DataFrame) -> DataFrame. Prefer the catalog code.
EXAMPLE:
{"candidates": [{"estimator": "LGBMClassifier", "reason": "many categoricals, 60k rows", "init_params": {},
  "search_space": null, "custom_code": null}]}"""

SCHEMA_D = """SCHEMA FinalChoice:
{"chosen": candidate estimator name, "rule": "argmax"|"weighted", "reason": str, "concerns": [str],
 "memory_note": "1-3 sentences of transferable lessons, no column names",
 "use_case_summary": "one sentence"}
EXAMPLE:
{"chosen": "CatBoostClassifier", "rule": "weighted", "reason": "highest validation macro-F1 with the weighted rule, small train/val gap",
 "concerns": [], "memory_note": "With many high-cardinality categoricals and strong imbalance, CatBoost beat LightGBM by 3 points.",
 "use_case_summary": "Route customer requests to the responsible department."}"""


class Agent:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM}]

    def _ask(self, step: str, text: str, schema: Any, validate: Callable[[Any], None] | None = None) -> Any:
        self.messages.append({"role": "user", "content": text})
        res = self.llm.complete_json(step, schema, self.messages, validate)
        if res is None:
            # keep the conversation consistent for later turns
            self.messages.append({"role": "assistant", "content": "{}"})
        return res

    def search_terms(self, use_case: str, info: str) -> list[str] | None:
        text = ("Before we start: turn this use case and information into 5-10 search terms for finding "
                "similar earlier runs. Include German and English synonyms.\n"
                f"USE CASE: {use_case or '-'}\nINFO: {info or '-'}\n"
                'SCHEMA: {"terms": [str]}  EXAMPLE: {"terms": ["routing", "Weiterleitung", "ticket", "department"]}')
        res = self._ask("search_terms", text, SearchTerms)
        return res.terms if res else None

    def split_decision(self, schema_text: str, use_case: str, info: str,
                       date_columns: list[str]) -> SplitDecision | None:
        text = ("First decision, from the schema and the user context only (no target statistics yet): "
                "should the data be split by time or stratified at random? Choose a time column only if it "
                "is a record-creation or event time that orders the records and the model will be used on "
                "newer records; otherwise null. 10% of the rows are then reserved as an untouched test part "
                "(the newest 10% for a time split).\n"
                f"USE CASE: {use_case or '-'}\nADDITIONAL INFORMATION: {info or '-'}\n"
                f"COLUMNS (name | type | missing | unique | range):\n{schema_text}\n"
                'SCHEMA: {"time_column": str|null, "reason": str}  '
                'EXAMPLE: {"time_column": null, "reason": "no column records when a row was created"}')
        allowed = set(date_columns)

        def check(d: SplitDecision) -> None:
            if d.time_column is not None and d.time_column not in allowed:
                raise ValueError(f"time_column must be null or one of the datetime columns {sorted(allowed)}")
        return self._ask("split", text, SplitDecision, check)

    def turn_a(self, use_case: str, info: str, memory_lines: list[str], profile_text: str,
               columns: list[str], split_note: str = "") -> DataDecisions | None:
        mem = "\n".join(memory_lines) if memory_lines else "(no similar earlier runs)"
        text = (f"TURN A: data decisions. {split_note}\nUSE CASE: {use_case or '-'}\nADDITIONAL INFORMATION: {info or '-'}\n"
                f"MEMORY OF SIMILAR EARLIER RUNS (other datasets; transfer only what plausibly applies):\n{mem}\n\n"
                f"DATA PROFILE:\n{profile_text}\n\n{COMMANDS}\n\n{SCHEMA_A}")
        cols = set(columns)

        def check(d: DataDecisions) -> None:
            r = d.column_roles
            bad = [c for c in ([r.time_column] if r.time_column else []) + r.id_columns + r.ignore_columns
                   + r.keep_columns if c not in cols]
            if bad:
                raise ValueError(f"unknown columns in column_roles: {bad}")
        return self._ask("turn_a", text, DataDecisions, check)

    def turn_b(self, dry_run: list[dict[str, Any]], columns: list[str]) -> DataDecisions | None:
        lines = []
        for r in dry_run:
            s = f"#{r['index']} {r['command']} {r.get('column') or ''}: " + ("OK" if r["valid"] else f"FAILED {r['error']}")
            s += f", rows affected {r.get('rows_affected', 0)}"
            if "parse_rate" in r:
                s += f", parse rate {r['parse_rate']:.1%}"
            if r.get("examples"):
                s += f", e.g. {r['examples']}"
            if r.get("unmapped_values"):
                s += f", unmapped {r['unmapped_values']}"
            lines.append(s)
        text = ("TURN B: dry-run report of your commands on the profiling sample:\n" + "\n".join(lines) +
                "\nReturn the final DataDecisions (same schema): keep only commands the evidence supports, "
                "fix failed ones. Commands that still fail will be dropped.")
        cols = set(columns)

        def check(d: DataDecisions) -> None:
            r = d.column_roles
            bad = [c for c in ([r.time_column] if r.time_column else []) + r.id_columns + r.ignore_columns
                   + r.keep_columns if c not in cols]
            if bad:
                raise ValueError(f"unknown columns in column_roles: {bad}")
        return self._ask("turn_b", text, DataDecisions, check)

    def turn_c(self, summary: dict[str, Any], catalog_lines: list[str], spaces: dict[str, Any],
               catalog_names: set[str], max_candidates: int) -> ModelChoice | None:
        text = ("TURN C: choose up to 3 models.\nDATA AFTER CLEANING:\n" + json.dumps(summary, default=str) +
                "\nCATALOG (name | description | flags):\n" + "\n".join(catalog_lines) +
                "\nDEFAULT SEARCH SPACES:\n" + json.dumps(spaces, separators=(",", ":")) +
                f"\n\n{SCHEMA_C}")

        def check(m: ModelChoice) -> None:
            bad = [c.estimator for c in m.candidates if c.estimator not in catalog_names]
            if bad:
                raise ValueError(f"not in the catalog: {bad}")
            if len(m.candidates) > max_candidates:
                raise ValueError(f"at most {max_candidates} candidates")
        return self._ask("turn_c", text, ModelChoice, check)

    def turn_d(self, results: str, min_quality: float | None, combos: set[tuple[str, str]]) -> FinalChoice | None:
        mq = f"{min_quality:.0%} balanced accuracy" if min_quality is not None else "not set"
        text = (f"TURN D: tuning results on the validation data (sample-weighted). Each candidate is shown with "
                f"two decision rules on the same validation probabilities: argmax = argmax(p); weighted = "
                f"argmax(p*w) with tuned class weights.\n{results}\n"
                f"Minimum quality: {mq}.\nSELECTION RULE: if a minimum is set and at least one combination "
                "reaches it, take the highest macro-F1 among those; if none reaches it, the highest balanced "
                "accuracy; without a minimum, the highest macro-F1. Deviate only with a stated reason "
                "(e.g. overfitting).\nChoose exactly one model and one rule (no ensembles), explain why, name "
                f"concerns (overfitting, suspicious dominant features), and write the memory note.\n\n{SCHEMA_D}")

        def check(f: FinalChoice) -> None:
            if (f.chosen, f.rule) not in combos:
                raise ValueError(f"chosen/rule must be one of {sorted(combos)}")
        return self._ask("turn_d", text, FinalChoice, check)
