"""Pydantic models for everything the LLM returns, plus the result records."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CommandName = Literal["drop_column", "drop_rows", "set_type", "replace_values", "map_values",
                      "handle_missing", "handle_outliers", "ordinal", "scaling"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Command(_Base):
    command: CommandName
    column: str | None = None
    reason: str = ""
    op: Literal["==", "!=", "<", "<=", ">", ">=", "isna", "in"] | None = None
    value: Any = None
    values: list[Any] | None = None
    replacement: Any = None
    mapping: dict[str, Any] | None = None
    type: Literal["numeric", "categorical", "datetime", "boolean", "text"] | None = None
    decimal: Literal["dot", "comma"] | None = None
    format: str | None = None
    unit: str | None = None
    strategy: str | None = None
    lower: float | None = None
    upper: float | None = None
    order: list[Any] | None = None
    overrides: dict[str, str] | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class ColumnRoles(_Base):
    time_column: str | None = None
    id_columns: list[str] = Field(default_factory=list)
    ignore_columns: list[str] = Field(default_factory=list)
    keep_columns: list[str] = Field(default_factory=list)


class DataDecisions(_Base):
    column_roles: ColumnRoles = Field(default_factory=ColumnRoles)
    commands: list[Command] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @field_validator("notes")
    @classmethod
    def _five(cls, v: list[str]) -> list[str]:
        return [s[:200] for s in v[:5]]


class SearchParam(_Base):
    type: Literal["int", "float", "categorical"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: list[Any] | None = None


class Candidate(_Base):
    estimator: str
    reason: str = ""
    init_params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, SearchParam] | None = None
    custom_code: str | None = None


class ModelChoice(_Base):
    candidates: list[Candidate] = Field(min_length=1, max_length=3)


class SplitDecision(_Base):
    time_column: str | None = None
    reason: str = ""


class FinalChoice(_Base):
    chosen: str
    rule: Literal["argmax", "weighted"] = "argmax"
    reason: str = ""
    concerns: list[str] = Field(default_factory=list)
    memory_note: str = ""
    use_case_summary: str = ""


class SearchTerms(_Base):
    terms: list[str] = Field(min_length=1, max_length=12)


class Metrics(_Base):
    balanced_accuracy: float
    macro_f1: float
    accuracy: float
    macro_fpr: float
    log_loss: float | None = None
    roc_auc: float | None = None


class Verdict(_Base):
    color: Literal["green", "yellow", "red"]
    label: str
    sentence: str
    min_quality_met: bool | None = None
    weak_classes: list[str] = Field(default_factory=list)


class RunRecord(_Base):
    """One row of the run memory (lists/dicts are JSON strings in the CSV)."""

    run_id: str
    timestamp: str
    data_file: str
    target: str
    use_case: str = ""
    use_case_summary: str = ""
    n_rows_seen: int = 0
    n_rows_used: int = 0
    n_cols: int = 0
    n_numeric: int = 0
    n_categorical: int = 0
    n_datetime: int = 0
    n_text: int = 0
    n_classes: int = 0
    imbalance_ratio: float = 0.0
    missing_share: float = 0.0
    has_time_column: bool = False
    split_mode: str = ""
    time_limit: float | None = None
    cost_limit: float | None = None
    min_quality: float | None = None
    llm_model: str = ""
    cleaning_summary: dict[str, int] = Field(default_factory=dict)
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    chosen_model: str = ""
    chosen_reason: str = ""
    best_params: dict[str, Any] = Field(default_factory=dict)
    test_balanced_accuracy: float | None = None
    test_macro_f1: float | None = None
    test_accuracy: float | None = None
    test_macro_fpr: float | None = None
    baseline_balanced_accuracy: float | None = None
    verdict: str = ""
    min_quality_met: bool | None = None
    runtime_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    agent_note: str = ""
    user_comment: str = ""
    model_path: str = ""
    decision_rule: str = ""
    test_fingerprint: str = ""          # identifies the reserved test part (file + rows)
