"""The Cleaner: type parsing, default rules and the agent's commands, fitted on training data.

A `Cleaner` is picklable and is applied unchanged to new data at prediction time.
Commands are plain dicts (validated elsewhere with pydantic) so that this module, and the
saved Predictor, depend only on numpy/pandas.

Output of `transform` is a DataFrame with float32 numeric columns and pandas categorical
columns with fixed categories (unseen values -> "__other__").
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from .types import ColumnType, normalize, type_from_command

OTHER = "__other__"
EPOCH = pd.Timestamp("1970-01-01")
ROW_DROP_OPS = ("drop_rows",)
COMMAND_OPS = ("drop_column", "drop_rows", "set_type", "replace_values", "map_values",
               "handle_missing", "handle_outliers", "ordinal", "scaling")
STRING_KINDS = ("categorical", "code", "text")


def _cast_value(v: Any, ct: ColumnType) -> Any:
    if v is None:
        return np.nan
    if ct.is_numeric:
        if isinstance(v, (int, float, bool)):
            return float(v)
        parsed = ct.parse(pd.Series([str(v)], dtype=str))
        if pd.isna(parsed.iloc[0]):
            return float(str(v).replace(",", "."))
        return float(parsed.iloc[0])
    if ct.kind == "datetime":
        return pd.Timestamp(str(v))
    return str(v)


def _match(col: pd.Series, op: str, value: Any, ct: ColumnType) -> pd.Series:
    if op == "isna":
        return col.isna()
    if op == "in":
        vals = [_cast_value(v, ct) for v in (value if isinstance(value, list) else [value])]
        return col.isin(vals)
    v = _cast_value(value, ct)
    ops = {"==": col.__eq__, "!=": col.__ne__, "<": col.__lt__, "<=": col.__le__,
           ">": col.__gt__, ">=": col.__ge__}
    if op not in ops:
        raise ValueError(f"unknown op {op!r}")
    return ops[op](v).fillna(False).astype(bool)


class Cleaner:
    """Types + default rules + commands. `fit` on training rows, `transform` anywhere."""

    def __init__(self, types: dict[str, ColumnType], commands: list[dict] | None = None,
                 roles: dict[str, Any] | None = None, *, rare_min: int = 10,
                 max_levels: int = 200, high_missing: float = 0.98,
                 max_drop_share: float = 0.05, max_date_cols: int = 8):
        self.types = {c: copy.deepcopy(t) for c, t in types.items()}
        self.commands = [dict(c) for c in (commands or [])]
        self.roles = dict(roles or {})
        self.rare_min, self.max_levels = rare_min, max_levels
        self.high_missing, self.max_drop_share = high_missing, max_drop_share
        self.max_date_cols = max_date_cols
        self.input_columns = list(types)
        self.scaling: dict[str, Any] = {"strategy": "standard", "overrides": {}}
        self.log: list[dict[str, Any]] = []
        self.fitted = False

    # ----------------------------------------------------------------- helpers
    def _note(self, action: str, column: str | None = None, **detail: Any) -> None:
        self.log.append({"action": action, "column": column, **detail})

    def _cmds(self, op: str) -> list[dict]:
        return [c for c in self.commands if c.get("command") == op]

    def apply_set_type(self, raw_sample: pd.DataFrame) -> None:
        """Turn `set_type` commands into parser overrides (needs a raw sample of the column)."""
        for c in self._cmds("set_type"):
            col = c["column"]
            if col not in self.types:
                continue
            self.types[col] = type_from_command(c["type"], raw_sample[col], c.get("decimal"),
                                                c.get("format"), c.get("unit"))
            self._note("set_type", col, type=c["type"], reason=c.get("reason", ""))

    # ----------------------------------------------------------------- parsing
    def parse(self, raw: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, ct in self.types.items():
            if col in raw.columns:
                out[col] = ct.parse(raw[col])
            elif ct.kind == "datetime":  # a column missing in new data is all-missing, in its own type
                out[col] = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
            elif ct.is_numeric:
                out[col] = pd.Series(np.nan, index=raw.index, dtype="float64")
            else:
                out[col] = pd.Series(np.nan, index=raw.index, dtype=object)
        return pd.DataFrame(out, index=raw.index)

    # ----------------------------------------------------------------- stateless value edits
    def _edit_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in self.commands:
            col = c.get("column")
            if col not in df.columns:
                continue
            ct = self.types[col]
            if c["command"] == "replace_values":
                vals = [_cast_value(v, ct) for v in c.get("values") or []]
                rep = c.get("replacement")
                hit = df[col].isin(vals)
                df[col] = df[col].mask(hit, np.nan if rep is None else _cast_value(rep, ct))
            elif c["command"] == "map_values":
                mapping = {str(k): v for k, v in (c.get("mapping") or {}).items()}
                if ct.kind in STRING_KINDS:
                    df[col] = df[col].map(lambda x: mapping.get(x, x) if isinstance(x, str) else x)
                else:
                    m = {_cast_value(k, ct): _cast_value(v, ct) for k, v in mapping.items()}
                    df[col] = df[col].replace(m)
        return df

    def _row_drop_mask(self, df: pd.DataFrame) -> pd.Series:
        """Rows to drop (training only). Commands hitting > max_drop_share are rejected."""
        drop = pd.Series(False, index=df.index)
        for c in self.commands:
            col, op = c.get("column"), c.get("command")
            if col not in df.columns:
                continue
            hit = None
            if op == "drop_rows":
                hit = _match(df[col], c.get("op", "=="), c.get("value"), self.types[col])
            elif op == "handle_missing" and c.get("strategy") == "drop_rows":
                hit = df[col].isna()
            elif op == "handle_outliers" and c.get("strategy") == "drop_rows":
                lo, hi = df[col].quantile([c.get("lower", 0.01), c.get("upper", 0.99)])
                hit = (df[col] < lo) | (df[col] > hi)
            if hit is None:
                continue
            c.pop("_rejected", None)
            share = float(hit.mean()) if len(hit) else 0.0
            if share > self.max_drop_share:
                self._note("rejected", col, command=op, rows_affected=int(hit.sum()),
                           reason=f"would drop {share:.1%} of rows (limit {self.max_drop_share * 100:g}%)")
                continue
            self._note(op, col, rows_affected=int(hit.sum()), reason=c.get("reason", ""))
            drop |= hit
        return drop

    # ----------------------------------------------------------------- fit
    def fit(self, raw_or_typed: pd.DataFrame, typed: bool = False) -> pd.Series:
        """Fit on training rows. Returns the boolean keep mask (row drops are training only)."""
        df = raw_or_typed if typed else self.parse(raw_or_typed)
        self.log = [e for e in self.log if e["action"] == "set_type"]
        df = self._edit_values(df)
        keep = ~self._row_drop_mask(df)
        df = df[keep]
        n = max(len(df), 1)
        keep_cols = set(self.roles.get("keep_columns") or [])

        # ---- columns to drop
        drop: dict[str, str] = {}
        for col in self.roles.get("id_columns") or []:
            drop[col] = "ID column"
        for col in self.roles.get("ignore_columns") or []:
            drop[col] = "ignored by the agent"
        for c in self._cmds("drop_column"):
            drop[c["column"]] = c.get("reason", "drop_column")
        hashes: dict[int, str] = {}
        for col in df.columns:
            if col in drop or col in keep_cols:
                continue
            s = df[col]
            nun = s.nunique(dropna=False)
            if nun <= 1:
                drop[col] = "constant"
                continue
            h = int(pd.util.hash_pandas_object(s.astype(str), index=False).sum())
            if h in hashes and s.astype(str).equals(df[hashes[h]].astype(str)):
                drop[col] = f"duplicate of {hashes[h]}"
                continue
            hashes[h] = col
            if is_row_id(s, self.types[col]):
                drop[col] = "row ID (unique per row)"
        self.dropped = {c: r for c, r in drop.items() if c in df.columns}
        for c, r in self.dropped.items():
            self._note("drop_column", c, reason=r)
        cols = [c for c in df.columns if c not in self.dropped]

        # ---- per-column fitted state
        self.clip: dict[str, tuple[float, float]] = {}
        for c in self._cmds("handle_outliers"):
            col = c.get("column")
            if col in cols and c.get("strategy") == "clip" and self.types[col].is_numeric:
                lo, hi = df[col].quantile([c.get("lower", 0.01), c.get("upper", 0.99)])
                self.clip[col] = (float(lo), float(hi))
                self._note("clip", col, lower=float(lo), upper=float(hi), reason=c.get("reason", ""))

        self.fill: dict[str, Any] = {}
        self.indicators: list[str] = []
        self.indicator_only: list[str] = []
        handled = set()
        for c in self._cmds("handle_missing"):
            col, strat = c.get("column"), c.get("strategy")
            if col not in cols or strat in (None, "keep_nan", "drop_rows"):
                handled.add(col)
                continue
            handled.add(col)
            s = df[col]
            if strat == "indicator":
                self.indicators.append(col)
            elif strat in ("median", "mean") and self.types[col].is_numeric:
                self.fill[col] = float(getattr(s, strat)()) if s.notna().any() else 0.0
            elif strat == "mode":
                m = s.mode()
                self.fill[col] = m.iloc[0] if len(m) else np.nan
            elif strat == "constant":
                self.fill[col] = _cast_value(c.get("value"), self.types[col])
            self._note("handle_missing", col, strategy=strat, reason=c.get("reason", ""))
        for col in cols:
            if col in handled or col in keep_cols:
                continue
            miss = float(df[col].isna().mean())
            if miss >= self.high_missing:
                self.indicator_only.append(col)
                self._note("missing_indicator_only", col, missing_share=round(miss, 4))
        cols = [c for c in cols if c not in self.indicator_only]

        self.ordinals: dict[str, list[str]] = {}
        for c in self._cmds("ordinal"):
            col = c.get("column")
            if col in cols:
                self.ordinals[col] = [str(v) for v in c.get("order") or []]
                self._note("ordinal", col, order=self.ordinals[col])

        self.categories: dict[str, list[str]] = {}
        self.numeric_cols: list[str] = []
        self.date_cols: list[str] = []
        self.text_cols: list[str] = []
        for col in cols:
            kind = self.types[col].kind
            if col in self.ordinals or self.types[col].is_numeric:
                self.numeric_cols.append(col)
            elif kind == "datetime":
                self.date_cols.append(col)
            elif kind == "text":
                self.text_cols.append(col)
            else:
                vc = df[col].value_counts()
                kept = vc[vc >= self.rare_min].index[: self.max_levels]
                levels = sorted(str(v) for v in kept)
                n_rare = int(len(vc) - len(levels))
                self.categories[col] = levels + [OTHER]
                if n_rare:
                    self._note("rare_to_other", col, levels_merged=n_rare, levels_kept=len(levels))
        # dates: the max_date_cols least-missing columns get pairwise differences
        order = sorted(self.date_cols, key=lambda c: float(df[c].isna().mean()))
        self.diff_dates = order[: self.max_date_cols]
        if self.date_cols:
            self._note("date_features", None, columns=self.date_cols,
                       pairwise_diffs=len(self.diff_dates) * (len(self.diff_dates) - 1) // 2)

        sc = self._cmds("scaling")
        if sc:
            self.scaling = {"strategy": sc[-1].get("strategy", "standard"),
                            "overrides": sc[-1].get("overrides") or {}}
        self.fitted = True
        X = self._features(df)
        self.feature_names = list(X.columns)
        self.cat_features = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        return keep

    # ----------------------------------------------------------------- transform
    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for col in self.numeric_cols:
            s = df[col]
            if col in self.ordinals:
                pos = {v: i for i, v in enumerate(self.ordinals[col])}
                s = s.map(lambda x: pos.get(str(x), np.nan) if pd.notna(x) else np.nan)
            s = pd.to_numeric(s, errors="coerce").astype("float64")
            if col in self.clip:
                s = s.clip(*self.clip[col])
            if col in self.indicators:
                out[f"{col}__missing"] = s.isna().astype("float32")
            if col in self.fill:
                s = s.fillna(self.fill[col])
            out[col] = s.astype("float32")
        for col in self.indicator_only:
            out[f"{col}__missing"] = df[col].isna().astype("float32")
        for col, cats in self.categories.items():
            s = df[col]
            if col in self.indicators:
                out[f"{col}__missing"] = s.isna().astype("float32")
            if col in self.fill:
                s = s.where(s.notna(), str(self.fill[col]))
            known = set(cats)
            s = s.map(lambda x: (x if x in known else OTHER) if isinstance(x, str) else np.nan)
            out[col] = pd.Series(pd.Categorical(s, categories=cats), index=df.index)
        for col in self.date_cols:
            d = df[col]
            out[f"{col}__year"] = d.dt.year.astype("float32")
            out[f"{col}__month"] = d.dt.month.astype("float32")
            out[f"{col}__dow"] = d.dt.dayofweek.astype("float32")
            out[f"{col}__days"] = ((d - EPOCH).dt.total_seconds() / 86400).astype("float32")
        for i, a in enumerate(self.diff_dates):
            for b in self.diff_dates[i + 1:]:
                out[f"{a}__minus__{b}"] = ((df[a] - df[b]).dt.total_seconds() / 86400).astype("float32")
        for col in self.text_cols:
            t = df[col].astype(object)
            out[f"{col}__len"] = t.map(lambda x: len(x) if isinstance(x, str) else np.nan).astype("float32")
            out[f"{col}__words"] = t.map(lambda x: len(x.split()) if isinstance(x, str) else np.nan).astype("float32")
        return pd.DataFrame(out, index=df.index)

    def transform(self, raw_or_typed: pd.DataFrame, typed: bool = False) -> pd.DataFrame:
        """Apply to any rows (no row drops). Used for validation/test and new data."""
        if not self.fitted:
            raise RuntimeError("Cleaner is not fitted")
        df = raw_or_typed if typed else self.parse(raw_or_typed)
        df = self._edit_values(df)
        X = self._features(df)
        return X[self.feature_names]

    def fit_transform(self, raw_or_typed: pd.DataFrame, typed: bool = False
                      ) -> tuple[pd.DataFrame, pd.Series]:
        df = raw_or_typed if typed else self.parse(raw_or_typed)
        keep = self.fit(df, typed=True)
        return self.transform(df[keep], typed=True), keep

    def summary(self) -> dict[str, Any]:
        types = {c: self.types[c].kind for c in self.types}
        return {
            "n_features": len(self.feature_names),
            "numeric": [c for c in self.feature_names if c not in self.cat_features],
            "categorical": {c: len(self.categories[c]) for c in self.cat_features},
            "dropped": self.dropped, "input_types": types, "scaling": self.scaling,
        }


def is_row_id(s: pd.Series, ct: ColumnType) -> bool:
    """A column with a distinct value in (nearly) every row and no reusable structure."""
    n = int(s.notna().sum())
    if n < 20 or s.isna().mean() > 0.01:
        return False
    nun = s.nunique()
    if ct.kind in ("code", "categorical", "text"):
        return nun >= 0.999 * n
    if ct.kind == "numeric":
        v = s.dropna()
        return nun == n and bool((v == np.round(v)).all()) and (
            v.is_monotonic_increasing or v.is_monotonic_decreasing)
    return False


def dry_run(commands: list[dict], types: dict[str, ColumnType], raw: pd.DataFrame,
            max_drop_share: float = 0.05) -> list[dict[str, Any]]:
    """Check each command against the profiling sample. Returns one report per command."""
    reports = []
    types = dict(types)
    for cmd in commands:  # later commands see the overridden types
        if cmd.get("command") == "set_type" and cmd.get("column") in types:
            try:
                types[cmd["column"]] = type_from_command(cmd["type"], raw[cmd["column"]], cmd.get("decimal"),
                                                         cmd.get("format"), cmd.get("unit"))
            except Exception:  # noqa: BLE001 - reported below
                pass
    base = Cleaner(types).parse(raw)
    for i, cmd in enumerate(commands):
        rep: dict[str, Any] = {"index": i, "command": cmd.get("command"), "column": cmd.get("column"),
                               "valid": True, "error": None, "rows_affected": 0}
        try:
            op, col = cmd.get("command"), cmd.get("column")
            if op not in COMMAND_OPS:
                raise ValueError(f"unknown command {op!r}")
            if op != "scaling" and col not in types:
                raise ValueError(f"column {col!r} does not exist")
            if op == "scaling":
                if cmd.get("strategy") not in ("none", "standard", "minmax", "robust"):
                    raise ValueError("scaling strategy must be none/standard/minmax/robust")
            elif op == "set_type":
                ct = type_from_command(cmd["type"], raw[col], cmd.get("decimal"),
                                       cmd.get("format"), cmd.get("unit"))
                parsed = ct.parse(raw[col])
                nonmiss = normalize(raw[col]).notna()
                rate = float(parsed[nonmiss].notna().mean()) if nonmiss.any() else 0.0
                rep["parse_rate"] = round(rate, 4)
                rep["examples"] = _examples(raw[col][nonmiss], parsed[nonmiss])
                if rate < 0.5:
                    raise ValueError(f"only {rate:.0%} of values parse as {cmd['type']}")
            else:
                c = Cleaner(types, [cmd], max_drop_share=max_drop_share)
                edited = c._edit_values(base)
                col_s = base[col]
                if op in ("replace_values", "map_values"):
                    changed = ~((edited[col] == col_s) | (edited[col].isna() & col_s.isna()))
                    rep["rows_affected"] = int(changed.sum())
                    rep["examples"] = _examples(col_s[changed], edited[col][changed])
                elif op in ("drop_rows", "handle_missing", "handle_outliers"):
                    if op == "handle_outliers" and not types[col].is_numeric:
                        raise ValueError("outlier handling needs a numeric column")
                    if op == "handle_missing" and cmd.get("strategy") not in (
                            "keep_nan", "median", "mean", "mode", "constant", "indicator", "drop_rows"):
                        raise ValueError("unknown missing-value strategy")
                    if op == "handle_missing" and cmd.get("strategy") in ("median", "mean") \
                            and not types[col].is_numeric:
                        raise ValueError("median/mean needs a numeric column")
                    hit = c._row_drop_mask(base)
                    for entry in c.log:
                        if entry["action"] == "rejected":
                            rep["rows_affected"] = entry["rows_affected"]
                            raise ValueError(entry["reason"])
                    if op == "handle_missing":
                        rep["rows_affected"] = int(col_s.isna().sum())
                    elif op == "handle_outliers" and cmd.get("strategy") == "clip":
                        lo, hi = col_s.quantile([cmd.get("lower", 0.01), cmd.get("upper", 0.99)])
                        rep["rows_affected"] = int(((col_s < lo) | (col_s > hi)).sum())
                    else:
                        rep["rows_affected"] = int(hit.sum())
                elif op == "ordinal":
                    order = [str(v) for v in cmd.get("order") or []]
                    vals = col_s.dropna().astype(str)
                    rep["rows_affected"] = int(vals.isin(order).sum())
                    missing = sorted(set(vals.unique()) - set(order))[:5]
                    if missing:
                        rep["unmapped_values"] = missing
                elif op == "drop_column":
                    rep["rows_affected"] = len(base)
        except Exception as e:  # noqa: BLE001 - every failure is reported to the agent
            rep["valid"], rep["error"] = False, f"{type(e).__name__}: {e}"[:200]
        reports.append(rep)
    return reports


def _examples(before: pd.Series, after: pd.Series, k: int = 3) -> list[str]:
    out = []
    for b, a in list(zip(before.astype(str).head(k), after.head(k))):
        out.append(f"{b[:30]} -> {str(a)[:30]}")
    return out
