"""Scalar type inference and parsing for raw string columns.

`infer_type(raw)` looks at a sample of a column and returns a `ColumnType`, i.e. the chosen
parser with its parameters. `ColumnType.parse(raw)` applies exactly the same parser to any
later chunk and to new data; values that fail to parse become NaN.

Used at training and at prediction time, so this module only depends on numpy/pandas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MISSING_TOKENS = frozenset(
    ["", "NA", "N/A", "n/a", "null", "NULL", "None", "NaN", "nan", "-", "?", "#N/A"]
)
PARSE_SHARE = 0.95

BOOL_PAIRS = [
    ("true", "false"), ("yes", "no"), ("y", "n"), ("t", "f"), ("1", "0"),
    ("ja", "nein"), ("on", "off"),
]
_NUM_DOT = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:[eE][+-]?\d+)?"
_NUM_COMMA = r"[+-]?(?:\d{1,3}(?:\.\d{3})+|\d+)?(?:,\d+)?(?:[eE][+-]?\d+)?"
RE_NUM_DOT = re.compile(rf"^{_NUM_DOT}$")
RE_NUM_COMMA = re.compile(rf"^{_NUM_COMMA}$")
RE_HAS_DIGIT = re.compile(r"\d")
RE_LEADING_ZERO = re.compile(r"^0\d+$")
RE_ALNUM_CODE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9_\-/.]+$")
RE_PERCENT = re.compile(r"^(?P<num>[+-]?[\d.,]+(?:[eE][+-]?\d+)?)\s*%$")
RE_UNIT = re.compile(
    r"^(?:(?P<pre>[^\d\s+\-.,]{1,4})\s*)?(?P<num>[+-]?[\d.,]*\d(?:[eE][+-]?\d+)?)"
    r"(?:\s*(?P<post>[^\d\s.,][^\d\s]{0,9}))?$"
)
RE_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")
RE_HHMMSS = re.compile(r"^(\d{1,3}):(\d{2}):(\d{2})$")
DURATION_UNITS = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1, "sek": 1, "sekunde": 1, "sekunden": 1,
    "min": 60, "mins": 60, "minute": 60, "minutes": 60, "minuten": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600, "std": 3600,
    "stunde": 3600, "stunden": 3600,
    "d": 86400, "day": 86400, "days": 86400, "tag": 86400, "tage": 86400, "tagen": 86400,
    "w": 604800, "week": 604800, "weeks": 604800, "woche": 604800, "wochen": 604800,
}
DATE_PATTERNS = {
    "iso": re.compile(
        r"^\d{4}-\d{1,2}-\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
    ),
    "dot": re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}(?: \d{1,2}:\d{2}(?::\d{2})?)?$"),
    "slash": re.compile(r"^\d{1,2}/\d{1,2}/\d{4}(?: \d{1,2}:\d{2}(?::\d{2})?)?$"),
}
TYPES = ("boolean", "code", "numeric", "percent", "currency", "datetime", "timeofday",
         "duration", "text", "categorical")
NUMERIC_KINDS = ("boolean", "numeric", "percent", "currency", "timeofday", "duration")


def normalize(raw: pd.Series) -> pd.Series:
    """Strip whitespace, NFKC-normalise, map missing tokens to NaN. Returns object/str series."""
    s = raw.astype("str") if raw.dtype != object else raw.astype(object).where(raw.notna(), "")
    s = s.astype("str").str.normalize("NFKC").str.strip()
    return s.mask(s.isin(MISSING_TOKENS))


def _share(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else 0.0


def _to_float_dot(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")


def _to_float_comma(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce"
    )


def _numeric_convention(vals: pd.Series) -> str:
    """'dot' or 'comma' decimal convention, from the majority of unambiguous values."""
    dot = vals.str.match(RE_NUM_DOT)
    comma = vals.str.match(RE_NUM_COMMA)
    only_dot = int((dot & ~comma).sum())
    only_comma = int((comma & ~dot).sum())
    return "comma" if only_comma > only_dot else "dot"


def _parse_number(s: pd.Series, decimal: str) -> pd.Series:
    pattern = RE_NUM_COMMA if decimal == "comma" else RE_NUM_DOT
    ok = s.str.match(pattern).fillna(False) & s.str.contains(RE_HAS_DIGIT).fillna(False)
    out = (_to_float_comma(s) if decimal == "comma" else _to_float_dot(s)).astype("float64")
    return out.where(ok)


@dataclass
class ColumnType:
    """The chosen parser of one column, applied identically to every chunk."""

    kind: str = "categorical"
    params: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    parse_rate: float = 1.0

    @property
    def is_numeric(self) -> bool:
        return self.kind in NUMERIC_KINDS

    def parse(self, raw: pd.Series, normalized: bool = False) -> pd.Series:
        s = raw if normalized else normalize(raw)
        k, p = self.kind, self.params
        if k == "boolean":
            low = s.str.lower()
            true_v, false_v = p.get("true", "1"), p.get("false", "0")
            out = pd.Series(np.nan, index=s.index, dtype="float64")
            out[low == true_v] = 1.0
            out[low == false_v] = 0.0
            return out
        if k == "numeric":
            return _parse_number(s, p.get("decimal", "dot"))
        if k == "percent":
            num = s.str.extract(RE_PERCENT)["num"]
            return _parse_number(num, p.get("decimal", "dot")) / 100.0
        if k == "currency":
            m = s.str.extract(RE_UNIT)
            unit = m["pre"].fillna("") + m["post"].fillna("")
            val = _parse_number(m["num"], p.get("decimal", "dot"))
            return val.where(unit.str.strip() == p.get("unit", ""))
        if k == "datetime":
            return parse_datetime(s, p)
        if k == "timeofday":
            m = s.str.extract(RE_HHMM).astype("float64")
            out = m[0] * 60 + m[1]
            return out.where((m[0] < 24) & (m[1] < 60))
        if k == "duration":
            return parse_duration(s)
        # code, text, categorical: stay strings
        return s.astype(object).where(s.notna(), np.nan)


def parse_datetime(s: pd.Series, params: dict[str, Any]) -> pd.Series:
    """Parse every supported date pattern in the column; result is naive UTC datetime64[ns]."""
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    fmt = params.get("format")
    if fmt:  # explicit strptime format from a set_type command
        return pd.to_datetime(s, format=fmt, errors="coerce").astype("datetime64[ns]")
    dayfirst = params.get("dayfirst", True)
    for name, pat in DATE_PATTERNS.items():
        m = s.str.match(pat).fillna(False)
        if not m.any():
            continue
        part = s[m]
        if name == "iso":
            parsed = pd.to_datetime(part, format="ISO8601", errors="coerce", utc=True)
            parsed = parsed.dt.tz_convert(None)
        elif name == "dot":
            parsed = pd.to_datetime(part, dayfirst=True, errors="coerce", format="mixed")
        else:
            parsed = pd.to_datetime(part, dayfirst=dayfirst, errors="coerce", format="mixed")
        out[m] = parsed.astype("datetime64[ns]").values
    return out


def parse_duration(s: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    m3 = s.str.extract(RE_HHMMSS).astype("float64")
    ok3 = m3[0].notna()
    out[ok3] = (m3[0] * 3600 + m3[1] * 60 + m3[2])[ok3]
    mu = s.str.extract(RE_UNIT)
    unit = (mu["pre"].fillna("") + mu["post"].fillna("")).str.lower().str.strip()
    factor = unit.map(DURATION_UNITS)
    num = pd.to_numeric(mu["num"].str.replace(",", ".", regex=False), errors="coerce")
    oku = factor.notna() & num.notna() & ~ok3
    out[oku] = (num * factor)[oku]
    return out


def infer_type(raw: pd.Series, already_normalized: bool = False) -> ColumnType:
    """Pick the first type (in the order of the spec table) that parses >= 95 % of values."""
    s = raw if already_normalized else normalize(raw)
    vals = s.dropna()
    if vals.empty:
        return ColumnType("categorical", flags=["all_missing"], parse_rate=0.0)
    n = len(vals)
    uniq = vals.unique()

    # 1 boolean: exactly two distinct values forming a known pair
    low_u = {str(v).lower() for v in uniq}
    if len(low_u) == 2:
        for t, f in BOOL_PAIRS:
            if low_u == {t, f}:
                return ColumnType("boolean", {"true": t, "false": f})

    # 2 code / ID strings
    lead0 = vals.str.match(RE_LEADING_ZERO)
    digits = vals.str.fullmatch(r"\d+")
    lens = vals.str.len()
    if _share(digits) >= PARSE_SHARE and lead0.any() and lens.nunique() == 1:
        return ColumnType("code", parse_rate=_share(digits))
    alnum = vals.str.match(RE_ALNUM_CODE)
    if _share(alnum) >= PARSE_SHARE and lens[alnum].nunique() == 1:
        return ColumnType("code", parse_rate=_share(alnum))

    # 3 numeric
    decimal = _numeric_convention(vals)
    num = _parse_number(vals, decimal)
    if _share(num.notna()) >= PARSE_SHARE:
        return ColumnType("numeric", {"decimal": decimal}, parse_rate=_share(num.notna()))

    # 4 percent
    pm = vals.str.extract(RE_PERCENT)["num"]
    if _share(pm.notna()) >= PARSE_SHARE:
        dec = _numeric_convention(pm.dropna())
        rate = _share(_parse_number(pm, dec).notna())
        if rate >= PARSE_SHARE:
            return ColumnType("percent", {"decimal": dec}, parse_rate=rate)

    # 5 currency / unit (time units become durations)
    um = vals.str.extract(RE_UNIT)
    unit = (um["pre"].fillna("") + um["post"].fillna("")).str.strip()
    has_unit = um["num"].notna() & (unit != "")
    if _share(um["num"].notna()) >= PARSE_SHARE and _share(has_unit) >= PARSE_SHARE:
        units = unit[has_unit].value_counts()
        if units.index.str.lower().isin(list(DURATION_UNITS)).all():
            rate = _share(parse_duration(vals).notna())
            if rate >= PARSE_SHARE:
                return ColumnType("duration", parse_rate=rate)
        top_share = units.iloc[0] / n
        if len(units) == 1 or top_share >= PARSE_SHARE:
            dec = _numeric_convention(um["num"].dropna())
            ct = ColumnType("currency", {"decimal": dec, "unit": str(units.index[0])})
            rate = _share(ct.parse(vals, normalized=True).notna())
            if rate >= PARSE_SHARE:
                ct.parse_rate = rate
                return ct
        if len(units) > 1:
            return ColumnType("categorical", flags=["mixed_units"])

    # 6 datetime
    matched = {k: vals.str.match(p).fillna(False) for k, p in DATE_PATTERNS.items()}
    any_date = pd.concat(matched.values(), axis=1).any(axis=1)
    if _share(any_date) >= PARSE_SHARE:
        flags: list[str] = []
        dayfirst = True
        if matched["slash"].any():
            parts = vals[matched["slash"]].str.extract(r"^(\d{1,2})/(\d{1,2})/").astype(int)
            if (parts[0] > 12).any():
                dayfirst = True
            elif (parts[1] > 12).any():
                dayfirst = False
            else:
                flags.append("ambiguous_date")
        if sum(int(m.any()) for m in matched.values()) > 1:
            flags.append("mixed_formats")
        ct = ColumnType("datetime", {"dayfirst": dayfirst}, flags=flags)
        rate = _share(ct.parse(vals, normalized=True).notna())
        if rate >= PARSE_SHARE:
            ct.parse_rate = rate
            return ct

    # 7 time of day / duration
    if _share(vals.str.match(RE_HHMM)) >= PARSE_SHARE:
        ct = ColumnType("timeofday")
        rate = _share(ct.parse(vals, normalized=True).notna())
        if rate >= PARSE_SHARE:
            ct.parse_rate = rate
            return ct
    dur = parse_duration(vals)
    if _share(dur.notna()) >= PARSE_SHARE:
        return ColumnType("duration", parse_rate=_share(dur.notna()))

    # 8 free text
    if lens.mean() > 40 and len(uniq) / n > 0.5:
        return ColumnType("text")

    flags = []
    numeric_share = _share(num.notna())
    if numeric_share >= 0.5:  # mostly numbers, but not enough to be numeric
        flags.append("mixed_formats")
    return ColumnType("categorical", flags=flags)


def type_from_command(kind: str, sample: pd.Series, decimal: str | None = None,
                      fmt: str | None = None, unit: str | None = None) -> ColumnType:
    """Build a parser for an agent `set_type` command (overrides inference)."""
    s = normalize(sample).dropna()
    if kind == "numeric":
        if unit:
            dec = decimal or _numeric_convention(s.str.extract(RE_UNIT)["num"].dropna())
            return ColumnType("currency", {"decimal": dec, "unit": unit})
        return ColumnType("numeric", {"decimal": decimal or _numeric_convention(s)})
    if kind == "datetime":
        inferred = infer_type(s, already_normalized=True)
        params = dict(inferred.params) if inferred.kind == "datetime" else {"dayfirst": True}
        if fmt:
            params["format"] = fmt
        return ColumnType("datetime", params)
    if kind == "boolean":
        low = sorted({v.lower() for v in s.unique()})
        for t, f in BOOL_PAIRS:
            if set(low) <= {t, f}:
                return ColumnType("boolean", {"true": t, "false": f})
        raise ValueError(f"values {low[:5]} are not a known boolean pair")
    if kind in ("categorical", "text"):
        return ColumnType(kind)
    raise ValueError(f"unknown type {kind!r}")


def check_regression_target(raw: pd.Series) -> str | None:
    """Return an error message if the target looks like regression or has one class."""
    s = normalize(raw).dropna()
    uniq = s.unique()
    if len(uniq) < 2:
        return "The target column has only one class. At least two are needed."
    num = pd.to_numeric(pd.Series(uniq), errors="coerce")
    nonint = num.dropna()
    nonint = nonint[nonint != np.round(nonint)]
    if num.notna().mean() >= 0.95 and len(nonint) > 50:
        return "This looks like a regression task, which is not supported."
    return None
