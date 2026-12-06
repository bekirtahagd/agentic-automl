"""Streaming ingest: class counts, per-class bottom-k training sample, uniform profiling sample.

The CSV is never loaded whole. Pass 1 streams the file once, counts classes and keeps a
uniform profiling sample (global bottom-k on a random key). Small files are kept whole in
pass 1. If the file has more labelled rows than `max_train_rows`, pass 2 streams it again
and keeps, per class, the rows with the smallest random key up to that class's quota.
Quotas are water-filled so that rare classes are kept whole.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ..runtime.types import MISSING_TOKENS, check_regression_target, normalize


class IngestError(ValueError):
    """Raised for data the tool cannot handle (missing target, regression, one class)."""


def read_header(path: str) -> list[str]:
    return list(pd.read_csv(path, nrows=0, dtype=str).columns)


def iter_chunks(path: str, chunksize: int, usecols: list[str] | None = None):
    return pd.read_csv(path, dtype=str, chunksize=chunksize, keep_default_na=False,
                       na_filter=False, usecols=usecols)


def water_fill(counts: dict[str, int], total_cap: int) -> dict[str, int]:
    """Per-class quotas q_k = min(n_k, level) with sum q_k = total_cap (rare classes whole)."""
    if sum(counts.values()) <= total_cap:
        return dict(counts)
    remaining, quotas = total_cap, {}
    items = sorted(counts.items(), key=lambda kv: kv[1])
    for i, (k, n) in enumerate(items):
        share = remaining // (len(items) - i)
        q = min(n, share)
        quotas[k] = q
        remaining -= q
    return quotas


@dataclass
class IngestResult:
    path: str
    columns: list[str]
    target: str
    n_rows_seen: int
    n_target_missing: int
    class_counts: dict[str, int]
    kept_counts: dict[str, int]
    train_raw: pd.DataFrame                       # feature columns as raw strings
    y: pd.Series                                  # target labels (original strings)
    weights: np.ndarray                           # 1 / rate_k per row
    profile_raw: pd.DataFrame                     # uniform sample incl. the target column
    rates: dict[str, float] = field(default_factory=dict)
    row_index: np.ndarray | None = None           # file row position of each training-sample row
    profile_index: np.ndarray | None = None       # file row position of each profiling-sample row

    @property
    def n_rows_labelled(self) -> int:
        return int(sum(self.class_counts.values()))


def _prune_bottom_k(df: pd.DataFrame, cap: int) -> pd.DataFrame:
    if len(df) <= cap:
        return df
    idx = np.argpartition(df["__u"].to_numpy(), cap - 1)[:cap]
    return df.iloc[np.sort(idx)]


def _prune_per_class(df: pd.DataFrame, target: str, quotas: dict[str, int]) -> pd.DataFrame:
    rank = df.groupby(target, sort=False)["__u"].rank(method="first")
    q = df[target].map(quotas).astype(float)
    return df[rank <= q]


def ingest(path: str, target: str, *, max_train_rows: int, profile_rows: int,
           chunksize: int, seed: int, progress: Callable[[str], None] | None = None
           ) -> IngestResult:
    columns = read_header(path)
    if target not in columns:
        raise IngestError(f"Target column {target!r} is not in the file header.")
    if len(columns) < 2:
        raise IngestError("The file needs at least one feature column besides the target.")

    rng = np.random.default_rng(seed)
    counts: dict[str, int] = {}
    n_seen = n_missing = 0
    prof: pd.DataFrame | None = None
    keep_all: list[pd.DataFrame] | None = []
    kept_rows = 0
    offset = 0

    for chunk in iter_chunks(path, chunksize):
        n = len(chunk)
        chunk.index = pd.RangeIndex(offset, offset + n)
        offset += n
        n_seen += n
        y = normalize(chunk[target])
        ok = y.notna()
        n_missing += int((~ok).sum())
        chunk = chunk[ok].copy()
        chunk[target] = y[ok].astype(str)
        for k, v in chunk[target].value_counts().items():
            counts[k] = counts.get(k, 0) + int(v)
        # uniform profiling sample (global bottom-k)
        chunk["__u"] = rng.random(len(chunk))
        prof = chunk if prof is None else pd.concat([prof, chunk])
        prof = _prune_bottom_k(prof, profile_rows)
        # small files: keep everything in this pass
        if keep_all is not None:
            kept_rows += len(chunk)
            if kept_rows <= max_train_rows:
                keep_all.append(chunk.drop(columns="__u"))
            else:
                keep_all = None
        if progress:
            progress(f"read {n_seen:,} rows")

    if not counts:
        raise IngestError("No rows with a target value were found.")
    assert prof is not None
    msg = check_regression_target(pd.Series(list(counts.keys()), dtype=str))
    if msg:
        raise IngestError(msg)

    if keep_all is not None:
        train = pd.concat(keep_all) if keep_all else prof.iloc[:0]
        kept = dict(counts)
    else:
        quotas = water_fill(counts, max_train_rows)
        rng2 = np.random.default_rng(seed + 1)
        parts: pd.DataFrame | None = None
        offset = 0
        for chunk in iter_chunks(path, chunksize):
            chunk.index = pd.RangeIndex(offset, offset + len(chunk))
            offset += len(chunk)
            y = normalize(chunk[target])
            ok = y.notna()
            chunk = chunk[ok].copy()
            chunk[target] = y[ok].astype(str)
            chunk["__u"] = rng2.random(len(chunk))
            parts = chunk if parts is None else pd.concat([parts, chunk])
            parts = _prune_per_class(parts, target, quotas)
            if progress:
                progress(f"sampled {offset:,} rows")
        assert parts is not None
        train = parts.sort_index().drop(columns="__u")
        kept = {k: int(v) for k, v in train[target].value_counts().items()}

    rates = {k: kept.get(k, 0) / counts[k] for k in counts}
    row_index = train.index.to_numpy()
    prof = prof.sort_index()
    y_train = train[target].astype(str)
    weights = y_train.map(lambda k: 1.0 / rates[k]).to_numpy(dtype="float64")
    feats = [c for c in columns if c != target]
    return IngestResult(
        path=path, columns=columns, target=target, n_rows_seen=n_seen,
        n_target_missing=n_missing, class_counts=counts, kept_counts=kept,
        train_raw=train[feats].reset_index(drop=True), y=y_train.reset_index(drop=True),
        weights=weights, profile_raw=prof.drop(columns="__u").reset_index(drop=True),
        rates=rates, row_index=row_index, profile_index=prof.index.to_numpy(),
    )


__all__ = ["IngestError", "IngestResult", "ingest", "read_header", "iter_chunks", "water_fill",
           "MISSING_TOKENS"]
