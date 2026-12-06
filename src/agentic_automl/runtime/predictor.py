"""The saved Predictor: Cleaner (incl. type parsers) + view + model + decision weights.

Depends only on `runtime/`, so `joblib.load("model.joblib")` works without the agent code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .clean import Cleaner
from .views import FittedModel


def apply_weights(proba: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Decision rule: argmax_k p_k * w_k."""
    return np.argmax(proba * weights[None, :], axis=1)


class Predictor:
    def __init__(self, cleaner: Cleaner, model: FittedModel, weights: np.ndarray,
                 classes: list[str], target: str, id_column: str | None,
                 info: dict[str, Any] | None = None):
        self.cleaner = cleaner
        self.model = model
        self.weights = np.asarray(weights, dtype="float64")
        self.classes = list(classes)
        self.target = target
        self.id_column = id_column
        self.info = info or {}

    def predict_proba(self, df_raw: pd.DataFrame) -> np.ndarray:
        X = self.cleaner.transform(df_raw.astype(str) if not _is_str(df_raw) else df_raw)
        return self.model.predict_proba(X)

    def predict(self, df_raw: pd.DataFrame) -> np.ndarray:
        idx = apply_weights(self.predict_proba(df_raw), self.weights)
        return np.asarray(self.classes, dtype=object)[idx]

    def predict_csv(self, in_path: str | Path, out_path: str | Path | None = None,
                    chunksize: int = 200_000) -> dict[str, Any]:
        in_path = Path(in_path)
        out_path = Path(out_path) if out_path else in_path.with_name(f"{in_path.stem}_predictions.csv")
        id_col = self.id_column
        header = list(pd.read_csv(in_path, nrows=0, dtype=str).columns)
        use_id = id_col if id_col and id_col in header else None
        id_name = use_id or "row_number"
        counts: dict[str, int] = {}
        n, first = 0, True
        for chunk in pd.read_csv(in_path, dtype=str, chunksize=chunksize, keep_default_na=False,
                                 na_filter=False):
            labels = self.predict(chunk)
            ids = chunk[use_id].to_numpy() if use_id else np.arange(n + 1, n + len(chunk) + 1)
            pd.DataFrame({id_name: ids, self.target: labels}).to_csv(
                out_path, mode="w" if first else "a", header=first, index=False)
            first = False
            n += len(chunk)
            for k, v in pd.Series(labels).value_counts().items():
                counts[str(k)] = counts.get(str(k), 0) + int(v)
        return {"output_path": str(out_path), "rows": n,
                "distribution": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "Predictor":
        return joblib.load(path)


def _is_str(df: pd.DataFrame) -> bool:
    return all(pd.api.types.is_string_dtype(t) or t == object for t in df.dtypes)
