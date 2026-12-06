"""Run memory: one one-row CSV file per run, merged on read, searched by text and data shape.

All access goes through `RunStore` (append, update_comment, search) so a database can
replace the CSV files later.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import config
from ..schemas import RunRecord

TEXT_FIELDS = ("use_case", "use_case_summary", "agent_note", "user_comment")
JSON_FIELDS = ("cleaning_summary", "candidates", "best_params")


def _props(r: dict[str, Any]) -> list[float]:
    n_cols = max(float(r.get("n_cols") or 0), 1.0)
    return [math.log10(max(float(r.get("n_rows_used") or 0), 1.0)), float(r.get("n_classes") or 0),
            float(r.get("n_categorical") or 0) / n_cols,
            math.log10(max(float(r.get("imbalance_ratio") or 1), 1.0)), float(r.get("missing_share") or 0)]


class RunStore:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    # ---------------------------------------------------------------- write
    def append(self, record: RunRecord) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        row = record.model_dump()
        for k in JSON_FIELDS:
            row[k] = json.dumps(row[k], ensure_ascii=False, default=str)
        path = self.folder / f"{record.run_id}.csv"
        pd.DataFrame([row]).to_csv(path, index=False)
        return path

    def update_comment(self, run_id: str, comment: str) -> bool:
        path = self.folder / f"{run_id}.csv"
        if not path.exists():
            return False
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df.loc[0, "user_comment"] = comment
        df.to_csv(path, index=False)
        return True

    # ---------------------------------------------------------------- read
    def load(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if not self.folder.exists():
            return rows
        for path in sorted(self.folder.glob("*.csv")):
            try:
                df = pd.read_csv(path, dtype=str, keep_default_na=False)
            except Exception:  # noqa: BLE001 - a broken file must not stop a run
                continue
            for r in df.to_dict("records"):
                for k in JSON_FIELDS:
                    try:
                        r[k] = json.loads(r.get(k) or "null")
                    except json.JSONDecodeError:
                        r[k] = None
                rows.append(r)
        return rows

    def search(self, terms: list[str], data_props: dict[str, Any], *, top_k: int = config.MEMORY_TOP_K,
               text_weight: float = config.MEMORY_TEXT_WEIGHT, test_fingerprint: str = ""
               ) -> list[dict[str, Any]]:
        """Top-k earlier runs by 0.7 * text similarity + 0.3 * data similarity.

        Runs that were evaluated on the same test part keep their lessons, but their test
        results and the comment written after seeing them are hidden (`same_test=True`).
        """
        rows = self.load()
        if not rows:
            return []
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        docs = [" ".join(str(r.get(f) or "") for f in TEXT_FIELDS) for r in rows]
        query = " ".join(terms)
        text_sim = np.zeros(len(rows))
        if query.strip() and any(d.strip() for d in docs):
            try:
                vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)
                m = vec.fit_transform(docs + [query])
                text_sim = cosine_similarity(m[-1], m[:-1]).ravel()
            except ValueError:
                pass
        P = np.array([_props(r) for r in rows])
        q = np.array(_props(data_props))
        sd = P.std(axis=0)
        sd[sd == 0] = 1.0
        dist = np.sqrt((((P - q) / sd) ** 2).mean(axis=1))
        data_sim = 1.0 / (1.0 + dist)
        score = text_weight * text_sim + (1 - text_weight) * data_sim
        order = np.argsort(-score)[:top_k]
        out = []
        for i in order:
            r = dict(rows[i])
            r["score"] = round(float(score[i]), 4)
            r["same_test"] = bool(test_fingerprint and r.get("test_fingerprint") == test_fingerprint)
            out.append(r)
        return out


def memory_line(r: dict[str, Any]) -> str:
    """One compact line per earlier run for turn A."""
    def num(k: str, fmt: str = "{:.0f}") -> str:
        try:
            return fmt.format(float(r.get(k) or 0))
        except (TypeError, ValueError):
            return "?"
    n_cols = max(float(r.get("n_cols") or 1), 1)
    cat_share = float(r.get("n_categorical") or 0) / n_cols
    parts = [str(r.get("use_case_summary") or r.get("use_case") or "(no use case)")[:160],
             f"{num('n_rows_used')} rows, {num('n_cols')} cols ({cat_share:.0%} categorical), "
             f"{num('n_classes')} classes, imbalance {num('imbalance_ratio')}:1, missing {num('missing_share', '{:.1%}')}",
             f"chosen {r.get('chosen_model')} ({r.get('decision_rule') or 'argmax'} rule)"]
    if r.get("same_test"):
        parts.append("test results hidden (same test part as this run)")
    else:
        parts.append(f"test BA {num('test_balanced_accuracy', '{:.3f}')}")
    if r.get("agent_note"):
        parts.append(f"note: {str(r['agent_note'])[:300]}")
    if r.get("user_comment") and not r.get("same_test"):
        parts.append(f"user comment: {str(r['user_comment'])[:200]}")
    return "- " + " | ".join(parts)
