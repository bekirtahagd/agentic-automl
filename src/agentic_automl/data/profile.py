"""Statistics on the profiling sample (row/class counts from the full stream) and the compact
text rendering for the LLM."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sst
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from .. import config
from ..runtime.clean import Cleaner
from ..runtime.spaces import LGBM_STABLE
from ..runtime.types import ColumnType, infer_type, normalize
from .ingest import IngestResult

NUM_SENTINELS = (-999.0, -9999.0, -99.0, 999.0, 9999.0, 99999.0, 999999.0)
DATE_SENTINELS = ("1900-01-01", "1970-01-01", "1899-12-30", "2099-12-31", "2999-12-31", "9999-12-31")
CAT_SENTINELS = ("unknown", "unbekannt", "missing", "none", "n.a.", "na", "tbd", "xxx", "undefined",
                 "not available", "k.a.")


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2 = sst.chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    r, k = ct.shape
    return float(math.sqrt(chi2 / (n * (min(r, k) - 1)))) if n else 0.0


def infer_types(profile_raw: pd.DataFrame, target: str) -> dict[str, ColumnType]:
    return {c: infer_type(profile_raw[c]) for c in profile_raw.columns if c != target}


def _encode(typed: pd.DataFrame, types: dict[str, ColumnType]) -> tuple[pd.DataFrame, list[bool]]:
    """Numeric matrix for MI: numerics median-filled, dates as days, strings as codes."""
    cols, discrete = {}, []
    for c in typed.columns:
        s = typed[c]
        kind = types[c].kind
        if kind == "datetime":
            v = (s - pd.Timestamp("1970-01-01")).dt.days.astype("float64")
            cols[c] = v.fillna(v.median() if v.notna().any() else 0)
            discrete.append(False)
        elif types[c].is_numeric:
            v = s.astype("float64")
            cols[c] = v.fillna(v.median() if v.notna().any() else 0)
            discrete.append(kind == "boolean")
        else:
            cols[c] = pd.Series(pd.factorize(s.astype(object).where(s.notna(), "__nan__"))[0], index=s.index)
            discrete.append(True)
    return pd.DataFrame(cols, index=typed.index), discrete


def build_profile(ing: IngestResult, types: dict[str, ColumnType], seed: int,
                  dev_idx: np.ndarray | None = None, example_idx: np.ndarray | None = None
                  ) -> dict[str, Any]:
    """Statistics without the reserved test rows.

    `dev_idx`: training-sample rows that are not in the test part (None = all rows).
    `example_idx`: training-sample rows the example rows may come from (training part only).
    """
    target = ing.target
    raw = ing.profile_raw
    if dev_idx is not None and ing.row_index is not None and ing.profile_index is not None:
        test_rows = np.setdiff1d(ing.row_index, ing.row_index[dev_idx])
        raw = raw[~np.isin(ing.profile_index, test_rows)].reset_index(drop=True)
    feats = [c for c in raw.columns if c != target]
    typed = Cleaner(types).parse(raw[feats])
    y = raw[target].astype(str)
    n = len(raw)
    rng = np.random.default_rng(seed)

    # ---------------- dataset
    counts = dict(sorted(ing.class_counts.items(), key=lambda kv: -kv[1]))
    norm = raw[feats].apply(normalize)
    miss_row = norm.isna().mean(axis=1)
    ds = {
        "rows_seen": ing.n_rows_seen, "rows_labelled": ing.n_rows_labelled,
        "rows_kept": int(sum(ing.kept_counts.values())), "rows_target_missing": ing.n_target_missing,
        "profile_rows": n, "n_columns": len(feats), "n_classes": len(counts),
        "class_counts": counts,
        "imbalance_ratio": float(max(counts.values()) / max(min(counts.values()), 1)),
        "duplicate_row_share": float(raw.duplicated().mean()),
        "rows_mostly_missing_share": float((miss_row > 0.8).mean()),
        "missing_share": float(norm.isna().to_numpy().mean()),
    }

    # ---------------- per column
    sub_idx = rng.choice(n, min(n, config.STATS_SUBSAMPLE), replace=False) if n else np.array([], int)
    sub_idx.sort()
    cols: dict[str, dict[str, Any]] = {}
    hashes: dict[int, str] = {}
    for c in feats:
        s, ct = typed[c], types[c]
        nonmiss = norm[c].notna()
        info: dict[str, Any] = {"type": ct.kind, "missing_share": round(float(s.isna().mean()), 4),
                                "parse_failure_share": round(float((nonmiss & s.isna()).sum() / max(nonmiss.sum(), 1)), 4),
                                "flags": list(ct.flags)}
        if ct.params:
            info["parser"] = ct.params
        nun = int(s.nunique())
        info["unique"] = nun
        vc = s.value_counts(dropna=True)
        top_share = float(vc.iloc[0] / max(s.notna().sum(), 1)) if len(vc) else 1.0
        if nun <= 1:
            info["flags"].append("constant")
        elif top_share >= config.NEAR_CONSTANT_SHARE:
            info["flags"].append("near_constant")
        if nun >= 0.999 * max(s.notna().sum(), 1) and s.notna().sum() > 20 and not ct.kind == "datetime":
            info["flags"].append("id_like")
        h = int(pd.util.hash_pandas_object(s.astype(str), index=False).sum())
        if h in hashes and s.astype(str).equals(typed[hashes[h]].astype(str)):
            info["duplicate_of"] = hashes[h]
            info["flags"].append("duplicate")
        else:
            hashes[h] = c
        if info["parse_failure_share"] > 0.01:
            info["flags"].append("parse_failures")
        sent = _sentinels(s, ct)
        if sent:
            info["sentinels"] = sent
            info["flags"].append("sentinel")
        if ct.kind == "datetime":
            v = s.dropna()
            if len(v):
                info.update(min=str(v.min().date()), max=str(v.max().date()),
                            future_share=round(float((v > pd.Timestamp.now()).mean()), 4),
                            granularity=_granularity(v))
        elif ct.is_numeric:
            v = s.dropna().astype("float64")
            if len(v):
                q = v.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).to_numpy()
                iqr = q[3] - q[1]
                out_share = float(((v < q[1] - 1.5 * iqr) | (v > q[3] + 1.5 * iqr)).mean())
                hist, edges = np.histogram(v, bins=10)
                info.update(min=_r(v.min()), p1=_r(q[0]), p25=_r(q[1]), median=_r(q[2]), p75=_r(q[3]),
                            p99=_r(q[4]), max=_r(v.max()), mean=_r(v.mean()), std=_r(v.std()),
                            skew=_r(v.skew()), kurtosis=_r(v.kurt()),
                            iqr_outlier_share=round(out_share, 4),
                            hist=[int(x) for x in hist], hist_range=[_r(edges[0]), _r(edges[-1])])
        else:
            v = s.dropna().astype(str)
            if ct.kind == "text":
                ln = v.str.len()
                info.update(len_mean=_r(ln.mean()), len_p50=_r(ln.median()), len_max=int(ln.max()) if len(ln) else 0)
            if len(vc):
                shares = vc / vc.sum()
                info["levels"] = nun
                info["top"] = [[_t(k), round(float(p), 4)] for k, p in shares.head(10).items()]
                info["rarest"] = [[_t(k), round(float(p), 5)] for k, p in shares.tail(5).items()]
                info["entropy"] = round(float(-(shares * np.log2(shares)).sum()), 3)
        cols[c] = info

    # ---------------- relation to the target
    yy = y.iloc[sub_idx]
    enc, discrete = _encode(typed.iloc[sub_idx], types)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi = mutual_info_classif(enc, yy, discrete_features=discrete, random_state=seed) if len(enc) else []
    for c, m in zip(feats, mi):
        cols[c]["mi"] = round(float(m), 4)
    for c in feats:
        s = typed[c].iloc[sub_idx]
        ct = types[c]
        if ct.is_numeric or ct.kind == "datetime":
            x = enc[c].to_numpy().reshape(-1, 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = f_classif(x, yy)[0][0] if np.nanstd(x) > 0 else 0.0
            cols[c]["anova_f"] = _r(f if np.isfinite(f) else 0.0)
        elif ct.kind != "text":
            cols[c]["cramers_v"] = round(cramers_v(s.astype(object).fillna("__nan__"), yy), 4)
        miss = s.isna()
        if 0.001 < miss.mean() < 0.999:
            cols[c]["missing_vs_target_v"] = round(cramers_v(miss, yy), 4)

    ranked = sorted(feats, key=lambda c: -cols[c].get("mi", 0))
    top_num = [c for c in ranked if types[c].is_numeric and types[c].kind != "boolean"][:10]
    per_class = {}
    for c in top_num:
        med = typed[c].astype("float64").groupby(y).median()
        per_class[c] = {str(k): _r(v) for k, v in med.items()}

    # ---------------- redundant pairs
    pairs = []
    num_cols = [c for c in feats if types[c].is_numeric or types[c].kind == "datetime"][:200]
    if len(num_cols) > 1:
        sp = enc[num_cols].rank().corr().abs()
        for i, a in enumerate(num_cols):
            for b in num_cols[i + 1:]:
                v = sp.loc[a, b]
                if np.isfinite(v) and v >= config.REDUNDANT_THRESHOLD:
                    pairs.append({"a": a, "b": b, "spearman": round(float(v), 4)})
    cat_cols = [c for c in feats if types[c].kind in ("categorical", "code")
                and 1 < cols[c]["unique"] <= 200][:60]
    sub_cat = typed[cat_cols].iloc[sub_idx[:5000]].astype(object).fillna("__nan__")
    for i, a in enumerate(cat_cols):
        for b in cat_cols[i + 1:]:
            v = cramers_v(sub_cat[a], sub_cat[b])
            if v >= config.REDUNDANT_THRESHOLD:
                pairs.append({"a": a, "b": b, "cramers_v": round(v, 4)})

    baseline = quick_baseline(ing, types, seed, dev_idx)
    ex_idx = example_idx if example_idx is not None else dev_idx
    if ex_idx is not None:
        ex = ing.train_raw.iloc[ex_idx[:5000]].copy()
        ex[target] = ing.y.iloc[ex_idx[:5000]].to_numpy()
    else:
        ex = raw
    return {"target": target, "dataset": ds, "columns": cols, "ranked": ranked,
            "per_class_medians": per_class, "redundant_pairs": pairs, "quick_baseline": baseline,
            "examples": _examples(ex, target)}


def quick_baseline(ing: IngestResult, types: dict[str, ColumnType], seed: int,
                   dev_idx: np.ndarray | None = None) -> dict[str, Any]:
    """One fast LightGBM on a stratified 3-fold split of <= 50k rows (default cleaning)."""
    try:
        import lightgbm as lgb
    except ImportError:
        return {"error": "lightgbm missing"}
    rng = np.random.default_rng(seed)
    rows = np.arange(len(ing.y)) if dev_idx is None else np.asarray(dev_idx)
    idx = np.sort(rng.choice(rows, min(len(rows), config.BASELINE_ROWS), replace=False))
    raw, y = ing.train_raw.iloc[idx], ing.y.iloc[idx].to_numpy()
    w = ing.weights[idx]
    cl = Cleaner(types)
    X, keep = cl.fit_transform(raw)
    y, w = y[keep.to_numpy()], w[keep.to_numpy()]
    classes, yi = np.unique(y, return_inverse=True)
    counts = np.bincount(yi)
    folds = min(3, int(counts.min())) if counts.min() >= 2 else 0
    imp = np.zeros(X.shape[1])
    oof = np.full(len(yi), -1)
    try:
        if folds >= 2:
            skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
            splits = list(skf.split(X, yi))
        else:
            cut = int(0.7 * len(yi))
            perm = rng.permutation(len(yi))
            splits = [(perm[:cut], perm[cut:])]
        for tr, va in splits:
            m = lgb.LGBMClassifier(n_estimators=40, learning_rate=0.2, num_leaves=31, max_bin=63, verbosity=-1,
                                   random_state=seed, n_jobs=-1, **LGBM_STABLE)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X.iloc[tr], yi[tr], sample_weight=w[tr])
                oof[va] = m.classes_[m.predict(X.iloc[va])]
            imp += m.booster_.feature_importance("gain")
        ok = oof >= 0
        ba = balanced_accuracy_score(yi[ok], oof[ok], sample_weight=w[ok])
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    share = imp / imp.sum() if imp.sum() > 0 else imp
    order = np.argsort(-share)[:10]
    top = [[X.columns[i], round(float(share[i]), 4)] for i in order]
    return {"balanced_accuracy": round(float(ba), 4), "rows": int(len(yi)), "folds": max(folds, 1),
            "top_features": top, "dominant_feature": bool(share.max() > 0.5) if len(share) else False}


def _sentinels(s: pd.Series, ct: ColumnType) -> list[list[Any]]:
    out = []
    n = max(len(s), 1)
    if ct.kind == "datetime":
        for d in DATE_SENTINELS:
            share = float((s == pd.Timestamp(d)).sum() / n)
            if share > 0:
                out.append([d, round(share, 4)])
    elif ct.is_numeric and ct.kind != "boolean":
        for v in NUM_SENTINELS:
            share = float((s == v).sum() / n)
            if share > 0:
                out.append([v, round(share, 4)])
    elif ct.kind in ("categorical", "code"):
        low = s.dropna().astype(str).str.lower()
        for v in CAT_SENTINELS:
            share = float((low == v).sum() / n)
            if share > 0:
                out.append([v, round(share, 4)])
    return out


def _granularity(v: pd.Series) -> str:
    if (v.dt.second != 0).any():
        return "seconds"
    if (v.dt.minute != 0).any() or (v.dt.hour != 0).any():
        return "minutes"
    if (v.dt.day != 1).any():
        return "day"
    return "month"


def _r(x: Any, d: int = 4) -> Any:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    if not np.isfinite(f):
        return None
    return float(f"{f:.{d}g}")


def _t(x: Any) -> str:
    s = str(x)
    return s if len(s) <= config.CELL_TRUNCATE else s[: config.CELL_TRUNCATE - 1] + "…"


def _examples(raw: pd.DataFrame, target: str, k: int = config.PROFILE_EXAMPLE_ROWS) -> list[dict[str, str]]:
    """k example rows stratified by target (round-robin over classes, largest first)."""
    groups = [g for _, g in sorted(raw.groupby(target), key=lambda kv: -len(kv[1]))]
    rows, i = [], 0
    while len(rows) < k and any(i < len(g) for g in groups):
        for g in groups:
            if i < len(g) and len(rows) < k:
                rows.append({c: _t(v) for c, v in g.iloc[i].items()})
        i += 1
    return rows


# ------------------------------------------------------------------------- rendering
def render_profile(p: dict[str, Any]) -> str:
    """Compact text for the LLM: one line per column, details for selected columns."""
    ds = p["dataset"]
    lines = [f"TARGET {p['target']}: {ds['n_classes']} classes, imbalance {ds['imbalance_ratio']:.0f}:1",
             "class counts: " + ", ".join(f"{_t(k)}={v}" for k, v in ds["class_counts"].items()),
             f"rows seen {ds['rows_seen']}, labelled {ds['rows_labelled']}, kept {ds['rows_kept']}, "
             f"target missing {ds['rows_target_missing']}; columns {ds['n_columns']}; "
             f"duplicate rows {ds['duplicate_row_share']:.1%}; rows >80% missing "
             f"{ds['rows_mostly_missing_share']:.1%}"]
    cols = p["columns"]
    many = len(cols) > 40
    ranked = p["ranked"]
    detail = set(ranked[: config.PROFILE_DETAIL_COLS]) if many else set(cols)
    detail |= {c for c, i in cols.items() if i["flags"]} if many else set()
    lines.append("COLUMNS (name | type | missing | unique | MI | assoc | flags)")
    for c in ranked:
        i = cols[c]
        assoc = (f"F={i['anova_f']}" if "anova_f" in i else
                 f"V={i['cramers_v']}" if "cramers_v" in i else "")
        if "missing_vs_target_v" in i:
            assoc += f" missV={i['missing_vs_target_v']}"
        line = (f"- {c} | {i['type']} | {i['missing_share']:.1%} | {i['unique']} | {i.get('mi', 0)} | "
                f"{assoc} | {','.join(i['flags'])}")
        if c in detail:
            line += "\n    " + _detail(i)
        lines.append(line)
    if p.get("per_class_medians"):
        lines.append("PER-CLASS MEDIANS (top numerics)")
        for c, m in p["per_class_medians"].items():
            lines.append(f"- {c}: " + ", ".join(f"{_t(k)}={v}" for k, v in m.items()))
    if p.get("redundant_pairs"):
        lines.append("REDUNDANT PAIRS: " + "; ".join(
            f"{x['a']}~{x['b']} ({x.get('spearman', x.get('cramers_v'))})" for x in p["redundant_pairs"]))
    qb = p.get("quick_baseline") or {}
    if "balanced_accuracy" in qb:
        lines.append(f"QUICK LIGHTGBM BASELINE: balanced accuracy {qb['balanced_accuracy']} "
                     f"({qb['folds']}-fold, {qb['rows']} rows); top features "
                     + ", ".join(f"{a}={b}" for a, b in qb["top_features"][:8])
                     + ("; ONE DOMINANT FEATURE (possible leak)" if qb.get("dominant_feature") else ""))
    lines.append("EXAMPLE ROWS")
    for r in p.get("examples", []):
        lines.append("- " + ", ".join(f"{k}={v}" for k, v in r.items() if v != ""))
    return "\n".join(lines)


def _detail(i: dict[str, Any]) -> str:
    parts = []
    if "parser" in i:
        parts.append(f"parser={i['parser']}")
    if i.get("parse_failure_share"):
        parts.append(f"parse_fail={i['parse_failure_share']:.1%}")
    if i.get("type") == "boolean" and "mean" in i:
        parts.append(f"share_true={i['mean']}")
    elif "median" in i:
        parts.append(f"min={i['min']} p1={i['p1']} p25={i['p25']} med={i['median']} p75={i['p75']} "
                     f"p99={i['p99']} max={i['max']} mean={i['mean']} std={i['std']} skew={i['skew']} "
                     f"outliers={i['iqr_outlier_share']:.1%} hist={i['hist']}")
    if "top" in i and "id_like" not in i["flags"]:
        parts.append("top=" + ",".join(f"{a}:{b:.1%}" for a, b in i["top"]))
        parts.append("rare=" + ",".join(f"{a}:{b:.2%}" for a, b in i["rarest"]))
    if "future_share" in i:
        parts.append(f"range={i['min']}..{i['max']} future={i['future_share']:.1%} gran={i['granularity']}")
    if "len_mean" in i:
        parts.append(f"len_mean={i['len_mean']} len_max={i['len_max']}")
    if i.get("sentinels"):
        parts.append("sentinels=" + ",".join(f"{a}:{b:.1%}" for a, b in i["sentinels"]))
    if i.get("duplicate_of"):
        parts.append(f"duplicate_of={i['duplicate_of']}")
    return "; ".join(parts)
