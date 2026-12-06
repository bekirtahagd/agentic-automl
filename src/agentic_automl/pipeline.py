"""run_pipeline(settings, progress_cb) -> RunResult. Orchestrates the whole run and writes the
run folder. The LLM decides (split order, data commands, models, final choice); this code
validates and executes, and falls back to defaults whenever an LLM step fails.

Order (test part first):
ingest -> types -> split decision -> reserve 10 % test -> profile (without test rows)
-> turns A/B -> cleaning -> turn C -> tuning -> decision rules -> turn D
-> one test evaluation -> final refit on all labelled rows -> save model, memory, report.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import pandas as pd

from . import config
from .agent.agent import Agent
from .config import Settings
from .data.ingest import ingest
from .data.profile import build_profile, infer_types, render_profile
from .data.split import SplitPlan, make_split
from .events import EventLog, NoteList, redact
from .llm.client import LLMClient
from .memory.store import RunStore, memory_line
from .report import metrics as M
from .report.verdict import make_verdict
from .runtime.catalog import build_catalog
from .runtime.clean import Cleaner, dry_run
from .runtime.custom import CustomCode
from .runtime.predictor import Predictor, apply_weights
from .runtime.spaces import SPACES
from .runtime.types import normalize
from .runtime.views import final_params, fit_model
from .schemas import DataDecisions, RunRecord
from .train.decision import cross_fit_decision_weights
from .train.tune import CandidateSpec, Fold, tune_candidate, validate_init, validate_space

log = logging.getLogger(__name__)
STAGES = ["Analysing data", "Cleaning data", "Choosing models", "Tuning models", "Final training"]
STAGE_START = {"Analysing data": 0.0, "Cleaning data": 0.2, "Choosing models": 0.3,
               "Tuning models": 0.35, "Final training": 0.85}
DEFAULT_TRIO = ["LGBMClassifier", "CatBoostClassifier", "LogisticRegression"]
LLM_STEP_STAGE = {"split": "Analysing data", "search_terms": "Analysing data", "turn_a": "Cleaning data",
                  "turn_b": "Cleaning data", "turn_c": "Choosing models", "turn_d": "Tuning models"}


@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    model_path: Path
    report: dict[str, Any]


def peak_memory_mb() -> float | None:
    """Peak resident memory of this process (Linux/macOS via resource, Windows via psapi)."""
    try:
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (nm, ctypes.c_size_t) for nm in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return round(c.PeakWorkingSetSize / 1024 / 1024, 1)
    except Exception:  # noqa: BLE001 - memory reporting is best effort
        pass
    return None


def _json(path: Path, obj: Any) -> None:
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    path.write_text(json.dumps(obj, indent=1, default=default, ensure_ascii=False), encoding="utf-8")


def select_combination(combos: list[dict[str, Any]], min_quality: float | None) -> dict[str, Any]:
    """Selection rule on validation: with a minimum reached by someone -> best macro-F1 among
    those; minimum reached by no one -> best balanced accuracy; no minimum -> best macro-F1."""
    if min_quality is not None:
        ok = [c for c in combos if c["balanced_accuracy"] >= min_quality]
        if ok:
            return max(ok, key=lambda c: (c["macro_f1"], c["balanced_accuracy"]))
        return max(combos, key=lambda c: (c["balanced_accuracy"], c["macro_f1"]))
    return max(combos, key=lambda c: (c["macro_f1"], c["balanced_accuracy"]))


SETTINGS_LOGGED = ("use_case", "extra_info", "model", "base_url", "max_cost_usd", "max_minutes", "min_quality",
                   "seed", "subset_threshold", "max_train_rows", "tuning_max_trials", "tuning_patience",
                   "llm_cache")  # never the API key


def run_pipeline(settings: Settings, progress_cb: Callable[[str, float, str], None] | None = None,
                 llm_client: Any = None, event_cb: Callable[[dict], None] | None = None) -> RunResult:
    """Runs everything. Live events go to runs/<run_id>/events.jsonl and, if given, to `event_cb`."""
    holder: dict[str, EventLog] = {}
    try:
        return _run_pipeline(settings, progress_cb, llm_client, event_cb, holder)
    except BaseException as e:
        if "events" in holder:
            message = redact(str(e), settings.api_key)
            holder["events"].emit("run_failed", error=f"{type(e).__name__}: {message[:500]}",
                                  error_type=type(e).__name__)
        raise


def _run_pipeline(settings: Settings, progress_cb: Callable[[str, float, str], None] | None,
                  llm_client: Any, event_cb: Callable[[dict], None] | None, holder: dict[str, EventLog]
                  ) -> RunResult:
    s = settings
    if not s.api_key and llm_client is None:
        raise ValueError("An API key is required to run (set LLM_API_KEY or pass it in the settings).")
    t_run = time.time()
    stage_times: dict[str, float] = {}
    state = {"stage": STAGES[0], "t": time.time()}

    def stage(name: str) -> None:
        stage_times[state["stage"]] = stage_times.get(state["stage"], 0.0) + time.time() - state["t"]
        state["stage"], state["t"] = name, time.time()
        if progress_cb:
            progress_cb(name, STAGE_START[name], "")

    def detail(msg: str, frac: float | None = None) -> None:
        if progress_cb:
            progress_cb(state["stage"], frac if frac is not None else STAGE_START[state["stage"]], msg)

    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(s.train_path).stem)[:40]
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{stem}_{uuid4().hex[:12]}"
    run_dir = Path(s.runs_dir) / run_id
    run_dir.mkdir(parents=True)
    ev = holder["events"] = EventLog(run_dir, run_id, event_cb, api_key=s.api_key)
    notes = NoteList(ev)
    ev.emit("run_started", run_dir=str(run_dir), data_file=str(s.train_path), target=s.target,
            settings={a: getattr(s, a, None) for a in SETTINGS_LOGGED})
    progress_cb = ev.wrap_progress(progress_cb)
    if progress_cb:
        progress_cb(STAGES[0], 0.0, "")

    # ------------------------------------------------------------ 1 ingest, types, split
    ing = ingest(s.train_path, s.target, max_train_rows=s.max_train_rows, profile_rows=s.profile_rows,
                 chunksize=s.chunksize, seed=s.seed, progress=detail)
    types = infer_types(ing.profile_raw, s.target)
    classes = sorted(ing.class_counts)
    k = len(classes)
    cls_index = {c: i for i, c in enumerate(classes)}
    y = ing.y.map(cls_index).to_numpy()
    n = len(y)

    llm = LLMClient(s, run_dir, client=llm_client, events=ev)
    agent = Agent(llm)
    if s.use_gpu:
        catalog = build_catalog(s.seed, use_gpu=True)
        if catalog:
            notes.append(f"GPU training available: {', '.join(catalog)}.")
        else:
            notes.append("GPU training unavailable. Switching to CPU.")
            catalog = build_catalog(s.seed)
    else:
        catalog = build_catalog(s.seed)

    date_cols = [c for c, t in types.items() if t.kind == "datetime"]
    time_col, split_reason = None, "stratified random split (no time column chosen)"
    if date_cols:
        schema_lines = []
        for c, t in types.items():
            col = normalize(ing.profile_raw[c])
            line = f"- {c} | {t.kind} | {col.isna().mean():.1%} | {col.nunique()}"
            if t.kind == "datetime":
                d = t.parse(col, normalized=True).dropna()
                if len(d):
                    line += f" | {d.min().date()}..{d.max().date()}"
            schema_lines.append(line)
        dec = agent.split_decision("\n".join(schema_lines), s.use_case, s.extra_info, date_cols)
        if dec and dec.time_column:
            time_col, split_reason = dec.time_column, dec.reason
        elif dec:
            split_reason = dec.reason or split_reason
    time_values = types[time_col].parse(ing.train_raw[time_col]) if time_col else None
    plan = make_split(y, time_values, seed=s.seed, fractions=config.SPLIT,
                      min_rows=config.MIN_CLASS_ROWS_PER_PART, n_folds=config.CV_FOLDS,
                      subset_threshold=s.subset_threshold, time_column=time_col)
    test_idx = plan.test
    dev_idx = np.setdiff1d(np.arange(n), test_idx)
    assert ing.row_index is not None and ing.profile_index is not None
    st = os.stat(s.train_path)
    fingerprint = hashlib.sha1(
        f"{Path(s.train_path).name}|{st.st_size}|{s.target}|".encode() + ing.row_index[test_idx].tobytes()
    ).hexdigest()[:16]
    # the reserved test rows leave every sample that feeds statistics or the agent
    keep_prof = ~np.isin(ing.profile_index, ing.row_index[test_idx])
    ing.profile_raw = ing.profile_raw[keep_prof].reset_index(drop=True)
    ing.profile_index = ing.profile_index[keep_prof]
    example_idx = plan.train if plan.mode == "holdout" else plan.pool
    detail("computing statistics")
    profile = build_profile(ing, types, s.seed, dev_idx, example_idx)
    _json(run_dir / "profile.json", profile)
    split_info = {**plan.describe(), "split_reason": split_reason, "test_fingerprint": fingerprint}
    _json(run_dir / "split.json", split_info)
    ev.emit("decision", step="split", summary=f"{plan.mode} ({plan.order})" + (f" on {time_col}" if time_col else ""),
            details={"time_column": time_col, "reason": split_reason, "n_test": len(test_idx), "n_rows": n,
                     "classes": k})

    # memory search (skipped with an empty memory)
    store = RunStore(s.memory_dir)
    kinds = [t.kind for t in types.values()]
    n_num = sum(t.is_numeric for t in types.values())
    data_props = {"n_rows_used": n, "n_cols": len(types), "n_classes": k,
                  "n_categorical": sum(kd in ("categorical", "code") for kd in kinds),
                  "imbalance_ratio": profile["dataset"]["imbalance_ratio"],
                  "missing_share": profile["dataset"]["missing_share"]}
    memory_lines: list[str] = []
    memory_hits: list[dict[str, Any]] = []
    if store.load():
        terms = agent.search_terms(s.use_case, s.extra_info) or re.findall(r"\w{3,}", f"{s.use_case} {s.extra_info}")
        memory_hits = store.search(terms, data_props, test_fingerprint=fingerprint)
        memory_lines = [memory_line(r) for r in memory_hits]

    # ------------------------------------------------------------ 2 data decisions, cleaning
    stage("Cleaning data")
    feats = list(types)
    split_note = (f"The split is already fixed: {plan.order}" + (f" on {time_col}" if time_col else "") +
                  "; 10% of the rows are reserved as a test part and are not in these statistics.")
    decisions = agent.turn_a(s.use_case, s.extra_info, memory_lines, render_profile(profile), feats, split_note)
    dry: list[dict[str, Any]] = []
    agent_data_failed = decisions is None
    if decisions is not None:
        cmds = [c.as_dict() for c in decisions.commands]
        dry = dry_run(cmds, types, ing.profile_raw[feats], max_drop_share=config.MAX_ROW_DROP_SHARE)
        final = agent.turn_b(dry, feats)
        if final is not None:
            decisions = final
            cmds = [c.as_dict() for c in decisions.commands]
            dry = dry_run(cmds, types, ing.profile_raw[feats], max_drop_share=config.MAX_ROW_DROP_SHARE)
        else:
            notes.append("Turn B failed: the valid commands from turn A are used.")
        valid_cmds = [c for c, r in zip(cmds, dry) if r["valid"]]
        for c, r in zip(cmds, dry):
            if not r["valid"]:
                notes.append(f"Command dropped ({c['command']} on {c.get('column')}): {r['error']}")
    else:
        decisions = DataDecisions()
        valid_cmds = []
        notes.append("LLM step failed, defaults used: data decisions (only the default cleaning rules apply).")
    roles = decisions.column_roles.model_dump()
    template = Cleaner(types, valid_cmds, roles, rare_min=config.RARE_CATEGORY_MIN,
                       max_levels=config.MAX_CATEGORY_LEVELS, high_missing=config.HIGH_MISSING_SHARE,
                       max_drop_share=config.MAX_ROW_DROP_SHARE, max_date_cols=config.MAX_DATE_COLUMNS_FOR_DIFFS)
    template.apply_set_type(ing.profile_raw[feats])
    ev.emit("decision", step="data", summary=f"{len(valid_cmds)} data commands"
            + (" (agent failed, defaults)" if agent_data_failed else ""),
            details={"commands": valid_cmds, "column_roles": roles, "notes": decisions.notes})
    _json(run_dir / "decisions.json", {"column_roles": roles, "commands": valid_cmds, "notes": decisions.notes,
                                        "dry_run": dry, "agent_failed": agent_data_failed,
                                        "time_column": time_col})
    detail("parsing and cleaning")
    typed = template.parse(ing.train_raw)
    w_all = ing.weights * (plan.weight_factor if plan.weight_factor is not None else 1.0)

    def make_fold(tr: np.ndarray, va: np.ndarray, tr_use: np.ndarray | None, va_use: np.ndarray | None
                  ) -> tuple[Fold, Cleaner]:
        cl = copy.deepcopy(template)
        keep = cl.fit(typed.iloc[tr], typed=True).to_numpy()
        rows = tr[keep]
        if tr_use is not None:
            rows = rows[np.isin(rows, tr_use)]
        va_rows = va if va_use is None else va_use
        fold = Fold(cl.transform(typed.iloc[rows], typed=True), y[rows], w_all[rows],
                    cl.transform(typed.iloc[va_rows], typed=True), y[va_rows], w_all[va_rows],
                    cl.cat_features, cl.categories, cl.scaling)
        return fold, cl

    if plan.mode == "holdout":
        fold, cleaner0 = make_fold(plan.train, plan.val, plan.train_sub, plan.val_sub)
        folds = [fold]
    else:
        pairs = [make_fold(tr, va, None, None) for tr, va in plan.folds]
        folds, cleaner0 = [p[0] for p in pairs], pairs[0][1]
    _json(run_dir / "cleaning_log.json", cleaner0.log)
    id_column = next((c for c in roles.get("id_columns") or [] if c in types), None) or next(
        (c for c, r in cleaner0.dropped.items() if r.startswith("row ID")), None)

    # ------------------------------------------------------------ 3 model choice
    stage("Choosing models")
    f0 = folds[0]
    num_feats = [c for c in f0.X_tr.columns if c not in f0.cat_features]
    summary = {
        "rows_all": n, "rows_per_fit": int(np.mean([len(f.y_tr) for f in folds])),
        "rows_validation": int(sum(len(f.y_va) for f in folds)),
        "split": f"{plan.mode} ({plan.order})" + (f", {len(folds)} folds" if plan.mode == "cv" else ""),
        "features": {"numeric": len(num_feats), "categorical": len(f0.cat_features)},
        "categorical_levels": {c: len(f0.categories[c]) for c in f0.cat_features},
        "classes": k, "imbalance_ratio": round(profile["dataset"]["imbalance_ratio"], 1),
        "missing_share": round(profile["dataset"]["missing_share"], 4),
        "time_budget_minutes": s.max_minutes,
        "quick_baseline": {kk: v for kk, v in profile["quick_baseline"].items() if kk != "rows"},
    }
    gpu_training = any(entry.use_gpu for entry in catalog.values())
    cat_lines = [f"- {e.name} | {e.doc} | {e.flags()}" for e in catalog.values()]
    spaces = {name: SPACES[name] for name in catalog if name in SPACES} if gpu_training else SPACES
    choice = agent.turn_c(summary, cat_lines, spaces, set(catalog), config.MAX_CANDIDATES)
    specs: list[CandidateSpec] = []
    if choice is not None:
        seen = set()
        for c in choice.candidates[: config.MAX_CANDIDATES]:
            if c.estimator in seen:
                continue
            seen.add(c.estimator)
            entry = catalog[c.estimator]
            proposed_space = {p: sp.model_dump(exclude_none=True) for p, sp in (c.search_space or {}).items()}
            proposed_init = c.init_params or {}
            if entry.use_gpu:
                # The GPU backends support a narrower set of parameters than their CPU counterparts.
                allowed = spaces[entry.name]
                proposed_space = {p: sp for p, sp in proposed_space.items() if p in allowed}
                proposed_init = {p: value for p, value in proposed_init.items() if p in allowed}
            space, n1 = validate_space(entry, proposed_space)
            init, n2 = validate_init(entry, proposed_init)
            custom, n3 = None, []
            if c.custom_code and not entry.use_gpu:
                try:
                    custom = CustomCode(c.custom_code)
                    if custom.build_model is None and not custom.has_prepare:
                        raise ValueError("defines neither build_model nor prepare")
                except Exception as e:  # noqa: BLE001
                    custom, n3 = None, [f"custom_code rejected ({type(e).__name__}: {str(e)[:100]}); catalog template used"]
            specs.append(CandidateSpec(entry, c.reason, init, space, custom, n1 + n2 + n3))
    if not specs:
        defaults = tuple(catalog) if gpu_training else DEFAULT_TRIO
        reason = "default GPU candidate" if gpu_training else "default trio"
        specs = [CandidateSpec(catalog[name], reason, {}, dict(SPACES.get(name, {})))
                 for name in defaults if name in catalog]
        notes.append(f"LLM step failed, defaults used: model choice ({', '.join(sp.name for sp in specs)}).")
    ev.emit("decision", step="models", summary=", ".join(sp.name for sp in specs),
            details=[{"estimator": sp.name, "reason": sp.reason, "search_space": sp.space} for sp in specs])
    _json(run_dir / "candidates.json", [{"estimator": sp.name, "reason": sp.reason, "init_params": sp.init_params,
                                          "search_space": sp.space, "custom_code": sp.custom.source if sp.custom else None,
                                          "notes": sp.notes} for sp in specs])

    # ------------------------------------------------------------ 4 tuning
    stage("Tuning models")
    limit_s = s.max_minutes * 60 if s.max_minutes else None
    refit_est = 0.1 * limit_s if limit_s else 0.0
    results: list[dict[str, Any]] = []
    for i, sp in enumerate(specs):
        budget = None
        if limit_s:
            # tuning always gets a minimum share of the limit, even when the LLM calls were slow
            floor = config.TUNING_MIN_SHARE * limit_s / len(specs)
            budget = max(floor, (limit_s - (time.time() - t_run) - refit_est) / (len(specs) - i))
        frac0 = 0.35 + 0.5 * i / len(specs)
        ev.emit("candidate_start", estimator=sp.name, index=i + 1, n_candidates=len(specs),
                time_budget_s=round(budget, 1) if budget else None, max_trials=s.tuning_max_trials)
        res = tune_candidate(sp, folds, k, seed=s.seed, time_budget=budget, patience=s.tuning_patience,
                             max_trials=s.tuning_max_trials,
                             progress=lambda m, f=frac0: detail(m, f),
                             on_event=ev.emit)
        ev.emit("candidate_done", estimator=sp.name, n_trials=res.get("n_trials"),
                tuning_s=res.get("tuning_seconds"), error=res.get("error"), default=res.get("default"),
                best=res.get("best"), best_params=res.get("best_params"), fit_time_s=res.get("fit_time_s"),
                n_fit_rows=res.get("n_fit_rows"))
        results.append(res)
        if limit_s and res.get("fit_time_s"):
            refit_est = max(refit_est, 1.3 * res["fit_time_s"] * n / max(res["n_fit_rows"], 1))
        for nt in res.get("notes") or []:
            notes.append(f"{sp.name}: {nt}")
        if res.get("error"):
            notes.append(f"{sp.name} failed and was skipped: {res['error']}")
    good = [r for r in results if not r.get("error")]
    if not good:
        raise RuntimeError("No candidate model could be trained: " + "; ".join(str(r.get("error")) for r in results))

    # decision rules per candidate. The weights are fitted on the same validation probabilities
    # they would be scored on, so the "weighted" rule is scored on cross-fitted predictions
    # (each part predicted with weights fitted on the other parts); argmax fits nothing.
    dev_rows = plan.train if plan.mode == "holdout" else plan.pool
    prior = np.bincount(y[dev_rows], weights=ing.weights[dev_rows], minlength=k)
    prior = prior / prior.sum()
    combos: list[dict[str, Any]] = []
    for r in good:
        yv, wv, pv = r["_y"], r["_w"], r["_proba"]
        _, info = cross_fit_decision_weights(pv, yv, prior, wv, n_splits=config.CV_FOLDS, seed=s.seed)
        wts = info["weights_fit_all"]
        r["decision_weights"] = wts.tolist()
        r["decision_info"] = {kk: v for kk, v in info.items()
                              if kk not in ("pred", "pred_weights_heldout", "weights_fit_all")}
        r["rules"] = {}
        for rule, pred in (("argmax", pv.argmax(axis=1)), ("weighted", info["pred_weights_heldout"])):
            sm = M.summary(yv, pred, k, wv)
            entry_ = {"estimator": r["estimator"], "rule": rule,
                      "balanced_accuracy": round(sm["balanced_accuracy"], 5),
                      "macro_f1": round(sm["macro_f1"], 5),
                      "recall_per_class": [round(x, 3) for x in sm["per_class"]["recall"]]}
            r["rules"][rule] = entry_
            combos.append(entry_)
    auto = select_combination(combos, s.min_quality)

    lines = ["classes (order of the recall lists): " + ", ".join(classes)]
    for r in good:
        lines.append(f"{r['estimator']}: {r['n_trials']} trials; log-loss default {r['default']['log_loss']:.4f} -> "
                     f"tuned {r['best']['log_loss']:.4f}; accuracy {r['best']['accuracy']:.4f}; "
                     f"train-val BA gap {r['train_val_gap']:+.3f}; fit {r['fit_time_s']}s; "
                     f"predict {r['predict_ms_per_1k']}ms/1k rows")
        for rule, e in r["rules"].items():
            lines.append(f"  rule {rule}: BA {e['balanced_accuracy']:.4f}, macro-F1 {e['macro_f1']:.4f}, "
                         f"recall/class {e['recall_per_class']}")
    final = agent.turn_d("\n".join(lines), s.min_quality, {(c["estimator"], c["rule"]) for c in combos})
    if final is not None:
        chosen_name, chosen_rule, chosen_reason = final.chosen, final.rule, final.reason
        concerns, memory_note, uc_summary = final.concerns, final.memory_note, final.use_case_summary
        chosen_by = "agent"
    else:
        chosen_name, chosen_rule = auto["estimator"], auto["rule"]
        chosen_reason = "Selection rule on the validation data (agent step failed)."
        concerns, memory_note, uc_summary = [], "", s.use_case
        chosen_by = "selection rule"
        notes.append("LLM step failed, defaults used: final choice (selection rule on validation).")
    ev.emit("decision", step="final", summary=f"{chosen_name} with the {chosen_rule} rule ({chosen_by})",
            details={"estimator": chosen_name, "rule": chosen_rule, "reason": chosen_reason, "chosen_by": chosen_by,
                     "concerns": concerns})
    chosen = next(r for r in good if r["estimator"] == chosen_name)
    spec = next(sp for sp in specs if sp.name == chosen_name)
    weights = np.asarray(chosen["decision_weights"]) if chosen_rule == "weighted" else np.ones(k)
    public = [{kk: v for kk, v in r.items() if not kk.startswith("_")} for r in results]
    _json(run_dir / "tuning.json", {"candidates": public, "combinations": combos,
                                     "selection_rule_pick": auto, "chosen": chosen_name, "rule": chosen_rule,
                                     "chosen_by": chosen_by})

    # ------------------------------------------------------------ 5 test once, final refit
    stage("Final training")
    fparams = final_params(chosen_name, chosen["best_params"], chosen.get("best_iteration"))
    fparams = {kk: (tuple(v) if isinstance(v, list) else v) for kk, v in fparams.items()}
    build = spec.custom.build_model if spec.custom else None
    prep = spec.custom if (spec.custom and spec.custom.has_prepare) else None
    if plan.mode == "holdout":
        test_model, test_cleaner = chosen["_models"][0], cleaner0
    else:  # one model on the whole cross-validation pool, then the single test evaluation
        detail("training on the cross-validation rows for the test evaluation")
        test_cleaner = copy.deepcopy(template)
        keep = test_cleaner.fit(typed.iloc[plan.pool], typed=True).to_numpy()
        rows = plan.pool[keep]
        test_model, _ = fit_model(spec.entry, fparams, test_cleaner.transform(typed.iloc[rows], typed=True),
                                  y[rows], w_all[rows], k, test_cleaner.cat_features, test_cleaner.categories,
                                  test_cleaner.scaling, seed=s.seed, build_model=build, prepare=prep)
    X_te = test_cleaner.transform(typed.iloc[test_idx], typed=True)
    y_te, w_te = y[test_idx], ing.weights[test_idx]
    p_te = test_model.predict_proba(X_te)
    pred_te = apply_weights(p_te, weights)
    test = M.summary(y_te, pred_te, k, w_te, p_te)
    test["support_counts"] = np.bincount(y_te, minlength=k).tolist()
    test["confusion_matrix"] = M.confusion(y_te, pred_te, k, w_te).round(2).tolist()
    majority = int(prior.argmax())
    base = M.baseline(y_te, k, majority, w_te, prior)
    verdict = make_verdict(test, base, classes, s.min_quality)
    _json(run_dir / "metrics.json", {"classes": classes, "test": test, "baseline": base,
                                      "validation": chosen["rules"][chosen_rule]})

    detail("final training on all labelled rows", 0.9)
    t_refit = time.time()
    final_cleaner = copy.deepcopy(template)
    keep = final_cleaner.fit(typed, typed=True).to_numpy()
    X_all = final_cleaner.transform(typed[keep], typed=True)
    final_model, _ = fit_model(spec.entry, fparams, X_all, y[keep], ing.weights[keep], k,
                               final_cleaner.cat_features, final_cleaner.categories, final_cleaner.scaling,
                               seed=s.seed, build_model=build, prepare=prep)
    predictor = Predictor(final_cleaner, final_model, weights, classes, s.target, id_column,
                          info={"run_id": run_id, "estimator": chosen_name, "rule": chosen_rule,
                                "tuned_class_weights": chosen["decision_weights"], "params": chosen["best_params"]})
    model_path = run_dir / "model.joblib"
    predictor.save(model_path)
    refit_s = time.time() - t_refit
    stage_times[state["stage"]] = stage_times.get(state["stage"], 0.0) + time.time() - state["t"]
    runtime = time.time() - t_run

    # ------------------------------------------------------------ report + memory
    notes = list(notes) + [nn for nn in llm.notes if nn not in notes]
    if limit_s and runtime > limit_s * 1.05:
        notes.append(f"The run took {runtime / 60:.1f} minutes, longer than the limit of {s.max_minutes:g} "
                     "minutes (a training step or an LLM call could not be interrupted).")
    per_stage = {st_: {"runtime_s": round(stage_times.get(st_, 0.0), 1), "tokens_in": 0, "tokens_out": 0,
                       "cost_usd": 0.0} for st_ in STAGES}
    for step, u in llm.per_step.items():
        tgt = per_stage[LLM_STEP_STAGE.get(step, STAGES[0])]
        tgt["tokens_in"] += int(u["tokens_in"])
        tgt["tokens_out"] += int(u["tokens_out"])
        tgt["cost_usd"] = round(tgt["cost_usd"] + u["cost_usd"], 6)
    pc, bpc = test["per_class"], base["per_class"]
    per_class_rows = [{"class": classes[i], "test_rows": test["support_counts"][i],
                       "precision": pc["precision"][i], "recall": pc["recall"][i], "f1": pc["f1"][i],
                       "fpr": pc["fpr"][i], "baseline_recall": bpc["recall"][i], "baseline_f1": bpc["f1"][i]}
                      for i in range(k)]
    metric_names = ["balanced_accuracy", "macro_f1", "accuracy", "macro_precision", "macro_recall",
                    "macro_fpr", "log_loss", "roc_auc"]
    report: dict[str, Any] = {
        "run_id": run_id, "run_dir": str(run_dir), "model_path": str(model_path),
        "data_file": s.train_path, "target": s.target, "id_column": id_column, "classes": classes,
        "verdict": verdict,
        "headline": {"balanced_accuracy": test["balanced_accuracy"],
                     "baseline_balanced_accuracy": base["balanced_accuracy"]},
        "metrics": [{"metric": m, "model": test.get(m), "baseline": base.get(m)} for m in metric_names],
        "per_class": per_class_rows,
        "confusion_matrix": {"labels": classes, "matrix": test["confusion_matrix"]},
        "candidates": public, "combinations": combos,
        "chosen": {"estimator": chosen_name, "rule": chosen_rule, "reason": chosen_reason,
                   "training_device": "GPU" if spec.entry.use_gpu else "CPU",
                   "chosen_by": chosen_by, "concerns": concerns, "best_params": chosen["best_params"],
                   "default_scores": chosen["default"], "tuned_scores": chosen["best"],
                   "decision_weights": weights.tolist(), "validation": chosen["rules"][chosen_rule]},
        "cleaning_log": final_cleaner.log, "agent_notes": decisions.notes,
        "validation_scheme": split_info,
        "data": {"rows_seen": ing.n_rows_seen, "rows_used": n, "rows_target_missing": ing.n_target_missing,
                 "columns": len(types), "features": len(final_cleaner.feature_names)},
        "usage": {"runtime_s": round(runtime, 1), "final_refit_s": round(refit_s, 1),
                  "peak_memory_mb": peak_memory_mb(),
                  "tokens_in": llm.tokens_in, "tokens_out": llm.tokens_out, "cost_usd": round(llm.cost, 6),
                  "per_stage": per_stage},
        "memory": {"lines_used": memory_lines, "agent_note": memory_note, "use_case_summary": uc_summary},
        "notes": notes, "llm_failed_steps": [nn for nn in notes if "LLM step failed" in nn or "cost limit" in nn],
        "settings": {"use_case": s.use_case, "extra_info": s.extra_info, "max_cost_usd": s.max_cost_usd,
                     "max_minutes": s.max_minutes, "min_quality": s.min_quality, "llm_model": s.model,
                     "seed": s.seed, "subset_threshold": s.subset_threshold, "max_train_rows": s.max_train_rows},
    }
    _json(run_dir / "report.json", report)

    summary_counts: dict[str, int] = {}
    for e in final_cleaner.log:
        key = e["action"] + (f":{e['strategy']}" if e.get("strategy") else "")
        summary_counts[key] = summary_counts.get(key, 0) + 1
    record = RunRecord(
        run_id=run_id, timestamp=datetime.now().isoformat(timespec="seconds"), data_file=str(s.train_path),
        target=s.target, use_case=s.use_case, use_case_summary=uc_summary, n_rows_seen=ing.n_rows_seen,
        n_rows_used=n, n_cols=len(types), n_numeric=n_num, n_categorical=data_props["n_categorical"],
        n_datetime=kinds.count("datetime"), n_text=kinds.count("text"), n_classes=k,
        imbalance_ratio=profile["dataset"]["imbalance_ratio"], missing_share=profile["dataset"]["missing_share"],
        has_time_column=time_col is not None, split_mode=f"{plan.mode}/{plan.order}",
        time_limit=s.max_minutes, cost_limit=s.max_cost_usd, min_quality=s.min_quality, llm_model=s.model,
        cleaning_summary=summary_counts,
        candidates=[{"estimator": r["estimator"], "reason": r.get("reason", ""),
                     "default_ba": r["default"]["balanced_accuracy"], "tuned_ba": r["best"]["balanced_accuracy"],
                     "default_macro_f1": r["default"]["macro_f1"], "tuned_macro_f1": r["best"]["macro_f1"]}
                    for r in good],
        chosen_model=chosen_name, chosen_reason=chosen_reason, best_params=chosen["best_params"],
        test_balanced_accuracy=test["balanced_accuracy"], test_macro_f1=test["macro_f1"],
        test_accuracy=test["accuracy"], test_macro_fpr=test["macro_fpr"],
        baseline_balanced_accuracy=base["balanced_accuracy"], verdict=verdict["color"],
        min_quality_met=verdict["min_quality_met"], runtime_s=round(runtime, 1), tokens_in=llm.tokens_in,
        tokens_out=llm.tokens_out, cost_usd=round(llm.cost, 6), agent_note=memory_note,
        model_path=str(model_path), decision_rule=chosen_rule, test_fingerprint=fingerprint)
    try:
        store.append(record)
    except OSError as e:
        notes.append(f"Run memory could not be written: {e}")
    if progress_cb:
        progress_cb("Done", 1.0, "")
    ev.emit("run_finished", runtime_s=report["usage"]["runtime_s"], verdict=verdict,
            chosen={"estimator": chosen_name, "rule": chosen_rule, "chosen_by": chosen_by},
            test={m_: test.get(m_) for m_ in ("macro_f1", "balanced_accuracy", "accuracy")},
            usage=report["usage"], model_path=str(model_path), report_path=str(run_dir / "report.json"))
    return RunResult(run_id, run_dir, model_path, report)


def save_comment(settings: Settings, run_id: str, comment: str) -> bool:
    """GUI hook: store the user's comment in the run memory."""
    return RunStore(settings.memory_dir).update_comment(run_id, comment)


def classify_csv(model_path: str | Path, input_path: str | Path, output_path: str | Path | None = None,
                 chunksize: int = config.CHUNKSIZE) -> dict[str, Any]:
    """GUI/CLI hook: classify a CSV in chunks with a saved model."""
    return Predictor.load(model_path).predict_csv(input_path, output_path, chunksize)
