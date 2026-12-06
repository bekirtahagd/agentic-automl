"""Structured live log of a run: `runs/<run_id>/events.jsonl`, one JSON object per line, written
while the run is going (flushed after every line), so a GUI can show what is happening right now.

Every event has these fields (schema version `v` = 1):

    v          int    schema version (1)
    seq        int    1, 2, 3 ... per run, no gaps
    ts         str    local time with offset, ISO 8601, milliseconds
    elapsed_s  float  seconds since the run started
    run_id     str
    type       str    one of EVENT_TYPES below
    stage      str    pipeline stage at the time of the event

plus the fields of its type (see EVENT_TYPES and the README). The API key is never written.

Reading: `read_events`, `EventReader` (incremental polling), `summarize` / `run_status` (one dict
with the current state for a progress view), `list_runs` / `latest_run`.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

SCHEMA_VERSION = 1
EVENTS_FILE = "events.jsonl"

# type -> fields beyond the common ones (documentation; also checked by the tests)
EVENT_TYPES: dict[str, list[str]] = {
    "run_started": ["run_dir", "data_file", "target", "settings"],
    "stage": ["progress", "previous_stage", "previous_stage_s"],
    "progress": ["progress", "message"],
    "llm_start": ["step", "attempt", "n_messages", "model"],
    "llm_call": ["step", "attempt", "model", "prompt", "response", "tokens_in", "tokens_out", "cost_usd",
                 "latency_s", "cached", "totals"],
    "llm_error": ["step", "attempt", "error"],
    "decision": ["step", "summary", "details"],
    "candidate_start": ["estimator", "index", "n_candidates", "time_budget_s", "max_trials"],
    "trial_start": ["estimator", "trial", "max_trials", "n_folds"],
    "fold_start": ["estimator", "trial", "fold", "n_folds"],
    "trial": ["estimator", "trial", "max_trials", "state", "loss", "best_loss", "is_best", "params",
              "duration_s", "error"],
    "candidate_done": ["estimator", "n_trials", "tuning_s", "error", "default", "best", "best_params",
                       "fit_time_s", "n_fit_rows"],
    "note": ["message"],
    "warning": ["step", "message"],
    "run_finished": ["runtime_s", "verdict", "chosen", "test", "usage", "model_path", "report_path"],
    "run_failed": ["error", "error_type"],
}


def redact(text: str, secret: str) -> str:
    return text.replace(secret, "[redacted]") if secret else text


def _clean(o: Any, secret: str) -> Any:
    if isinstance(o, dict):
        return {redact(str(k), secret): _clean(v, secret) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v, secret) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, np.ndarray):
        return _clean(o.tolist(), secret)
    if isinstance(o, str):
        return redact(o, secret)
    if o is None or isinstance(o, (int, float, bool)):
        return o
    return redact(str(o), secret)


class EventLog:
    """Appends events to `events.jsonl`; `listener` (optional) gets every event dict in-process."""

    def __init__(self, run_dir: Path, run_id: str, listener: Callable[[dict], None] | None = None,
                 *, api_key: str = ""):
        self.path = Path(run_dir) / EVENTS_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.listener = listener
        self.stage = ""
        self.seq = 0
        self.t0 = time.monotonic()
        self._secret = api_key
        self._stage_t = self.t0
        self._lock = threading.Lock()

    def emit(self, type_: str, **data: Any) -> dict[str, Any]:
        with self._lock:
            self.seq += 1
            rec = {"v": SCHEMA_VERSION, "seq": self.seq,
                   "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                   "elapsed_s": round(time.monotonic() - self.t0, 3), "run_id": self.run_id, "type": type_,
                   "stage": self.stage, **_clean(data, self._secret)}
            try:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
            except OSError:  # logging must never stop a run
                pass
        if self.listener:
            try:
                self.listener(rec)
            except Exception:  # noqa: BLE001 - a broken GUI callback must not stop a run
                pass
        return rec

    def wrap_progress(self, cb: Callable[[str, float, str], None] | None) -> Callable[[str, float, str], None]:
        """Returns a progress callback that writes `stage` / `progress` events and then calls `cb`."""
        def wrapped(stage: str, frac: float, detail: str) -> None:
            if stage != self.stage:
                prev, now = self.stage, time.monotonic()
                self.stage = stage
                self.emit("stage", progress=round(frac, 4), previous_stage=prev or None,
                          previous_stage_s=round(now - self._stage_t, 2) if prev else None)
                self._stage_t = now
                if detail:
                    self.emit("progress", progress=round(frac, 4), message=detail)
            else:
                self.emit("progress", progress=round(frac, 4), message=detail)
            if cb:
                cb(stage, frac, detail)
        return wrapped


class NoteList(list):
    """A list of run notes that also writes a `note` event for every appended note."""

    def __init__(self, events: EventLog, items: Iterable[str] = ()):
        super().__init__(items)
        self.events = events

    def append(self, item: str) -> None:  # type: ignore[override]
        super().append(item)
        self.events.emit("note", message=item)


# ---------------------------------------------------------------------------------------- reading
def _parse_lines(chunk: str) -> list[dict[str, Any]]:
    out = []
    for line in chunk.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def read_events(run_dir: str | Path, since_seq: int = 0, types: Iterable[str] | None = None
                ) -> list[dict[str, Any]]:
    """All complete events with `seq > since_seq` (optionally only the given types)."""
    p = Path(run_dir) / EVENTS_FILE
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8", errors="replace")
    if text and not text.endswith("\n"):  # a line that is being written right now
        text = text[: text.rfind("\n") + 1]
    want = set(types) if types else None
    return [e for e in _parse_lines(text) if e.get("seq", 0) > since_seq and (want is None or e.get("type") in want)]


class EventReader:
    """Incremental reader for polling GUIs: `poll()` returns only the events written since the last
    call (reads from a byte offset, so it stays cheap for long runs)."""

    def __init__(self, run_dir: str | Path):
        self.path = Path(run_dir) / EVENTS_FILE
        self.offset = 0
        self.events: list[dict[str, Any]] = []

    def poll(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        new = _parse_lines(data[: end + 1].decode("utf-8", errors="replace"))
        self.events.extend(new)
        return new

    def status(self) -> dict[str, Any]:
        self.poll()
        return summarize(self.events, now=datetime.now().astimezone())


def summarize(events: list[dict[str, Any]], *, now: datetime | None = None) -> dict[str, Any]:
    """Current state of a run from its events, shaped for a progress view."""
    st: dict[str, Any] = {
        "run_id": None, "run_dir": None, "state": "unknown", "stage": None, "progress": 0.0, "message": "",
        "started": None, "last_update": None, "elapsed_s": 0.0, "stage_times_s": {},
        "llm": {"calls": 0, "running": None, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0,
                "errors": 0, "last": None},
        "tuning": {}, "decisions": [], "notes": [], "warnings": [], "result": None, "error": None,
        "n_events": len(events), "eta": None, "seconds_since_update": None, "budget_remaining_s": None,
    }
    x: dict[str, Any] = {"limit_s": None, "n_rows": None, "cv": False, "cand_t0": None, "budget": None,
                         "trial_t0": None, "stage_t0": 0.0,
                         "durs": [], "done_s": [], "refit_s": 0.0, "lat": [], "llm_final": False}
    for e in events:
        t = e.get("type")
        st["last_update"] = e.get("ts")
        st["elapsed_s"] = e.get("elapsed_s", st["elapsed_s"])
        st["run_id"] = e.get("run_id", st["run_id"])
        if e.get("stage"):
            st["stage"] = e["stage"]
        if t == "run_started":
            st.update(state="running", run_dir=e.get("run_dir"), started=e.get("ts"))
            mm = (e.get("settings") or {}).get("max_minutes")
            x["limit_s"] = mm * 60 if mm else None
        elif t == "stage":
            st["progress"], st["message"] = e.get("progress", st["progress"]), ""
            x["stage_t0"] = st["elapsed_s"]
            if e.get("previous_stage"):
                st["stage_times_s"][e["previous_stage"]] = e.get("previous_stage_s")
        elif t == "progress":
            st["progress"] = max(st["progress"], e.get("progress") or 0.0)
            st["message"] = e.get("message", "")
        elif t == "llm_start":
            st["llm"]["running"] = {"step": e.get("step"), "attempt": e.get("attempt"), "since": e.get("ts")}
        elif t == "llm_call":
            llm = st["llm"]
            llm["running"] = None
            llm["calls"] += 1
            tot = e.get("totals") or {}
            llm["tokens_in"] = tot.get("tokens_in", llm["tokens_in"] + (e.get("tokens_in") or 0))
            llm["tokens_out"] = tot.get("tokens_out", llm["tokens_out"] + (e.get("tokens_out") or 0))
            llm["cost_usd"] = tot.get("cost_usd", llm["cost_usd"] + (e.get("cost_usd") or 0.0))
            x["lat"].append(e.get("latency_s") or 0.0)
            x["llm_final"] = x["llm_final"] or e.get("step") == "turn_d"
            llm["last"] = {k: e.get(k) for k in ("step", "tokens_in", "tokens_out", "cost_usd", "latency_s",
                                                 "cached", "response")}
        elif t == "llm_error":
            st["llm"]["running"] = None
            st["llm"]["errors"] += 1
        elif t == "decision":
            if e.get("step") == "split":
                x["n_rows"] = (e.get("details") or {}).get("n_rows")
                x["cv"] = str(e.get("summary", "")).startswith("cv")
            st["decisions"].append({"step": e.get("step"), "summary": e.get("summary")})
        elif t == "candidate_start":
            x["cand_t0"], x["budget"], x["durs"] = e.get("elapsed_s", 0.0), e.get("time_budget_s"), []
            x["trial_t0"] = None
            st["tuning"][e["estimator"]] = {"status": "running", "trials": 0, "max_trials": e.get("max_trials"),
                                            "best_loss": None, "index": e.get("index"),
                                            "n_candidates": e.get("n_candidates")}
        elif t in ("trial_start", "fold_start"):
            c = st["tuning"].setdefault(e["estimator"], {"status": "running", "trials": 0})
            c.update(active_trial=e.get("trial"), active_fold=e.get("fold"), n_folds=e.get("n_folds"))
            if t == "trial_start":
                x["trial_t0"] = st["elapsed_s"]
        elif t == "trial":
            c = st["tuning"].setdefault(e["estimator"], {"status": "running", "trials": 0})
            c["trials"] = e.get("trial", c["trials"] + 1)
            c["best_loss"] = e.get("best_loss")
            c.update(active_trial=None, active_fold=None)
            x["trial_t0"] = None
            if e.get("state") == "COMPLETE" and e.get("duration_s") is not None:
                x["durs"].append(e["duration_s"])
        elif t == "candidate_done":
            x["done_s"].append(e.get("tuning_s") or 0.0)
            if e.get("fit_time_s") and x["n_rows"] and e.get("n_fit_rows"):
                x["refit_s"] = max(x["refit_s"], 1.3 * e["fit_time_s"] * x["n_rows"] / e["n_fit_rows"])
            x["cand_t0"] = None
            c = st["tuning"].setdefault(e["estimator"], {})
            c.update(status="failed" if e.get("error") else "done", trials=e.get("n_trials"),
                     best=e.get("best"), error=e.get("error"), active_trial=None, active_fold=None)
        elif t == "note":
            st["notes"].append(e.get("message"))
        elif t == "warning":
            st["warnings"].append(f"{e.get('step')}: {e.get('message')}")
        elif t == "run_finished":
            st.update(state="done", progress=1.0, result={k: e.get(k) for k in (
                "verdict", "chosen", "test", "usage", "model_path", "report_path", "runtime_s")})
        elif t == "run_failed":
            st.update(state="failed", error=e.get("error"))
    as_of = st["last_update"]
    if st["state"] == "running" and now is not None and as_of:
        last = datetime.fromisoformat(as_of)
        lag = max(0.0, (now.astimezone() - last.astimezone()).total_seconds())
        st["seconds_since_update"] = round(lag, 1)
        st["elapsed_s"] = round(st["elapsed_s"] + lag, 1)
        as_of = max(now.astimezone(), last.astimezone()).isoformat()
    if x["limit_s"] is not None:
        st["budget_remaining_s"] = round(max(0.0, x["limit_s"] - st["elapsed_s"]), 1)
    st["eta"] = _eta(st, x, as_of)
    return st


def _eta(st: dict[str, Any], x: dict[str, Any], as_of: str | None) -> dict[str, Any] | None:
    """Estimate remaining work from completed trials, independently of the run's soft budget."""
    if st["state"] in ("done", "failed"):
        return {"remaining_s": 0.0, "finish_at": st["last_update"], "method": "finished", "confidence": "high"}
    if st["state"] != "running":
        return None
    el, stage = st["elapsed_s"], st["stage"]
    llm_s = sum(x["lat"]) / len(x["lat"]) if x["lat"] else 0.0
    rem, method = None, "unknown"
    if stage == "Tuning models" and st["tuning"]:
        n_cand = max((c.get("n_candidates") or 0) for c in st["tuning"].values()) or len(st["tuning"])
        cur = next((c for c in st["tuning"].values() if c.get("status") == "running"), None)
        avg_cand = (sum(x["done_s"]) / len(x["done_s"])) if x["done_s"] else None
        left = 0.0
        if cur is not None and x["cand_t0"] is not None:
            spent = el - x["cand_t0"]
            if len(x["durs"]) < 2:
                return None
            avg_trial = sum(x["durs"]) / len(x["durs"])
            left = max(0, (cur.get("max_trials") or 0) - cur["trials"]) * avg_trial
            if x["trial_t0"] is not None:
                left -= min(avg_trial, el - x["trial_t0"])
            if x["budget"]:
                left = min(left, max(0.0, x["budget"] - spent))
            avg_cand = avg_cand or spent + left
        n_left = n_cand - len(x["done_s"]) - (1 if cur is not None else 0)
        rem = max(0.0, left) + max(0, n_left) * (avg_cand or 0.0)
        rem += (0 if x["llm_final"] else llm_s) + x["refit_s"] * (2 if x["cv"] else 1)
        method = "tuning"
    elif stage == "Final training" and x["refit_s"]:
        rem = x["refit_s"] * (2 if x["cv"] else 1) - (el - x["stage_t0"])
        method = "refit"
    if rem is None or rem <= 0:
        return None
    finish = (datetime.fromisoformat(as_of) + timedelta(seconds=rem)).isoformat(timespec="seconds") if as_of else None
    return {"remaining_s": round(rem, 1), "finish_at": finish, "method": method, "confidence": "low"}


def run_status(run_dir: str | Path) -> dict[str, Any]:
    return summarize(read_events(run_dir), now=datetime.now().astimezone())


def list_runs(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Runs with an events file, newest first: run_id, run_dir, state, started, stage, progress."""
    root = Path(runs_dir)
    if not root.exists():
        return []
    out = []
    for p in root.iterdir():
        if (p / EVENTS_FILE).exists():
            s = run_status(p)
            out.append({"run_id": s["run_id"] or p.name, "run_dir": str(p), "state": s["state"],
                        "started": s["started"], "stage": s["stage"], "progress": s["progress"],
                        "mtime": (p / EVENTS_FILE).stat().st_mtime})
    return sorted(out, key=lambda r: r["mtime"], reverse=True)


def latest_run(runs_dir: str | Path) -> Path | None:
    runs = list_runs(runs_dir)
    return Path(runs[0]["run_dir"]) if runs else None
