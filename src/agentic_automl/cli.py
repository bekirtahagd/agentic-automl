"""Command line: `automl run --train path --target col [...]`, `automl predict --model path --input path`."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import Settings


def _run(a: argparse.Namespace) -> int:
    from .pipeline import run_pipeline

    s = Settings(train_path=a.train, target=a.target)
    for name in ("base_url", "api_key", "model", "use_case", "extra_info", "seed", "subset_threshold",
                 "max_train_rows", "runs_dir", "memory_dir", "tuning_max_trials", "tuning_patience"):
        v = getattr(a, name)
        if v is not None:
            setattr(s, name, v)
    s.max_cost_usd, s.max_minutes = a.max_cost, a.max_minutes
    s.min_quality = a.min_quality / 100 if a.min_quality is not None else None
    if a.no_cache:
        s.llm_cache = False
    last = {"stage": ""}

    def progress(stage: str, frac: float, detail: str) -> None:
        if stage != last["stage"]:
            last["stage"] = stage
            print(f"[{frac:4.0%}] {stage}", flush=True)
        elif detail and a.verbose:
            print(f"        {detail}", flush=True)

    try:
        res = run_pipeline(s, progress)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    r = res.report
    v = r["verdict"]
    print(f"\nVerdict: {v['label']} ({v['color']})\n{v['sentence']}")
    if v["min_quality_met"] is not None:
        print("Minimum quality reached." if v["min_quality_met"] else "Minimum quality NOT reached.")
    for line in v["unreliable_sentences"]:
        print(line)
    if v["too_few_to_judge"]:
        print("Too few examples to judge: " + ", ".join(v["too_few_to_judge"]))
    ch = r["chosen"]
    m = {x["metric"]: x["model"] for x in r["metrics"]}
    print(f"Model: {ch['estimator']} with the {ch['rule']} rule (chosen by the {ch['chosen_by']})")
    print(f"Test: balanced accuracy {m['balanced_accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}, "
          f"accuracy {m['accuracy']:.4f}")
    u = r["usage"]
    print(f"Runtime {u['runtime_s']:.0f}s, tokens {u['tokens_in']}+{u['tokens_out']}, cost ${u['cost_usd']:.4f}, "
          f"peak memory {u['peak_memory_mb']} MB")
    for nline in r["notes"]:
        print(f"Note: {nline}")
    print(f"Model: {res.model_path}\nReport: {res.run_dir / 'report.json'}")
    return 0


def _predict(a: argparse.Namespace) -> int:
    from .pipeline import classify_csv

    out = classify_csv(a.model, a.input, a.output, a.chunksize)
    print(json.dumps(out, indent=1))
    return 0


def format_event(e: dict) -> str | None:
    """One readable line per event for `automl watch` (None = not shown)."""
    t, head = e.get("type"), f"[{e.get('elapsed_s', 0):7.1f}s]"
    if t == "stage":
        return f"{head} == {e.get('stage')} ({e.get('progress', 0):.0%})"
    if t == "progress" and e.get("message") and ": trial " not in e["message"]:  # trials have own events
        return f"{head}    {e['message']}"
    if t == "llm_start":
        return f"{head}    LLM {e.get('step')} (try {e.get('attempt')}) ..."
    if t == "llm_call":
        tot = e.get("totals") or {}
        resp = " ".join(str(e.get("response") or "").split())
        return (f"{head}    LLM {e.get('step')}: {e.get('tokens_in')}+{e.get('tokens_out')} tokens, "
                f"${e.get('cost_usd', 0):.4f}, {e.get('latency_s')}s (total ${tot.get('cost_usd', 0):.4f})\n"
                f"             {resp[:300]}")
    if t in ("llm_error", "warning"):
        return f"{head} !! {e.get('step')}: {e.get('error') or e.get('message')}"
    if t == "decision":
        return f"{head} -> {e.get('step')}: {e.get('summary')}"
    if t == "trial_start":
        return f"{head}    {e.get('estimator')} trial {e.get('trial')}/{e.get('max_trials')} started"
    if t == "fold_start":
        return f"{head}    {e.get('estimator')} validation fold {e.get('fold')}/{e.get('n_folds')}"
    if t == "trial":
        loss, best = e.get("loss"), e.get("best_loss")
        return (f"{head}    {e.get('estimator')} trial {e.get('trial')}/{e.get('max_trials')}: "
                f"{'pruned/failed' if loss is None else f'log-loss {loss:.4f}'}"
                + ("" if best is None else f", best {best:.4f}"))
    if t == "candidate_done":
        b = e.get("best") or {}
        return (f"{head} -> {e.get('estimator')} done: {e.get('n_trials')} trials"
                + (f", error {e['error']}" if e.get("error") else f", macro-F1 {b.get('macro_f1', 0):.4f}"))
    if t == "note":
        return f"{head} note: {e.get('message')}"
    if t == "run_finished":
        return f"{head} DONE: {e.get('chosen')}, test {e.get('test')}"
    if t == "run_failed":
        return f"{head} FAILED: {e.get('error')}"
    return None


def _watch(a: argparse.Namespace) -> int:
    import time
    from pathlib import Path

    from .events import EventReader, latest_run, summarize

    run_dir = Path(a.run) if a.run else latest_run(a.runs_dir)
    if run_dir is None or not (run_dir / "events.jsonl").exists():
        print("No run with events.jsonl found.", file=sys.stderr)
        return 2
    print(f"Watching {run_dir}")
    reader = EventReader(run_dir)
    while True:
        for e in reader.poll():
            line = format_event(e)
            if line:
                print(line, flush=True)
            if e.get("type") in ("trial", "candidate_done") and e.get("stage") != "Done":
                eta = summarize(reader.events[: reader.events.index(e) + 1])["eta"] or {}
                if eta.get("remaining_s") is not None:
                    print(f"             ETA ~{eta['remaining_s'] / 60:.1f} min ({eta['method']}, "
                          f"{eta['confidence']} confidence)", flush=True)
            if e.get("type") in ("run_finished", "run_failed"):
                return int(e.get("type") == "run_failed")
        if not a.follow:
            return 0
        time.sleep(a.interval)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="automl", description="Agentic AutoML for tabular classification")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="build a model from a CSV file")
    r.add_argument("--train", required=True)
    r.add_argument("--target", required=True)
    r.add_argument("--base-url", dest="base_url")
    r.add_argument("--api-key", dest="api_key", help="default: env LLM_API_KEY")
    r.add_argument("--model", help="default: env LLM_MODEL")
    r.add_argument("--use-case", dest="use_case")
    r.add_argument("--info", dest="extra_info")
    r.add_argument("--max-cost", type=float, help="maximum LLM cost in USD")
    r.add_argument("--max-minutes", type=float, help="maximum run time in minutes")
    r.add_argument("--min-quality", type=float, help="minimum balanced accuracy in percent")
    r.add_argument("--seed", type=int)
    r.add_argument("--subset-threshold", dest="subset_threshold", type=int)
    r.add_argument("--max-train-rows", dest="max_train_rows", type=int)
    r.add_argument("--max-trials", dest="tuning_max_trials", type=int)
    r.add_argument("--patience", dest="tuning_patience", type=int)
    r.add_argument("--runs-dir", dest="runs_dir")
    r.add_argument("--memory-dir", dest="memory_dir")
    r.add_argument("--no-cache", action="store_true", help="do not reuse cached LLM answers")
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(fn=_run)
    q = sub.add_parser("predict", help="classify a CSV with a saved model")
    q.add_argument("--model", required=True)
    q.add_argument("--input", required=True)
    q.add_argument("--output")
    q.add_argument("--chunksize", type=int, default=200_000)
    q.set_defaults(fn=_predict)
    w = sub.add_parser("watch", help="show the live events of a run (default: the newest run)")
    w.add_argument("run", nargs="?", help="run folder; default: newest run in --runs-dir")
    w.add_argument("--runs-dir", dest="runs_dir", default="runs")
    w.add_argument("-f", "--follow", action="store_true", help="keep waiting for new events")
    w.add_argument("--interval", type=float, default=1.0)
    w.set_defaults(fn=_watch)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if getattr(a, "verbose", False) else logging.WARNING)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
