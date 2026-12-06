# Agentic AutoML

One LLM agent decides, deterministic Python computes: CSV + target column in, tuned classifier,
plain-language verdict and a reusable prediction model out. Status: work in progress.

```bash
python -m pip install -e ".[dev]"
cp .env.example .env        # then put your key into .env (never committed); env variables also work
automl run --train data/train.csv --target contact --max-minutes 20
automl predict --model runs/<run>/model.joblib --input data/test_features.csv
python -m pytest
```

Place your own CSVs in `data/` and adjust the target name to match your training file.

## Local GUI

From the repository root, install the project and run:

```bash
python -m streamlit run src/agentic_automl/gui/app.py
```

In **Daten**, select a local CSV and its target column. Provide an API key in
the agent settings or through `LLM_API_KEY` in the local `.env`. Train the model,
then select a new CSV under **Vorhersagen**. Predicted labels are saved next to
that file as `<name>_predictions.csv`.

The **Training** view refreshes while the run works in the background. It shows
the current model, tuning trial and validation fold when available, elapsed time,
and agent steps waiting for a response. The remaining-time estimate appears
once there are measured trials to base it on.

## Interface for the GUI

The GUI needs only these three functions from `agentic_automl.pipeline` and `Settings` from
`agentic_automl.config` (every GUI field of step 1 is a `Settings` attribute).

| Call | Purpose |
|---|---|
| `run_pipeline(settings, progress_cb) -> RunResult` | Runs everything. `progress_cb(stage, fraction, detail)`; stages: Analysing data, Cleaning data, Choosing models, Tuning models, Final training, Done. Raises `ValueError` for bad input (no API key, unknown target, regression target). |
| `save_comment(settings, run_id, comment)` | Stores the user's comment in the run memory. |
| `classify_csv(model_path, input_path) -> dict` | Chunked prediction; writes `<name>_predictions.csv` next to the input and returns `output_path`, `rows`, `distribution`. |

`RunResult.report` is the same dict as `runs/<run_id>/report.json` and holds everything the GUI shows:

- `verdict`: `color` (green/yellow/red), `label`, `sentence`, `min_quality_met`, `weak_classes`,
  `unreliable_sentences`, `too_few_to_judge`
- `headline`: `balanced_accuracy`, `baseline_balanced_accuracy`
- `metrics`: list of `{metric, model, baseline}`; `per_class`: rows with precision/recall/f1/fpr
- `confusion_matrix`: `labels`, `matrix`
- `candidates` (validation scores, default vs tuned, reasons), `combinations` (model x decision rule),
  `chosen` (estimator, rule, reason, best_params, default_scores, tuned_scores)
- `cleaning_log`, `validation_scheme`, `usage` (runtime, tokens, cost, `per_stage`), `notes`
  (includes "LLM step failed, defaults used" messages), `run_id`, `model_path`

## Live log for a progress view (`events.jsonl`)

Every run writes `runs/<run_id>/events.jsonl` while it runs: one JSON object per line, flushed
after every line, never the API key. `llm_log.jsonl` (full prompts and answers) stays as before.
Watch a run in a terminal with `automl watch --follow` (newest run) or `automl watch runs/<run_id> -f`.

Common fields of every event (schema version `v` = 1):
`v`, `seq` (1, 2, 3 ... without gaps), `ts` (local ISO time), `elapsed_s`, `run_id`, `type`, `stage`.

| `type` | Extra fields | When |
|---|---|---|
| `run_started` | `run_dir`, `data_file`, `target`, `settings` | first event |
| `stage` | `progress` (0..1), `previous_stage`, `previous_stage_s` | a new stage starts (last one: `Done`) |
| `progress` | `progress`, `message` | detail inside a stage (rows read, cleaning, refit ...) |
| `llm_start` | `step`, `attempt`, `n_messages`, `model` | an LLM request was sent (show "waiting for LLM") |
| `llm_call` | `step`, `attempt`, `model`, `prompt`, `response`, `tokens_in`, `tokens_out`, `cost_usd`, `latency_s`, `cached`, `totals` {`tokens_in`, `tokens_out`, `cost_usd`} | an LLM answer arrived; `response` is the raw answer |
| `llm_error` | `step`, `attempt`, `error` | the provider call failed |
| `warning` | `step`, `message` | an LLM step fell back to defaults or hit the cost limit |
| `decision` | `step` (`split`, `data`, `models`, `final`), `summary`, `details` | what the agent decided, parsed |
| `candidate_start` | `estimator`, `index`, `n_candidates`, `time_budget_s`, `max_trials` | tuning of a model starts |
| `trial_start` | `estimator`, `trial`, `max_trials`, `n_folds` | one tuning trial starts |
| `fold_start` | `estimator`, `trial`, `fold`, `n_folds` | fitting starts for a validation fold |
| `trial` | `estimator`, `trial`, `max_trials`, `state`, `loss`, `best_loss`, `is_best`, `params`, `duration_s`, `error` | one tuning trial finished (`loss` = validation log-loss, `null` if pruned/failed) |
| `candidate_done` | `estimator`, `n_trials`, `tuning_s`, `error`, `default`, `best`, `best_params`, `fit_time_s`, `n_fit_rows` | tuning of a model finished |
| `note` | `message` | a note that also ends up in `report.json` |
| `run_finished` | `runtime_s`, `verdict`, `chosen`, `test` (macro_f1, balanced_accuracy, accuracy), `usage`, `model_path`, `report_path` | last event of a successful run |
| `run_failed` | `error`, `error_type` | last event when the run raised (also on Ctrl+C) |

Reading API in `agentic_automl.events`:

| Call | Purpose |
|---|---|
| `run_pipeline(settings, progress_cb, event_cb=fn)` | `fn(event_dict)` gets every event in-process (same dicts as in the file) |
| `latest_run(runs_dir)`, `list_runs(runs_dir)` | find the running/newest run (the run folder exists from the first event on) |
| `run_status(run_dir)` | one dict for the progress view: `state` (running/done/failed), `stage`, `progress`, `message`, `elapsed_s`, `stage_times_s`, `llm` {`calls`, `running`, `tokens_in`, `tokens_out`, `cost_usd`, `errors`, `last`}, `tuning` {estimator: `status`, `trials`, `max_trials`, `best_loss`}, `decisions`, `notes`, `warnings`, `result`, `error`, `eta` {`remaining_s`, `finish_at`, `method`, `confidence`} |
| `EventReader(run_dir).poll()` | only the new events since the last call (for polling every 1-2 s); `.status()` = `run_status` |
| `read_events(run_dir, since_seq=0, types=None)` | all events, optionally filtered |

The live status updates `elapsed_s` at each poll. The status exposes `active_trial`,
`active_fold` and `n_folds` for the current candidate. An ETA is available when completed
trials or fits provide a basis for estimating remaining work. `budget_remaining_s` tracks
the configured time budget separately.

## Robustness checks (run locally with a real LLM)

```bash
# 1 sample with every column renamed: the result must be structurally the same as on the original
python scripts/rename_columns.py data/train.csv data/renamed_train.csv --target contact
python scripts/rename_columns.py data/test_features.csv data/renamed_test.csv
automl run --train data/renamed_train.csv --target outcome --max-minutes 15
automl predict --model runs/<run>/model.joblib --input data/renamed_test.csv

# 2 large file: peak memory must stay roughly flat between 5M and 50M rows
python scripts/make_synthetic_csv.py 5000000 data/big5.csv
python scripts/make_synthetic_csv.py 50000000 data/big50.csv
automl run --train data/big5.csv --target label --max-minutes 20      # prints "peak memory ... MB"
automl run --train data/big50.csv --target label --max-minutes 20
```
