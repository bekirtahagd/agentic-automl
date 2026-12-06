"""Local Streamlit workspace for selecting data, training, and predicting."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from agentic_automl.config import Settings
from agentic_automl.events import redact, summarize
from agentic_automl.pipeline import RunResult, classify_csv, run_pipeline, save_comment


VIEWS = ("Daten", "Training", "Ergebnis", "Vorhersagen")
STAGE_LABELS = {
    "Analysing data": "Daten prüfen",
    "Cleaning data": "Daten aufbereiten",
    "Choosing models": "Modelle auswählen",
    "Tuning models": "Modelle vergleichen",
    "Final training": "Modell prüfen und speichern",
    "Done": "Training abgeschlossen",
}
LLM_STEP_LABELS = {
    "split": "Testaufteilung festlegen",
    "search_terms": "Frühere Läufe suchen",
    "turn_a": "Datenaufbereitung planen",
    "turn_b": "Bereinigungsvorschläge prüfen",
    "turn_c": "Modellkandidaten auswählen",
    "turn_d": "Modellergebnisse prüfen",
}
VERDICTS = {
    "green": "Gut",
    "yellow": "Mit Vorsicht nutzbar",
    "red": "Nicht zuverlässig",
}
DATA_DIR = Path(__file__).resolve().parents[4] / "auftraginformationen" / "data"


def show(view: str) -> None:
    st.session_state["view"] = view


def select_csv(key: str, label: str) -> Path | None:
    """Browse the Streamlit server's filesystem and return a selected CSV path."""
    initial_folder = DATA_DIR if DATA_DIR.is_dir() else Path.cwd()
    folder_key = f"{key}_folder"
    selected_key = f"{key}_selected"
    with st.popover(label):
        location = st.text_input("Ordnerpfad", str(initial_folder), key=folder_key)
        try:
            folder = Path(location).expanduser().resolve(strict=True)
            entries = sorted(
                (path for path in folder.iterdir()
                 if path.is_dir() or (path.is_file() and path.suffix.lower() == ".csv")),
                key=lambda path: (not path.is_dir(), path.name.casefold()),
            )
        except (OSError, RuntimeError):
            st.error("Der Ordner lässt sich nicht öffnen. Prüfe den Pfad und die Leserechte.")
        else:
            def open_folder(path: Path) -> None:
                st.session_state[folder_key] = str(path)

            st.button("Übergeordneter Ordner", key=f"{key}_up", on_click=open_folder,
                      args=(folder.parent,), disabled=folder == folder.parent)
            choice = st.selectbox(
                "Ordnerinhalt", entries, index=None, placeholder="Ordner oder CSV auswählen",
                format_func=lambda path: path.name + ("/" if path.is_dir() else ""),
                key=f"{key}_entries_{folder}",
            )
            if choice is not None and choice.is_dir():
                st.button("Ordner öffnen", key=f"{key}_open", on_click=open_folder, args=(choice,))
            elif choice is not None and st.button("CSV übernehmen", key=f"{key}_choose"):
                st.session_state[selected_key] = choice
            elif not entries:
                st.caption("In diesem Ordner liegen keine CSV-Dateien oder Unterordner.")

    selected = st.session_state.get(selected_key)
    if selected is not None:
        if not selected.is_file():
            st.error("Die gewählte CSV-Datei ist nicht mehr verfügbar. Wähle eine andere Datei.")
            return None
        st.caption(str(selected))
    return selected


def begin_training(settings: Settings) -> None:
    st.session_state["training_job"] = settings
    st.session_state.pop("training_error", None)
    show("Training")


def data_view() -> None:
    st.header("Trainingsdaten")
    path = select_csv("train", "Trainingsdatei auswählen")
    columns = []
    if path:
        try:
            columns = list(pd.read_csv(path, nrows=0).columns)
        except (OSError, ValueError):
            st.error("Der Spaltenkopf lässt sich nicht lesen. Prüfe das CSV-Format.")
    target = st.selectbox("Zielspalte", columns, index=None, disabled=not columns,
                          placeholder="Spalte auswählen", key=f"target_{path}")

    settings = Settings(train_path=str(path or ""), target=target or "")
    with st.expander("Anwendungsfall und Grenzen"):
        settings.use_case = st.text_input("Anwendungsfall")
        settings.extra_info = st.text_area("Hinweise zu den Daten", height=80)
        cost, duration, quality = st.columns(3)
        settings.max_cost_usd = cost.number_input("Kostenlimit in USD", min_value=0.0, value=None, step=0.1)
        settings.max_minutes = duration.number_input("Zeitlimit in Minuten", min_value=0.1, value=None)
        minimum = quality.number_input("Mindestqualität in %", min_value=0.0, max_value=100.0,
                                       value=None, help="Balanced Accuracy auf den Testdaten")
        settings.min_quality = None if minimum is None else minimum / 100
    with st.expander("Einstellungen für den Agenten"):
        settings.base_url = st.text_input("Anbieter-URL", settings.base_url).strip()
        settings.model = st.text_input("LLM-Modell", settings.model).strip()
        entered_key = st.text_input("API-Schlüssel", type="password",
                                    placeholder="Aus der Umgebung geladen" if settings.api_key else "")
        settings.api_key = entered_key.strip() or settings.api_key
    with st.expander("Erweiterte Einstellungen"):
        threshold, capacity, seed = st.columns(3)
        settings.subset_threshold = threshold.number_input(
            "Stichprobe ab Zeilenzahl", min_value=1, value=settings.subset_threshold)
        settings.max_train_rows = capacity.number_input(
            "Maximale Trainingszeilen", min_value=1, value=settings.max_train_rows)
        settings.seed = seed.number_input("Zufallsstart", min_value=0, value=settings.seed,
                                          max_value=2**32 - 1)

    if path and target and not settings.api_key:
        st.caption("Hinterlege einen API-Schlüssel in den Agenten-Einstellungen oder in der lokalen .env.")
    st.button("Modell trainieren", type="primary",
              disabled=not (path and target and settings.api_key and settings.base_url and settings.model),
              on_click=begin_training, args=(settings,))


def duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    if not minutes:
        return f"{seconds} Sek."
    hours, minutes = divmod(minutes, 60)
    return f"{hours} Std. {minutes:02} Min." if hours else f"{minutes} Min. {seconds:02} Sek."


@st.fragment(run_every=1.0)
def live_training_view() -> None:
    job = st.session_state["live_training"]
    settings = job["settings"]
    events = job["events"]
    while True:
        try:
            events.append(job["queue"].get_nowait())
        except Empty:
            break
    status = summarize(events, now=datetime.now().astimezone())

    if job["future"].done():
        st.session_state.pop("live_training")
        try:
            result = job["future"].result()
        except Exception as error:
            message = status["error"] or redact(str(error), settings.api_key)
            st.session_state["training_error"] = f"Training abgebrochen. {message}"
        else:
            st.session_state["result"] = result
            st.session_state["memory_dir"] = settings.memory_dir
            st.session_state.pop("prediction", None)
            st.session_state["next_view"] = "Ergebnis"
        st.rerun()

    stage = status["stage"] or "Analysing data"
    st.progress(max(0.0, min(1.0, status["progress"])), text=STAGE_LABELS.get(stage, stage))
    llm = status["llm"]
    candidate = next(((name, info) for name, info in status["tuning"].items()
                      if info["status"] == "running"), None)
    if llm["running"]:
        step = LLM_STEP_LABELS.get(llm["running"]["step"], "Agentenentscheidung")
        st.text(f"Warte auf Antwort · {step}")
    elif candidate:
        name, info = candidate
        parts = [name, f'Modell {info["index"]} von {info["n_candidates"]}']
        if info.get("active_trial") is not None:
            parts.append(f'Versuch {info["active_trial"]} von bis zu {info["max_trials"]}')
        elif info["trials"]:
            parts.append(f'{info["trials"]} Versuche verarbeitet')
        if info.get("active_fold") is not None:
            parts.append(f'Validierung {info["active_fold"]} von {info["n_folds"]}')
        st.text(" · ".join(parts))
    elif status["message"]:
        st.text(status["message"])

    timing = [f'Laufzeit {duration(status["elapsed_s"])}']
    if status["eta"] and status["eta"]["remaining_s"] is not None:
        timing.append(f'Restzeit ca. {duration(status["eta"]["remaining_s"])}')
    else:
        timing.append("Restzeit noch offen")
    if status["budget_remaining_s"] is not None:
        timing.append(f'Zeitbudget verbleibend {duration(status["budget_remaining_s"])}')
    st.caption(" · ".join(timing))
    if status["seconds_since_update"] is not None:
        st.caption(f'Letzte Meldung vor {duration(status["seconds_since_update"])}')

    with st.expander("Laufdetails"):
        st.caption(f'{llm["calls"]} Agentenaufrufe · {llm["tokens_in"] + llm["tokens_out"]:,} Tokens · '
                   f'{llm["cost_usd"]:.4f} USD')
        if status["tuning"]:
            st.dataframe([
                {"Modell": name, "Versuche": info["trials"], "Limit": info["max_trials"],
                 "Bester Log-Loss": info["best_loss"]}
                for name, info in status["tuning"].items()
            ], hide_index=True)
        if status["warnings"]:
            st.text(status["warnings"][-1])


def training_view() -> None:
    st.header("Training")
    if settings := st.session_state.pop("training_job", None):
        events = SimpleQueue()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="automl-training")
        future = executor.submit(run_pipeline, settings, event_cb=events.put)
        executor.shutdown(wait=False)
        st.session_state["live_training"] = {
            "settings": settings, "future": future, "queue": events, "events": [],
        }

    if job := st.session_state.get("live_training"):
        settings = job["settings"]
        st.caption(f"{Path(settings.train_path).name} · Zielspalte {settings.target}")
        live_training_view()
    elif message := st.session_state.get("training_error"):
        st.error(message)
        st.button("Zurück zu den Trainingsdaten", on_click=show, args=("Daten",))
    elif st.session_state.get("result"):
        st.write("Das Modell wurde trainiert und gespeichert.")
        st.button("Ergebnis ansehen", type="primary", on_click=show, args=("Ergebnis",))
    else:
        st.write("Wähle die Trainingsdatei und die Zielspalte, um das Training zu starten.")
        st.button("Zu den Trainingsdaten", on_click=show, args=("Daten",))


def result_view(result: RunResult) -> None:
    report = result.report
    verdict = report["verdict"]
    headline = report["headline"]
    header, outcome = st.columns([3, 2], vertical_alignment="center")
    header.header("Modellergebnis")
    color = verdict["color"]
    outcome.badge(VERDICTS.get(color, verdict["label"]), color=color if color in VERDICTS else "gray")
    test_rows = f'{report["validation_scheme"]["n_test"]:,}'.replace(",", ".")
    st.caption(f'{Path(report["data_file"]).name} · {report["chosen"]["estimator"]} · {test_rows} Testfälle')
    st.metric("Erkennungsrate im Klassendurchschnitt",
              f'{headline["balanced_accuracy"]:.2%}'.replace(".", ","),
              help="Balanced Accuracy. Jede im Test vertretene Klasse zählt gleich viel.")
    baseline = f'{headline["baseline_balanced_accuracy"]:.2%}'.replace(".", ",")
    st.caption(f"Häufigste Kategorie als Standardantwort · {baseline}")
    if verdict["min_quality_met"] is not None:
        st.write("Mindestqualität erreicht." if verdict["min_quality_met"] else "Mindestqualität verfehlt.")
    if verdict["weak_classes"]:
        st.write("Schwach erkannte Kategorien")
        st.text(", ".join(verdict["weak_classes"]))
    if verdict["too_few_to_judge"]:
        st.write("Zu wenige Testfälle für eine Einschätzung")
        st.text(", ".join(verdict["too_few_to_judge"]))
    if report.get("llm_failed_steps"):
        st.caption("Für einzelne Agentenschritte wurden Standardentscheidungen verwendet.")

    with st.expander("Prüfdetails"):
        st.dataframe(pd.DataFrame(report["metrics"]).rename(
            columns={"metric": "Kennzahl", "model": "Modell", "baseline": "Mehrheits-Baseline"}),
            hide_index=True)
        st.subheader("Kennzahlen je Klasse")
        st.dataframe(report["per_class"], hide_index=True)
        matrix = report["confusion_matrix"]
        st.subheader("Konfusionsmatrix")
        st.caption("Zeilen zeigen die tatsächlichen Klassen, Spalten die Vorhersagen.")
        st.dataframe(pd.DataFrame(matrix["matrix"], index=matrix["labels"], columns=matrix["labels"]))
        st.subheader("Modellauswahl")
        st.text(report["chosen"]["reason"])
        st.json({"gewählt": report["chosen"], "Kandidaten": report["candidates"]})
        st.subheader("Datenaufbereitung")
        st.dataframe(report["cleaning_log"], hide_index=True)
        st.subheader("Datensplit und Laufzeit")
        st.json({"Validierung": report["validation_scheme"], "Laufdaten": report["usage"]})
        st.caption(f"Bericht gespeichert unter {result.run_dir / 'report.json'}")
    with st.expander("Lauf kommentieren"):
        with st.form(f"comment_{result.run_id}"):
            comment = st.text_area("Kommentar", height=80)
            if st.form_submit_button("Kommentar speichern"):
                try:
                    saved = save_comment(Settings(memory_dir=st.session_state["memory_dir"]), result.run_id, comment)
                except OSError:
                    saved = False
                if saved:
                    st.success("Kommentar gespeichert.")
                else:
                    st.error("Der Kommentar konnte nicht im Laufverlauf gespeichert werden.")
    st.button("Neue Daten klassifizieren", type="primary", on_click=show, args=("Vorhersagen",))


def prediction_view(result: RunResult) -> None:
    st.header("Neue Daten klassifizieren")
    st.caption(f'Gespeichertes Modell · {result.report["chosen"]["estimator"]}')
    path = select_csv("predict", "CSV für Vorhersagen auswählen")
    if path is None:
        return
    output = path.with_name(f"{path.stem}_predictions.csv")
    overwrite = output.exists()
    confirmed = not overwrite or st.checkbox("Vorhandene Vorhersagedatei ersetzen", key=f"replace_{output}")
    if st.button("Klassifizieren", type="primary", disabled=not confirmed):
        st.session_state.pop("prediction", None)
        try:
            with st.spinner("CSV wird klassifiziert"):
                with TemporaryDirectory(prefix=".automl-", dir=output.parent) as temp_dir:
                    temporary = Path(temp_dir) / output.name
                    stats = classify_csv(result.model_path, path, temporary)
                    temporary.replace(output)
                    stats["output_path"] = str(output)
            st.session_state["prediction"] = (path, stats)
        except Exception as error:
            st.error(f"Vorhersage abgebrochen. {error}")
    prediction = st.session_state.get("prediction")
    if prediction and prediction[0] == path:
        stats = prediction[1]
        st.write(f'{stats["rows"]:,} Vorhersagen gespeichert'.replace(",", "."))
        st.caption(stats["output_path"])
        with st.expander("Verteilung der vorhergesagten Klassen"):
            st.dataframe([{"Klasse": key, "Vorhersagen": count}
                          for key, count in stats["distribution"].items()], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Agentic AutoML", layout="centered")
    st.html("""
        <style>
        .stMainBlockContainer { max-width: 760px; padding-top: 1.75rem; }
        h1, h2, h3 { letter-spacing: -0.02em; }
        [data-testid="stHeading"] h1 { font-size: 1.125rem; padding: 0; }
        [data-testid="stHeading"] h2 { font-size: 1.625rem; line-height: 1.2; }
        [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
        </style>
    """)
    st.title("Agentic AutoML")
    if next_view := st.session_state.pop("next_view", None):
        show(next_view)
    if "view" not in st.session_state:
        show("Daten")
    view = st.segmented_control("Arbeitsablauf", VIEWS, key="view", label_visibility="collapsed",
                                disabled=("training_job" in st.session_state
                                          or "live_training" in st.session_state)) or "Daten"
    result = st.session_state.get("result")
    if view == "Daten":
        data_view()
    elif view == "Training":
        training_view()
    elif result is None:
        st.write("Trainiere zuerst ein Modell mit einer CSV-Datei.")
        st.button("Zu den Trainingsdaten", on_click=show, args=("Daten",))
    elif view == "Ergebnis":
        result_view(result)
    else:
        prediction_view(result)


if __name__ == "__main__":
    main()
