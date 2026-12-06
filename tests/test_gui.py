from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pandas as pd
from streamlit.testing.v1 import AppTest

from agentic_automl import pipeline
from conftest import FakeLLM


APP = Path(__file__).resolve().parents[1] / "src" / "agentic_automl" / "gui" / "app.py"


def test_gui_trains_from_selected_csv_and_predicts(tmp_path, dataset_path, monkeypatch):
    inference_path = tmp_path / "new.csv"
    original_rows = pd.read_csv(dataset_path, dtype=str).drop(columns="label").head(12)
    original_rows.to_csv(inference_path, index=False)
    actual_run = pipeline.run_pipeline
    fake = FakeLLM()
    release_fold = Event()

    def train(settings, *, event_cb):
        assert Path(settings.train_path) == dataset_path
        assert settings.target == "label"
        settings.runs_dir = str(tmp_path / "runs")
        settings.memory_dir = str(tmp_path / "memory")
        settings.llm_cache = False
        settings.tuning_max_trials = 1
        def capture(event):
            event_cb(event)
            if event["type"] == "fold_start" and not release_fold.wait(30):
                raise TimeoutError("The live view did not observe the fold")

        return actual_run(settings, llm_client=fake, event_cb=capture)

    monkeypatch.setattr(pipeline, "run_pipeline", train)
    monkeypatch.setenv("LLM_API_KEY", "local-test")
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["train_folder"] = str(tmp_path)
    app.session_state["predict_folder"] = str(tmp_path)
    app.run()
    assert not app.exception

    app.selectbox(key=f"train_entries_{tmp_path}").set_value(dataset_path).run()
    app.button(key="train_choose").click().run()
    app.selectbox(key=f"target_{dataset_path}").select("label").run()
    next(button for button in app.button if button.label == "Modell trainieren").click().run()
    try:
        deadline = monotonic() + 25
        while monotonic() < deadline:
            if any("Versuch 1" in line.value and "Validierung 1" in line.value for line in app.text):
                break
            sleep(0.1)
            app.run()
        else:
            raise AssertionError("The GUI did not show the running trial and fold")
    finally:
        release_fold.set()
    deadline = monotonic() + 35
    while "result" not in app.session_state and monotonic() < deadline:
        sleep(0.1)
        app.run()
    assert not app.exception
    result = app.session_state["result"]
    assert result.model_path.is_file()
    assert app.metric[0].label == "Erkennungsrate im Klassendurchschnitt"
    assert "c" in fake.calls

    next(button for button in app.button if button.label == "Neue Daten klassifizieren").click().run()
    app.selectbox(key=f"predict_entries_{tmp_path}").set_value(inference_path).run()
    app.button(key="predict_choose").click().run()
    next(button for button in app.button if button.label == "Klassifizieren").click().run()
    assert not app.exception
    predictions = pd.read_csv(tmp_path / "new_predictions.csv", dtype=str)
    assert list(predictions.columns) == ["id", "label"]
    pd.testing.assert_series_equal(predictions["id"], original_rows["id"])
    assert len(list((tmp_path / "runs").iterdir())) == 1
