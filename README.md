# Agentic AutoML

Agentic AutoML trainiert und vergleicht Klassifikationsmodelle für tabellarische Daten. Ein KI-Agent schlägt vor, wie die Daten aufbereitet werden und welche Modelle infrage kommen. Die Python-Pipeline führt die Aufbereitung aus, trainiert die Modelle und misst ihre Qualität. Über die Streamlit-Oberfläche lässt sich der Lauf verfolgen und das fertige Modell auf neue CSV-Dateien anwenden.

## START AI Hackathon

Agentic AutoML wurde gemeinsam von Daniel Langwost, Matin Rahimi, Bekir Taha Gede und Praveen Yogarasa für den Case 3 des START AI Hackathons entwickelt. Mit diesem Projekt haben wir den Hackathon gewonnen.

Die Aufgabe war, in der Nachschubplanung für jeden Artikel den zuständigen internen Ansprechpartner vorherzusagen. Im Hackathon-Lauf erreichte das ausgewählte XGBoost-Modell **99,14 % Macro-F1** auf 6.406 zurückgehaltenen, gelabelten Zeilen. Die Mehrheitsklassen-Baseline erreichte auf denselben Zeilen 5,00 %.

## GUI starten

Voraussetzungen sind `uv` und für das Training ein API-Key. OpenRouter ist als Anbieter voreingestellt. Die GUI startet man mit dem folgenden Befehl im Repository-Ordner.

```powershell
uv run --python 3.12 python -m streamlit run src/agentic_automl/gui/app.py
```

Anschließend öffnet man die GUI unter [localhost:8501](http://127.0.0.1:8501).

1. Unter **Daten** wählt man eine Trainings-CSV mit bekannten Klassen und ihre Zielspalte. Im Hackathon hieß sie `contact`.
2. Unter **Einstellungen für den Agenten** hinterlegt man den API-Schlüssel. Alternativ lässt sich `.env.example` nach `.env` kopieren und `LLM_API_KEY` dort setzen.
3. Mit **Modell trainieren** startet man den Lauf. Der Fortschritt erscheint unter **Training**, die Messwerte unter **Ergebnis**.
4. Unter **Vorhersagen** wählt man eine neue CSV aus. Die GUI speichert die vorhergesagten Klassen neben der Eingabedatei als `<dateiname>_predictions.csv`.

### Beispieldaten erzeugen

Mit diesen PowerShell-Befehlen erzeugt man eine synthetische Trainingsdatei. Als Zielspalte dient `label`.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
uv run --python 3.12 python scripts/make_synthetic_csv.py 1500 data/synthetic_train.csv
```

## Projektstruktur und Tests

- `src/agentic_automl/pipeline.py` steuert den Ablauf von der Datenprüfung bis zur Vorhersage.
- `src/agentic_automl/gui/` enthält die Streamlit-Oberfläche.
- `tests/` prüft unter anderem die Datenaufbereitung, die Pipeline und den GUI-Ablauf.
- `runs/` enthält lokal erzeugte Modelle, Berichte und Fortschrittslogs. Mit `uv run --python 3.12 automl watch --follow` lässt sich der neueste Lauf auch im Terminal verfolgen.

```powershell
uv run --python 3.12 --extra dev pytest
```

Der GUI-Test verwendet einen Test-Stub für das LLM und trainiert ein echtes Klassifikationsmodell.
