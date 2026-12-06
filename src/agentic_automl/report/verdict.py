"""Traffic-light verdict in plain language."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import config

LABELS = {"green": "Good", "yellow": "Usable with care", "red": "Not reliable"}


def make_verdict(test: dict[str, Any], baseline: dict[str, Any], classes: list[str],
                 min_quality: float | None = None) -> dict[str, Any]:
    pc = test["per_class"]
    support = np.asarray(pc["support"], dtype=float)
    counts = np.asarray(test.get("support_counts", support))
    recall, fpr = np.asarray(pc["recall"]), np.asarray(pc["fpr"])
    judge = counts >= config.MIN_TEST_ROWS_TO_JUDGE
    too_few = [classes[i] for i in range(len(classes)) if not judge[i] and counts[i] > 0]
    weak = [classes[i] for i in range(len(classes)) if judge[i] and recall[i] < config.WEAK_RECALL]
    high_fpr = [classes[i] for i in range(len(classes)) if judge[i] and fpr[i] > config.DECISION_MAX_FPR]
    k = len(classes)
    ba, f = test["balanced_accuracy"], test["macro_f1"]
    f0 = baseline["macro_f1"]
    s = (ba - 1 / k) / (1 - 1 / k) if k > 1 else 0.0
    met = None
    if min_quality is not None:
        met = ba >= min_quality
        color = "red" if not met else ("yellow" if weak else "green")
    else:
        if f < 0.5 or f - f0 < 0.1 or s < 0.25:
            color = "red"
        elif f >= 0.8 and s >= 0.6 and not weak and not high_fpr:
            color = "green"
        else:
            color = "yellow"
    base_ba = baseline["balanced_accuracy"]
    sentence = (f"The model sorts {ba:.0%} of cases correctly, balanced across all {k} categories. "
                f"Guessing would get {base_ba:.0%}.")
    unreliable = [f"Predictions of '{c}' are often wrong." for c in weak]
    return {
        "color": color, "label": LABELS[color], "sentence": sentence,
        "balanced_accuracy": ba, "baseline_balanced_accuracy": base_ba,
        "min_quality": min_quality, "min_quality_met": met,
        "weak_classes": weak, "high_fpr_classes": high_fpr, "too_few_to_judge": too_few,
        "unreliable_sentences": unreliable, "skill": s,
    }
