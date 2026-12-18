"""Evaluation metrics computed from per-question option probabilities."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .data import TASK_INDEX, TASKS


def roc_auc(scores, labels) -> float:
    """Mann-Whitney AUC with tied scores counted as half."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    positives, negatives = scores[labels], np.sort(scores[~labels])
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    below = np.searchsorted(negatives, positives, side="left")
    below_or_equal = np.searchsorted(negatives, positives, side="right")
    return float((below + below_or_equal).sum() / 2 / (len(positives) * len(negatives)))


def expected_calibration_error(confidence, correct, bins: int = 15) -> float:
    """Weighted gap between confidence and accuracy over equal-width confidence bins."""
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        selected = index == b
        if selected.any():
            error += selected.mean() * abs(confidence[selected].mean() - correct[selected].mean())
    return float(error)


def summarize(probabilities: list[list[float]], labels: list[int], tasks: list[int]) -> dict[str, float]:
    """probabilities[i] holds the option distribution (real options only) for question i."""
    if not labels:
        return {}
    predictions = [int(np.argmax(p)) for p in probabilities]
    correct = [int(p == y) for p, y in zip(predictions, labels)]
    confidence = [float(max(p)) for p in probabilities]
    nll = [-float(np.log(max(p[y], 1e-12))) for p, y in zip(probabilities, labels)]

    metrics = {"accuracy": float(np.mean(correct)), "nll": float(np.mean(nll)),
               "ece": expected_calibration_error(confidence, correct)}

    by_task = defaultdict(list)
    for i, t in enumerate(tasks):
        by_task[t].append(i)
    for t, rows in by_task.items():
        metrics[f"accuracy_{TASKS[t]}"] = float(np.mean([correct[i] for i in rows]))
        metrics[f"count_{TASKS[t]}"] = len(rows)
    metrics["accuracy_macro"] = float(np.mean([metrics[f"accuracy_{TASKS[t]}"] for t in by_task]))

    noul = by_task.get(TASK_INDEX["noul"], [])
    if noul:
        p_yes = [probabilities[i][1] for i in noul]
        y = [labels[i] for i in noul]
        metrics["noul_brier"] = float(np.mean([(p - t) ** 2 for p, t in zip(p_yes, y)]))
        if 0 < sum(y) < len(y):
            metrics["noul_auc"] = roc_auc(p_yes, y)

    score = by_task.get(TASK_INDEX["score"], [])
    if score:
        expected = [float(np.dot(probabilities[i], np.arange(len(probabilities[i])))) for i in score]
        truth = [labels[i] for i in score]
        metrics["score_mae"] = float(np.mean([abs(e - t) for e, t in zip(expected, truth)]))
        metrics["score_within_1"] = float(np.mean([abs(predictions[i] - labels[i]) <= 1 for i in score]))
    return metrics
