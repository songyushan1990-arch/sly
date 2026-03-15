from __future__ import annotations

import numpy as np


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> float:
    if y_true.size == 0:
        return 0.0

    scores: list[float] = []
    for class_index in range(num_classes):
        true_positive = float(np.sum((y_true == class_index) & (y_pred == class_index)))
        false_positive = float(np.sum((y_true != class_index) & (y_pred == class_index)))
        false_negative = float(np.sum((y_true == class_index) & (y_pred != class_index)))

        precision = true_positive / max(true_positive + false_positive, 1.0)
        recall = true_positive / max(true_positive + false_negative, 1.0)
        if precision + recall == 0.0:
            scores.append(0.0)
            continue
        scores.append(2.0 * precision * recall / (precision + recall))

    return float(np.mean(scores))


def summarize_predictions(
    grouped_true: dict[str, list[int]],
    grouped_pred: dict[str, list[int]],
    num_classes: int,
) -> dict[str, float]:
    results: dict[str, float] = {}
    for prefix in ("full", "missing", "overall"):
        y_true = np.asarray(grouped_true[prefix], dtype=np.int64)
        y_pred = np.asarray(grouped_pred[prefix], dtype=np.int64)
        results[f"{prefix}_accuracy"] = compute_accuracy(y_true, y_pred)

    overall_true = np.asarray(grouped_true["overall"], dtype=np.int64)
    overall_pred = np.asarray(grouped_pred["overall"], dtype=np.int64)
    results["macro_f1"] = compute_macro_f1(overall_true, overall_pred, num_classes)
    return results
