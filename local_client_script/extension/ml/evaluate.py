"""Evaluation metrics for closed-set classification tasks."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List


def confusion_matrix(y_true: List[str], y_pred: List[str]) -> Dict[str, Dict[str, int]]:
    labels = sorted(set(y_true) | set(y_pred))
    matrix: Dict[str, Dict[str, int]] = {label: {other: 0 for other in labels} for label in labels}
    for gt, pred in zip(y_true, y_pred):
        if gt not in matrix:
            matrix[gt] = {}
        if pred not in matrix[gt]:
            matrix[gt][pred] = 0
        matrix[gt][pred] += 1
    return matrix


def accuracy_score(y_true: List[str], y_pred: List[str]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for gt, pred in zip(y_true, y_pred) if gt == pred) / len(y_true)


def precision_recall_f1_support(y_true: List[str], y_pred: List[str], positive_label: str) -> Dict[str, float]:
    tp = sum(1 for gt, pred in zip(y_true, y_pred) if gt == positive_label and pred == positive_label)
    fp = sum(1 for gt, pred in zip(y_true, y_pred) if gt != positive_label and pred == positive_label)
    fn = sum(1 for gt, pred in zip(y_true, y_pred) if gt == positive_label and pred != positive_label)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": sum(1 for gt in y_true if gt == positive_label)}


def evaluate_binary_predictions(y_true: List[str], y_pred: List[str]) -> Dict[str, object]:
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "precision": precision_recall_f1_support(y_true, y_pred, "malware")["precision"],
        "recall": precision_recall_f1_support(y_true, y_pred, "malware")["recall"],
        "f1": precision_recall_f1_support(y_true, y_pred, "malware")["f1"],
    }


def evaluate_multiclass_predictions(y_true: List[str], y_pred: List[str]) -> Dict[str, object]:
    labels = sorted(set(y_true) | set(y_pred))
    per_class = {}
    for label in labels:
        metrics = precision_recall_f1_support(y_true, y_pred, label)
        per_class[label] = metrics

    macro_f1 = sum(metrics["f1"] for metrics in per_class.values()) / len(per_class) if per_class else 0.0
    weighted = 0.0
    total = len(y_true)
    if total:
        for label, metrics in per_class.items():
            weighted += metrics["support"] * metrics["f1"]
        weighted /= total

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "per_class": per_class,
        "macro_f1": macro_f1,
        "weighted_f1": weighted,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
