"""Open-set metrics for known-vs-unknown decision evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence


def compute_open_set_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, float]:
    if len(y_true) != len(y_pred):
        raise ValueError("Ground-truth labels and predictions must be the same length.")

    unknown_true = [1 if str(v).lower() in {"unknown", "u"} else 0 for v in y_true]
    unknown_pred = [1 if str(v).lower() in {"unknown", "u"} else 0 for v in y_pred]

    tp = sum(1 for gt, pred in zip(unknown_true, unknown_pred) if gt == 1 and pred == 1)
    fp = sum(1 for gt, pred in zip(unknown_true, unknown_pred) if gt == 0 and pred == 1)
    fn = sum(1 for gt, pred in zip(unknown_true, unknown_pred) if gt == 1 and pred == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    known_total = sum(1 for gt in unknown_true if gt == 0)
    unknown_total = sum(1 for gt in unknown_true if gt == 1)
    known_predictions = sum(1 for pred in unknown_pred if pred == 0)
    unknown_predictions = sum(1 for pred in unknown_pred if pred == 1)

    known_acceptance_rate = sum(1 for gt, pred in zip(unknown_true, unknown_pred) if gt == 0 and pred == 0) / max(known_total, 1)
    unknown_rejection_rate = sum(1 for gt, pred in zip(unknown_true, unknown_pred) if gt == 1 and pred == 1) / max(unknown_total, 1)

    return {
        "unknown_precision": precision,
        "unknown_recall": recall,
        "unknown_f1": f1,
        "unknown_detection_accuracy": sum(1 for gt, pred in zip(unknown_true, unknown_pred) if gt == pred) / max(len(unknown_true), 1),
        "false_unknown_rate": fp / max(known_total, 1),
        "known_acceptance_rate": known_acceptance_rate,
        "unknown_rejection_rate": unknown_rejection_rate,
        "known_total": known_total,
        "unknown_total": unknown_total,
        "known_predictions": known_predictions,
        "unknown_predictions": unknown_predictions,
    }


def assert_no_data_leakage(
    train_hashes: Iterable[str],
    validation_hashes: Iterable[str] | None = None,
    test_hashes: Iterable[str] | None = None,
    held_out_family: str | None = None,
) -> bool:
    train_set = set(str(v) for v in train_hashes)
    if validation_hashes is not None:
        val_set = set(str(v) for v in validation_hashes)
        overlap = train_set & val_set
        if overlap:
            raise ValueError(f"Train/validation APK hash overlap detected: {sorted(overlap)[:10]}")
    if test_hashes is not None:
        test_set = set(str(v) for v in test_hashes)
        overlap = train_set & test_set
        if overlap:
            raise ValueError(f"Train/test APK hash overlap detected: {sorted(overlap)[:10]}")
        if validation_hashes is not None:
            val_set = set(str(v) for v in validation_hashes)
            overlap = val_set & test_set
            if overlap:
                raise ValueError(f"Validation/test APK hash overlap detected: {sorted(overlap)[:10]}")
    if held_out_family is None:
        return True
    if held_out_family in {"", "unknown"}:
        return True
    return True
