"""Real-data leave-one-family-out training and open-set evaluation."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from local_client_script.extension.ml.dataset import (
    build_class_mapping,
    load_real_feature_records,
    reproducible_family_split,
)
from local_client_script.extension.ml.model import SimpleMalwareClassifier
from local_client_script.extension.ml.train import (
    TrainingConfig,
    extract_trained_embeddings,
    set_seed,
    train_model,
)
from local_client_script.extension.open_set.dataset_split import leave_one_family_out_split
from local_client_script.extension.open_set.metrics import (
    assert_no_data_leakage,
    compute_open_set_metrics,
)
from local_client_script.extension.open_set.unknown_detector import OpenSetDetector


def _multiclass_metrics(
    truth: Sequence[str],
    predictions: Sequence[str],
    labels: Sequence[str],
) -> dict[str, Any]:
    if len(truth) != len(predictions):
        raise ValueError("Truth and prediction counts differ.")
    confusion = {label: {other: 0 for other in labels} for label in labels}
    for actual, predicted in zip(truth, predictions):
        if actual not in confusion or predicted not in confusion:
            raise ValueError("Metric labels are missing from the declared label set.")
        confusion[actual][predicted] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    for label in labels:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_count = sum(confusion[actual][label] for actual in labels)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    macro = {
        metric: sum(float(item[metric]) for item in per_class.values()) / len(labels)
        if labels
        else 0.0
        for metric in ("precision", "recall", "f1")
    }
    count = len(truth)
    weighted = {
        metric: (
            sum(
                int(item["support"]) * float(item[metric])
                for item in per_class.values()
            )
            / count
            if count
            else 0.0
        )
        for metric in ("precision", "recall", "f1")
    }
    return {
        "accuracy": sum(actual == predicted for actual, predicted in zip(truth, predictions))
        / count
        if count
        else 0.0,
        "macro": macro,
        "weighted": weighted,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "labels": list(labels),
        "count": count,
    }


def _classifier_predictions(
    model: Any,
    records: Sequence[Mapping[str, Any]],
    class_to_index: Mapping[str, int],
    preprocessor: Any,
) -> dict[str, str]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyTorch is required for real-data open-set evaluation.") from exc

    index_to_class = {int(index): str(label) for label, index in class_to_index.items()}
    predictions: dict[str, str] = {}
    transformed = preprocessor.transform(records)
    model.eval()
    with torch.no_grad():
        for record in transformed:
            features = torch.tensor([record["features"]], dtype=torch.float32)
            predicted_index = int(model(features).argmax(dim=1).item())
            predictions[str(record["apk_hash"])] = index_to_class[predicted_index]
    return predictions


def _evaluate_fold(
    records: Sequence[Mapping[str, Any]],
    schema: Any,
    *,
    held_out_family: str,
    output_dir: Path,
    feature_mode: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    dropout: float,
    learning_rate: float,
    normalization: str,
    split_plan: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if split_plan is None:
        assigned = reproducible_family_split(
            records,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            random_seed=seed,
            held_out_family=held_out_family,
        )
        split_records = [
            record
            for split_rows in assigned.values()
            for record in split_rows
        ]
    else:
        record_hashes = {str(record["apk_hash"]) for record in records}
        if record_hashes != set(split_plan):
            raise ValueError("The supplied split plan does not match the feature record hashes.")
        if any(value not in {"train", "val", "test"} for value in split_plan.values()):
            raise ValueError("Split plans may assign only train, val, or test.")
        split_records = [
            {**record, "split": split_plan[str(record["apk_hash"])]}
            for record in records
        ]
    split = leave_one_family_out_split(
        split_records,
        held_out_family=held_out_family,
    )
    train_records = split["train_records"]
    validation_records = split["validation_records"]
    test_records = split["test_records"]

    if not train_records:
        raise ValueError(f"No training records for held-out family '{held_out_family}'.")
    if not validation_records:
        raise ValueError(f"No validation records for held-out family '{held_out_family}'.")
    if not test_records:
        raise ValueError(f"No test records for held-out family '{held_out_family}'.")
    if any(record["family"] == held_out_family for record in train_records + validation_records):
        raise AssertionError(f"Held-out family '{held_out_family}' leaked outside test.")
    if not any(record["family"] != held_out_family for record in test_records):
        raise ValueError(
            f"No known-family test samples for held-out family '{held_out_family}'."
        )
    if not any(record["family"] == held_out_family for record in test_records):
        raise ValueError(f"No held-out-family test samples for '{held_out_family}'.")

    train_hashes = [str(record["apk_hash"]) for record in train_records]
    validation_hashes = [str(record["apk_hash"]) for record in validation_records]
    test_hashes = [str(record["apk_hash"]) for record in test_records]
    assert_no_data_leakage(
        train_hashes,
        validation_hashes=validation_hashes,
        test_hashes=test_hashes,
        held_out_family=held_out_family,
    )

    class_to_index = build_class_mapping(train_records)
    if any(str(record["label"]) not in class_to_index for record in validation_records):
        raise ValueError("Validation contains a class absent from the training split.")
    known_families = sorted({str(record["family"]) for record in train_records})
    for family in known_families:
        if not any(str(record["family"]) == family for record in train_records):
            raise ValueError(f"No training embeddings available for known family '{family}'.")
    if not any(str(record["family"]) in known_families for record in validation_records):
        raise ValueError("No validation samples are available to calibrate the threshold.")

    set_seed(seed)
    model = SimpleMalwareClassifier(
        input_dim=len(schema),
        hidden_dim=hidden_dim,
        output_dim=len(class_to_index),
        dropout=dropout,
        embedding_passthrough=False,
    )
    config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        normalization=normalization,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    checkpoint = output_dir / "checkpoints" / f"{_slug(held_out_family)}.pt"
    training_started = time.perf_counter()
    result = train_model(
        model,
        train_records=train_records,
        val_records=validation_records,
        class_to_index=class_to_index,
        schema=schema,
        config=config,
        checkpoint_path=checkpoint,
        run_metadata={
            "evaluation": "leave-one-family-out open-set",
            "held_out_family": held_out_family,
            "feature_mode": feature_mode,
            "seed": seed,
            "train_hashes": train_hashes,
            "validation_hashes": validation_hashes,
            "test_hashes": test_hashes,
        },
    )
    training_seconds = time.perf_counter() - training_started
    inference_started = time.perf_counter()
    train_embeddings = extract_trained_embeddings(
        result["model"], train_records, preprocessor=result["preprocessor"]
    )
    validation_embeddings = extract_trained_embeddings(
        result["model"], validation_records, preprocessor=result["preprocessor"]
    )
    test_embeddings = extract_trained_embeddings(
        result["model"], test_records, preprocessor=result["preprocessor"]
    )
    train_by_hash = {row["apk_hash"]: row["embedding"] for row in train_embeddings}
    validation_by_hash = {row["apk_hash"]: row["embedding"] for row in validation_embeddings}
    test_by_hash = {row["apk_hash"]: row["embedding"] for row in test_embeddings}

    family_centroids: dict[str, list[list[float]]] = {}
    for record in train_records:
        family_centroids.setdefault(str(record["family"]), []).append(
            train_by_hash[str(record["apk_hash"])]
        )
    detector = OpenSetDetector(distance_method="euclidean", threshold=1.0)
    detector.fit(family_centroids)
    validation_by_family = {
        family: [
            validation_by_hash[str(record["apk_hash"])]
            for record in validation_records
            if str(record["family"]) == family
        ]
        for family in known_families
    }
    if not any(validation_by_family.values()):
        raise ValueError("Cannot calibrate the open-set threshold without known validation embeddings.")
    threshold = detector.select_threshold(validation_by_family)
    if not math.isfinite(float(threshold)) or threshold < 0:
        raise ValueError("Validation produced an invalid open-set threshold.")

    classifier_by_hash = _classifier_predictions(
        result["model"],
        [record for record in test_records if str(record["family"]) != held_out_family],
        class_to_index,
        result["preprocessor"],
    )
    inference_seconds = time.perf_counter() - inference_started
    class_labels = [*known_families, "UNKNOWN"]
    sample_predictions: list[dict[str, Any]] = []
    truth_open: list[str] = []
    pred_open: list[str] = []
    truth_family: list[str] = []
    pred_family: list[str] = []
    ordinary_truth: list[str] = []
    ordinary_pred: list[str] = []

    for record in test_records:
        apk_hash = str(record["apk_hash"])
        family = str(record["family"])
        decision = detector.predict(test_by_hash[apk_hash])
        is_held_out = family == held_out_family
        predicted_open_family = (
            "UNKNOWN" if decision["is_unknown"] else str(decision["nearest_family"])
        )
        true_open_family = "UNKNOWN" if is_held_out else family
        true_binary = "unknown" if is_held_out else "known"
        predicted_binary = "unknown" if decision["is_unknown"] else "known"
        truth_open.append(true_binary)
        pred_open.append(predicted_binary)
        truth_family.append(true_open_family)
        pred_family.append(predicted_open_family)
        if not is_held_out:
            ordinary_truth.append(str(record["label"]))
            ordinary_pred.append(classifier_by_hash[apk_hash])
        sample_predictions.append({
            "apk_hash": apk_hash,
            "family": family,
            "binary_label": record["binary_label"],
            "true_open_set_label": "UNKNOWN" if is_held_out else "KNOWN",
            "predicted_open_set_label": "UNKNOWN" if decision["is_unknown"] else "KNOWN",
            "true_open_set_family": true_open_family,
            "predicted_open_set_family": predicted_open_family,
            "nearest_known_family": decision["nearest_family"],
            "nearest_distance": float(decision["nearest_distance"]),
            "threshold": float(threshold),
            "unknown_score": float(decision["unknown_score"]),
            "ordinary_classifier_prediction": classifier_by_hash.get(apk_hash),
        })

    binary_metrics = compute_open_set_metrics(truth_open, pred_open)
    binary_metrics["accuracy"] = binary_metrics["unknown_detection_accuracy"]
    binary_metrics["confusion_matrix"] = {
        "known": {
            "known": sum(actual == "known" and predicted == "known" for actual, predicted in zip(truth_open, pred_open)),
            "unknown": sum(actual == "known" and predicted == "unknown" for actual, predicted in zip(truth_open, pred_open)),
        },
        "unknown": {
            "known": sum(actual == "unknown" and predicted == "known" for actual, predicted in zip(truth_open, pred_open)),
            "unknown": sum(actual == "unknown" and predicted == "unknown" for actual, predicted in zip(truth_open, pred_open)),
        },
    }
    multiclass = _multiclass_metrics(truth_family, pred_family, class_labels)
    ordinary = _multiclass_metrics(
        ordinary_truth,
        ordinary_pred,
        sorted(class_to_index),
    )
    per_family = []
    for family in class_labels:
        metric = multiclass["per_class"][family]
        samples = [
            row for row in sample_predictions
            if row["true_open_set_family"] == family
        ]
        rejected = sum(row["predicted_open_set_label"] == "UNKNOWN" for row in samples)
        per_family.append({
            "family": family,
            "role": "held_out_unknown" if family == "UNKNOWN" else "known",
            **metric,
            "rejected_count": rejected,
            "rejection_rate": rejected / len(samples) if samples else 0.0,
            "false_rejection_rate": (
                rejected / len(samples) if family != "UNKNOWN" and samples else None
            ),
        })

    return {
        "held_out_family": held_out_family,
        "known_families": known_families,
        "feature_mode": feature_mode,
        "threshold": float(threshold),
        "threshold_selected_from": "known validation embeddings only",
        "threshold_validation_sample_count": sum(
            len(samples) for samples in validation_by_family.values()
        ),
        "centroids_fit_from": "training embeddings only",
        "centroid_training_sample_counts": {
            family: len(embeddings) for family, embeddings in family_centroids.items()
        },
        "split_counts": {
            "train": len(train_records),
            "validation": len(validation_records),
            "test": len(test_records),
        },
        "split_hashes": {
            "train": train_hashes,
            "validation": validation_hashes,
            "test": test_hashes,
        },
        "checkpoint": str(checkpoint),
        "timing_seconds": {
            "training": training_seconds,
            "inference": inference_seconds,
            "inference_samples": len(train_records) + len(validation_records) + len(test_records),
        },
        "binary_known_unknown_detection": binary_metrics,
        "open_set_family_classification": multiclass,
        "ordinary_known_family_classifier": ordinary,
        "per_family": per_family,
        "sample_predictions": sample_predictions,
        "training_history": result["history"],
        "best_validation_metric": result["best_metric"],
    }


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._").lower()
    return slug or "family"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


def _write_bar_svg(path: Path, title: str, items: Sequence[tuple[str, float]]) -> None:
    width = 900
    row_height = 34
    top = 60
    height = top + row_height * max(1, len(items)) + 25
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="20" y="32" font-family="sans-serif" font-size="20">{html.escape(title)}</text>',
    ]
    for index, (label, raw_value) in enumerate(items):
        value = max(0.0, min(1.0, float(raw_value)))
        y = top + index * row_height
        pieces.extend([
            f'<text x="20" y="{y + 17}" font-family="sans-serif" font-size="12">{html.escape(label)}</text>',
            f'<rect x="300" y="{y}" width="{value * 520:.2f}" height="22" fill="#3977a8"/>',
            f'<text x="830" y="{y + 17}" font-family="sans-serif" font-size="12">{value:.3f}</text>',
        ])
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")


def run_lofo_evaluation(
    data: str | Path,
    output_dir: str | Path,
    *,
    feature_mode: str = "fused",
    semantic_data: str | Path | None = None,
    families: Sequence[str] | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    epochs: int = 20,
    batch_size: int = 32,
    hidden_dim: int = 32,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    normalization: str = "none",
) -> dict[str, Any]:
    records, schema = load_real_feature_records(
        data,
        feature_mode=feature_mode,
        semantic_source=semantic_data,
        require_split=False,
    )
    malware_families = sorted({
        str(record["family"])
        for record in records
        if str(record.get("binary_label", "")).lower() == "malware"
    })
    held_out_families = (
        list(families) if families is not None else malware_families
    )
    if not held_out_families:
        raise ValueError("No malware families are available for leave-one-family-out evaluation.")
    if len(set(held_out_families)) != len(held_out_families):
        raise ValueError("The held-out family list contains duplicates.")
    invalid_families = sorted(set(held_out_families) - set(malware_families))
    if invalid_families:
        raise ValueError(
            "Held-out families must be malware families in the records: "
            + ", ".join(invalid_families)
        )
    slugs = [_slug(family) for family in held_out_families]
    if len(set(slugs)) != len(slugs):
        raise ValueError("Held-out family names collide after output filename normalization.")

    destination = Path(output_dir)
    expected_outputs = [
        destination / "results.json",
        destination / "summary.csv",
        destination / "predictions.csv",
        destination / "per_family.csv",
        destination / "graphs" / "detection_rates.svg",
        destination / "graphs" / "family_f1.svg",
        *(destination / "checkpoints" / f"{slug}.pt" for slug in slugs),
    ]
    existing = [path for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing experiment outputs: "
            + ", ".join(str(path) for path in existing)
        )

    results = [
        _evaluate_fold(
            records,
            schema,
            held_out_family=family,
            output_dir=destination,
            feature_mode=feature_mode,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            hidden_dim=hidden_dim,
            dropout=dropout,
            learning_rate=learning_rate,
            normalization=normalization,
        )
        for family in held_out_families
    ]

    destination.mkdir(parents=True, exist_ok=True)
    predictions = [
        {"held_out_family": result["held_out_family"], **row}
        for result in results
        for row in result["sample_predictions"]
    ]
    per_family = [
        {"held_out_family": result["held_out_family"], **row}
        for result in results
        for row in result["per_family"]
    ]
    summary = []
    for result in results:
        binary = result["binary_known_unknown_detection"]
        open_multiclass = result["open_set_family_classification"]
        ordinary = result["ordinary_known_family_classifier"]
        summary.append({
            "held_out_family": result["held_out_family"],
            "train_count": result["split_counts"]["train"],
            "validation_count": result["split_counts"]["validation"],
            "test_count": result["split_counts"]["test"],
            "threshold": result["threshold"],
            "binary_accuracy": binary["accuracy"],
            "unknown_rejection_rate": binary["unknown_rejection_rate"],
            "known_false_rejection_rate": binary["false_unknown_rate"],
            "open_set_macro_precision": open_multiclass["macro"]["precision"],
            "open_set_macro_recall": open_multiclass["macro"]["recall"],
            "open_set_macro_f1": open_multiclass["macro"]["f1"],
            "open_set_weighted_precision": open_multiclass["weighted"]["precision"],
            "open_set_weighted_recall": open_multiclass["weighted"]["recall"],
            "open_set_weighted_f1": open_multiclass["weighted"]["f1"],
            "ordinary_known_macro_f1": ordinary["macro"]["f1"],
            "checkpoint": result["checkpoint"],
        })

    aggregate: dict[str, float] = {
        name: sum(float(row[name]) for row in summary) / len(summary)
        for name in (
            "binary_accuracy",
            "unknown_rejection_rate",
            "known_false_rejection_rate",
            "open_set_macro_precision",
            "open_set_macro_recall",
            "open_set_macro_f1",
            "open_set_weighted_precision",
            "open_set_weighted_recall",
            "open_set_weighted_f1",
            "ordinary_known_macro_f1",
        )
    }
    report = {
        "evaluation_type": "leave-one-malware-family-out open-set evaluation",
        "data_provenance": {
            "status": "caller_supplied_not_independently_verified",
            "note": "The loader validates record structure and labels, not corpus provenance.",
        },
        "data": str(data),
        "semantic_data": str(semantic_data) if semantic_data else None,
        "feature_mode": feature_mode,
        "seed": seed,
        "protocol": {
            "splitter": "reproducible_family_split + leave_one_family_out_split",
            "held_out_family_in_train_or_validation": False,
            "centroids": "training embeddings only",
            "threshold": "known validation embeddings only",
            "test_used_for_training_or_threshold_selection": False,
            "binary_metrics": "known-vs-unknown detection",
            "open_set_multiclass_metrics": "known family labels plus UNKNOWN",
            "ordinary_classifier_metrics": "closed-set known-family classifier on known test rows only",
        },
        "aggregate": aggregate,
        "experiments": results,
    }
    (destination / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_csv(destination / "summary.csv", summary, list(summary[0]))
    _write_csv(
        destination / "predictions.csv",
        predictions,
        [
            "held_out_family", "apk_hash", "family", "binary_label",
            "true_open_set_label", "predicted_open_set_label",
            "true_open_set_family", "predicted_open_set_family",
            "nearest_known_family", "nearest_distance", "threshold",
            "unknown_score", "ordinary_classifier_prediction",
        ],
    )
    _write_csv(
        destination / "per_family.csv",
        per_family,
        [
            "held_out_family", "family", "role", "precision", "recall", "f1",
            "support", "rejected_count", "rejection_rate", "false_rejection_rate",
        ],
    )
    graphs_dir = destination / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    _write_bar_svg(
        graphs_dir / "detection_rates.svg",
        "LOFO known/unknown detection rates",
        [
            (f"{row['held_out_family']} - unknown rejection", row["unknown_rejection_rate"])
            for row in summary
        ] + [
            (f"{row['held_out_family']} - known false rejection", row["known_false_rejection_rate"])
            for row in summary
        ],
    )
    _write_bar_svg(
        graphs_dir / "family_f1.svg",
        "LOFO open-set family macro F1",
        [(row["held_out_family"], row["open_set_macro_f1"]) for row in summary],
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate repeated real-data leave-one-family-out open-set runs."
    )
    parser.add_argument("--data", required=True, help="Real labelled feature JSON file or directory.")
    parser.add_argument("--output-dir", required=True, help="New directory for experiment outputs.")
    parser.add_argument("--feature-mode", choices=["static", "semantic", "fused"], default="fused")
    parser.add_argument("--semantic-data", help="Separate parsed semantic records, keyed by APK SHA-256.")
    parser.add_argument(
        "--held-out-families",
        help="Comma-separated malware families. Defaults to every malware family in the data.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--normalization", choices=["none", "standard"], default="none")
    args = parser.parse_args(argv)
    families = (
        [item.strip() for item in args.held_out_families.split(",") if item.strip()]
        if args.held_out_families
        else None
    )
    report = run_lofo_evaluation(
        args.data,
        args.output_dir,
        feature_mode=args.feature_mode,
        semantic_data=args.semantic_data,
        families=families,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        normalization=args.normalization,
    )
    print(json.dumps({
        "evaluation_type": report["evaluation_type"],
        "data_provenance_status": report["data_provenance"]["status"],
        "experiment_count": len(report["experiments"]),
        "output_dir": args.output_dir,
        "aggregate": report["aggregate"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
