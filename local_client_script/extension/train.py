"""Command-line entry point for training the extension classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from local_client_script.extension.feature_adapter import DEFAULT_FEATURE_SCHEMA
from local_client_script.extension.ml.dataset import (
    build_class_mapping,
    load_feature_records,
    load_real_feature_records,
    records_for_split,
    reproducible_family_split,
)
from local_client_script.extension.ml.model import SimpleMalwareClassifier
from local_client_script.extension.ml.train import (
    TrainingConfig,
    evaluate_records,
    extract_trained_embeddings,
    train_model,
)
from local_client_script.extension.open_set.metrics import compute_open_set_metrics
from local_client_script.extension.open_set.unknown_detector import OpenSetDetector


def _evaluate_open_set(
    train_embeddings: list[dict[str, Any]],
    validation_embeddings: list[dict[str, Any]],
    test_embeddings: list[dict[str, Any]],
    *,
    train_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    held_out_family: str,
) -> dict[str, Any]:
    """Fit centroids on train and select the unknown threshold on validation only."""
    train_by_hash = {item["apk_hash"]: item["embedding"] for item in train_embeddings}
    validation_by_hash = {item["apk_hash"]: item["embedding"] for item in validation_embeddings}
    test_by_hash = {item["apk_hash"]: item["embedding"] for item in test_embeddings}
    family_train: dict[str, list[list[float]]] = {}
    for record in train_records:
        family_train.setdefault(str(record["family"]), []).append(
            train_by_hash[str(record["apk_hash"])]
        )
    detector = OpenSetDetector(distance_method="euclidean", threshold=1.0)
    detector.fit(family_train)
    validation_by_family: dict[str, list[list[float]]] = {
        family: [] for family in family_train
    }
    for record in validation_records:
        family = str(record["family"])
        if family in validation_by_family:
            validation_by_family[family].append(
                validation_by_hash[str(record["apk_hash"])]
            )
    threshold = detector.select_threshold(validation_by_family)

    sample_predictions = []
    true_labels = []
    predicted_labels = []
    for record in test_records:
        apk_hash = str(record["apk_hash"])
        family = str(record["family"])
        prediction = detector.predict(test_by_hash[apk_hash])
        is_unknown = family == held_out_family
        sample_predictions.append({
            "apk_hash": apk_hash,
            "family": family,
            "true_open_set_label": "UNKNOWN" if is_unknown else "KNOWN",
            "predicted_open_set_label": "UNKNOWN" if prediction["is_unknown"] else "KNOWN",
            "nearest_family": prediction["nearest_family"],
            "nearest_distance": prediction["nearest_distance"],
            "unknown_score": prediction["unknown_score"],
        })
        true_labels.append("unknown" if is_unknown else "known")
        predicted_labels.append("unknown" if prediction["is_unknown"] else "known")
    return {
        "held_out_family": held_out_family,
        "threshold": threshold,
        "threshold_selected_from": "validation",
        "train_centroids": sorted(detector.centroids),
        "metrics": compute_open_set_metrics(true_labels, predicted_labels),
        "sample_predictions": sample_predictions,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the extension Android malware classifier on adapter feature records.")
    parser.add_argument("--data", required=True, help="Real feature JSON file, directory, or legacy adapter record JSON.")
    parser.add_argument("--output", required=True, help="Checkpoint path to create. Existing checkpoints are never overwritten.")
    parser.add_argument("--feature-mode", choices=["static", "semantic", "fused"], default="fused")
    parser.add_argument("--real-data", action="store_true", help="Use strict real-record loading and family-aware splits.")
    parser.add_argument("--semantic-data", help="Optional directory/JSON of separate semantic records keyed by APK hash.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--held-out-family", help="Optional family to place only in test.")
    parser.add_argument("--embedding-output", type=Path, help="Override the default embeddings JSON output path.")
    parser.add_argument("--history-output", type=Path, help="Override the default training-history JSON path.")
    parser.add_argument("--evaluation-output", type=Path, help="Override the default evaluation JSON path.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--class-weighting", choices=["none", "balanced"], default="none")
    parser.add_argument("--normalization", choices=["none", "standard"], default="none")
    args = parser.parse_args(argv)

    output_path = Path(args.output)
    if output_path.exists():
        raise SystemExit(f"Refusing to overwrite existing checkpoint: {output_path}")

    if args.real_data:
        records, feature_schema = load_real_feature_records(
            args.data,
            feature_mode=args.feature_mode,
            semantic_source=args.semantic_data,
            require_split=False,
        )
        splits = reproducible_family_split(
            records,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            random_seed=args.seed,
            held_out_family=args.held_out_family,
        )
        train_records = splits["train"]
        val_records = splits["val"]
        test_records = splits["test"]
    else:
        records = load_feature_records(args.data)
        feature_schema = DEFAULT_FEATURE_SCHEMA
        train_records = records_for_split(records, "train")
        val_records = records_for_split(records, "val")
        test_records = records_for_split(records, "test")
    if not train_records:
        raise SystemExit("No training records remain after validation and split checks.")
    if not val_records:
        raise SystemExit("No validation records remain; test data cannot be used for threshold or model selection.")
    if not test_records:
        raise SystemExit("No test records remain after splitting; refusing to report test evaluation.")
    class_to_index = build_class_mapping(train_records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_path.stem
    artifact_paths = {
        "history": args.history_output or output_path.with_name(f"{stem}.history.json"),
        "evaluation": args.evaluation_output or output_path.with_name(f"{stem}.evaluation.json"),
        "embeddings": args.embedding_output or output_path.with_name(f"{stem}.embeddings.json"),
        "config": output_path.with_name(f"{stem}.config.json"),
    }
    resolved_artifacts = [path.resolve() for path in artifact_paths.values()]
    if output_path.resolve() in resolved_artifacts:
        raise SystemExit("Training artifact paths must not overwrite the checkpoint.")
    if len(resolved_artifacts) != len(set(resolved_artifacts)):
        raise SystemExit("Training artifact output paths must be distinct.")
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        class_weighting=args.class_weighting,
        normalization=args.normalization,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    model = SimpleMalwareClassifier(
        input_dim=len(feature_schema),
        hidden_dim=args.hidden_dim,
        output_dim=len(class_to_index),
        dropout=args.dropout,
        embedding_passthrough=False,
    )
    result = train_model(
        model,
        train_records=train_records,
        val_records=val_records,
        class_to_index=class_to_index,
        config=config,
        checkpoint_path=args.output,
        schema=feature_schema,
        run_metadata={
            "feature_mode": args.feature_mode if args.real_data else "legacy-fused",
            "real_data": args.real_data,
            "train_ratio": args.train_ratio if args.real_data else None,
            "val_ratio": args.val_ratio if args.real_data else None,
            "held_out_family": args.held_out_family if args.real_data else None,
            "split_counts": {
                "train": len(train_records),
                "val": len(val_records),
                "test": len(test_records),
            },
            "device": "cpu",
            "semantic_source": args.semantic_data,
        },
    )
    evaluations = {
        "train": evaluate_records(result["model"], train_records, class_to_index, preprocessor=result["preprocessor"], batch_size=args.batch_size, schema=feature_schema),
        "val": evaluate_records(result["model"], val_records, class_to_index, preprocessor=result["preprocessor"], batch_size=args.batch_size, schema=feature_schema),
        "test": evaluate_records(result["model"], test_records, class_to_index, preprocessor=result["preprocessor"], batch_size=args.batch_size, schema=feature_schema),
    }
    embeddings = {
        split_name: extract_trained_embeddings(
            result["model"],
            split_records,
            preprocessor=result["preprocessor"],
        )
        for split_name, split_records in (
            ("train", train_records),
            ("val", val_records),
            ("test", test_records),
        )
    }
    open_set_result = None
    if args.real_data and args.held_out_family:
        open_set_result = _evaluate_open_set(
            embeddings["train"],
            embeddings["val"],
            embeddings["test"],
            train_records=train_records,
            validation_records=val_records,
            test_records=test_records,
            held_out_family=args.held_out_family,
        )
        evaluations["open_set"] = open_set_result
    for path in artifact_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    artifact_paths["history"].write_text(json.dumps(result["history"], indent=2), encoding="utf-8")
    artifact_paths["evaluation"].write_text(json.dumps(evaluations, indent=2), encoding="utf-8")
    artifact_paths["embeddings"].write_text(json.dumps(embeddings, indent=2), encoding="utf-8")
    run_metadata = {
        "real_data": args.real_data,
        "train_ratio": args.train_ratio if args.real_data else None,
        "val_ratio": args.val_ratio if args.real_data else None,
        "held_out_family": args.held_out_family if args.real_data else None,
        "split_counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "device": "cpu",
        "semantic_source": args.semantic_data,
    }
    artifact_config = {
        "checkpoint": str(output_path),
        "feature_mode": args.feature_mode if args.real_data else "legacy-fused",
        "feature_schema": feature_schema.to_dict(),
        "class_to_index": class_to_index,
        "training_config": config.__dict__,
        "run_metadata": run_metadata,
        "history": str(artifact_paths["history"]),
        "evaluation": str(artifact_paths["evaluation"]),
        "embeddings": str(artifact_paths["embeddings"]),
    }
    artifact_paths["config"].write_text(json.dumps(artifact_config, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(Path(args.output)),
        "class_to_index": class_to_index,
        "input_dimension": len(feature_schema),
        "feature_mode": args.feature_mode,
        "feature_names": feature_schema.names,
        "split_counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "embedding_output": str(artifact_paths["embeddings"]),
        "history_output": str(artifact_paths["history"]),
        "evaluation_output": str(artifact_paths["evaluation"]),
        "config_output": str(artifact_paths["config"]),
        "history": result["history"],
        "best_metric": result["best_metric"],
        "evaluations": evaluations,
        "open_set": open_set_result,
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
