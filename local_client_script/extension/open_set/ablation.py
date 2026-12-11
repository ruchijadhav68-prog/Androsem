"""Reproducible real-data static/semantic/open-set ablation study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from local_client_script.extension.ml.dataset import (
    load_real_feature_records,
    reproducible_family_split,
)
from local_client_script.extension.open_set.lofo_evaluation import (
    _evaluate_fold,
    _write_bar_svg,
    _write_csv,
)

FEATURE_CONFIGS = {
    "A": {"name": "Static features only", "feature_mode": "static"},
    "B": {"name": "LLM semantic features only", "feature_mode": "semantic"},
    "C": {"name": "Static and semantic fusion", "feature_mode": "fused"},
}
PROTOCOL_CONFIGS = {
    "D": {"name": "Closed-set classification without unknown detection"},
    "E": {"name": "Open-set classification with unknown detection"},
}


def _label_identity(records: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, str]]:
    return {
        str(record["apk_hash"]): (
            str(record["family"]),
            str(record["binary_label"]),
        )
        for record in records
    }


def _metric_row(
    config_id: str,
    fold: str,
    metrics: Mapping[str, Any] | None,
    status: str,
    *,
    timing: Mapping[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    ordinary = (metrics or {}).get("ordinary_known_family_classifier", {})
    open_binary = (metrics or {}).get("binary_known_unknown_detection", {})
    open_family = (metrics or {}).get("open_set_family_classification", {})
    return {
        "configuration": config_id,
        "fold": fold,
        "status": status,
        "closed_accuracy": ordinary.get("accuracy"),
        "closed_macro_precision": ordinary.get("macro", {}).get("precision"),
        "closed_macro_recall": ordinary.get("macro", {}).get("recall"),
        "closed_macro_f1": ordinary.get("macro", {}).get("f1"),
        "closed_weighted_f1": ordinary.get("weighted", {}).get("f1"),
        "open_binary_accuracy": open_binary.get("accuracy"),
        "unknown_family_rejection_rate": open_binary.get("unknown_rejection_rate"),
        "known_family_false_rejection_rate": open_binary.get("false_unknown_rate"),
        "open_macro_precision": open_family.get("macro", {}).get("precision"),
        "open_macro_recall": open_family.get("macro", {}).get("recall"),
        "open_macro_f1": open_family.get("macro", {}).get("f1"),
        "open_weighted_f1": open_family.get("weighted", {}).get("f1"),
        "training_seconds": (timing or {}).get("training"),
        "inference_seconds": (timing or {}).get("inference"),
        "inference_samples": (timing or {}).get("inference_samples"),
        "error": error,
    }


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _comparison_effect(
    rows_by_config: Mapping[str, Sequence[Mapping[str, Any]]],
    metric: str,
    left: str,
    right: str,
) -> dict[str, Any]:
    left_rows = {
        str(row["fold"]): row[metric]
        for row in rows_by_config.get(left, ())
        if row.get("status") == "complete" and isinstance(row.get(metric), (int, float))
    }
    right_rows = {
        str(row["fold"]): row[metric]
        for row in rows_by_config.get(right, ())
        if row.get("status") == "complete" and isinstance(row.get(metric), (int, float))
    }
    shared = sorted(set(left_rows) & set(right_rows))
    if not shared:
        return {
            "status": "incomplete",
            "reason": f"No completed paired folds for {left} vs {right}.",
            "paired_folds": [],
            "mean_difference": None,
        }
    differences = [float(right_rows[fold]) - float(left_rows[fold]) for fold in shared]
    return {
        "status": "measured",
        "comparison": f"{right} minus {left}",
        "metric": metric,
        "paired_folds": shared,
        "per_fold_difference": dict(zip(shared, differences)),
        "mean_difference": _mean(differences),
        "interpretation": (
            "positive favors semantic-containing configuration"
            if right in {"B", "C"}
            else "negative favors semantic-containing configuration"
        ),
    }


def run_ablation_study(
    data: str | Path,
    output_dir: str | Path,
    *,
    semantic_data: str | Path | None = None,
    families: Sequence[str] | None = None,
    feature_mode: str | None = None,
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
    """Run paired feature-mode LOFO folds and closed/open protocol comparisons."""
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty ablation output directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    effective_semantic_data = semantic_data
    if feature_mode is not None and feature_mode not in {"static", "semantic", "fused"}:
        raise ValueError("feature_mode must be static, semantic, or fused.")
    if feature_mode is not None and feature_mode != "static" and effective_semantic_data is None:
        effective_semantic_data = None

    configuration: dict[str, Any] = {
        **{key: dict(value) for key, value in FEATURE_CONFIGS.items()},
        **{key: dict(value) for key, value in PROTOCOL_CONFIGS.items()},
    }
    model_config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "normalization": normalization,
        "device": "cpu",
        "seed": seed,
    }
    loaded: dict[str, tuple[list[dict[str, Any]], Any]] = {}
    load_errors: dict[str, str] = {}
    base_records: list[dict[str, Any]] = []
    try:
        base_records, _ = load_real_feature_records(
            data,
            feature_mode="static",
        )
        for config_id, config in FEATURE_CONFIGS.items():
            mode = str(config["feature_mode"])
            if feature_mode is not None and mode != feature_mode:
                load_errors[config_id] = (
                    f"Not requested; --feature-mode={feature_mode} restricts this ablation."
                )
                continue
            try:
                semantic_source = (
                    effective_semantic_data if mode in {"semantic", "fused"} else None
                )
                mode_records, schema = load_real_feature_records(
                    data,
                    feature_mode=mode,
                    semantic_source=semantic_source,
                )
                if _label_identity(mode_records) != _label_identity(base_records):
                    raise ValueError(
                        "Feature mode does not contain the same APK hashes and source labels as static data."
                    )
                loaded[config_id] = (mode_records, schema)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                load_errors[config_id] = str(exc)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        load_errors["A"] = str(exc)
        load_errors["B"] = f"Static/source-label baseline unavailable: {exc}"
        load_errors["C"] = f"Static/source-label baseline unavailable: {exc}"

    if base_records:
        malware_families = sorted({
            str(record["family"])
            for record in base_records
            if str(record["binary_label"]).lower() == "malware"
        })
        held_out_families = list(families) if families is not None else malware_families
        bad_families = sorted(set(held_out_families) - set(malware_families))
        if bad_families:
            load_errors["folds"] = (
                "Held-out family names are not malware families in source records: "
                + ", ".join(bad_families)
            )
            held_out_families = []
    else:
        held_out_families = list(families or [])

    fold_results: dict[str, dict[str, Any]] = {}
    rows_by_config: dict[str, list[dict[str, Any]]] = {key: [] for key in configuration}
    prediction_rows: list[dict[str, Any]] = []
    if base_records and not load_errors.get("folds"):
        for held_family in held_out_families:
            fold_key = held_family
            try:
                static_split = reproducible_family_split(
                    base_records,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    random_seed=seed,
                    held_out_family=held_family,
                )
                split_plan = {
                    str(record["apk_hash"]): str(record["split"])
                    for split_records in static_split.values()
                    for record in split_records
                }
                fold_results[fold_key] = {}
                for config_id in ("A", "B", "C"):
                    if config_id not in loaded:
                        reason = load_errors.get(config_id, "Feature mode was not loaded.")
                        row = _metric_row(config_id, fold_key, None, "failed", error=reason)
                        rows_by_config[config_id].append(row)
                        fold_results[fold_key][config_id] = {
                            "status": "failed",
                            "error": reason,
                        }
                        continue
                    mode_records, schema = loaded[config_id]
                    try:
                        result = _evaluate_fold(
                            mode_records,
                            schema,
                            held_out_family=held_family,
                            output_dir=destination / "checkpoints" / config_id.lower(),
                            feature_mode=str(FEATURE_CONFIGS[config_id]["feature_mode"]),
                            train_ratio=train_ratio,
                            val_ratio=val_ratio,
                            seed=seed,
                            epochs=epochs,
                            batch_size=batch_size,
                            hidden_dim=hidden_dim,
                            dropout=dropout,
                            learning_rate=learning_rate,
                            normalization=normalization,
                            split_plan=split_plan,
                        )
                        result.update({
                            "status": "complete",
                            "configuration": configuration[config_id],
                            "model_config": {
                                **model_config,
                                "input_dimension": len(schema),
                                "feature_schema": schema.to_dict(),
                            },
                            "split_plan": dict(split_plan),
                        })
                        fold_results[fold_key][config_id] = result
                        row = _metric_row(
                            config_id,
                            fold_key,
                            result,
                            "complete",
                            timing=result["timing_seconds"],
                        )
                        rows_by_config[config_id].append(row)
                        for sample in result["sample_predictions"]:
                            prediction_rows.append({
                                "configuration": config_id,
                                "fold": fold_key,
                                **sample,
                            })
                    except Exception as exc:
                        reason = f"{type(exc).__name__}: {exc}"
                        fold_results[fold_key][config_id] = {
                            "status": "failed",
                            "error": reason,
                            "configuration": configuration[config_id],
                            "model_config": dict(model_config),
                            "split_plan": dict(split_plan),
                        }
                        rows_by_config[config_id].append(
                            _metric_row(config_id, fold_key, None, "failed", error=reason)
                        )

                fused_result = fold_results[fold_key].get("C", {})
                for config_id, source_metric in (
                    ("D", "ordinary_known_family_classifier"),
                    ("E", "open_set_family_classification"),
                ):
                    if fused_result.get("status") != "complete":
                        reason = "Blocked: fused feature model did not complete."
                        fold_results[fold_key][config_id] = {
                            "status": "blocked",
                            "error": reason,
                            "configuration": configuration[config_id],
                            "model_config": dict(model_config),
                        }
                        rows_by_config[config_id].append(
                            _metric_row(config_id, fold_key, None, "blocked", error=reason)
                        )
                        continue
                    derived = {
                        "status": "complete",
                        "configuration": configuration[config_id],
                        "model_config": dict(model_config),
                        "held_out_family": held_family,
                        "source_configuration": "C",
                        "metrics": fused_result[source_metric],
                        "timing_seconds": dict(fused_result["timing_seconds"]),
                        "training_reused": True,
                        "evaluation": (
                            "closed-set known-family classifier; unknown test rows excluded"
                            if config_id == "D"
                            else "centroid open-set classification including UNKNOWN"
                        ),
                        "split_hashes": fused_result["split_hashes"],
                    }
                    fold_results[fold_key][config_id] = derived
                    if config_id == "D":
                        row = _metric_row(
                            config_id, fold_key,
                            {"ordinary_known_family_classifier": derived["metrics"]},
                            "complete",
                            timing=derived["timing_seconds"],
                        )
                        for sample in fused_result["sample_predictions"]:
                            if sample["ordinary_classifier_prediction"] is not None:
                                prediction_rows.append({
                                    "configuration": "D",
                                    "fold": fold_key,
                                    **sample,
                                    "predicted_open_set_label": None,
                                    "predicted_open_set_family": None,
                                    "nearest_known_family": None,
                                    "nearest_distance": None,
                                    "threshold": None,
                                    "unknown_score": None,
                                })
                    else:
                        row = _metric_row(
                            config_id, fold_key,
                            {
                                "binary_known_unknown_detection": fused_result["binary_known_unknown_detection"],
                                "open_set_family_classification": derived["metrics"],
                            },
                            "complete",
                            timing=derived["timing_seconds"],
                        )
                        for sample in fused_result["sample_predictions"]:
                            prediction_rows.append({
                                "configuration": "E",
                                "fold": fold_key,
                                **sample,
                            })
                    rows_by_config[config_id].append(row)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                fold_results.setdefault(fold_key, {})
                for config_id in configuration:
                    if config_id not in fold_results[fold_key]:
                        fold_results[fold_key][config_id] = {
                            "status": "failed",
                            "error": reason,
                            "configuration": configuration[config_id],
                            "model_config": dict(model_config),
                        }
                        rows_by_config[config_id].append(
                            _metric_row(config_id, fold_key, None, "failed", error=reason)
                        )

    for config_id in configuration:
        if not rows_by_config[config_id]:
            reason = load_errors.get(config_id) or load_errors.get("folds") or (
                "No eligible held-out family folds were available."
            )
            rows_by_config[config_id].append(
                _metric_row(config_id, "N/A", None, "incomplete", error=reason)
            )

    comparison: list[dict[str, Any]] = []
    for config_id in configuration:
        completed = [row for row in rows_by_config[config_id] if row["status"] == "complete"]
        row: dict[str, Any] = {
            "configuration": config_id,
            "name": configuration[config_id]["name"],
            "completed_folds": len(completed),
            "total_folds": len(held_out_families),
            "status": (
                "complete"
                if completed and len(completed) == len(held_out_families)
                else "incomplete" if completed else "failed"
            ),
        }
        for metric in rows_by_config[config_id][0]:
            if metric in {"configuration", "fold", "status", "error"}:
                continue
            values = [
                float(item[metric])
                for item in completed
                if isinstance(item.get(metric), (int, float))
            ]
            row[metric] = _mean(values)
        comparison.append(row)

    semantic_effect = {
        "status": "incomplete",
        "note": "Effect is computed only from paired completed folds; no result is inferred for failed configurations.",
        "semantic_only_vs_static_closed_macro_f1": _comparison_effect(
            rows_by_config, "closed_macro_f1", "A", "B"
        ),
        "fused_vs_static_closed_macro_f1": _comparison_effect(
            rows_by_config, "closed_macro_f1", "A", "C"
        ),
        "semantic_only_vs_static_open_macro_f1": _comparison_effect(
            rows_by_config, "open_macro_f1", "A", "B"
        ),
        "fused_vs_static_open_macro_f1": _comparison_effect(
            rows_by_config, "open_macro_f1", "A", "C"
        ),
    }
    effect_results = [
        item
        for item in semantic_effect.values()
        if isinstance(item, dict) and item.get("status") == "measured"
    ]
    if effect_results:
        semantic_effect["status"] = "measured"
    report = {
        "study": "AndroSem real-data ablation",
        "data": str(data),
        "semantic_data": str(effective_semantic_data) if effective_semantic_data else None,
        "data_provenance": {
            "status": "caller_supplied_not_independently_verified",
            "note": "Record validation cannot independently establish corpus provenance.",
        },
        "source_record_count": len(base_records),
        "held_out_families": list(held_out_families),
        "splits": {
            "strategy": "same deterministic family-stratified split plan per fold and feature mode",
            "train_ratio": train_ratio,
            "validation_ratio": val_ratio,
            "seed": seed,
            "hash_leakage_checks": "performed for every completed fold",
        },
        "model_configuration": model_config,
        "configuration_definitions": configuration,
        "protocol": {
            "A_to_C": "Each feature mode is evaluated with the same known-family classifier and centroid open-set detector.",
            "D": "Closed-set classifier metrics on known-family test samples only; no unknown detector.",
            "E": "Centroid open-set predictions using training-only centroids and validation-only threshold calibration.",
            "D_and_E_reuse": "Both derive from the fused model in C; no extra training or test-driven choices.",
            "training_time": "train_model wall-clock duration including checkpoint save.",
            "inference_time": "embedding extraction plus known-sample classifier inference wall-clock duration.",
        },
        "load_errors": load_errors,
        "fold_results": fold_results,
        "comparison": comparison,
        "semantic_feature_effect": semantic_effect,
        "interpretation": (
            "Semantic improvement can be stated only where paired comparisons are measured; "
            "positive F1 deltas favor the semantic-containing configuration."
            if semantic_effect["status"] == "measured"
            else "Semantic effect is not established because no complete paired real-data comparison is available."
        ),
    }
    (destination / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_rows = [
        row
        for config_id in configuration
        for row in rows_by_config[config_id]
    ]
    fieldnames = list(summary_rows[0])
    _write_csv(destination / "summary.csv", summary_rows, fieldnames)
    _write_csv(
        destination / "comparison.csv",
        comparison,
        list(comparison[0]),
    )
    prediction_fields = sorted({
        key for row in prediction_rows for key in row
    }) or ["configuration", "fold", "apk_hash", "error"]
    _write_csv(destination / "predictions.csv", prediction_rows, prediction_fields)

    graphs_dir = destination / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    for metric, filename, title in (
        ("closed_macro_f1", "closed_set_macro_f1.svg", "Closed-set known-family macro F1"),
        ("open_macro_f1", "open_set_macro_f1.svg", "Open-set family macro F1"),
        ("unknown_family_rejection_rate", "unknown_rejection.svg", "Unknown-family rejection rate"),
        ("known_family_false_rejection_rate", "known_false_rejection.svg", "Known-family false rejection rate"),
    ):
        chart_items = [
            (
                f"{row['configuration']}: {row['name']} ({row['status']})",
                float(row[metric]),
            )
            for row in comparison
            if isinstance(row.get(metric), (int, float))
        ]
        _write_bar_svg(graphs_dir / filename, title, chart_items)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real-data static/semantic/fusion ablation experiments.")
    parser.add_argument("--data", required=True, help="Source-labelled real feature JSON file or directory.")
    parser.add_argument("--semantic-data", help="Separate parsed semantic records, keyed by APK SHA-256.")
    parser.add_argument("--output-dir", required=True, help="New or empty result directory.")
    parser.add_argument("--held-out-families", help="Comma-separated malware families; defaults to all.")
    parser.add_argument("--feature-mode", choices=["static", "semantic", "fused"], help="Optional single feature mode; omitted runs A-C.")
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
    held_out = (
        [value.strip() for value in args.held_out_families.split(",") if value.strip()]
        if args.held_out_families
        else None
    )
    report = run_ablation_study(
        args.data,
        args.output_dir,
        semantic_data=args.semantic_data,
        families=held_out,
        feature_mode=args.feature_mode,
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
        "output_dir": args.output_dir,
        "configurations": {
            item["configuration"]: item["status"]
            for item in report["comparison"]
        },
        "semantic_feature_effect_status": report["semantic_feature_effect"]["status"],
        "interpretation": report["interpretation"],
    }, indent=2))
    return 0 if all(row["status"] == "complete" for row in report["comparison"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
