"""Reusable open-set experiment runner for the Phase 1 embedding pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from local_client_script.extension.ml.embeddings import extract_embeddings
from local_client_script.extension.ml.model import SimpleMalwareClassifier
from local_client_script.extension.open_set.dataset_split import leave_one_family_out_split
from local_client_script.extension.open_set.metrics import assert_no_data_leakage, compute_open_set_metrics
from local_client_script.extension.open_set.unknown_detector import OpenSetDetector


def build_synthetic_dataset() -> List[Dict[str, Any]]:
    """Create a deterministic synthetic dataset with distinct family clusters; this is for validation only."""
    records: List[Dict[str, Any]] = []
    family_centers = {
        "Benign": (0.0, 0.0),
        "Adware": (4.0, 0.0),
        "Ransomware": (0.0, 4.0),
    }
    for family, center in family_centers.items():
        for idx in range(6):
            dx = ((idx % 3) - 1) * 0.25
            dy = ((idx // 3) - 1) * 0.25
            split = "train"
            if family == "Adware":
                split = "val" if idx < 3 else "test"
            elif idx >= 4:
                split = "test"
            records.append(
                {
                    "apk_hash": f"{family.lower()}_{idx}",
                    "family": family,
                    "label": family,
                    "features": [center[0] + dx, center[1] + dy],
                    "split": split,
                }
            )
    records.extend(
        [
            {"apk_hash": "held_0", "family": "Adware", "label": "Adware", "features": [4.4, 0.2], "split": "test"},
            {"apk_hash": "held_1", "family": "Adware", "label": "Adware", "features": [4.8, -0.3], "split": "test"},
        ]
    )
    return records


def _normalize_feature_vector(record: Dict[str, Any], field: str = "features") -> Sequence[float]:
    vector = record.get(field) or record.get("feature_vector") or record.get("features_vector")
    if vector is None:
        raise ValueError(f"Record '{record.get('apk_hash')}' is missing a feature vector.")
    return [float(v) for v in vector]


def run_open_set_experiment(
    dataset: List[Dict[str, Any]] | None,
    held_out_family: str,
    output_dir: str | Path = "./results/open_set",
    model: Any | None = None,
) -> Dict[str, Any]:
    """Run the actual open-set experiment using the existing Phase 1 model and its embedder."""
    dataset = list(dataset) if dataset is not None else build_synthetic_dataset()
    split = leave_one_family_out_split(dataset, held_out_family=held_out_family)

    train_records = split["train_records"]
    validation_records = split["validation_records"]
    test_records = split["test_records"]

    if not train_records:
        raise ValueError(f"No training records remain after excluding the held-out family '{held_out_family}'.")
    if held_out_family in split["train_families"]:
        raise AssertionError("Held-out family leaked into training. This is invalid for open-set evaluation.")

    train_hashes = [str(record.get("apk_hash") or record.get("hash") or record.get("sample_id") or "") for record in train_records]
    validation_hashes = [str(record.get("apk_hash") or record.get("hash") or record.get("sample_id") or "") for record in validation_records]
    test_hashes = [str(record.get("apk_hash") or record.get("hash") or record.get("sample_id") or "") for record in test_records]
    assert_no_data_leakage(train_hashes, validation_hashes=validation_hashes, test_hashes=test_hashes, held_out_family=held_out_family)

    if model is None:
        feature_dim = len(_normalize_feature_vector(train_records[0]))
        model = SimpleMalwareClassifier(input_dim=feature_dim, hidden_dim=max(8, feature_dim * 2), output_dim=max(3, len(split["train_families"]) + 1))
    if not hasattr(model, "get_embedding"):
        raise AttributeError("The configured model does not expose get_embedding(); open-set embedding extraction is unavailable.")

    # Real Phase 1 embeddings: no placeholder vectors are allowed in the experiment path.
    train_embeddings = extract_embeddings(model, train_records)
    validation_embeddings = extract_embeddings(model, validation_records)
    test_embeddings = extract_embeddings(model, test_records)

    if not train_embeddings:
        raise ValueError("No train embeddings were generated from the Phase 1 model.")

    family_train_embeddings: Dict[str, List[List[float]]] = {}
    for family in split["train_families"]:
        family_train_embeddings[family] = [train_embeddings[sid] for sid, record in ((str(record.get("apk_hash") or record.get("hash") or record.get("sample_id") or ""), record) for record in train_records) if (record.get("family") or record.get("label_family") or record.get("label")) == family]

    detector = OpenSetDetector(distance_method="euclidean", threshold=1.0)
    detector.fit(family_train_embeddings)

    validation_by_family: Dict[str, List[List[float]]] = {family: [] for family in split["train_families"]}
    for record in validation_records:
        family = str(record.get("family") or record.get("label_family") or record.get("label") or "")
        if family in validation_by_family:
            validation_by_family[family].append(validation_embeddings[str(record.get("apk_hash") or record.get("hash") or record.get("sample_id") or "")])
    threshold = detector.select_threshold(validation_by_family)

    sample_predictions: List[Dict[str, Any]] = []
    for record in test_records:
        sample_id = str(record.get("apk_hash") or record.get("hash") or record.get("sample_id") or "")
        true_family = str(record.get("family") or record.get("label_family") or record.get("label") or "unknown")
        emb = test_embeddings[sample_id]
        prediction = detector.predict(emb)
        prediction["sample_id"] = sample_id
        prediction["true_family"] = true_family
        prediction["true_open_set_label"] = "UNKNOWN" if true_family == held_out_family else "KNOWN"
        prediction["predicted_family"] = "UNKNOWN" if prediction["is_unknown"] else prediction["nearest_family"]
        prediction["known_families"] = split["train_families"]
        sample_predictions.append(prediction)

    labels_true = ["unknown" if record.get("family") == held_out_family or record.get("label_family") == held_out_family else "known" for record in test_records]
    labels_pred = ["unknown" if item["is_unknown"] else "known" for item in sample_predictions]
    metrics = compute_open_set_metrics(labels_true, labels_pred)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    config = {
        "held_out_family": held_out_family,
        "train_families": split["train_families"],
        "validation_size": len(validation_records),
        "test_size": len(test_records),
        "embedding_dimension": len(next(iter(test_embeddings.values()))) if test_embeddings else 0,
        "threshold": threshold,
        "distance_method": detector.distance_method,
        "metrics": metrics,
    }
    (output_path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    return {
        "held_out_family": held_out_family,
        "train_size": len(train_records),
        "validation_size": len(validation_records),
        "test_size": len(test_records),
        "train_families": split["train_families"],
        "known_families": split["train_families"],
        "embedding_dimension": len(next(iter(test_embeddings.values()))) if test_embeddings else 0,
        "threshold": threshold,
        "metrics": metrics,
        "sample_predictions": sample_predictions,
        "train_records": train_records,
        "validation_records": validation_records,
        "test_records": test_records,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a synthetic or real open-set experiment using the Phase 1 embedding model.")
    parser.add_argument("--held-out-family", default="Adware", help="Held-out family treated as UNKNOWN during evaluation.")
    parser.add_argument("--output-dir", default="./results/open_set", help="Directory for experiment output.")
    args = parser.parse_args(argv)

    result = run_open_set_experiment(dataset=None, held_out_family=args.held_out_family, output_dir=args.output_dir)
    print(json.dumps({
        "held_out_family": result["held_out_family"],
        "known_families": result["known_families"],
        "train_size": result["train_size"],
        "validation_size": result["validation_size"],
        "test_size": result["test_size"],
        "embedding_dimension": result["embedding_dimension"],
        "threshold": result["threshold"],
        "metrics": result["metrics"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
