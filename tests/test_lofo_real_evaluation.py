import hashlib
import json

import pytest

from local_client_script.extension.feature_adapter import DEFAULT_FEATURE_SCHEMA
from local_client_script.extension.ml.dataset import reproducible_family_split


def _records(samples_per_family=5):
    static_names = [
        item.name for item in DEFAULT_FEATURE_SCHEMA.definitions if item.source == "static"
    ]
    from local_client_script.extension.semantic.semantic_schema import SEMANTIC_CONCEPTS
    families = [
        ("Benign", "benign"),
        ("FamilyA", "malware"),
        ("FamilyB", "malware"),
        ("FamilyC", "malware"),
    ]
    records = []
    for family_index, (family, label) in enumerate(families):
        for sample_index in range(samples_per_family):
            digest = hashlib.sha256(f"{family}-{sample_index}".encode()).hexdigest()
            records.append({
                "apk_hash": digest,
                "sha256": digest,
                "label": label,
                "family": family,
                "static_features": {
                    name: float(family_index + sample_index / 10)
                    for name in static_names
                },
                "semantic_features": {
                    name: float((family_index + sample_index / 10) / 5)
                    for name in SEMANTIC_CONCEPTS
                },
                "semantic_status": "parsed",
            })
    return records


def test_lofo_runner_persists_per_fold_metrics_predictions_and_graphs(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.open_set.lofo_evaluation import run_lofo_evaluation

    data = tmp_path / "records.json"
    data.write_text(json.dumps({"records": _records()}), encoding="utf-8")
    output = tmp_path / "experiment"
    report = run_lofo_evaluation(
        data,
        output,
        feature_mode="static",
        families=["FamilyA", "FamilyB"],
        epochs=1,
        batch_size=4,
        hidden_dim=8,
        seed=17,
    )

    assert report["data_provenance"]["status"] == "caller_supplied_not_independently_verified"
    assert len(report["experiments"]) == 2
    assert report["protocol"]["threshold"] == "known validation embeddings only"
    assert (output / "results.json").is_file()
    assert (output / "summary.csv").is_file()
    assert (output / "predictions.csv").is_file()
    assert (output / "per_family.csv").is_file()
    assert (output / "graphs" / "detection_rates.svg").is_file()
    assert (output / "graphs" / "family_f1.svg").is_file()

    for experiment in report["experiments"]:
        held_out = experiment["held_out_family"]
        held_hashes = {
            record["apk_hash"]
            for record in _records()
            if record["family"] == held_out
        }
        assert experiment["threshold_selected_from"] == "known validation embeddings only"
        assert experiment["centroids_fit_from"] == "training embeddings only"
        assert not held_hashes & set(experiment["split_hashes"]["train"])
        assert not held_hashes & set(experiment["split_hashes"]["validation"])
        assert held_hashes <= set(experiment["split_hashes"]["test"])
        all_hashes = sum(experiment["split_hashes"].values(), [])
        assert len(all_hashes) == len(set(all_hashes))
        assert experiment["binary_known_unknown_detection"]["accuracy"] >= 0.0
        assert experiment["open_set_family_classification"]["confusion_matrix"]
        assert experiment["ordinary_known_family_classifier"]["count"] > 0
        assert all("nearest_distance" in item for item in experiment["sample_predictions"])
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_lofo_evaluation(
            data,
            output,
            feature_mode="static",
            families=["FamilyA", "FamilyB"],
            epochs=1,
            batch_size=4,
            hidden_dim=8,
            seed=17,
        )


def test_lofo_runner_rejects_non_malware_holdout_and_hash_leakage(tmp_path):
    from local_client_script.extension.open_set.lofo_evaluation import run_lofo_evaluation

    records = _records()
    records[1]["apk_hash"] = records[0]["apk_hash"]
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate APK hash"):
        run_lofo_evaluation(
            path,
            tmp_path / "out",
            feature_mode="static",
            families=["FamilyA"],
        )

    path.write_text(json.dumps(_records()), encoding="utf-8")
    with pytest.raises(ValueError, match="must be malware families"):
        run_lofo_evaluation(
            path,
            tmp_path / "out",
            feature_mode="static",
            families=["Benign"],
        )


def test_test_feature_changes_cannot_change_calibrated_threshold(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.open_set.lofo_evaluation import run_lofo_evaluation

    original = _records()
    test_hashes = {
        record["apk_hash"]
        for record in reproducible_family_split(
            original,
            held_out_family="FamilyA",
            random_seed=29,
        )["test"]
    }
    changed = json.loads(json.dumps(original))
    for record in changed:
        if record["apk_hash"] in test_hashes:
            record["static_features"] = {
                name: value + 100_000.0
                for name, value in record["static_features"].items()
            }

    original_path = tmp_path / "original.json"
    changed_path = tmp_path / "changed.json"
    original_path.write_text(json.dumps(original), encoding="utf-8")
    changed_path.write_text(json.dumps(changed), encoding="utf-8")
    options = {
        "feature_mode": "static",
        "families": ["FamilyA"],
        "epochs": 1,
        "batch_size": 4,
        "hidden_dim": 8,
        "seed": 29,
    }
    first = run_lofo_evaluation(original_path, tmp_path / "first", **options)
    second = run_lofo_evaluation(changed_path, tmp_path / "second", **options)

    assert first["experiments"][0]["threshold"] == second["experiments"][0]["threshold"]


def test_ablation_runs_paired_static_semantic_fused_and_protocol_comparisons(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.open_set.ablation import run_ablation_study

    data = tmp_path / "records.json"
    data.write_text(json.dumps(_records()), encoding="utf-8")
    output = tmp_path / "ablation"
    report = run_ablation_study(
        data,
        output,
        families=["FamilyA", "FamilyB"],
        epochs=1,
        batch_size=4,
        hidden_dim=8,
        seed=31,
    )

    assert [row["configuration"] for row in report["comparison"]] == ["A", "B", "C", "D", "E"]
    assert all(row["status"] == "complete" for row in report["comparison"])
    assert report["semantic_feature_effect"]["status"] == "measured"
    assert (output / "results.json").is_file()
    assert (output / "comparison.csv").is_file()
    assert (output / "summary.csv").is_file()
    assert (output / "predictions.csv").is_file()
    assert (output / "graphs" / "closed_set_macro_f1.svg").is_file()
    assert (output / "graphs" / "open_set_macro_f1.svg").is_file()

    for fold in report["fold_results"].values():
        hash_splits = [
            fold[config]["split_hashes"]
            for config in ("A", "B", "C")
        ]
        assert hash_splits[0] == hash_splits[1] == hash_splits[2]
        assert fold["D"]["training_reused"] is True
        assert fold["E"]["training_reused"] is True
        for config in ("A", "B", "C"):
            assert fold[config]["model_config"]["seed"] == 31
            assert fold[config]["timing_seconds"]["training"] >= 0
            assert fold[config]["timing_seconds"]["inference"] >= 0


def test_ablation_marks_missing_semantics_and_missing_real_data_incomplete(tmp_path):
    from local_client_script.extension.open_set.ablation import run_ablation_study

    records = _records()
    for record in records:
        record.pop("semantic_features")
        record["semantic_status"] = "missing"
    data = tmp_path / "static-only.json"
    data.write_text(json.dumps(records), encoding="utf-8")
    report = run_ablation_study(
        data,
        tmp_path / "partial",
        families=["FamilyA"],
        epochs=1,
        batch_size=4,
        hidden_dim=8,
    )
    configs = {row["configuration"]: row for row in report["comparison"]}
    assert configs["A"]["status"] == "complete"
    assert configs["B"]["status"] == "failed"
    assert configs["C"]["status"] == "failed"
    assert configs["D"]["status"] == "failed"
    assert configs["E"]["status"] == "failed"
    assert report["semantic_feature_effect"]["status"] == "incomplete"
    assert all(
        value is None
        for name, value in configs["B"].items()
        if name.endswith("_f1")
    )

    missing = run_ablation_study(
        tmp_path / "not-present.json",
        tmp_path / "missing-input",
    )
    assert all(row["status"] == "failed" for row in missing["comparison"])
    assert missing["semantic_feature_effect"]["status"] == "incomplete"


def test_ablation_static_experiment_ignores_missing_semantic_source(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.open_set.ablation import run_ablation_study

    records = _records()
    for record in records:
        record.pop("semantic_features")
        record["semantic_status"] = "missing"
    data = tmp_path / "static-records.json"
    data.write_text(json.dumps(records), encoding="utf-8")
    report = run_ablation_study(
        data,
        tmp_path / "static-ablation",
        semantic_data=tmp_path / "missing-semantics",
        families=["FamilyA"],
        epochs=1,
        batch_size=4,
        hidden_dim=8,
        seed=37,
    )
    results = {row["configuration"]: row for row in report["comparison"]}
    assert results["A"]["status"] == "complete"
    assert results["B"]["status"] == "failed"
    assert results["C"]["status"] == "failed"
    assert results["D"]["status"] == "failed"
    assert results["E"]["status"] == "failed"
    assert "missing-semantics" in report["load_errors"]["B"]


def test_ablation_rejects_missing_or_unmatched_semantics_without_blocking_static(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.open_set.ablation import run_ablation_study
    from local_client_script.extension.semantic.semantic_schema import SEMANTIC_CONCEPTS

    records = _records()
    for record in records:
        record.pop("semantic_features")
        record["semantic_status"] = "missing"
    data = tmp_path / "static-records.json"
    data.write_text(json.dumps(records), encoding="utf-8")
    semantic_dir = tmp_path / "semantics"
    semantic_dir.mkdir()
    missing_report = run_ablation_study(
        data,
        tmp_path / "missing-semantic-ablation",
        semantic_data=semantic_dir,
        families=["FamilyA"],
        epochs=1,
        batch_size=4,
        hidden_dim=8,
    )
    missing_results = {
        row["configuration"]: row for row in missing_report["comparison"]
    }
    assert missing_results["A"]["status"] == "complete"
    assert missing_results["B"]["status"] == "failed"
    assert missing_results["C"]["status"] == "failed"
    assert "No matching semantic record" in missing_report["load_errors"]["B"]

    unmatched_hash = "f" * 64
    (semantic_dir / f"{unmatched_hash}.json").write_text(json.dumps({
        "apk_hash": unmatched_hash,
        "semantic_status": "parsed",
        "features": {name: 0.25 for name in SEMANTIC_CONCEPTS},
    }), encoding="utf-8")
    mismatch_report = run_ablation_study(
        data,
        tmp_path / "mismatched-semantic-ablation",
        semantic_data=semantic_dir,
        families=["FamilyA"],
        epochs=1,
        batch_size=4,
        hidden_dim=8,
    )
    mismatch_results = {
        row["configuration"]: row for row in mismatch_report["comparison"]
    }
    assert mismatch_results["A"]["status"] == "complete"
    assert mismatch_results["B"]["status"] == "failed"
    assert mismatch_results["C"]["status"] == "failed"
    assert "No matching semantic record" in mismatch_report["load_errors"]["C"]


def test_ablation_rejects_duplicate_apk_hashes(tmp_path):
    from local_client_script.extension.open_set.ablation import run_ablation_study

    records = _records()
    records.append(dict(records[0]))
    data = tmp_path / "duplicate-records.json"
    data.write_text(json.dumps(records), encoding="utf-8")
    report = run_ablation_study(data, tmp_path / "duplicate-ablation")
    assert "Duplicate APK hash" in report["load_errors"]["A"]
    assert all(row["status"] == "failed" for row in report["comparison"])
