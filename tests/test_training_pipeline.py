import hashlib
import json

import pytest

from local_client_script.extension.feature_adapter import DEFAULT_FEATURE_SCHEMA
from local_client_script.extension.ml.dataset import (
    FeaturePreprocessor,
    build_class_mapping,
    encode_labels,
    load_feature_records,
    load_real_feature_records,
    records_for_split,
    reproducible_family_split,
)
from local_client_script.extension.ml.model import SimpleMalwareClassifier
from local_client_script.extension.ml.train import TrainingConfig


def make_records():
    dimension = len(DEFAULT_FEATURE_SCHEMA)
    rows = []
    for index, label in enumerate(["B", "A", "B", "A", "A", "C"]):
        split = "train" if index < 4 else "val" if index == 4 else "test"
        features = [float(index)] + [0.0] * (dimension - 1)
        rows.append({
            "apk_hash": f"sample-{index}",
            "features": features,
            "label": label,
            "family": label,
            "split": split,
            "schema_version": DEFAULT_FEATURE_SCHEMA.version,
        })
    return rows


def test_dataset_loading_and_explicit_splits(tmp_path):
    path = tmp_path / "records.json"
    path.write_text(json.dumps({"records": make_records()}), encoding="utf-8")

    records = load_feature_records(path)

    assert len(records) == 6
    assert len(records_for_split(records, "train")) == 4
    assert len(records_for_split(records, "val")) == 1
    assert len(records_for_split(records, "test")) == 1


def test_training_class_mapping_is_deterministic_and_train_only():
    records = make_records()
    mapping = build_class_mapping(records[:4])

    assert mapping == {"A": 0, "B": 1}
    assert encode_labels(records[4:], mapping, unknown_policy="exclude") == [0, None]
    with pytest.raises(ValueError, match="absent from the training mapping"):
        encode_labels(records[4:], mapping)


def test_standard_preprocessing_fits_only_on_training_records():
    records = make_records()
    preprocessor = FeaturePreprocessor(method="standard")
    train = preprocessor.fit_transform(records[:2])
    validation = preprocessor.transform(records[4:5])

    assert preprocessor.mean[0] == 0.5
    assert preprocessor.scale[0] == 0.5
    assert train[0]["features"][0] == pytest.approx(-1.0)
    assert validation[0]["features"][0] == pytest.approx(7.0)


def test_training_configuration_rejects_implicit_invalid_options():
    with pytest.raises(ValueError, match="class_weighting"):
        TrainingConfig(class_weighting="automatic").validate()


def test_model_architecture_accepts_training_configuration():
    model = SimpleMalwareClassifier(
        input_dim=len(DEFAULT_FEATURE_SCHEMA),
        hidden_dim=16,
        output_dim=2,
        embedding_passthrough=False,
    )
    assert model.input_dim == len(DEFAULT_FEATURE_SCHEMA)
    assert model.hidden_dim == 16
    assert model.output_dim == 2
    assert model.embedding_passthrough is False


def test_pytorch_training_checkpoint_and_embeddings(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.ml.train import (
        evaluate_records,
        extract_trained_embeddings,
        load_training_checkpoint,
        save_checkpoint,
        train_model,
    )

    records = make_records()
    train_records = records[:4]
    val_records = records[4:5]
    model = SimpleMalwareClassifier(
        input_dim=len(DEFAULT_FEATURE_SCHEMA),
        hidden_dim=8,
        output_dim=2,
        embedding_passthrough=False,
    )
    checkpoint = tmp_path / "model.pt"
    result = train_model(
        model,
        train_records=train_records,
        val_records=val_records,
        config=TrainingConfig(epochs=1, batch_size=2, seed=7),
        checkpoint_path=checkpoint,
    )

    assert len(result["history"]) == 1
    assert checkpoint.exists()
    metrics = evaluate_records(result["model"], val_records, result["class_to_index"], preprocessor=result["preprocessor"])
    assert "macro_f1" in metrics
    embeddings = extract_trained_embeddings(result["model"], val_records, preprocessor=result["preprocessor"])
    assert embeddings[0]["apk_hash"] == "sample-4"
    assert embeddings[0]["embedding"]

    loaded_model, payload = load_training_checkpoint(checkpoint)
    assert payload["class_to_index"] == result["class_to_index"]
    assert loaded_model.input_dim == len(DEFAULT_FEATURE_SCHEMA)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        save_checkpoint(
            checkpoint,
            result["model"],
            class_to_index=result["class_to_index"],
            preprocessor=result["preprocessor"],
            training_config=result["config"],
            history=result["history"],
            best_metric=result["best_metric"],
        )


def test_incompatible_checkpoint_schema_is_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    from local_client_script.extension.ml.train import load_training_checkpoint

    checkpoint = tmp_path / "incompatible.pt"
    torch.save(
        {
            "checkpoint_version": "1.0",
            "model_state_dict": {},
            "model_config": {"input_dim": len(DEFAULT_FEATURE_SCHEMA), "output_dim": 2},
            "class_to_index": {"A": 0, "B": 1},
            "feature_schema": DEFAULT_FEATURE_SCHEMA.to_dict(),
            "schema_version": "2.0",
            "preprocessing": {},
        },
        checkpoint,
    )
    with pytest.raises(ValueError, match="schema version"):
        load_training_checkpoint(checkpoint)


def make_real_feature_records(count_per_family=4):
    from local_client_script.extension.feature_adapter import DEFAULT_FEATURE_SCHEMA
    from local_client_script.extension.semantic.semantic_schema import SEMANTIC_CONCEPTS

    static_names = [
        definition.name
        for definition in DEFAULT_FEATURE_SCHEMA.definitions
        if definition.source == "static"
    ]
    records = []
    for family_index, family in enumerate(("FamilyA", "FamilyB")):
        for index in range(count_per_family):
            digest = hashlib.sha256(f"{family}-{index}".encode()).hexdigest()
            records.append({
                "apk_hash": digest,
                "sha256": digest,
                "label": "malware",
                "family": family,
                "static_features": {
                    name: float(family_index + index)
                    for name in static_names
                },
                "semantic_features": {
                    name: float(family_index * 0.5 + index * 0.1)
                    for name in SEMANTIC_CONCEPTS
                },
                "semantic_status": "parsed",
            })
    return records


def test_real_feature_loading_supports_static_semantic_and_fused(tmp_path):
    records = make_real_feature_records()
    path = tmp_path / "real_records.json"
    path.write_text(json.dumps({"records": records}), encoding="utf-8")

    static_records, static_schema = load_real_feature_records(path, feature_mode="static")
    semantic_records, semantic_schema = load_real_feature_records(path, feature_mode="semantic")
    fused_records, fused_schema = load_real_feature_records(path, feature_mode="fused")

    assert static_records[0]["family"] == "FamilyA"
    assert len(static_records) == 8
    assert len(static_records[0]["features"]) == len(static_schema)
    assert len(semantic_records[0]["features"]) == len(semantic_schema)
    assert len(fused_records[0]["features"]) == len(fused_schema)
    assert len(fused_schema) == len(static_schema) + len(semantic_schema)


def test_real_loading_rejects_missing_or_nonfinite_features():
    records = make_real_feature_records(2)
    records[0]["semantic_features"] = {}

    with pytest.raises(ValueError, match="missing real semantic_features"):
        load_real_feature_records(records, feature_mode="semantic")

    records = make_real_feature_records(2)
    records[0]["static_features"]["sdk_min"] = float("nan")
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_real_feature_records(records, feature_mode="static")


def test_real_loader_rejects_duplicate_hash_and_inconsistent_vector():
    records = make_real_feature_records(2)
    with pytest.raises(ValueError, match="Duplicate APK hash"):
        load_real_feature_records(records + [dict(records[0])], feature_mode="static")

    record = make_real_feature_records(2)[0]
    record["feature_names"] = ["sdk_min"]
    record["features"] = [999.0]
    with pytest.raises(ValueError, match="conflicts with the feature vector"):
        load_real_feature_records([record], feature_mode="static")

    record = make_real_feature_records(2)[0]
    record["label"] = "benign"
    record["binary_label"] = "malware"
    with pytest.raises(ValueError, match="inconsistent source label"):
        load_real_feature_records([record], feature_mode="static")


def test_real_loader_joins_separate_semantic_records_by_sha256(tmp_path):
    from local_client_script.extension.semantic.semantic_schema import SEMANTIC_CONCEPTS

    static_records = make_real_feature_records(2)
    for record in static_records:
        record.pop("semantic_features")
        record["semantic_status"] = "missing"
    semantic_records = [
        {
            "semantic_status": "parsed",
            "features": {name: 0.25 for name in SEMANTIC_CONCEPTS},
            "sample_dir": f"/preproc/{record['apk_hash']}",
        }
        for record in static_records
    ]
    static_path = tmp_path / "static.json"
    semantic_path = tmp_path / "semantic"
    semantic_path.mkdir()
    static_path.write_text(json.dumps({"records": static_records}), encoding="utf-8")
    for index, record in enumerate(semantic_records):
        (semantic_path / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")

    fused_records, fused_schema = load_real_feature_records(
        static_path,
        feature_mode="fused",
        semantic_source=semantic_path,
    )

    assert len(fused_records) == 4
    semantic_start = len([
        definition
        for definition in fused_schema.definitions
        if definition.source == "static"
    ])
    assert fused_records[0]["features"][semantic_start:] == [0.25] * len(SEMANTIC_CONCEPTS)


def test_real_loader_rejects_duplicate_semantic_apk_hashes():
    from local_client_script.extension.semantic.semantic_schema import SEMANTIC_CONCEPTS

    record = make_real_feature_records(2)[0]
    semantic = {
        "apk_hash": record["apk_hash"],
        "semantic_status": "parsed",
        "features": {name: 0.25 for name in SEMANTIC_CONCEPTS},
    }
    with pytest.raises(ValueError, match="Duplicate semantic APK hash"):
        load_real_feature_records(
            [record],
            feature_mode="fused",
            semantic_source=[semantic, dict(semantic)],
        )


def test_reproducible_family_split_prevents_hash_crossing():
    records = make_real_feature_records(5)
    first = reproducible_family_split(records, train_ratio=0.6, val_ratio=0.2, random_seed=17)
    second = reproducible_family_split(records, train_ratio=0.6, val_ratio=0.2, random_seed=17)

    for split_name in ("train", "val", "test"):
        assert [record["apk_hash"] for record in first[split_name]] == [
            record["apk_hash"] for record in second[split_name]
        ]
    all_hashes = [
        record["apk_hash"]
        for split_records in first.values()
        for record in split_records
    ]
    assert len(all_hashes) == len(set(all_hashes))
    split_sets = {
        split_name: {record["apk_hash"] for record in split_records}
        for split_name, split_records in first.items()
    }
    assert not split_sets["train"] & split_sets["val"]
    assert not split_sets["train"] & split_sets["test"]
    assert not split_sets["val"] & split_sets["test"]


def test_real_training_saves_checkpoint_embeddings_history_and_evaluation(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.ml.train import (
        extract_trained_embeddings,
        load_training_checkpoint,
        train_model,
    )
    records, schema = load_real_feature_records(
        make_real_feature_records(4),
        feature_mode="static",
    )
    splits = reproducible_family_split(records, train_ratio=0.6, val_ratio=0.2, random_seed=7)
    train_records = splits["train"]
    val_records = splits["val"]
    class_to_index = build_class_mapping(train_records)

    model = SimpleMalwareClassifier(
        input_dim=len(schema),
        hidden_dim=8,
        output_dim=len(class_to_index),
        dropout=0.1,
        embedding_passthrough=False,
    )
    checkpoint = tmp_path / "real-model.pt"
    result = train_model(
        model,
        train_records=train_records,
        val_records=val_records,
        class_to_index=class_to_index,
        schema=schema,
        config=TrainingConfig(epochs=2, batch_size=2, seed=7),
        checkpoint_path=checkpoint,
    )

    assert checkpoint.is_file()
    assert len(result["history"]) == 2
    embeddings = extract_trained_embeddings(
        result["model"],
        val_records,
        preprocessor=result["preprocessor"],
    )
    assert embeddings
    assert embeddings[0]["embedding"]

    loaded_model, payload = load_training_checkpoint(checkpoint, expected_schema=schema)
    assert payload["class_to_index"] == class_to_index
    assert loaded_model.input_dim == len(schema)


def test_checkpoint_output_is_never_overwritten(tmp_path):
    from local_client_script.extension.train import main

    data = tmp_path / "records.json"
    data.write_text(json.dumps({"records": make_real_feature_records(4)}), encoding="utf-8")
    checkpoint = tmp_path / "existing.pt"
    checkpoint.write_text("existing", encoding="utf-8")

    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        main([
            "--data", str(data),
            "--output", str(checkpoint),
            "--real-data",
            "--feature-mode", "static",
            "--epochs", "1",
        ])


def test_real_cli_persists_checkpoint_config_history_evaluation_and_embeddings(tmp_path):
    pytest.importorskip("torch")
    from local_client_script.extension.train import main

    data = tmp_path / "real-records.json"
    data.write_text(json.dumps({"records": make_real_feature_records(4)}), encoding="utf-8")
    checkpoint = tmp_path / "artifacts" / "classifier.pt"

    assert main([
        "--data", str(data),
        "--output", str(checkpoint),
        "--real-data",
        "--feature-mode", "static",
        "--epochs", "1",
        "--batch-size", "2",
        "--seed", "11",
    ]) == 0

    assert checkpoint.is_file()
    assert checkpoint.with_name("classifier.config.json").is_file()
    assert checkpoint.with_name("classifier.history.json").is_file()
    assert checkpoint.with_name("classifier.evaluation.json").is_file()
    embeddings = json.loads(
        checkpoint.with_name("classifier.embeddings.json").read_text(encoding="utf-8")
    )
    assert set(embeddings) == {"train", "val", "test"}
    assert all(embeddings[split] for split in ("train", "val", "test"))


def test_open_set_threshold_is_selected_from_validation_not_test():
    from local_client_script.extension.train import _evaluate_open_set

    train_records = [{"apk_hash": "train", "family": "Known"}]
    val_records = [{"apk_hash": "val", "family": "Known"}]
    test_records = [
        {"apk_hash": "known-test", "family": "Known"},
        {"apk_hash": "held-test", "family": "HeldOut"},
    ]
    train_embeddings = [{"apk_hash": "train", "embedding": [0.0, 0.0]}]
    validation_embeddings = [{"apk_hash": "val", "embedding": [3.0, 0.0]}]
    test_embeddings = [
        {"apk_hash": "known-test", "embedding": [2.0, 0.0]},
        {"apk_hash": "held-test", "embedding": [100.0, 0.0]},
    ]

    first = _evaluate_open_set(
        train_embeddings,
        validation_embeddings,
        test_embeddings,
        train_records=train_records,
        validation_records=val_records,
        test_records=test_records,
        held_out_family="HeldOut",
    )
    second = _evaluate_open_set(
        train_embeddings,
        validation_embeddings,
        [{**test_embeddings[0], "embedding": [5000.0, 0.0]}, test_embeddings[1]],
        train_records=train_records,
        validation_records=val_records,
        test_records=test_records,
        held_out_family="HeldOut",
    )

    assert first["threshold_selected_from"] == "validation"
    assert first["threshold"] == second["threshold"] == 3.0
    assert first["sample_predictions"][1]["true_open_set_label"] == "UNKNOWN"
