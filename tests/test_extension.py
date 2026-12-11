import json

from local_client_script.extension.features.static_features import (
    extract_manifest_features,
    extract_permission_features,
    extract_string_features,
    build_static_feature_vector,
)
from local_client_script.extension.semantic.semantic_feature_extractor import SemanticFeatureExtractor
from local_client_script.extension.fusion.feature_fusion import FeatureFusion
from local_client_script.extension.ml.dataset import build_dataset_from_records, train_val_test_split
from local_client_script.extension.ml.model import SimpleMalwareClassifier
from local_client_script.extension.ml.evaluate import evaluate_binary_predictions, evaluate_multiclass_predictions


def test_manifest_feature_extraction():
    manifest = {
        "package_name": "com.example.demo",
        "min_sdk": 21,
        "target_sdk": 34,
        "components": {
            "activities": ["a", "b"],
            "services": ["s1"],
            "receivers": ["r1", "r2"],
            "providers": ["p1"],
        },
        "exported_components": 2,
        "permissions": [
            "android.permission.INTERNET",
            "android.permission.SEND_SMS",
            "android.permission.READ_CONTACTS",
        ],
    }
    features = extract_manifest_features(manifest)
    assert features["sdk_min"] == 21
    assert features["activities_count"] == 2
    assert features["services_count"] == 1
    assert features["permissions_total"] == 3
    assert features["permission_send_sms"] == 1


def test_permission_feature_extraction():
    perms = [
        "android.permission.INTERNET",
        "android.permission.SEND_SMS",
        "android.permission.READ_CONTACTS",
        "android.permission.RECEIVE_BOOT_COMPLETED",
    ]
    features = extract_permission_features(perms)
    assert features["permission_internet"] == 1
    assert features["permission_send_sms"] == 1
    assert features["permission_read_contacts"] == 1
    assert features["permission_receive_boot_completed"] == 1
    assert features["permissions_total"] == 4


def test_string_feature_extraction():
    strings = [
        "https://example.com",
        "http://10.0.0.1",
        "base64payloadstringabc123def456",
        "sms",
        "malware",
        "admob",
        "android.intent.action.BOOT_COMPLETED",
    ]
    features = extract_string_features(strings)
    assert features["url_count"] >= 1
    assert features["suspicious_keyword_count"] >= 1
    assert features["encoded_string_indicators"] >= 1
    assert features["total_strings"] == 7


def test_structured_feature_vector_generation():
    vector = build_static_feature_vector(
        {
            "package_name": "com.example.app",
            "min_sdk": 23,
            "target_sdk": 34,
            "components": {"activities": ["a"], "services": [], "receivers": [], "providers": []},
            "exported_components": 1,
            "permissions": ["android.permission.INTERNET", "android.permission.CAMERA"],
        },
        ["https://example.com", "sms", "android"],
        ["android.permission.INTERNET", "android.permission.CAMERA"],
        {"class_count": 8, "method_count": 25},
    )
    assert vector["package_name_hash"]
    assert vector["sdk_min"] == 23
    assert vector["string_url_count"] >= 1
    assert vector["api_class_count"] == 8


def test_semantic_json_parsing_and_invalid_json_handling():
    extractor = SemanticFeatureExtractor()
    payload = {
        "sms_behavior": 0.82,
        "network_behavior": 0.71,
        "obfuscation": 0.63,
        "persistence_behavior": 0.58,
    }
    parsed = extractor.parse_json_text(json.dumps(payload))
    assert parsed["sms_behavior"] == 0.82
    assert extractor.parse_json_text("not valid json") == {}


def test_feature_fusion_and_missing_feature_handling():
    fusion = FeatureFusion()
    static = {"sdk_min": 21, "permission_internet": 1}
    semantic = {"network_behavior": 0.8, "sms_behavior": 0.2}
    code = {"api_sms_count": 3}
    fused = fusion.fuse(static, semantic, code)
    assert len(fused) > 0
    assert fused["sdk_min"] == 21
    assert fused["network_behavior"] == 0.8
    assert fused["api_sms_count"] == 3
    assert fusion.fuse({}, {}, {}) == {}


def test_dataset_loading_and_splits():
    samples = [
        {"apk_hash": "a", "features": [1.0, 2.0], "label": "benign"},
        {"apk_hash": "b", "features": [2.0, 3.0], "label": "malware"},
        {"apk_hash": "c", "features": [3.0, 4.0], "label": "malware"},
        {"apk_hash": "d", "features": [4.0, 5.0], "label": "benign"},
    ]
    dataset = build_dataset_from_records(samples)
    train, valid, test = train_val_test_split(dataset, train_ratio=0.5, val_ratio=0.25, random_seed=7)
    all_hashes = train + valid + test
    assert len(set(all_hashes)) == len(all_hashes)
    assert len(train) > 0 and len(valid) > 0 and len(test) > 0


def test_model_forward_pass_and_embedding():
    model = SimpleMalwareClassifier(input_dim=4, hidden_dim=8, output_dim=2)
    x = [[1.0, 0.5, 2.0, 3.0], [0.0, 1.0, 1.0, 1.0]]
    logits = model(x)
    emb = model.get_embedding(x)
    assert logits.shape[0] == 2
    assert emb.shape[0] == 2
    assert emb.shape[1] > 0


def test_evaluation_metrics():
    binary = evaluate_binary_predictions(["malware", "benign", "malware"], ["malware", "benign", "benign"])
    multiclass = evaluate_multiclass_predictions(
        ["benign", "malware", "malware"],
        ["benign", "malware", "benign"],
    )
    assert binary["accuracy"] >= 0.0
    assert multiclass["macro_f1"] >= 0.0
    assert "confusion_matrix" in binary
    assert "per_class" in multiclass


def test_family_discovery_and_leave_one_family_out_split():
    from local_client_script.extension.open_set.dataset_split import list_families, leave_one_family_out_split

    rows = [
        {"apk_hash": "a1", "family": "A", "label": "malware", "split": "train"},
        {"apk_hash": "a2", "family": "A", "label": "malware", "split": "train"},
        {"apk_hash": "b1", "family": "B", "label": "malware", "split": "train"},
        {"apk_hash": "b2", "family": "B", "label": "malware", "split": "train"},
        {"apk_hash": "c1", "family": "C", "label": "malware", "split": "val"},
        {"apk_hash": "d1", "family": "D", "label": "malware", "split": "test"},
    ]
    families = list_families(rows)
    assert families == ["A", "B", "C", "D"]
    split = leave_one_family_out_split(rows, held_out_family="D")
    assert split["train_families"] == ["A", "B"]
    assert split["held_out_family"] == "D"
    assert "D" not in split["train_families"]
    assert all(item["family"] != "D" for item in split["train_records"])
    assert split["validation_records"]
    assert split["test_records"]


def test_threshold_selection_and_unknown_detection_on_synthetic_data():
    from local_client_script.extension.open_set.unknown_detector import OpenSetDetector

    detector = OpenSetDetector(distance_method="euclidean", threshold=1.5)
    known = {
        "A": [[0.0, 0.0], [0.1, 0.1]],
        "B": [[3.0, 3.0], [3.1, 3.1]],
    }
    detector.fit(known)
    unknown_sample = [0.9, 5.0]
    decision = detector.predict(unknown_sample)
    assert decision["is_unknown"] is True
    assert decision["unknown_score"] >= 0.0
    assert decision["nearest_known_family"] in {"A", "B"}


def test_open_set_metrics_and_data_leakage_checks():
    from local_client_script.extension.open_set.metrics import compute_open_set_metrics, assert_no_data_leakage

    y_true = ["A", "A", "unknown", "unknown"]
    y_pred = ["A", "unknown", "unknown", "unknown"]
    metrics = compute_open_set_metrics(y_true, y_pred)
    assert "unknown_precision" in metrics
    assert metrics["unknown_recall"] >= 0.0

    leakage = assert_no_data_leakage(train_hashes=["a", "b"], test_hashes=["c", "d"], held_out_family="D")
    assert leakage is True


def test_end_to_end_synthetic_open_set_embedding_pipeline_uses_real_model():
    from local_client_script.extension.open_set.experiment import run_open_set_experiment

    model = SimpleMalwareClassifier(input_dim=2, hidden_dim=8, output_dim=3)
    records = []
    seed = 0
    for family, center in {
        "Benign": (0.0, 0.0),
        "Adware": (4.0, 0.0),
        "Ransomware": (0.0, 4.0),
    }.items():
        for idx in range(6):
            dx = ((idx % 3) - 1) * 0.25
            dy = ((idx // 3) - 1) * 0.25
            records.append({
                "apk_hash": f"{family.lower()}_{idx}",
                "family": family,
                "label": family,
                "features": [center[0] + dx, center[1] + dy],
                "split": "train" if family != "Adware" else "val" if idx < 3 else "test",
            })

    # Synthetic held-out family: Adware is unknown in the open-set experiment; all known families are Benign and Ransomware.
    records.extend([
        {"apk_hash": "held_0", "family": "Adware", "label": "Adware", "features": [4.4, 0.2], "split": "test"},
        {"apk_hash": "held_1", "family": "Adware", "label": "Adware", "features": [4.8, -0.3], "split": "test"},
    ])

    result = run_open_set_experiment(records, held_out_family="Adware", model=model)
    assert result["held_out_family"] == "Adware"
    assert "Adware" not in result["train_families"]
    assert result["embedding_dimension"] > 0
    assert result["threshold"] >= 0.0
    assert isinstance(result["sample_predictions"], list)
    assert result["sample_predictions"]
    assert all("nearest_family" in item for item in result["sample_predictions"])
    assert all("nearest_distance" in item for item in result["sample_predictions"])
    assert all("unknown_score" in item for item in result["sample_predictions"])
    assert all("is_unknown" in item for item in result["sample_predictions"])


def test_multiple_held_out_families_are_supported():
    from local_client_script.extension.open_set.dataset_split import leave_one_family_out_split

    records = [
        {"apk_hash": "b1", "family": "Benign", "split": "train"},
        {"apk_hash": "b2", "family": "Benign", "split": "train"},
        {"apk_hash": "a1", "family": "Adware", "split": "train"},
        {"apk_hash": "a2", "family": "Adware", "split": "val"},
        {"apk_hash": "r1", "family": "Ransomware", "split": "train"},
        {"apk_hash": "r2", "family": "Ransomware", "split": "val"},
        {"apk_hash": "a_test_1", "family": "Adware", "split": "test"},
        {"apk_hash": "r_test_1", "family": "Ransomware", "split": "test"},
    ]

    split_a = leave_one_family_out_split(records, held_out_family="Adware")
    split_r = leave_one_family_out_split(records, held_out_family="Ransomware")

    assert "Adware" not in split_a["train_families"]
    assert "Adware" not in {r["family"] for r in split_a["train_records"]}
    assert "Ransomware" not in split_r["train_families"]
    assert "Ransomware" not in {r["family"] for r in split_r["train_records"]}


def test_phase3_cluster_unknown_embeddings_detects_groups_and_noise():
    from local_client_script.extension.openset_clustering.clustering import cluster_unknown_embeddings

    unknown_samples = [
        {"sample_id": "u1", "is_unknown": True, "embedding": [1.0, 1.1]},
        {"sample_id": "u2", "is_unknown": True, "embedding": [1.2, 0.9]},
        {"sample_id": "u3", "is_unknown": True, "embedding": [0.8, 1.0]},
        {"sample_id": "u4", "is_unknown": True, "embedding": [5.0, 5.1]},
        {"sample_id": "u5", "is_unknown": True, "embedding": [5.2, 4.9]},
        {"sample_id": "u6", "is_unknown": True, "embedding": [4.8, 5.0]},
        {"sample_id": "u7", "is_unknown": True, "embedding": [20.0, 20.0]},
    ]

    result = cluster_unknown_embeddings(unknown_samples)
    assert result["n_unknown_samples"] == 7
    assert result["algorithm"] in {"hdbscan", "dbscan"}
    assert result["n_clusters"] >= 1
    assert result["n_noise_samples"] >= 0
    assert result["clusters"]
    assert any(item["size"] >= 2 for item in result["cluster_summaries"])


def test_phase3_end_to_end_unknown_clustering_uses_phase2_predictions():
    from local_client_script.extension.ml.model import SimpleMalwareClassifier
    from local_client_script.extension.ml.embeddings import extract_embeddings
    from local_client_script.extension.open_set.experiment import run_open_set_experiment
    from local_client_script.extension.openset_clustering.clustering import cluster_unknown_embeddings

    model = SimpleMalwareClassifier(input_dim=2, hidden_dim=8, output_dim=3)
    records = []
    centers = {"Benign": (0.0, 0.0), "Adware": (4.0, 0.0), "Ransomware": (0.0, 4.0)}
    for family, center in centers.items():
        for idx in range(4):
            dx = ((idx % 2) - 0.5) * 0.2
            dy = ((idx // 2) - 0.5) * 0.2
            split = "train" if family != "Adware" else "val" if idx < 2 else "test"
            records.append({
                "apk_hash": f"{family.lower()}_{idx}",
                "family": family,
                "label": family,
                "features": [center[0] + dx, center[1] + dy],
                "split": split,
            })
    records.extend([
        {"apk_hash": "held_0", "family": "Adware", "label": "Adware", "features": [4.7, 0.2], "split": "test"},
        {"apk_hash": "held_1", "family": "Adware", "label": "Adware", "features": [5.1, -0.3], "split": "test"},
        {"apk_hash": "held_2", "family": "Adware", "label": "Adware", "features": [4.8, 0.4], "split": "test"},
    ])

    result = run_open_set_experiment(records, held_out_family="Adware", model=model)
    embeddings = extract_embeddings(model, result["test_records"])
    unknown_predictions = [
        {"sample_id": item["sample_id"], "is_unknown": item["is_unknown"], "embedding": embeddings[item["sample_id"]]}
        for item in result["sample_predictions"]
        if item["is_unknown"]
    ]

    clustered = cluster_unknown_embeddings(unknown_predictions)
    assert clustered["n_unknown_samples"] == len(unknown_predictions)
    assert clustered["n_unknown_samples"] > 0
    assert clustered["algorithm"] in {"hdbscan", "dbscan"}
    assert "cluster_summaries" in clustered
