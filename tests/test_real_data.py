import json
import zipfile

from local_client_script.extension.real_data import (
    dataset_statistics, generate_manifest_template, load_manifest, prepare_dataset_manifest,
    prepare_lofo_split, sha256_file, validate_apk, validate_dataset, validate_manifest_records,
)


def _apk(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AndroidManifest.xml", b"binary manifest placeholder")
        archive.writestr("classes.dex", f"not executed:{path.name}".encode())


def _record(path, sample_id, family="Known", label="malware"):
    return {"sample_id": sample_id, "apk_path": str(path), "sha256": sha256_file(path), "family": family, "label": label, "dataset": "Drebin"}


def test_valid_invalid_and_missing_apk_handling(tmp_path):
    apk = tmp_path / "valid.apk"; _apk(apk)
    assert validate_apk(apk)["valid"]
    assert not validate_apk(tmp_path / "missing.apk")["valid"]
    broken = tmp_path / "broken.apk"; broken.write_bytes(b"not an archive")
    assert not validate_apk(broken)["valid"]


def test_hash_manifest_duplicates_and_statistics(tmp_path):
    apk = tmp_path / "one.apk"; _apk(apk)
    record = _record(apk, "one")
    assert len(record["sha256"]) == 64
    assert not validate_manifest_records([record])
    duplicate = dict(record, sample_id="two")
    assert any("duplicate SHA256" in error for error in validate_manifest_records([record, duplicate]))
    checked = validate_dataset([record])
    stats = dataset_statistics([record], checked)
    assert stats["labels"] == {"malware": 1} and stats["families"] == {"Known": 1}


def test_additional_real_dataset_sources_are_supported(tmp_path):
    apk = tmp_path / "source.apk"; _apk(apk)
    record = _record(apk, "source")
    for source in ("CIC-MalDroid2020", "AndroZoo"):
        candidate = dict(record, dataset=source)
        assert not validate_manifest_records([candidate])


def test_prepare_dataset_manifest_preserves_source_labels_and_canonical_fields(tmp_path):
    root = tmp_path / "dataset"; root.mkdir()
    benign = root / "benign.apk"; malware = root / "malware.apk"
    _apk(benign); _apk(malware)
    metadata = tmp_path / "labels.json"
    metadata.write_text(json.dumps([
        {"sample_id": "b1", "relative_path": "benign.apk", "family": "Benign", "label": "benign", "dataset": "Drebin", "source_file": "official-label.csv"},
        {"sample_id": "m1", "relative_path": "malware.apk", "family": "Alpha", "label": "malware", "dataset": "Drebin", "source_file": "official-label.csv"},
    ]), encoding="utf-8")
    output = tmp_path / "manifest.json"
    report = prepare_dataset_manifest(root, "Drebin", metadata, output)
    records = load_manifest(output)
    assert len(records) == 2
    assert all({"apk_filename", "relative_path", "sha256", "family", "label", "dataset", "processing_status"} <= set(record) for record in records)
    assert {record["family"] for record in records} == {"Benign", "Alpha"}
    assert report["statistics"]["labels"] == {"benign": 1, "malware": 1}


def test_prepare_dataset_rejects_missing_metadata(tmp_path):
    root = tmp_path / "dataset"; root.mkdir()
    apk = root / "unknown.apk"; _apk(apk)
    metadata = tmp_path / "labels.json"
    metadata.write_text(json.dumps([
        {"sample_id": "other", "relative_path": "other.apk", "family": "Alpha", "label": "malware", "dataset": "Drebin"}
    ]), encoding="utf-8")
    try:
        prepare_dataset_manifest(root, "Drebin", metadata, tmp_path / "manifest.json")
        assert False, "Missing metadata should be rejected"
    except ValueError as exc:
        assert "Missing APK file" in str(exc) or "Missing metadata" in str(exc)


def test_prepare_dataset_rejects_invalid_and_missing_labels(tmp_path):
    root = tmp_path / "dataset"; root.mkdir()
    apk = root / "invalid.apk"; _apk(apk)
    metadata = tmp_path / "labels.json"
    metadata.write_text(json.dumps([
        {"sample_id": "i1", "relative_path": "invalid.apk", "family": "", "label": "suspicious", "dataset": "Drebin"}
    ]), encoding="utf-8")
    try:
        prepare_dataset_manifest(root, "Drebin", metadata, tmp_path / "manifest.json")
        assert False, "Invalid labels should be rejected"
    except ValueError as exc:
        assert "missing required fields" in str(exc) or "missing_family" in str(exc) or "label must be benign or malware" in str(exc)


def test_prepare_dataset_rejects_repeated_metadata_records(tmp_path):
    root = tmp_path / "dataset"; root.mkdir()
    apk = root / "repeat.apk"; _apk(apk)
    metadata = tmp_path / "labels.json"
    repeated = {"sample_id": "same", "relative_path": "repeat.apk", "family": "Alpha", "label": "malware", "dataset": "Drebin"}
    metadata.write_text(json.dumps([repeated, dict(repeated)]), encoding="utf-8")
    try:
        prepare_dataset_manifest(root, "Drebin", metadata, tmp_path / "manifest.json")
        assert False, "Repeated metadata records should be rejected"
    except ValueError as exc:
        assert "Repeated metadata" in str(exc)


def test_prepare_dataset_rejects_corrupted_archive(tmp_path):
    root = tmp_path / "dataset"; root.mkdir()
    apk = root / "broken.apk"; apk.write_bytes(b"not a zip")
    metadata = tmp_path / "labels.json"
    metadata.write_text(json.dumps([
        {"sample_id": "b1", "relative_path": "broken.apk", "family": "Alpha", "label": "malware", "dataset": "Drebin"}
    ]), encoding="utf-8")
    try:
        prepare_dataset_manifest(root, "Drebin", metadata, tmp_path / "manifest.json")
        assert False, "Corrupted APK should be rejected"
    except ValueError as exc:
        assert "corrupt or unreadable APK" in str(exc) or "invalid archive" in str(exc)


def test_json_manifest_template_and_lofo_separation(tmp_path):
    apks = []
    for index, family in enumerate(("Alpha", "Alpha", "Beta", "Beta", "Benign", "Benign")):
        apk = tmp_path / f"{index}.apk"; _apk(apk); apks.append(_record(apk, str(index), family, "benign" if family == "Benign" else "malware"))
    result = prepare_lofo_split(apks, "Beta", random_seed=1)
    assert all(row["family"] != "Beta" for row in result["train_records"] + result["validation_records"])
    hashes = [row["apk_hash"] for key in ("train_records", "validation_records", "test_records") for row in result[key]]
    assert len(hashes) == len(set(hashes))
    root = tmp_path / "raw"; root.mkdir(); source = root / "template.apk"; _apk(source)
    output = tmp_path / "manifest.json"; generate_manifest_template(root, output, "Drebin")
    assert load_manifest(output)[0]["label"] == ""
