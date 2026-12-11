import pytest

from local_client_script.extension.research.config import ResearchConfig, ResearchPaths
from local_client_script.extension.research.dataset_contract import (
    convert_to_research_record,
    family_isolated_split,
    validate_research_records,
)


def make_record(index, family, category=None, split=None):
    category = category or ("Benign" if family.startswith("Benign") else "Adware")
    return {
        "hash": f"hash-{family}-{index}",
        "apk_path": f"APKs/{category}/{family}/sample-{index}.apk",
        "category": category,
        "family": family,
        **({"split": split} if split is not None else {}),
    }


def make_dataset():
    records = []
    for family, category in [("BenignSource", "Benign"), ("FamilyA", "Adware"), ("FamilyB", "Ransomware"), ("HeldFamily", "Adware")]:
        records.extend(make_record(index, family, category) for index in range(4))
    return records


def test_malware_family_becomes_label_and_category_is_retained():
    record = convert_to_research_record(make_record(0, "FamilyA", "Adware"))

    assert record["label"] == "FamilyA"
    assert record["family"] == "FamilyA"
    assert record["category"] == "Adware"


def test_benign_uses_benign_label_and_source_family():
    record = convert_to_research_record(make_record(0, "BenignSource", "Benign"))

    assert record["label"] == "Benign"
    assert record["family"] == "BenignSource"
    assert record["category"] == "Benign"


def test_family_isolated_split_contract():
    result = family_isolated_split(make_dataset(), held_out_family="HeldFamily", random_seed=7)
    train = result["train_records"]
    validation = result["validation_records"]
    test = result["test_records"]

    assert result["held_out_family"] == "HeldFamily"
    assert "HeldFamily" not in {record["family"] for record in train}
    assert "HeldFamily" not in {record["family"] for record in validation}
    assert "HeldFamily" in {record["family"] for record in test}
    assert {record["split"] for record in train} == {"train"}
    assert {record["split"] for record in validation} == {"val"}
    assert {record["split"] for record in test} == {"test"}


def test_family_split_has_no_hash_leakage():
    result = family_isolated_split(make_dataset(), held_out_family="HeldFamily", random_seed=7)
    report = validate_research_records(
        result["train_records"] + result["validation_records"] + result["test_records"],
        held_out_family="HeldFamily",
        min_family_samples=1,
        require_split=True,
    )

    assert report.is_valid, report.errors


def test_duplicate_hash_detection():
    records = make_dataset()
    records[1]["hash"] = records[0]["hash"]

    report = validate_research_records(records, min_family_samples=1)

    assert not report.is_valid
    assert any("Duplicate APK hashes" in error for error in report.errors)


def test_missing_metadata_detection():
    record = make_record(0, "FamilyA", "Adware")
    del record["family"]
    del record["category"]
    del record["apk_path"]

    report = validate_research_records([record], min_family_samples=1)

    assert not report.is_valid
    assert any("missing family" in error for error in report.errors)
    assert any("missing category" in error for error in report.errors)
    assert any("missing apk_path" in error for error in report.errors)


def test_unknown_category_detection():
    report = validate_research_records([make_record(0, "FamilyA", "UnknownCategory")], min_family_samples=1)

    assert not report.is_valid
    assert any("unknown category" in error for error in report.errors)


def test_insufficient_family_detection():
    report = validate_research_records(make_dataset(), min_family_samples=5)

    assert not report.is_valid
    assert any("minimum is 5" in error for error in report.errors)


def test_split_overlap_and_held_out_leakage_detection():
    records = [
        make_record(0, "FamilyA", "Adware", "train"),
        make_record(1, "FamilyA", "Adware", "val"),
        make_record(2, "HeldFamily", "Adware", "train"),
        make_record(3, "FamilyB", "Ransomware", "test"),
    ]
    records[1]["hash"] = records[0]["hash"]

    report = validate_research_records(records, held_out_family="HeldFamily", min_family_samples=1, require_split=True)

    assert not report.is_valid
    assert any("Held-out family" in error for error in report.errors)
    assert any("train/val APK hash overlap" in error for error in report.errors)


def test_configuration_validation_and_paths():
    paths = ResearchPaths()
    config = ResearchConfig(paths=paths, held_out_family=None)
    config.validate()

    assert paths.apk_root == paths.data_root / "APKs"
    assert paths.preprocessed_root == paths.data_root / "preproc"
    assert paths.feature_record_root == paths.data_root / "feature_records"
    assert paths.checkpoint_root == paths.data_root / "checkpoints"
    assert paths.experiment_root == paths.data_root / "experiments"

    with pytest.raises(ValueError, match="train_ratio"):
        ResearchConfig(train_ratio=0.0).validate()
    with pytest.raises(ValueError, match="held_out_family"):
        ResearchConfig(held_out_family=" ").validate()
