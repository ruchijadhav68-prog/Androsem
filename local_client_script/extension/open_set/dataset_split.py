"""Leave-one-family-out dataset split utilities for open-set experiments."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def _family_of(record: Dict[str, Any]) -> str:
    value = record.get("family") or record.get("label_family") or record.get("label")
    return str(value) if value is not None else ""


def list_families(records: Iterable[Dict[str, Any]]) -> List[str]:
    families: List[str] = []
    for record in records:
        family = _family_of(record)
        if family and family not in families:
            families.append(family)
    return families


def _sample_id(record: Dict[str, Any]) -> str:
    return str(record.get("apk_hash") or record.get("hash") or record.get("sample_id") or "")


def leave_one_family_out_split(
    records: Iterable[Dict[str, Any]],
    held_out_family: str,
    train_split_name: str = "train",
    val_split_name: str = "val",
    test_split_name: str = "test",
) -> Dict[str, Any]:
    """Return explicit train/validation/test splits with one family held out from training.

    Training must exclude the held-out family, validation must exclude it as well, and the test set
    contains both known-family samples and held-out-family samples treated as UNKNOWN.
    """
    all_records = list(records)
    families = list_families(all_records)
    if not families:
        raise ValueError("No families found in the dataset.")
    if held_out_family not in families:
        raise ValueError(f"Held-out family '{held_out_family}' not found. Available families: {families}")

    train_records = [
        record
        for record in all_records
        if _family_of(record) != held_out_family and str(record.get("split") or train_split_name) == train_split_name
    ]
    validation_records = [
        record
        for record in all_records
        if _family_of(record) != held_out_family and str(record.get("split") or val_split_name) == val_split_name
    ]
    test_records = [
        record
        for record in all_records
        if _family_of(record) == held_out_family or str(record.get("split") or test_split_name) == test_split_name
    ]

    train_families = sorted({ _family_of(record) for record in train_records if _family_of(record) not in {"", "unknown"} })
    validation_families = sorted({ _family_of(record) for record in validation_records if _family_of(record) not in {"", "unknown"} })

    if held_out_family in train_families:
        raise AssertionError("Held-out family leaked into training. This is invalid for open-set evaluation.")
    if held_out_family in validation_families:
        raise AssertionError("Held-out family leaked into validation. This is invalid for open-set evaluation.")

    all_split_hashes = [_sample_id(record) for record in train_records + validation_records + test_records]
    duplicates = sorted({sample_id for sample_id in all_split_hashes if all_split_hashes.count(sample_id) > 1})
    if duplicates:
        raise AssertionError(f"Sample hash overlap between splits detected: {duplicates[:10]}")

    for record in test_records:
        family = _family_of(record)
        if family == held_out_family:
            record["open_set_label"] = "unknown"
            record["true_open_set_label"] = "UNKNOWN"
            record["true_family"] = family
        else:
            record["open_set_label"] = "known"
            record["true_open_set_label"] = "KNOWN"
            record["true_family"] = family

    return {
        "held_out_family": held_out_family,
        "train_families": train_families,
        "train_records": train_records,
        "validation_records": validation_records,
        "val_records": validation_records,
        "test_records": test_records,
        "families": families,
    }


def available_families(dataset: Iterable[Dict[str, Any]]) -> List[str]:
    return list_families(dataset)
