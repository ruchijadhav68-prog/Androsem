"""Family-level research records, validation, and future split preparation."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .config import KNOWN_CATEGORIES

_ALLOWED_SPLITS = {"train", "val", "test"}


@dataclass
class ValidationReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _value(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def convert_to_research_record(record: Mapping[str, Any], *, split: str | None = None) -> Dict[str, Any]:
    """Convert a legacy category/family record to the explicit research label policy."""
    apk_hash = _value(record, "apk_hash", "hash", "sample_id")
    category = _value(record, "category", "label")
    family = _value(record, "family", "label_family")
    apk_path = _value(record, "apk_path", "path")
    if category is None:
        category = ""
    category = str(category)
    if category.lower() == "benign":
        label = "Benign"
    else:
        label = str(family or "")
    output: Dict[str, Any] = {
        "apk_hash": str(apk_hash or ""),
        "label": label,
        "family": str(family or ""),
        "category": category,
        "split": split if split is not None else record.get("split"),
        "apk_path": str(apk_path or ""),
    }
    if "features" in record:
        output["features"] = record["features"]
    if "schema_version" in record:
        output["schema_version"] = record["schema_version"]
    return output


def validate_research_records(
    records: Sequence[Mapping[str, Any]],
    *,
    held_out_family: str | None = None,
    known_categories: Sequence[str] = KNOWN_CATEGORIES,
    min_family_samples: int = 2,
    require_split: bool = False,
    require_features: bool = False,
) -> ValidationReport:
    """Detect metadata, duplicate, split-leakage, and family-support problems."""
    report = ValidationReport()
    if min_family_samples < 1:
        report.errors.append("min_family_samples must be at least 1.")
    allowed_categories = {str(category).lower() for category in known_categories}
    hashes: List[str] = []
    family_counts: Counter[str] = Counter()
    split_hashes: Dict[str, set[str]] = defaultdict(set)

    for index, record in enumerate(records):
        prefix = f"Record {index}"
        apk_hash = str(_value(record, "apk_hash", "hash", "sample_id") or "")
        category = str(_value(record, "category") or "")
        family = str(_value(record, "family", "label_family") or "")
        apk_path = str(_value(record, "apk_path", "path") or "")
        split = record.get("split")
        hashes.append(apk_hash)
        if not apk_hash:
            report.errors.append(f"{prefix} is missing apk_hash.")
        if not family:
            report.errors.append(f"{prefix} is missing family.")
        else:
            family_counts[family] += 1
        if not category:
            report.errors.append(f"{prefix} is missing category.")
        elif category.lower() not in allowed_categories:
            report.errors.append(f"{prefix} has unknown category '{category}'.")
        if not apk_path:
            report.errors.append(f"{prefix} is missing apk_path.")
        if require_split and split not in _ALLOWED_SPLITS:
            report.errors.append(f"{prefix} has invalid split; expected train, val, or test.")
        if split in _ALLOWED_SPLITS and apk_hash:
            split_hashes[str(split)].add(apk_hash)
        if require_features:
            features = record.get("features")
            if not isinstance(features, (list, tuple)) or not features:
                report.errors.append(f"{prefix} is missing a non-empty features vector.")
            elif any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) for value in features):
                report.errors.append(f"{prefix} contains a non-numeric, NaN, or infinite feature.")

    duplicate_hashes = sorted(hash_value for hash_value, count in Counter(hashes).items() if hash_value and count > 1)
    if duplicate_hashes:
        report.errors.append(f"Duplicate APK hashes detected: {duplicate_hashes[:10]}")
    for family, count in sorted(family_counts.items()):
        if count < min_family_samples:
            report.errors.append(f"Family '{family}' has only {count} samples; minimum is {min_family_samples}.")

    if held_out_family:
        held_out = str(held_out_family)
        for split in ("train", "val"):
            present = {str(record.get("family")) for record in records if record.get("split") == split}
            if held_out in present:
                report.errors.append(f"Held-out family '{held_out}' is present in {split}.")

    split_pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for first, second in split_pairs:
        overlap = sorted(split_hashes[first] & split_hashes[second])
        if overlap:
            report.errors.append(f"{first}/{second} APK hash overlap detected: {overlap[:10]}")
    return report


def _split_family_records(
    records: Sequence[Mapping[str, Any]],
    *,
    train_ratio: float,
    validation_ratio: float,
    rng: random.Random,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    shuffled = [dict(record) for record in records]
    shuffled.sort(key=lambda item: str(item.get("apk_hash", "")))
    rng.shuffle(shuffled)
    count = len(shuffled)
    if count == 1:
        return shuffled, [], []
    train_count = max(1, int(count * train_ratio))
    validation_count = int(count * validation_ratio)
    if count >= 3:
        validation_count = max(1, validation_count)
        if train_count + validation_count >= count:
            validation_count = max(1, count - train_count - 1)
    test_start = min(count, train_count + validation_count)
    return shuffled[:train_count], shuffled[train_count:test_start], shuffled[test_start:]


def family_isolated_split(
    records: Sequence[Mapping[str, Any]],
    *,
    held_out_family: str,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    random_seed: int = 42,
    known_categories: Sequence[str] = KNOWN_CATEGORIES,
) -> Dict[str, Any]:
    """Prepare train/validation/test records with one malware family held out."""
    if not held_out_family or str(held_out_family).lower() == "benign":
        raise ValueError("held_out_family must be a non-benign family name.")
    if train_ratio <= 0 or validation_ratio < 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio and validation_ratio must leave room for a test split.")
    normalized = [convert_to_research_record(record) for record in records]
    report = validate_research_records(normalized, min_family_samples=1, known_categories=known_categories)
    if not report.is_valid:
        raise ValueError("Invalid research records: " + "; ".join(report.errors))
    held_out = str(held_out_family)
    if not any(record["family"] == held_out for record in normalized):
        raise ValueError(f"Held-out family '{held_out}' was not found in the records.")

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    held_out_records: List[Dict[str, Any]] = []
    for record in normalized:
        if record["family"] == held_out:
            held_out_records.append(record)
        else:
            grouped[record["family"]].append(record)

    rng = random.Random(random_seed)
    train_records: List[Dict[str, Any]] = []
    validation_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    for family in sorted(grouped):
        family_train, family_val, family_test = _split_family_records(
            grouped[family],
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            rng=rng,
        )
        for record in family_train:
            record["split"] = "train"
        for record in family_val:
            record["split"] = "val"
        for record in family_test:
            record["split"] = "test"
        train_records.extend(family_train)
        validation_records.extend(family_val)
        test_records.extend(family_test)

    for record in held_out_records:
        record["split"] = "test"
    test_records.extend(held_out_records)
    result = {
        "held_out_family": held_out,
        "known_families": sorted(grouped),
        "train_records": train_records,
        "validation_records": validation_records,
        "test_records": test_records,
    }
    final_report = validate_research_records(
        train_records + validation_records + test_records,
        held_out_family=held_out,
        min_family_samples=1,
        require_split=True,
        known_categories=known_categories,
    )
    if not final_report.is_valid:
        raise ValueError("Generated family-isolated split is invalid: " + "; ".join(final_report.errors))
    return result


__all__ = [
    "ValidationReport",
    "convert_to_research_record",
    "family_isolated_split",
    "validate_research_records",
]
