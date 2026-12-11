"""Validated records, label mappings, preprocessing, and PyTorch datasets."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from local_client_script.extension.feature_adapter import (
    DEFAULT_FEATURE_SCHEMA,
    FeatureSchema,
    validate_feature_record,
    validate_feature_records,
)


def build_dataset_from_records(records: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    """Normalize adapter records without changing their explicit split assignment."""
    dataset: List[Dict[str, object]] = []
    for record in records:
        normalized = {
            "apk_hash": str(record.get("apk_hash") or record.get("hash") or ""),
            "features": list(record.get("features") or []),
            "label": record.get("label"),
            "family": record.get("family"),
            "split": record.get("split"),
        }
        for key in ("schema_version", "semantic_status", "semantic_features_available"):
            if key in record:
                normalized[key] = record[key]
        dataset.append(normalized)
    return dataset


def load_feature_records(
    source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA,
) -> List[Dict[str, Any]]:
    """Load and validate adapter records from a JSON path, wrapper, or sequence."""
    if isinstance(source, (str, Path)):
        with Path(source).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = source

    if isinstance(payload, Mapping):
        records = payload.get("records", payload.get("samples"))
        if records is None:
            raise ValueError("Dataset JSON must contain a 'records' or 'samples' list.")
    else:
        records = payload
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError("Dataset records must be a list.")

    normalized = build_dataset_from_records(records)
    for record in normalized:
        schema_version = record.get("schema_version")
        if schema_version is not None and str(schema_version) != schema.version:
            raise ValueError(
                f"Record '{record.get('apk_hash')}' uses schema version {schema_version!r}; "
                f"expected {schema.version!r}."
            )
        validate_feature_record(record, schema)
    return normalized


def records_for_split(records: Sequence[Mapping[str, Any]], split: str) -> List[Dict[str, Any]]:
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of: train, val, test.")
    return [dict(record) for record in records if record.get("split") == split]


REAL_FEATURE_MODES = {"static", "semantic", "fused"}


def _feature_schema_for_mode(feature_mode: str, mode_schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA) -> FeatureSchema:
    """Build a deterministic model schema for a real-data feature mode."""
    if feature_mode not in REAL_FEATURE_MODES:
        raise ValueError("feature_mode must be one of: static, semantic, fused.")
    from local_client_script.extension.feature_adapter import FeatureDefinition, FeatureSchema
    selected = []
    for definition in mode_schema.definitions:
        if feature_mode == "fused" or definition.source == feature_mode:
            selected.append(definition)
    if not selected:
        raise ValueError(f"No feature definitions are available for mode '{feature_mode}'.")
    definitions = [
        FeatureDefinition(
            name=item.name,
            feature_type="float",
            index=index,
            default=0.0,
            source=item.source,
            version=item.version,
        )
        for index, item in enumerate(selected)
    ]
    return FeatureSchema(definitions)


def _real_record_hash(record: Mapping[str, Any]) -> str:
    return str(
        record.get("apk_hash")
        or record.get("sha256")
        or record.get("hash")
        or record.get("sample_id")
        or ""
    ).strip()


def _real_static_vector(record: Mapping[str, Any], schema: FeatureSchema) -> list[float]:
    static_features = record.get("static_features")
    legacy_features = record.get("features")
    legacy_schema = record.get("feature_names")
    vector = []
    for definition in schema.definitions:
        if isinstance(static_features, Mapping) and definition.name in static_features:
            value = static_features[definition.name]
        elif isinstance(static_features, Mapping):
            raise ValueError(
                f"Static feature '{definition.name}' for APK '{_real_record_hash(record)}' "
                "is missing."
            )
        elif isinstance(legacy_features, list) and isinstance(legacy_schema, list):
            try:
                position = legacy_schema.index(definition.name)
                value = legacy_features[position]
            except (ValueError, IndexError):
                value = definition.default
        else:
            position = next(
                (
                    index
                    for index, item in enumerate(DEFAULT_FEATURE_SCHEMA.definitions)
                    if item.name == definition.name
                ),
                None,
            )
            value = (
                legacy_features[position]
                if position is not None and isinstance(legacy_features, list) and position < len(legacy_features)
                else definition.default
            )
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"Feature '{definition.name}' for APK '{_real_record_hash(record)}' "
                "is missing or not numeric."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(
                f"Feature '{definition.name}' for APK '{_real_record_hash(record)}' "
                "is NaN or infinite."
            )
        vector.append(numeric)
    return vector


def _real_semantic_vector(record: Mapping[str, Any], schema: FeatureSchema) -> list[float]:
    semantic_features = record.get("semantic_features")
    if not isinstance(semantic_features, Mapping) or not semantic_features:
        raise ValueError(
            f"APK '{_real_record_hash(record)}' is missing real semantic_features."
        )
    vector = []
    for definition in schema.definitions:
        value = semantic_features.get(definition.name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Semantic feature '{definition.name}' for APK '{_real_record_hash(record)}' "
                "is missing or not numeric."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(
                f"Semantic feature '{definition.name}' for APK '{_real_record_hash(record)}' "
                "is NaN or infinite."
            )
        vector.append(numeric)
    return vector


def _read_real_records(
    source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    source_kind: str,
) -> list[dict[str, Any]]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            records: list[dict[str, Any]] = []
            for record_path in sorted(path.rglob("*.json")):
                payload = json.loads(record_path.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping):
                    raw = payload.get("records") or payload.get("samples")
                    candidates = raw if isinstance(raw, list) else [payload]
                elif isinstance(payload, list):
                    candidates = payload
                else:
                    raise ValueError(f"Real feature file '{record_path}' must contain JSON objects.")
                for candidate in candidates:
                    if not isinstance(candidate, Mapping):
                        raise ValueError(f"Real feature file '{record_path}' contains a non-object record.")
                    item = dict(candidate)
                    if (
                        source_kind == "semantic"
                        and not _real_record_hash(item)
                        and not item.get("sample_dir")
                    ):
                        item.setdefault("apk_hash", record_path.stem)
                    records.append(item)
            return records
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = source

    if isinstance(payload, Mapping):
        raw_records = payload.get("records") or payload.get("samples")
        candidates = raw_records if isinstance(raw_records, list) else [payload]
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        candidates = payload
    else:
        raise ValueError("Real feature source must be a JSON object, list, or records/samples wrapper.")
    if not all(isinstance(item, Mapping) for item in candidates):
        raise ValueError("Real feature records must all be JSON objects.")
    return [dict(item) for item in candidates]


def _semantic_record_id(record: Mapping[str, Any]) -> str:
    digest = _real_record_hash(record)
    if digest:
        return digest
    sample_dir = record.get("sample_dir")
    if sample_dir:
        return Path(str(sample_dir)).name
    return ""


def _validate_real_record_consistency(
    record: Mapping[str, Any],
    apk_hash: str,
    *,
    validate_semantic: bool = True,
) -> None:
    names = record.get("feature_names")
    values = record.get("features")
    if names is None and values is None:
        return
    if names is None and isinstance(values, list):
        names = list(DEFAULT_FEATURE_SCHEMA.names)
    if not isinstance(names, list) or not isinstance(values, list) or len(names) != len(values):
        raise ValueError(
            f"Real feature record '{apk_hash}' has inconsistent feature_names/features dimensions."
        )
    if not all(isinstance(name, str) for name in names) or len(names) != len(set(names)):
        raise ValueError(f"Real feature record '{apk_hash}' has invalid or duplicate feature names.")
    vector_by_name: dict[str, float] = {}
    for name, value in zip(names, values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Feature '{name}' for APK '{apk_hash}' is missing or not numeric."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Feature '{name}' for APK '{apk_hash}' is NaN or infinite.")
        vector_by_name[name] = numeric

    static_features = record.get("static_features")
    if isinstance(static_features, Mapping):
        for name, value in static_features.items():
            if name not in vector_by_name:
                continue
            if isinstance(value, bool):
                numeric = float(int(value))
            elif isinstance(value, (int, float)):
                numeric = float(value)
            else:
                raise ValueError(f"Static feature '{name}' for APK '{apk_hash}' is not numeric.")
            if not math.isfinite(numeric) or numeric != vector_by_name[name]:
                raise ValueError(
                    f"Static feature '{name}' conflicts with the feature vector for APK '{apk_hash}'."
                )

    semantic_features = record.get("semantic_features")
    if validate_semantic and isinstance(semantic_features, Mapping):
        for name, value in semantic_features.items():
            if name not in vector_by_name:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Semantic feature '{name}' for APK '{apk_hash}' is not numeric.")
            if not math.isfinite(float(value)) or float(value) != vector_by_name[name]:
                raise ValueError(
                    f"Semantic feature '{name}' conflicts with the feature vector for APK '{apk_hash}'."
                )


def load_real_feature_records(
    source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    feature_mode: str = "fused",
    semantic_source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    require_split: bool = False,
) -> tuple[list[dict[str, Any]], FeatureSchema]:
    """Load real static/semantic/fused records and strict source labels."""
    records_payload = _read_real_records(source, source_kind="static")
    semantic_records: dict[str, Mapping[str, Any]] = {}
    if semantic_source is not None:
        for semantic_record in _read_real_records(semantic_source, source_kind="semantic"):
            digest = _semantic_record_id(semantic_record)
            if not digest:
                raise ValueError("Semantic record is missing an APK hash or sample_dir.")
            if digest in semantic_records:
                raise ValueError(f"Duplicate semantic APK hash '{digest}' appears more than once.")
            if semantic_record.get("semantic_status") != "parsed":
                raise ValueError(
                    f"Semantic record '{digest}' is not parsed; refusing to treat it as real features."
                )
            values = semantic_record.get("semantic_features", semantic_record.get("features"))
            if not isinstance(values, Mapping):
                raise ValueError(f"Semantic record '{digest}' has no named semantic feature mapping.")
            semantic_records[digest] = {**dict(semantic_record), "semantic_features": dict(values)}

    mode_schema = _feature_schema_for_mode(feature_mode)

    normalized: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for index, record in enumerate(records_payload):
        apk_hash = _real_record_hash(record)
        if not apk_hash:
            raise ValueError(f"Real feature record {index} is missing an APK hash.")
        if len(apk_hash) != 64 or any(character not in "0123456789abcdefABCDEF" for character in apk_hash):
            raise ValueError(
                f"Real feature record {index} has an invalid SHA-256 APK hash."
            )
        if apk_hash in seen_hashes:
            raise ValueError(f"Duplicate APK hash '{apk_hash}' appears more than once.")
        seen_hashes.add(apk_hash)
        if semantic_source is not None and apk_hash in semantic_records:
            external_semantics = semantic_records[apk_hash]["semantic_features"]
            internal_semantics = record.get("semantic_features")
            if isinstance(internal_semantics, Mapping) and dict(internal_semantics) != dict(external_semantics):
                raise ValueError(
                    f"Conflicting embedded and separate semantic features for APK '{apk_hash}'."
                )
            record["semantic_features"] = external_semantics
            record["semantic_status"] = "parsed"
        elif semantic_source is not None and feature_mode in {"semantic", "fused"}:
            raise ValueError(f"No matching semantic record for APK '{apk_hash}'.")
        if feature_mode in {"semantic", "fused"} and record.get("semantic_status") != "parsed":
            raise ValueError(
                f"APK '{apk_hash}' does not have parsed semantic feature provenance."
            )
        label = str(record.get("label") or "").strip()
        binary_label = record.get("binary_label")
        if binary_label is not None and str(binary_label).strip().lower() != label.lower():
            raise ValueError(
                f"Real feature record '{apk_hash}' has inconsistent source label and binary_label."
            )
        family = str(record.get("family") or "").strip()
        if not label:
            raise ValueError(f"Real feature record '{apk_hash}' is missing a source label.")
        if not family:
            raise ValueError(f"Real feature record '{apk_hash}' is missing a malware family.")
        if str(label).lower() not in {"benign", "malware"}:
            raise ValueError(
                f"Real feature record '{apk_hash}' has invalid source label '{label}'; expected benign or malware."
            )
        _validate_real_record_consistency(
            record,
            apk_hash,
            validate_semantic=feature_mode != "static",
        )

        if feature_mode == "static":
            features = _real_static_vector(record, mode_schema)
        elif feature_mode == "semantic":
            features = _real_semantic_vector(record, mode_schema)
        else:
            static_schema = _feature_schema_for_mode("static")
            semantic_schema = _feature_schema_for_mode("semantic")
            static_vector = _real_static_vector(record, static_schema)
            semantic_vector = _real_semantic_vector(record, semantic_schema)
            from local_client_script.extension.fusion.feature_fusion import FeatureFusion

            fused_values = FeatureFusion().fuse(
                dict(zip(static_schema.names, static_vector)),
                dict(zip(semantic_schema.names, semantic_vector)),
                {},
            )
            features = [float(fused_values[definition.name]) for definition in mode_schema.definitions]

        split = str(record.get("split") or "").strip()
        if require_split and split not in {"train", "val", "test"}:
            raise ValueError(
                f"Real feature record '{apk_hash}' has invalid split '{split or 'missing'}'."
            )
        normalized.append({
            "apk_hash": apk_hash,
            "features": features,
            "binary_label": label,
            "label": "Benign" if str(label).lower() == "benign" else family,
            "family": family,
            "split": split if split in {"train", "val", "test"} else "train",
            "schema_version": mode_schema.version,
        })
    unmatched_semantic = sorted(set(semantic_records) - seen_hashes)
    if unmatched_semantic:
        raise ValueError(
            "Semantic records have no matching static/source-label record: "
            + ", ".join(unmatched_semantic[:10])
        )
    if not normalized:
        raise ValueError("No real feature records were loaded.")
    validate_feature_records(normalized, mode_schema)
    return normalized, mode_schema


def reproducible_family_split(
    records: Sequence[Mapping[str, Any]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_seed: int = 42,
    held_out_family: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Create reproducible family-grouped train/validation/test splits."""
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must leave room for test and be positive.")
    rng = random.Random(random_seed)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_hashes: set[str] = set()
    for record in records:
        item = dict(record)
        apk_hash = str(item.get("apk_hash") or "").strip()
        family = str(item.get("family") or "").strip()
        if not apk_hash:
            raise ValueError("Cannot split a record without apk_hash.")
        if not family:
            raise ValueError(f"Record '{apk_hash}' is missing family.")
        if apk_hash in seen_hashes:
            raise ValueError(f"Duplicate APK hash '{apk_hash}' cannot be split.")
        seen_hashes.add(apk_hash)
        grouped[family].append(item)
    if held_out_family is not None and held_out_family not in grouped:
        raise ValueError(
            f"Held-out family '{held_out_family}' is not present in the records."
        )

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    split_hashes = {"train": set(), "val": set(), "test": set()}
    two_sample_family_index = 0

    for family in sorted(grouped):
        family_records = sorted(grouped[family], key=lambda item: str(item["apk_hash"]))
        rng.shuffle(family_records)
        if held_out_family is not None and family == held_out_family:
            for record in family_records:
                record["split"] = "test"
                test.append(record)
                split_hashes["test"].add(str(record["apk_hash"]))
            continue
        count = len(family_records)
        train_count = max(1, int(count * train_ratio))
        val_count = int(count * val_ratio)
        if count >= 3:
            val_count = max(1, val_count)
        if count >= 3 and train_count + val_count >= count:
            train_count = max(1, count - 2)
            val_count = 1
        if count == 2:
            train_count = 1
            val_count = 0
        for record in family_records[:train_count]:
            record["split"] = "train"
            train.append(record)
            split_hashes["train"].add(str(record["apk_hash"]))
        for record in family_records[train_count:train_count + val_count]:
            record["split"] = "val"
            val.append(record)
            split_hashes["val"].add(str(record["apk_hash"]))
        remaining_records = family_records[train_count + val_count:]
        if count == 2 and remaining_records:
            target_split = "val" if two_sample_family_index % 2 == 0 else "test"
            two_sample_family_index += 1
            remaining_records[0]["split"] = target_split
            (val if target_split == "val" else test).append(remaining_records[0])
            split_hashes[target_split].add(str(remaining_records[0]["apk_hash"]))
            remaining_records = remaining_records[1:]
        for record in remaining_records:
            record["split"] = "test"
            test.append(record)
            split_hashes["test"].add(str(record["apk_hash"]))

    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_hashes[first] & split_hashes[second]
        if overlap:
            raise AssertionError(f"{first}/{second} APK hash overlap detected: {sorted(overlap)}")
    if not val:
        candidates = [record for record in test if len(test) > 1]
        if candidates:
            selected = candidates[0]
            test.remove(selected)
            selected["split"] = "val"
            val.append(selected)
    if not test:
        candidates = [record for record in val if len(val) > 1]
        if candidates:
            selected = candidates[0]
            val.remove(selected)
            selected["split"] = "test"
            test.append(selected)
    if not val or not test:
        raise ValueError(
            "The dataset is too small to create non-empty train, validation, and test splits."
        )
    return {"train": train, "val": val, "test": test}


def build_class_mapping(train_records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Create one deterministic mapping from training labels only."""
    if not train_records:
        raise ValueError("Cannot build a class mapping from an empty training split.")
    labels = {str(record.get("label", "")).strip() for record in train_records}
    if "" in labels:
        raise ValueError("Training records must contain non-empty labels.")
    return {label: index for index, label in enumerate(sorted(labels))}


def encode_labels(
    records: Sequence[Mapping[str, Any]],
    class_to_index: Mapping[str, int],
    *,
    unknown_policy: str = "error",
) -> List[int | None]:
    """Encode labels with an explicit policy for classes absent from training."""
    if unknown_policy not in {"error", "exclude"}:
        raise ValueError("unknown_policy must be 'error' or 'exclude'.")
    encoded: List[int | None] = []
    unknown: List[str] = []
    for record in records:
        label = str(record.get("label", "")).strip()
        if label not in class_to_index:
            unknown.append(label)
            encoded.append(None)
        else:
            encoded.append(int(class_to_index[label]))
    if unknown and unknown_policy == "error":
        raise ValueError(
            "Records contain labels absent from the training mapping: "
            + ", ".join(sorted(set(unknown)))
        )
    return encoded


@dataclass
class FeaturePreprocessor:
    """Optional train-fitted standardization with persisted schema metadata."""

    schema_version: str = DEFAULT_FEATURE_SCHEMA.version
    method: str = "none"
    mean: List[float] | None = None
    scale: List[float] | None = None
    input_dim: int = len(DEFAULT_FEATURE_SCHEMA)

    def fit(self, train_records: Sequence[Mapping[str, Any]], schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA) -> "FeaturePreprocessor":
        validate_feature_records(train_records, schema)
        if not train_records:
            raise ValueError("Cannot fit preprocessing on an empty training split.")
        self.input_dim = len(train_records[0]["features"])
        self.schema_version = schema.version
        if self.method not in {"none", "standard"}:
            raise ValueError("Preprocessing method must be 'none' or 'standard'.")
        if self.method == "none":
            self.mean = None
            self.scale = None
            return self
        columns = list(zip(*(record["features"] for record in train_records)))
        self.mean = [sum(float(value) for value in column) / len(column) for column in columns]
        self.scale = []
        for column, mean in zip(columns, self.mean):
            variance = sum((float(value) - mean) ** 2 for value in column) / len(column)
            self.scale.append(math.sqrt(variance) or 1.0)
        return self

    def transform(self, records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if self.input_dim <= 0:
            raise ValueError("Preprocessor has no valid input dimension.")
        result = []
        for record in records:
            current = dict(record)
            features = [float(value) for value in record["features"]]
            if len(features) != self.input_dim:
                raise ValueError(
                    f"Record '{record.get('apk_hash')}' has dimension {len(features)}; "
                    f"expected {self.input_dim}."
                )
            if self.method == "standard":
                if self.mean is None or self.scale is None:
                    raise ValueError("Standard preprocessor has not been fitted.")
                features = [(value - mean) / scale for value, mean, scale in zip(features, self.mean, self.scale)]
            current["features"] = features
            result.append(current)
        return result

    def fit_transform(self, train_records: Sequence[Mapping[str, Any]], schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA) -> List[Dict[str, Any]]:
        return self.fit(train_records, schema=schema).transform(train_records)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "schema_version": self.schema_version,
            "input_dim": self.input_dim,
            "mean": self.mean,
            "scale": self.scale,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FeaturePreprocessor":
        return cls(
            schema_version=str(payload.get("schema_version", "")),
            method=str(payload.get("method", "none")),
            mean=list(payload["mean"]) if payload.get("mean") is not None else None,
            scale=list(payload["scale"]) if payload.get("scale") is not None else None,
            input_dim=int(payload.get("input_dim", 0)),
        )


class FeatureTensorDataset:
    """PyTorch Dataset that retains APK hash and family metadata."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        class_to_index: Mapping[str, int],
        *,
        unknown_policy: str = "error",
        schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA,
    ):
        try:
            import torch
            from torch.utils.data import Dataset
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("PyTorch is required for FeatureTensorDataset and model training.") from exc
        validate_feature_records(records, schema)
        encoded = encode_labels(records, class_to_index, unknown_policy=unknown_policy)
        self._torch = torch
        self.records = [dict(record) for record, label in zip(records, encoded) if label is not None]
        self.labels = [int(label) for label in encoded if label is not None]
        self._dataset_base = Dataset

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        return {
            "features": self._torch.tensor(record["features"], dtype=self._torch.float32),
            "label": self._torch.tensor(self.labels[index], dtype=self._torch.long),
            "apk_hash": str(record["apk_hash"]),
            "family": str(record["family"]),
        }


def train_val_test_split(dataset: List[Dict[str, object]], train_ratio: float = 0.7, val_ratio: float = 0.15, random_seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    """Legacy random split helper retained for backward compatibility."""
    if not dataset:
        return [], [], []
    random.seed(random_seed)
    shuffled = dataset[:]
    random.shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    if n_test <= 0:
        n_test = max(1, n_total - n_train)
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:n_train + n_val + n_test]
    return [item["apk_hash"] for item in train], [item["apk_hash"] for item in val], [item["apk_hash"] for item in test]
