"""Explicit adapter from synthetic telemetry to the unchanged AndroSem schema.

This adapter is deliberately separate from real APK adaptation.  The values are
illustrative proxy features and must never be represented as static APK facts.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from typing import Any, Mapping, Sequence

from .feature_adapter import DEFAULT_FEATURE_SCHEMA, FeatureSchema, validate_feature_records


def adapt_synthetic_telemetry(row: Mapping[str, Any], *, split: str, schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA) -> dict[str, Any]:
    if row.get("source_dataset") != "AndroSem-Synthetic":
        raise ValueError("Synthetic adapter only accepts AndroSem-Synthetic telemetry.")
    profile = str(row.get("behaviour_profile", "")).strip()
    session = str(row.get("simulation_session_id", "")).strip()
    if not profile or not session or split not in {"train", "val", "test"}:
        raise ValueError("Synthetic telemetry needs a profile, session ID, and valid split.")
    proxies = {
        "file_api_count": row.get("file_read_count", 0) + row.get("file_write_count", 0) + row.get("file_rename_count", 0),
        "sms_api_count": row.get("simulated_sms_event_count", 0),
        "network_api_count": row.get("simulated_network_event_count", 0),
        "sensitive_api_count": row.get("simulated_photo_access_count", 0) + row.get("simulated_contact_access_count", 0) + row.get("simulated_sms_event_count", 0),
        "advertising_sdk_count": row.get("simulated_ad_event_count", 0),
    }
    features = [float(proxies.get(definition.name, definition.default)) for definition in schema.definitions]
    digest = hashlib.sha256(str(row.get("sample_id", "")).encode("utf-8")).hexdigest()
    record = {"apk_hash": digest, "features": features, "label": profile, "family": profile,
              "split": split, "schema_version": schema.version, "source_dataset": "AndroSem-Synthetic",
              "simulation_session_id": session, "simulation_seed": row.get("simulation_seed"),
              "feature_provenance": "synthetic_telemetry_proxy"}
    validate_feature_records([record], schema)
    return record


def split_by_session(rows: Sequence[Mapping[str, Any]], *, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Assign whole sessions to splits, preventing row-level time-series leakage."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows: grouped[str(row.get("simulation_session_id", ""))].append(row)
    if len(grouped) < 3 or "" in grouped: raise ValueError("At least three named sessions are required.")
    sessions = sorted(grouped); random.Random(seed).shuffle(sessions)
    # Reserve at least one entire session for validation and test, including
    # the smallest supported three-session experiment.
    train_end = min(len(sessions) - 2, max(1, int(len(sessions) * .7)))
    val_end = min(len(sessions) - 1, max(train_end + 1, int(len(sessions) * .85)))
    cuts = (train_end, val_end)
    result = {"train": [], "val": [], "test": []}
    for index, session in enumerate(sessions):
        split = "train" if index < cuts[0] else "val" if index < cuts[1] else "test"
        result[split].extend(adapt_synthetic_telemetry(row, split=split) for row in grouped[session])
    if not result["val"] or not result["test"]: raise ValueError("Not enough sessions for three non-empty splits.")
    return result
