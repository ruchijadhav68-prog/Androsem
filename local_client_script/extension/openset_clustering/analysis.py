"""Analysis helpers for unknown behavioral clusters."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence


def summarize_cluster_behavior(cluster_members: Sequence[Dict[str, Any]], metadata_by_sample: Dict[str, Dict[str, Any]] | None = None) -> Dict[str, float]:
    """Aggregate numeric feature statistics for a cluster when behavioral metadata is available."""
    if not cluster_members:
        return {}

    metadata_by_sample = metadata_by_sample or {}
    features: Dict[str, List[float]] = {}
    for sample in cluster_members:
        sample_id = str(sample.get("sample_id") or sample.get("apk_hash") or sample.get("hash") or "")
        meta = metadata_by_sample.get(sample_id) or sample.get("metadata") or sample.get("behavioral_features") or {}
        if not isinstance(meta, dict):
            continue
        for key, value in meta.items():
            if isinstance(value, (int, float)):
                features.setdefault(key, []).append(float(value))

    summary: Dict[str, float] = {}
    for key, values in features.items():
        if not values:
            continue
        mean_value = sum(values) / len(values)
        summary[key] = float(mean_value)
    return summary


def summarize_cluster_quality(cluster_members: Sequence[Dict[str, Any]], centroid: Sequence[float]) -> Dict[str, float]:
    """Summarize how compact a cluster is in the embedding space."""
    if not cluster_members:
        return {"mean_distance_to_centroid": 0.0, "max_distance_to_centroid": 0.0, "min_distance_to_centroid": 0.0}

    distances = []
    for sample in cluster_members:
        embedding = sample.get("embedding")
        if embedding is None:
            continue
        if len(embedding) != len(centroid):
            continue
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(embedding, centroid)))
        distances.append(distance)

    if not distances:
        return {"mean_distance_to_centroid": 0.0, "max_distance_to_centroid": 0.0, "min_distance_to_centroid": 0.0}

    return {
        "mean_distance_to_centroid": float(sum(distances) / len(distances)),
        "max_distance_to_centroid": float(max(distances)),
        "min_distance_to_centroid": float(min(distances)),
    }
