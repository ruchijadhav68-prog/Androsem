"""Unknown behavioral clustering using the learned Phase 1 embedding space."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

try:
    import hdbscan  # type: ignore
except ImportError:  # pragma: no cover - fallback when HDBSCAN is unavailable
    hdbscan = None

from sklearn.cluster import DBSCAN

from .analysis import summarize_cluster_behavior, summarize_cluster_quality


def _sample_id(sample: Dict[str, Any]) -> str:
    return str(sample.get("sample_id") or sample.get("apk_hash") or sample.get("hash") or sample.get("id") or "")


def _embedding_from_sample(sample: Dict[str, Any]) -> Sequence[float]:
    embedding = sample.get("embedding")
    if embedding is None:
        if "embeddings" in sample and isinstance(sample["embeddings"], dict):
            embedding = sample["embeddings"].get("embedding")
    if embedding is None:
        raise ValueError(f"Sample '{_sample_id(sample)}' is missing a valid embedding.")
    return [float(value) for value in embedding]


def _cluster_centroid(members: Sequence[Dict[str, Any]]) -> List[float]:
    if not members:
        return []
    dim = len(_embedding_from_sample(members[0]))
    centroid = [0.0 for _ in range(dim)]
    for member in members:
        embedding = _embedding_from_sample(member)
        for idx, value in enumerate(embedding):
            centroid[idx] += float(value)
    for idx in range(dim):
        centroid[idx] /= len(members)
    return centroid


def _build_cluster_assignments(labels: Sequence[int], sample_ids: Sequence[str]) -> Dict[str, List[str]]:
    clusters: Dict[str, List[str]] = defaultdict(list)
    for sample_id, label in zip(sample_ids, labels):
        clusters[str(label)].append(sample_id)
    return dict(sorted(clusters.items(), key=lambda pair: int(pair[0]) if pair[0].lstrip("-").isdigit() else -1))


def _pick_representative(cluster_members: Sequence[Dict[str, Any]], centroid: Sequence[float]) -> Dict[str, Any]:
    if not cluster_members:
        return {"sample_id": None, "distance_to_centroid": 0.0}

    best = None
    best_distance = float("inf")
    for member in cluster_members:
        embedding = _embedding_from_sample(member)
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(embedding, centroid)))
        if distance < best_distance:
            best_distance = distance
            best = member
    if best is None:
        return {"sample_id": None, "distance_to_centroid": 0.0}
    return {"sample_id": _sample_id(best), "distance_to_centroid": float(best_distance)}


def cluster_unknown_embeddings(
    unknown_samples: Sequence[Dict[str, Any]],
    *,
    algorithm: str = "auto",
    eps: float = 1.25,
    min_samples: int = 2,
    metadata_by_sample: Dict[str, Dict[str, Any]] | None = None,
    embedding_lookup: Dict[str, Sequence[float]] | None = None,
) -> Dict[str, Any]:
    """Cluster only the samples already classified as UNKNOWN by the Phase 2 detector.

    This function rejects known samples and requires an embedding for every unknown sample. It uses
    HDBSCAN when available and otherwise falls back to DBSCAN, reporting the algorithm explicitly.
    """
    if not unknown_samples:
        return {
            "algorithm": "dbscan" if algorithm in {"auto", "dbscan"} else algorithm,
            "n_unknown_samples": 0,
            "n_clusters": 0,
            "n_noise_samples": 0,
            "noise_ratio": 0.0,
            "clusters": {},
            "cluster_summaries": [],
            "cluster_statistics": {},
            "message": "No unknown samples available for clustering.",
        }

    cleaned: List[Dict[str, Any]] = []
    for sample in unknown_samples:
        if sample.get("is_unknown") is not None and not bool(sample.get("is_unknown")):
            raise ValueError("cluster_unknown_embeddings() must receive only UNKNOWN samples. Known samples are not valid input.")
        sample_id = _sample_id(sample)
        if sample.get("embedding") is not None or "embeddings" in sample:
            embedding = _embedding_from_sample(sample)
        elif embedding_lookup is not None and sample_id in embedding_lookup:
            embedding = [float(value) for value in embedding_lookup[sample_id]]
        else:
            raise ValueError(f"Sample '{sample_id}' has no embedding and no embedding_lookup entry; cannot cluster unknown samples.")
        cleaned.append({**sample, "sample_id": sample_id, "embedding": embedding})

    X = [sample["embedding"] for sample in cleaned]
    sample_ids = [_sample_id(sample) for sample in cleaned]

    active_algorithm = algorithm
    if active_algorithm == "auto":
        active_algorithm = "hdbscan" if hdbscan is not None else "dbscan"

    if active_algorithm == "hdbscan":
        if hdbscan is None:
            active_algorithm = "dbscan"
        else:
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_samples, min_samples=min_samples)
            labels = clusterer.fit_predict(X)
    if active_algorithm == "dbscan":
        clusterer = DBSCAN(eps=eps, min_samples=min_samples)
        labels = clusterer.fit_predict(X)

    clusters = _build_cluster_assignments(labels, sample_ids)
    non_noise_clusters = {cluster_id: members for cluster_id, members in clusters.items() if cluster_id != "-1"}

    cluster_summaries: List[Dict[str, Any]] = []
    cluster_statistics: Dict[str, Any] = {}
    for cluster_id, members in sorted(non_noise_clusters.items(), key=lambda item: int(item[0])):
        member_records = [sample for sample in cleaned if _sample_id(sample) in members]
        centroid = _cluster_centroid(member_records)
        rep = _pick_representative(member_records, centroid)
        quality = summarize_cluster_quality(member_records, centroid)
        behavioral_summary = summarize_cluster_behavior(member_records, metadata_by_sample)
        cluster_summaries.append({
            "cluster_id": int(cluster_id),
            "size": len(member_records),
            "percentage_of_unknown_samples": (len(member_records) / len(cleaned)) * 100.0,
            "sample_ids": members,
            "representative_sample": rep["sample_id"],
            "distance_to_centroid": rep["distance_to_centroid"],
            "mean_distance_to_centroid": quality["mean_distance_to_centroid"],
            "max_distance_to_centroid": quality["max_distance_to_centroid"],
            "min_distance_to_centroid": quality["min_distance_to_centroid"],
            "centroid": centroid,
            "behavioral_features": behavioral_summary,
        })
        cluster_statistics[str(cluster_id)] = {
            "size": len(member_records),
            "representative_sample": rep["sample_id"],
            "mean_distance_to_centroid": quality["mean_distance_to_centroid"],
            "max_distance_to_centroid": quality["max_distance_to_centroid"],
            "min_distance_to_centroid": quality["min_distance_to_centroid"],
        }

    noise_ids = clusters.get("-1", [])
    n_noise_samples = len(noise_ids)
    result = {
        "algorithm": active_algorithm,
        "n_unknown_samples": len(cleaned),
        "n_clusters": len(non_noise_clusters),
        "n_noise_samples": n_noise_samples,
        "noise_ratio": (n_noise_samples / len(cleaned)) if cleaned else 0.0,
        "clusters": {str(cluster_id): members for cluster_id, members in non_noise_clusters.items()},
        "noise_samples": noise_ids,
        "cluster_summaries": cluster_summaries,
        "cluster_statistics": cluster_statistics,
    }

    if not cluster_summaries:
        result["message"] = "No stable clusters discovered for the unknown samples."
    return result


def cluster_unknown_predictions(
    sample_predictions: Sequence[Dict[str, Any]],
    embeddings_by_sample: Dict[str, Sequence[float]] | None = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Cluster the output of the Phase 2 detector, given the unknown prediction records and embedding vectors."""
    unknown_records = []
    for record in sample_predictions:
        if record.get("is_unknown"):
            sample_id = _sample_id(record)
            if embeddings_by_sample is not None and sample_id in embeddings_by_sample:
                record = {**record, "embedding": [float(v) for v in embeddings_by_sample[sample_id]]}
            unknown_records.append(record)
    return cluster_unknown_embeddings(unknown_records, embedding_lookup=embeddings_by_sample, **kwargs)


def _load_json_payload(path: str | Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        if "sample_predictions" in data:
            return list(data["sample_predictions"])
        if "unknown_samples" in data:
            return list(data["unknown_samples"])
        raise ValueError("JSON input must contain either 'sample_predictions' or 'unknown_samples'.")
    if isinstance(data, list):
        return list(data)
    raise ValueError("Unsupported JSON payload for unknown clustering.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cluster only the samples classified as UNKNOWN by the Phase 2 open-set detector.")
    parser.add_argument("--input", type=str, help="Path to a JSON file containing unknown samples or sample_predictions.")
    parser.add_argument("--eps", type=float, default=1.25, help="DBSCAN epsilon if HDBSCAN is unavailable.")
    parser.add_argument("--min-samples", type=int, default=2, help="Minimum cluster size for the fallback DBSCAN path.")
    args = parser.parse_args(argv)

    if args.input is None:
        print(json.dumps({"message": "No input JSON file provided. Use --input <path>.", "n_unknown_samples": 0}, indent=2))
        return 0

    unknown_samples = _load_json_payload(args.input)
    report = cluster_unknown_embeddings(unknown_samples, eps=args.eps, min_samples=args.min_samples)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
