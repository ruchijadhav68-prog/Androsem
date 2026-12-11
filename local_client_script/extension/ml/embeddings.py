"""Embedding helper functions for open-set-ready representations."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, Iterable, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def extract_embedding_vector(model, x) -> list[float]:
    if hasattr(model, "get_embedding"):
        embedding = model.get_embedding(x)
        if hasattr(embedding, "detach"):
            return embedding.detach().cpu().flatten().tolist()
        arr = embedding if not isinstance(embedding, Sequence) else list(embedding)
        if np is not None:
            arr = np.asarray(arr, dtype=float).reshape(-1)
            return arr.tolist()
        return list(arr)
    return []


def normalize_embedding(embedding: Sequence[float]) -> list[float]:
    if not embedding:
        return []
    norm = sum(v * v for v in embedding) ** 0.5
    if norm == 0:
        return list(embedding)
    return [float(v) / float(norm) for v in embedding]


def extract_embeddings(model, records: Iterable[Dict[str, Any]], feature_key: str = "features", sample_id_key: str = "apk_hash") -> Dict[str, list[float]]:
    """Return a mapping of sample hashes to the real embedding produced by the Phase 1 model."""
    result: Dict[str, list[float]] = {}
    for record in records:
        sample_id = record.get(sample_id_key) or record.get("hash") or record.get("sample_id") or f"sample_{len(result)}"
        feature_vector = record.get(feature_key) or record.get("feature_vector") or record.get("features_vector")
        if feature_vector is None:
            raise ValueError(f"Record '{sample_id}' is missing a feature vector under key '{feature_key}'.")
        if not hasattr(model, "get_embedding"):
            raise AttributeError("The model does not expose get_embedding(); embedding extraction is unavailable.")
        if hasattr(model, "eval"):
            model.eval()
        with (nullcontext() if not hasattr(model, "training") else nullcontext()):
            try:
                if hasattr(model, "train") and hasattr(model, "training"):
                    was_training = model.training
                    model.eval()
                    try:
                        embedding = model.get_embedding(feature_vector)
                    finally:
                        if hasattr(model, "train"):
                            model.train(was_training)
                else:
                    embedding = model.get_embedding(feature_vector)
            except TypeError:
                embedding = model.get_embedding([feature_vector])
                if hasattr(embedding, "shape") and getattr(embedding, "ndim", 1) > 1:
                    embedding = embedding[0]
        if hasattr(embedding, "detach"):
            embedding = embedding.detach().cpu().flatten().tolist()
        elif np is not None and hasattr(embedding, "__array__"):
            embedding = np.asarray(embedding, dtype=float).reshape(-1).tolist()
        result[str(sample_id)] = [float(value) for value in embedding]
    return result
