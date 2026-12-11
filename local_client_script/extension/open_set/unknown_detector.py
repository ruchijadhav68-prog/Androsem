"""Distance-based unknown detector for open-set malware family recognition."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence


class OpenSetDetector:
    """Centroid-based unknown detector using nearest-family distance relative to a validation threshold."""

    def __init__(self, distance_method: str = "euclidean", threshold: float = 1.0):
        self.distance_method = distance_method
        self.threshold = threshold
        self.centroids: Dict[str, List[float]] = {}

    def fit(self, family_embeddings: Dict[str, Sequence[Sequence[float]]]):
        self.centroids = {}
        for family, embeds in family_embeddings.items():
            if not embeds:
                continue
            arr = [list(item) for item in embeds]
            dim = len(arr[0])
            centroid = [0.0 for _ in range(dim)]
            for item in arr:
                for i in range(dim):
                    centroid[i] += float(item[i])
            for i in range(dim):
                centroid[i] /= len(arr)
            self.centroids[str(family)] = centroid

    def _distance(self, a: Sequence[float], b: Sequence[float]) -> float:
        if self.distance_method == "cosine":
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            if na == 0.0 or nb == 0.0:
                return 1.0
            return 1.0 - (dot / (na * nb))
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def predict(self, sample: Sequence[float]) -> Dict[str, object]:
        if not self.centroids:
            return {
                "is_unknown": True,
                "unknown_score": 1.0,
                "nearest_family": None,
                "nearest_distance": float("inf"),
                "nearest_known_family": None,
                "nearest_family_distance": float("inf"),
                "threshold": self.threshold,
            }

        nearest_family = None
        nearest_distance = float("inf")
        for family, centroid in self.centroids.items():
            dist = self._distance(list(sample), list(centroid))
            if dist < nearest_distance:
                nearest_family = family
                nearest_distance = dist

        unknown_score = max(0.0, nearest_distance / max(self.threshold, 1e-6))
        is_unknown = nearest_distance > self.threshold
        return {
            "is_unknown": is_unknown,
            "unknown_score": unknown_score,
            "nearest_family": nearest_family,
            "nearest_distance": nearest_distance,
            "nearest_known_family": nearest_family,
            "nearest_family_distance": nearest_distance,
            "threshold": self.threshold,
        }

    def select_threshold(self, validation_embeddings: Dict[str, List[Sequence[float]]]) -> float:
        """Use the largest distance from a validation sample to its own family centroid as the threshold.

        Validation samples are grouped by family and compared against the corresponding training centroid
        for that family. The largest such observed distance is used as the global threshold; no test
        data are used for threshold selection.
        """
        distances: List[float] = []
        for family, samples in validation_embeddings.items():
            if not samples:
                continue
            centroid = self.centroids.get(family)
            if centroid is None:
                continue
            for sample in samples:
                distances.append(self._distance(list(sample), list(centroid)))
        if not distances:
            return self.threshold
        self.threshold = max(distances)
        return self.threshold
