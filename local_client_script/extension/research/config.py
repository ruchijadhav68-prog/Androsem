"""Configuration and paths for the family-isolated research pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

KNOWN_CATEGORIES: Tuple[str, ...] = (
    "Benign",
    "Adware",
    "Ransomware",
    "SMSMalware",
    "Scareware",
)


@dataclass(frozen=True)
class ResearchPaths:
    """One shared data layout for future real experiments."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def data_root(self) -> Path:
        return self.project_root / "data"

    @property
    def apk_root(self) -> Path:
        return self.data_root / "APKs"

    @property
    def preprocessed_root(self) -> Path:
        return self.data_root / "preproc"

    @property
    def dataset_split_root(self) -> Path:
        return self.data_root / "dataset_splits"

    @property
    def feature_record_root(self) -> Path:
        return self.data_root / "feature_records"

    @property
    def checkpoint_root(self) -> Path:
        return self.data_root / "checkpoints"

    @property
    def experiment_root(self) -> Path:
        return self.data_root / "experiments"

    def as_dict(self) -> Dict[str, str]:
        return {
            "project_root": str(self.project_root),
            "data_root": str(self.data_root),
            "apk_root": str(self.apk_root),
            "preprocessed_root": str(self.preprocessed_root),
            "dataset_split_root": str(self.dataset_split_root),
            "feature_record_root": str(self.feature_record_root),
            "checkpoint_root": str(self.checkpoint_root),
            "experiment_root": str(self.experiment_root),
        }


@dataclass
class DatasetPreparationConfig:
    """Configuration for source-labelled APK dataset preparation."""

    dataset_root: Path
    dataset_source: str
    metadata_path: Path | None = None
    manifest_path: Path | None = None

    def validate(self) -> None:
        if not str(self.dataset_source).strip():
            raise ValueError("dataset_source must be non-empty.")
        if not str(self.dataset_root).strip():
            raise ValueError("dataset_root must be non-empty.")

    def as_dict(self) -> Dict[str, str | None]:
        self.validate()
        return {
            "dataset_root": str(self.dataset_root),
            "dataset_source": self.dataset_source,
            "metadata_path": str(self.metadata_path) if self.metadata_path else None,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
        }


@dataclass
class ResearchConfig:
    """Serializable research settings; no concrete held-out family is assumed."""

    paths: ResearchPaths = field(default_factory=ResearchPaths)
    held_out_family: str | None = None
    random_seed: int = 42
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    min_family_samples: int = 2
    known_categories: Tuple[str, ...] = KNOWN_CATEGORIES

    def validate(self) -> None:
        if self.held_out_family is not None and not str(self.held_out_family).strip():
            raise ValueError("held_out_family must be a non-empty family name or None.")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative.")
        if not 0.0 < self.train_ratio < 1.0:
            raise ValueError("train_ratio must be between 0 and 1.")
        if not 0.0 <= self.validation_ratio < 1.0:
            raise ValueError("validation_ratio must be between 0 and 1.")
        if self.train_ratio + self.validation_ratio >= 1.0:
            raise ValueError("train_ratio + validation_ratio must be less than 1.")
        if self.min_family_samples < 1:
            raise ValueError("min_family_samples must be at least 1.")
        if not self.known_categories:
            raise ValueError("known_categories cannot be empty.")

    def as_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "paths": self.paths.as_dict(),
            "held_out_family": self.held_out_family,
            "random_seed": self.random_seed,
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "min_family_samples": self.min_family_samples,
            "known_categories": list(self.known_categories),
        }


__all__ = [
    "DatasetPreparationConfig",
    "KNOWN_CATEGORIES",
    "ResearchConfig",
    "ResearchPaths",
]
