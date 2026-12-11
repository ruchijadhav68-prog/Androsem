"""Reproducible PyTorch training, evaluation, checkpoints, and embeddings."""

from __future__ import annotations

import random
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from local_client_script.extension.feature_adapter import DEFAULT_FEATURE_SCHEMA, FeatureSchema
from local_client_script.extension.ml.dataset import (
    FeaturePreprocessor,
    FeatureTensorDataset,
    build_class_mapping,
    encode_labels,
)
from local_client_script.extension.ml.evaluate import evaluate_multiclass_predictions
from local_client_script.extension.ml.model import SimpleMalwareClassifier

CHECKPOINT_VERSION = "1.0"


@dataclass
class TrainingConfig:
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 42
    class_weighting: str = "none"
    normalization: str = "none"
    hidden_dim: int = 32
    dropout: float = 0.2
    num_workers: int = 0

    def validate(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive.")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay cannot be negative.")
        if self.class_weighting not in {"none", "balanced"}:
            raise ValueError("class_weighting must be 'none' or 'balanced'.")
        if self.normalization not in {"none", "standard"}:
            raise ValueError("normalization must be 'none' or 'standard'.")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch sources when those libraries are available."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _require_torch():
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyTorch is required for the real training pipeline.") from exc
    return torch, DataLoader


def _build_loader(records, class_to_index, batch_size, *, shuffle, num_workers=0, unknown_policy="error", schema=DEFAULT_FEATURE_SCHEMA):
    _, DataLoader = _require_torch()
    dataset = FeatureTensorDataset(records, class_to_index, unknown_policy=unknown_policy, schema=schema)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def _class_weights(records: Sequence[Mapping[str, Any]], class_to_index: Mapping[str, int], torch):
    counts = [0 for _ in range(len(class_to_index))]
    for label in encode_labels(records, class_to_index):
        counts[int(label)] += 1
    total = sum(counts)
    weights = [total / (len(counts) * count) if count else 0.0 for count in counts]
    return torch.tensor(weights, dtype=torch.float32)


def _run_epoch(model, loader, criterion, *, optimizer=None):
    torch, _ = _require_torch()
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            features = batch["features"]
            labels = batch["label"]
            if training:
                optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach().cpu()) * labels.shape[0]
            total_correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu())
            total_items += int(labels.shape[0])
    return {
        "loss": total_loss / total_items if total_items else 0.0,
        "accuracy": total_correct / total_items if total_items else 0.0,
        "count": total_items,
    }


def train_epoch(model, features, labels=None, *, optimizer=None, criterion=None, batch_size=32):
    """Run one training epoch, accepting records or legacy feature/label sequences."""
    torch, _ = _require_torch()
    if isinstance(features, Sequence) and features and isinstance(features[0], Mapping):
        records = list(features)
        mapping = build_class_mapping(records)
    else:
        if labels is None:
            raise ValueError("labels are required when features are not adapter records.")
        records = [
            {"apk_hash": f"sample_{index}", "features": list(vector), "label": str(label), "family": str(label), "split": "train"}
            for index, (vector, label) in enumerate(zip(features, labels))
        ]
        mapping = build_class_mapping(records)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss()
    loader = _build_loader(records, mapping, batch_size, shuffle=True)
    return _run_epoch(model, loader, criterion, optimizer=optimizer)


def evaluate_records(
    model,
    records: Sequence[Mapping[str, Any]],
    class_to_index: Mapping[str, int],
    *,
    preprocessor: FeaturePreprocessor | None = None,
    batch_size: int = 32,
    schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA,
) -> Dict[str, Any]:
    """Evaluate only labels known to the training mapping; report excluded labels explicitly."""
    known_records = [record for record in records if str(record.get("label", "")) in class_to_index]
    excluded_labels = sorted({str(record.get("label", "")) for record in records if str(record.get("label", "")) not in class_to_index})
    if preprocessor is not None:
        known_records = preprocessor.transform(known_records)
    loader = _build_loader(known_records, class_to_index, batch_size, shuffle=False, unknown_policy="exclude", schema=schema) if known_records else None
    torch, _ = _require_torch()
    y_true: List[str] = []
    y_pred: List[str] = []
    index_to_class = {index: label for label, index in class_to_index.items()}
    model.eval()
    with torch.no_grad():
        if loader is not None:
            for batch in loader:
                logits = model(batch["features"])
                predictions = logits.argmax(dim=1).tolist()
                y_pred.extend(index_to_class[int(index)] for index in predictions)
                y_true.extend(index_to_class[int(index)] for index in batch["label"].tolist())
    metrics = evaluate_multiclass_predictions(y_true, y_pred)
    metrics["excluded_unknown_labels"] = excluded_labels
    metrics["evaluated_count"] = len(y_true)
    return metrics


def _model_config(model: SimpleMalwareClassifier) -> Dict[str, Any]:
    return {
        "input_dim": int(model.input_dim),
        "hidden_dim": int(model.hidden_dim),
        "output_dim": int(model.output_dim),
        "dropout": float(getattr(model, "dropout", 0.2)),
        "embedding_passthrough": bool(getattr(model, "embedding_passthrough", False)),
    }


def save_checkpoint(
    path: str | Path,
    model: SimpleMalwareClassifier,
    *,
    class_to_index: Mapping[str, int],
    schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA,
    preprocessor: FeaturePreprocessor,
    training_config: TrainingConfig,
    history: Sequence[Mapping[str, Any]],
    best_metric: float,
    run_metadata: Mapping[str, Any] | None = None,
) -> Path:
    torch, _ = _require_torch()
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {output_path}")
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_state_dict": model.state_dict(),
        "model_config": _model_config(model),
        "input_dimension": len(schema),
        "class_to_index": dict(sorted((str(key), int(value)) for key, value in class_to_index.items())),
        "feature_schema": schema.to_dict(),
        "schema_version": schema.version,
        "preprocessing": preprocessor.to_dict(),
        "training_config": asdict(training_config),
        "seed": training_config.seed,
        "history": list(history),
        "best_metric": float(best_metric),
        "run_metadata": dict(run_metadata or {}),
    }
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.link(temporary_path, output_path)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint: {output_path}"
        ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path


def load_training_checkpoint(
    path: str | Path,
    *,
    expected_schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA,
    map_location: str = "cpu",
):
    torch, _ = _require_torch()
    checkpoint = torch.load(Path(path), map_location=map_location)
    required = {
        "checkpoint_version", "model_state_dict", "model_config", "class_to_index",
        "feature_schema", "schema_version", "preprocessing",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {missing}")
    checkpoint_schema = FeatureSchema.from_dict(checkpoint["feature_schema"])
    if checkpoint["schema_version"] != expected_schema.version:
        raise ValueError(
            f"Checkpoint schema version {checkpoint['schema_version']!r} does not match expected {expected_schema.version!r}."
        )
    if checkpoint["preprocessing"].get("schema_version") != expected_schema.version:
        raise ValueError("Checkpoint preprocessing schema version is incompatible with the expected schema.")
    checkpoint_schema = FeatureSchema.from_dict(checkpoint["feature_schema"])
    if checkpoint_schema.to_dict() != expected_schema.to_dict():
        raise ValueError("Checkpoint feature schema is incompatible with the expected schema.")
    model_config = dict(checkpoint["model_config"])
    if int(model_config.get("input_dim", -1)) != len(expected_schema):
        raise ValueError("Checkpoint model input dimension is incompatible with the feature schema.")
    mapping = checkpoint["class_to_index"]
    if sorted(int(value) for value in mapping.values()) != list(range(len(mapping))):
        raise ValueError("Checkpoint class_to_index values must be contiguous and zero-based.")
    if int(model_config.get("output_dim", -1)) != len(mapping):
        raise ValueError("Checkpoint output dimension does not match class_to_index.")
    model = SimpleMalwareClassifier(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def extract_trained_embeddings(
    model,
    records: Sequence[Mapping[str, Any]],
    *,
    preprocessor: FeaturePreprocessor | None = None,
) -> List[Dict[str, Any]]:
    """Extract Phase 2-compatible embeddings while preserving sample metadata."""
    torch, _ = _require_torch()
    transformed = preprocessor.transform(records) if preprocessor is not None else [dict(record) for record in records]
    model.eval()
    output = []
    with torch.no_grad():
        for record in transformed:
            features = torch.tensor([record["features"]], dtype=torch.float32)
            embedding = model.get_embedding(features).detach().cpu().reshape(-1).tolist()
            output.append({
                "apk_hash": str(record["apk_hash"]),
                "family": str(record["family"]),
                "label": str(record["label"]),
                "embedding": [float(value) for value in embedding],
            })
    return output


def train_model(
    model: SimpleMalwareClassifier,
    features: Sequence[Sequence[float]] | None = None,
    labels: Sequence[int] | None = None,
    *,
    train_records: Sequence[Mapping[str, Any]] | None = None,
    val_records: Sequence[Mapping[str, Any]] | None = None,
    class_to_index: Mapping[str, int] | None = None,
    schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA,
    preprocessor: FeaturePreprocessor | None = None,
    config: TrainingConfig | None = None,
    checkpoint_path: str | Path | None = None,
    run_metadata: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Train the classifier and optionally save a complete reproducibility checkpoint."""
    torch, _ = _require_torch()
    config = config or TrainingConfig()
    config.validate()
    set_seed(config.seed)
    model.embedding_passthrough = False

    if train_records is None:
        if features is None or labels is None:
            raise ValueError("train_records or both features and labels must be provided.")
        train_records = [
            {"apk_hash": f"sample_{index}", "features": list(vector), "label": str(label), "family": str(label), "split": "train"}
            for index, (vector, label) in enumerate(zip(features, labels))
        ]
    train_records = [dict(record) for record in train_records]
    val_records = [dict(record) for record in (val_records or [])]
    if class_to_index is None:
        class_to_index = build_class_mapping(train_records)
    class_to_index = dict(class_to_index)
    if int(model.output_dim) != len(class_to_index):
        raise ValueError("Model output_dim must equal the number of training classes.")
    preprocessor = preprocessor or FeaturePreprocessor(method=config.normalization, input_dim=len(schema))
    train_processed = preprocessor.fit_transform(train_records, schema=schema)
    val_processed = preprocessor.transform(val_records) if val_records else []
    train_loader = _build_loader(train_processed, class_to_index, config.batch_size, shuffle=True, num_workers=config.num_workers, schema=schema)
    val_loader = _build_loader(val_processed, class_to_index, config.batch_size, shuffle=False, num_workers=config.num_workers, unknown_policy="exclude", schema=schema) if val_processed and any(str(item.get("label")) in class_to_index for item in val_processed) else None

    criterion_kwargs: Dict[str, Any] = {}
    if config.class_weighting == "balanced":
        criterion_kwargs["weight"] = _class_weights(train_processed, class_to_index, torch)
    criterion = torch.nn.CrossEntropyLoss(**criterion_kwargs)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history: List[Dict[str, Any]] = []
    best_metric = float("-inf")
    best_state = None

    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_epoch(model, train_loader, criterion, optimizer=optimizer)
        val_metrics = _run_epoch(model, val_loader, criterion) if val_loader is not None else {"loss": 0.0, "accuracy": 0.0, "count": 0}
        epoch_result = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(epoch_result)
        metric = val_metrics["accuracy"] if val_loader is not None else train_metrics["accuracy"]
        if metric > best_metric:
            best_metric = metric
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    result = {
        "model": model,
        "class_to_index": class_to_index,
        "preprocessor": preprocessor,
        "history": history,
        "best_metric": best_metric,
        "config": config,
    }
    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            model,
            class_to_index=class_to_index,
            schema=schema,
            preprocessor=preprocessor,
            training_config=config,
            history=history,
            best_metric=best_metric,
            run_metadata=run_metadata,
        )
    return result


__all__ = [
    "CHECKPOINT_VERSION",
    "TrainingConfig",
    "evaluate_records",
    "extract_trained_embeddings",
    "load_training_checkpoint",
    "save_checkpoint",
    "set_seed",
    "train_epoch",
    "train_model",
]
