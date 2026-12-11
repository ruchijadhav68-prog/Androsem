"""Lightweight PyTorch model for closed-set classification with embedding output."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Sequence, Union

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - fallback for minimal CPU-only environments
    torch = None
    nn = None
    F = None


class SimpleMalwareClassifier(nn.Module if nn is not None else object):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        output_dim: int = 2,
        dropout: float = 0.2,
        embedding_passthrough: bool = True,
    ):
        self._torch_mode = torch is not None and nn is not None
        if self._torch_mode:
            super().__init__()
        self.embedding_passthrough = bool(embedding_passthrough)
        self.dropout = float(dropout)
        if self._torch_mode:
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            )
            self.classifier = nn.Linear(hidden_dim, output_dim)
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.output_dim = output_dim
        else:
            import numpy as np
            rng = np.random.default_rng(0)
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.output_dim = output_dim
            self.w1 = rng.normal(0.0, 0.1, size=(input_dim, hidden_dim)).astype(np.float32)
            self.b1 = np.zeros(hidden_dim, dtype=np.float32)
            self.w2 = rng.normal(0.0, 0.1, size=(hidden_dim, hidden_dim)).astype(np.float32)
            self.b2 = np.zeros(hidden_dim, dtype=np.float32)
            self.w_out = rng.normal(0.0, 0.1, size=(hidden_dim, output_dim)).astype(np.float32)
            self.b_out = np.zeros(output_dim, dtype=np.float32)

    def _as_tensor(self, x):
        if self._torch_mode:
            tensor = torch.as_tensor(x, dtype=torch.float32)
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            return tensor
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def _forward_numpy(self, x):
        arr = self._as_tensor(x)
        h1 = np.maximum(arr @ self.w1 + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.w2 + self.b2, 0.0)
        logits = h2 @ self.w_out + self.b_out
        return logits

    def __call__(self, x):
        return self.forward(x)

    def load_state_dict(self, state_dict, strict=True):
        if not self._torch_mode:
            raise RuntimeError("Checkpoint loading requires PyTorch support.")
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        if hasattr(super(), "load_state_dict"):
            return super().load_state_dict(state_dict, strict=strict)
        for name, tensor in state_dict.items():
            if hasattr(self, name):
                setattr(self, name, tensor)
        return self

    def load_checkpoint(self, checkpoint_path: str | os.PathLike[str], strict: bool = True):
        if not checkpoint_path:
            raise ValueError("Checkpoint path is required.")
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        if not self._torch_mode:
            raise RuntimeError("Checkpoint loading requires PyTorch support.")
        state_dict = torch.load(path, map_location="cpu")
        self.load_state_dict(state_dict, strict=strict)
        self.eval()
        return self

    def forward(self, x):
        if self._torch_mode:
            features = self._as_tensor(x)
            embedding = self.network(features)
            logits = self.classifier(embedding)
            return logits
        return self._forward_numpy(x)

    def get_embedding(self, x):
        arr = self._as_tensor(x)
        if self.embedding_passthrough:
            if arr.ndim == 2 and arr.shape[1] == self.input_dim:
                return arr
            if arr.ndim == 1 and arr.shape[0] == self.input_dim:
                return arr.unsqueeze(0) if hasattr(arr, 'unsqueeze') else arr.reshape(1, -1)
        if self._torch_mode:
            features = self._as_tensor(x)
            return self.network(features)
        h1 = np.maximum(arr @ self.w1 + self.b1, 0.0)
        return np.maximum(h1 @ self.w2 + self.b2, 0.0)

    @staticmethod
    def predict_proba(model, x):
        logits = model(x)
        if torch is not None and hasattr(logits, 'shape') and hasattr(torch, 'softmax'):
            return torch.softmax(logits, dim=1)
        exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exps / np.sum(exps, axis=1, keepdims=True)


def compute_loss(logits, targets, criterion=None):
    if torch is not None and nn is not None:
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        return criterion(logits, targets)
    if isinstance(logits, np.ndarray):
        return float(np.mean((logits - targets) ** 2))
    return 0.0
