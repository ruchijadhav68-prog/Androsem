"""Feature fusion for structured static and semantic representations."""

from __future__ import annotations

from typing import Any, Dict


class FeatureFusion:
    """Fuse static, semantic, and code-side features into a single vector."""

    def __init__(self):
        self.schema = set()

    def fuse(self, static: Dict[str, Any], semantic: Dict[str, Any], code: Dict[str, Any]) -> Dict[str, Any]:
        if not static and not semantic and not code:
            return {}

        fused: Dict[str, Any] = {}
        for group in (static, semantic, code):
            for key, value in (group or {}).items():
                if value is None:
                    continue
                fused[key] = value
        return fused
