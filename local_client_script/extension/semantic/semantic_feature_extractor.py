"""LLM semantic feature extraction and parsing."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from .semantic_schema import SEMANTIC_CONCEPTS, default_semantic_features


class SemanticFeatureExtractor:
    """Extract semantic concepts from raw LLM summaries or JSON outputs."""

    def __init__(self, concept_names: Optional[list[str]] = None):
        self.concept_names = concept_names or SEMANTIC_CONCEPTS

    def parse_json_text(self, raw: str) -> Dict[str, float]:
        """Parse a structured JSON summary into numeric concept scores."""
        if not raw or not isinstance(raw, str):
            return {}
        text = raw.strip()
        if not text:
            return {}

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                return {}
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}

        if isinstance(parsed, dict):
            out = default_semantic_features()
            for key in self.concept_names:
                value = parsed.get(key)
                if isinstance(value, (int, float)):
                    out[key] = float(value)
                elif isinstance(value, str):
                    try:
                        out[key] = float(value)
                    except ValueError:
                        pass
            return {k: v for k, v in out.items() if v is not None and v != 0.0}
        return {}

    def extract_from_summary(self, summary: str) -> Dict[str, float]:
        """Extract structured semantic features from natural-language summaries."""
        if not summary:
            return {}
        return self.parse_json_text(summary)

    def default_features(self) -> Dict[str, float]:
        return default_semantic_features()
