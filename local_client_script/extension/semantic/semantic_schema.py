"""Semantic concept schema for the LLM-derived behavioral representation."""

from __future__ import annotations

from typing import Dict, List

SEMANTIC_CONCEPTS: List[str] = [
    "sms_behavior",
    "network_behavior",
    "persistence_behavior",
    "data_collection",
    "dynamic_code_loading",
    "command_execution",
    "reflection",
    "obfuscation",
    "credential_access",
    "location_access",
    "file_access",
    "background_execution",
    "anti_analysis",
]


def default_semantic_features() -> Dict[str, float]:
    return {concept: 0.0 for concept in SEMANTIC_CONCEPTS}
