"""Structured static feature extraction from manifest, strings, and code metadata."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence


PERMISSION_MAP = {
    "android.permission.INTERNET": "permission_internet",
    "android.permission.READ_SMS": "permission_read_sms",
    "android.permission.SEND_SMS": "permission_send_sms",
    "android.permission.RECEIVE_SMS": "permission_receive_sms",
    "android.permission.READ_CONTACTS": "permission_read_contacts",
    "android.permission.WRITE_EXTERNAL_STORAGE": "permission_write_external_storage",
    "android.permission.ACCESS_FINE_LOCATION": "permission_access_fine_location",
    "android.permission.RECORD_AUDIO": "permission_record_audio",
    "android.permission.CAMERA": "permission_camera",
    "android.permission.RECEIVE_BOOT_COMPLETED": "permission_receive_boot_completed",
    "android.permission.SYSTEM_ALERT_WINDOW": "permission_system_alert_window",
    "android.permission.READ_PHONE_STATE": "permission_read_phone_state",
}


def _coerce_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def extract_manifest_features(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Convert manifest metadata into a compact, ML-friendly feature dictionary."""
    permissions = _coerce_list(manifest.get("permissions", []))
    components = manifest.get("components", {}) if isinstance(manifest.get("components"), dict) else {}
    activities = _coerce_list(components.get("activities", []))
    services = _coerce_list(components.get("services", []))
    receivers = _coerce_list(components.get("receivers", []))
    providers = _coerce_list(components.get("providers", []))

    features: Dict[str, Any] = {
        "sdk_min": _to_int(manifest.get("min_sdk"), 0),
        "sdk_target": _to_int(manifest.get("target_sdk"), 0),
        "activities_count": len(activities),
        "services_count": len(services),
        "receivers_count": len(receivers),
        "providers_count": len(providers),
        "exported_components_count": _to_int(manifest.get("exported_components"), 0),
        "has_launcher_activity": bool(manifest.get("has_launcher_activity")),
        "has_boot_receiver": bool(manifest.get("has_boot_receiver")),
        "has_sms_receiver": bool(manifest.get("has_sms_receiver")),
        "has_device_admin": bool(manifest.get("has_device_admin")),
        "permissions_total": len(permissions),
    }

    for perm_name, feat_name in PERMISSION_MAP.items():
        features[feat_name] = 1 if perm_name in permissions else 0

    return features


def extract_permission_features(permissions: Sequence[str]) -> Dict[str, Any]:
    """Create permission indicators from a set/list of permission strings."""
    perm_list = [str(p).strip() for p in permissions if str(p).strip()]
    result: Dict[str, Any] = {"permissions_total": len(perm_list)}
    for perm_name, feat_name in PERMISSION_MAP.items():
        result[feat_name] = 1 if perm_name in perm_list else 0
    return result


def _count_ip_like_strings(values: Iterable[str]) -> int:
    pattern = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    count = 0
    for value in values:
        if pattern.search(str(value)):
            count += 1
    return count


def extract_string_features(strings: Sequence[str]) -> Dict[str, Any]:
    """Create compact string features from the extracted APK strings."""
    text_values = [str(s) for s in strings]
    url_re = re.compile(r"https?://|www\.[A-Za-z0-9\-]+\.[A-Za-z]{2,}", re.IGNORECASE)
    base64_like_re = re.compile(r"^[A-Za-z0-9+/]{20,}={0,2}$")
    suspicious_keywords = [
        "sms", "mms", "ransom", "encrypt", "decryption", "locker",
        "malware", "virus", "risk", "warning", "bank", "bitcoin",
        "device admin", "device_admin", "premium", "payment",
    ]
    ad_keywords = ["admob", "airpush", "startapp", "leadbolt", "mopub", "inmobi"]

    url_count = sum(1 for value in text_values if url_re.search(value))
    ip_count = _count_ip_like_strings(text_values)
    encoded_string_indicators = sum(1 for value in text_values if len(value) >= 20 and base64_like_re.match(value))
    suspicious_count = 0
    ad_count = 0

    lowered = [value.lower() for value in text_values]
    for value in lowered:
        if any(keyword in value for keyword in suspicious_keywords):
            suspicious_count += 1
        if any(keyword in value for keyword in ad_keywords):
            ad_count += 1

    result = {
        "total_strings": len(text_values),
        "unique_strings": len(set(text_values)),
        "url_count": url_count,
        "ip_count": ip_count,
        "suspicious_keyword_count": suspicious_count,
        "advertising_sdk_count": ad_count,
        "encoded_string_indicators": encoded_string_indicators,
        "base64_like_count": sum(1 for value in text_values if len(value) >= 20 and base64_like_re.match(value)),
        "has_long_base64": any(len(value) >= 20 and base64_like_re.match(value) for value in text_values),
    }
    result["string_url_count"] = result["url_count"]
    result["string_suspicious_keyword_count"] = result["suspicious_keyword_count"]
    result["string_encoded_string_indicators"] = result["encoded_string_indicators"]
    return result


def extract_code_features(code_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Extract lightweight code- and API-based features from decompiled metadata."""
    features: Dict[str, Any] = {
        "class_count": _to_int(code_metadata.get("class_count"), 0),
        "method_count": _to_int(code_metadata.get("method_count"), 0),
        "sensitive_api_count": _to_int(code_metadata.get("sensitive_api_count"), 0),
        "sms_api_count": _to_int(code_metadata.get("sms_api_count"), 0),
        "network_api_count": _to_int(code_metadata.get("network_api_count"), 0),
        "telephony_api_count": _to_int(code_metadata.get("telephony_api_count"), 0),
        "file_api_count": _to_int(code_metadata.get("file_api_count"), 0),
        "command_exec_count": _to_int(code_metadata.get("command_exec_count"), 0),
        "reflection_count": _to_int(code_metadata.get("reflection_count"), 0),
        "dynamic_loading_count": _to_int(code_metadata.get("dynamic_loading_count"), 0),
        "native_library_count": _to_int(code_metadata.get("native_library_count"), 0),
    }
    return features


def _hash_package_name(pkg: str) -> str:
    if not pkg:
        return "unknown"
    return hashlib.sha256(pkg.encode("utf-8")).hexdigest()[:16]


def build_static_feature_vector(manifest: Optional[Dict[str, Any]], strings: Sequence[str], permissions: Sequence[str], code_metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine the manifest, permission, strings, and code metadata into a structured feature vector."""
    features: Dict[str, Any] = {}

    if manifest is not None:
        features.update(extract_manifest_features(manifest))
        features["package_name_hash"] = _hash_package_name(str(manifest.get("package_name", "")))
    else:
        features["package_name_hash"] = "unknown"

    string_features = extract_string_features(strings)
    features.update(string_features)
    features.update(extract_permission_features(permissions))

    if code_metadata is not None:
        features.update(extract_code_features(code_metadata))
        features["api_class_count"] = _to_int(code_metadata.get("class_count"), 0)
        features["api_method_count"] = _to_int(code_metadata.get("method_count"), 0)

    # lightweight structural scores
    if code_metadata:
        class_count = max(1, _to_int(code_metadata.get("class_count"), 1))
        method_count = max(1, _to_int(code_metadata.get("method_count"), 1))
        features["class_name_entropy"] = min(1.0, float(class_count) / 50.0)
        features["method_name_entropy"] = min(1.0, float(method_count) / 200.0)
        features["obfuscation_score"] = min(1.0, float(code_metadata.get("obfuscation_score", 0.0)))
        features["dynamic_loading_score"] = min(1.0, float(code_metadata.get("dynamic_loading_score", 0.0)))
        features["reflection_score"] = min(1.0, float(code_metadata.get("reflection_score", 0.0)))
    else:
        features["class_name_entropy"] = 0.0
        features["method_name_entropy"] = 0.0
        features["obfuscation_score"] = 0.0
        features["dynamic_loading_score"] = 0.0
        features["reflection_score"] = 0.0

    return features
