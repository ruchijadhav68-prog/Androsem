"""Schema helpers for structured static feature extraction."""

from __future__ import annotations

from typing import Any, Dict, Iterable


FEATURE_SCHEMA: Dict[str, str] = {
    # manifest
    "sdk_min": "int",
    "sdk_target": "int",
    "activities_count": "int",
    "services_count": "int",
    "receivers_count": "int",
    "providers_count": "int",
    "exported_components_count": "int",
    "has_launcher_activity": "bool",
    "has_boot_receiver": "bool",
    "has_sms_receiver": "bool",
    "has_device_admin": "bool",
    "permission_internet": "bool",
    "permission_send_sms": "bool",
    "permission_read_sms": "bool",
    "permission_receive_boot_completed": "bool",
    "permission_read_contacts": "bool",
    "permission_write_external_storage": "bool",
    "permission_access_fine_location": "bool",
    "permission_record_audio": "bool",
    "permission_camera": "bool",
    "permissions_total": "int",
    # strings
    "total_strings": "int",
    "unique_strings": "int",
    "url_count": "int",
    "ip_count": "int",
    "suspicious_keyword_count": "int",
    "advertising_sdk_count": "int",
    "encoded_string_indicators": "int",
    "base64_like_count": "int",
    "has_long_base64": "bool",
    # code/api
    "class_count": "int",
    "method_count": "int",
    "sensitive_api_count": "int",
    "sms_api_count": "int",
    "network_api_count": "int",
    "telephony_api_count": "int",
    "file_api_count": "int",
    "command_exec_count": "int",
    "reflection_count": "int",
    "dynamic_loading_count": "int",
    "native_library_count": "int",
    # structural
    "class_name_entropy": "float",
    "method_name_entropy": "float",
    "obfuscation_score": "float",
    "dynamic_loading_score": "float",
    "reflection_score": "float",
    "package_name_hash": "str",
}


def normalize_feature_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        return list(value)
    return value


def schema_keys() -> Iterable[str]:
    return FEATURE_SCHEMA.keys()
