"""Build deterministic extension records from preprocessed APK artifacts."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .features.feature_schema import FEATURE_SCHEMA
from .features.static_features import PERMISSION_MAP, build_static_feature_vector
from .fusion.feature_fusion import FeatureFusion
from .semantic.semantic_feature_extractor import SemanticFeatureExtractor
from .semantic.semantic_schema import SEMANTIC_CONCEPTS, default_semantic_features

SCHEMA_VERSION = "1.0"
_ALLOWED_SPLITS = {"train", "val", "test"}
_ANDROID_NS = "{http://schemas.android.com/apk/res/android}"


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    feature_type: str
    index: int
    default: float
    source: str
    version: str = SCHEMA_VERSION


class FeatureSchema:
    """Serializable, ordered numeric feature schema used by the adapter."""

    def __init__(self, definitions: Sequence[FeatureDefinition], version: str = SCHEMA_VERSION):
        self.version = version
        self.definitions = tuple(definitions)
        self._validate_definitions()

    def _validate_definitions(self) -> None:
        names = [item.name for item in self.definitions]
        indexes = [item.index for item in self.definitions]
        if len(names) != len(set(names)):
            raise ValueError("Feature schema contains duplicate feature names.")
        if indexes != list(range(len(indexes))):
            raise ValueError("Feature schema indexes must be contiguous and zero-based.")
        if any(item.source not in {"static", "semantic"} for item in self.definitions):
            raise ValueError("Feature schema sources must be 'static' or 'semantic'.")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.definitions)

    def __len__(self) -> int:
        return len(self.definitions)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.version,
            "features": [asdict(item) for item in self.definitions],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FeatureSchema":
        if not isinstance(payload, Mapping) or not isinstance(payload.get("features"), list):
            raise ValueError("Feature schema JSON must contain a 'features' list.")
        definitions = [FeatureDefinition(**item) for item in payload["features"]]
        return cls(definitions, version=str(payload.get("schema_version", SCHEMA_VERSION)))

    @classmethod
    def from_json(cls, text: str) -> "FeatureSchema":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("Feature schema is not valid JSON.") from exc
        return cls.from_dict(payload)


def _build_default_schema() -> FeatureSchema:
    definitions: List[FeatureDefinition] = []
    index = 0
    for name, feature_type in FEATURE_SCHEMA.items():
        if name == "package_name_hash":
            continue
        definitions.append(
            FeatureDefinition(
                name=name,
                feature_type="float",
                index=index,
                default=0.0,
                source="static",
            )
        )
        index += 1
    for name in PERMISSION_MAP.values():
        if name in {item.name for item in definitions}:
            continue
        definitions.append(
            FeatureDefinition(
                name=name,
                feature_type="float",
                index=index,
                default=0.0,
                source="static",
            )
        )
        index += 1
    for name in SEMANTIC_CONCEPTS:
        definitions.append(
            FeatureDefinition(
                name=name,
                feature_type="float",
                index=index,
                default=0.0,
                source="semantic",
            )
        )
        index += 1
    return FeatureSchema(definitions)


DEFAULT_FEATURE_SCHEMA = _build_default_schema()


def _sample_value(sample: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = sample.get(key)
        if value is not None and value != "":
            return value
    return None


def _read_json(path: Path) -> Dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_strings(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]


def _manifest_from_xml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return {}

    manifest: Dict[str, Any] = {
        "package_name": root.attrib.get("package", ""),
        "permissions": [],
        "components": {"activities": [], "services": [], "receivers": [], "providers": []},
        "exported_components": 0,
        "has_launcher_activity": False,
        "has_boot_receiver": False,
        "has_sms_receiver": False,
        "has_device_admin": False,
    }
    sdk = root.find("uses-sdk")
    if sdk is not None:
        manifest["min_sdk"] = sdk.attrib.get(f"{_ANDROID_NS}minSdkVersion", 0)
        manifest["target_sdk"] = sdk.attrib.get(f"{_ANDROID_NS}targetSdkVersion", 0)
    manifest["permissions"] = sorted(
        {
            name
            for item in root.findall("uses-permission")
            for name in [item.attrib.get(f"{_ANDROID_NS}name")]
            if name
        }
    )

    application = root.find("application")
    if application is None:
        return manifest
    component_tags = {
        "activities": "activity",
        "services": "service",
        "receivers": "receiver",
        "providers": "provider",
    }
    for tag, xml_tag in component_tags.items():
        for component in application.findall(xml_tag):
            name = component.attrib.get(f"{_ANDROID_NS}name")
            if name:
                manifest["components"][tag].append(name)
            if component.attrib.get(f"{_ANDROID_NS}exported", "").lower() == "true":
                manifest["exported_components"] += 1
            actions = {
                action.attrib.get(f"{_ANDROID_NS}name")
                for intent_filter in component.findall("intent-filter")
                for action in intent_filter.findall("action")
            }
            if tag == "activities" and {
                "android.intent.action.MAIN",
                "android.intent.category.LAUNCHER",
            }.issubset(actions):
                manifest["has_launcher_activity"] = True
            if tag == "receivers":
                manifest["has_boot_receiver"] |= "android.intent.action.BOOT_COMPLETED" in actions
                manifest["has_sms_receiver"] |= "android.provider.Telephony.SMS_RECEIVED" in actions
    return manifest


def _manifest_from_artifacts(sample_dir: Path) -> Dict[str, Any]:
    if not sample_dir.is_dir():
        raise ValueError(f"Preprocessed sample directory does not exist: {sample_dir}")
    for name in ("metadata.json", "meta.json"):
        payload = _read_json(sample_dir / name)
        if payload and (payload.get("permissions") is not None or payload.get("components") is not None):
            signals = payload.get("manifest_signals", {})
            if isinstance(signals, Mapping):
                payload = dict(payload)
                payload.update(
                    {
                        "has_launcher_activity": signals.get("has_launcher_activity", payload.get("has_launcher_activity", False)),
                        "has_boot_receiver": signals.get("has_boot_receiver", payload.get("has_boot_receiver", False)),
                        "has_sms_receiver": signals.get("has_sms_receiver", payload.get("has_sms_receiver", False)),
                        "has_device_admin": signals.get("has_device_admin", payload.get("has_device_admin", False)),
                        "exported_components": (
                            signals.get("exported_services_count", 0)
                            + signals.get("exported_receivers_count", 0)
                        ),
                    }
                )
            return payload
    for path in (
        sample_dir / "apktool_out" / "AndroidManifest.xml",
        sample_dir / "AndroidManifest.xml",
    ):
        manifest = _manifest_from_xml(path)
        if manifest:
            return manifest
    return {}


def _java_files(sample_dir: Path) -> Iterable[Path]:
    for root_name in ("java_src", "sources"):
        root = sample_dir / root_name
        if root.exists():
            yield from sorted(root.rglob("*.java"))


def _extract_code_metadata(sample_dir: Path) -> Dict[str, Any]:
    text_parts = []
    class_count = 0
    method_count = 0
    for java_path in _java_files(sample_dir):
        text = java_path.read_text(encoding="utf-8", errors="ignore")
        text_parts.append(text)
        class_count += len(re.findall(r"\b(?:class|interface|enum)\s+[A-Za-z_$][\w$]*", text))
        method_count += len(re.findall(r"\b[A-Za-z_$][\w$<>\[\], ?]*\s+[A-Za-z_$][\w$]*\s*\([^;{}]*\)\s*(?:throws [^{]+)?\{", text))
    text = "\n".join(text_parts)

    def count(pattern: str) -> int:
        return len(re.findall(pattern, text, re.IGNORECASE))

    sms_api_count = count(r"SmsManager|SEND_SMS|RECEIVE_SMS|sendTextMessage")
    network_api_count = count(r"HttpURLConnection|URLConnection|OkHttp|Socket|\.openConnection\(")
    telephony_api_count = count(r"TelephonyManager|PhoneStateListener|SubscriptionManager")
    file_api_count = count(r"FileInputStream|FileOutputStream|RandomAccessFile|java\.io\.File")
    command_exec_count = count(r"Runtime\.getRuntime\(\)\.exec|ProcessBuilder")
    reflection_count = count(r"Class\.forName|getDeclaredMethod|getMethod|java\.lang\.reflect")
    dynamic_loading_count = count(r"DexClassLoader|PathClassLoader|System\.loadLibrary|System\.load\(")
    native_library_count = count(r"\.so\b|System\.loadLibrary|native\s+[A-Za-z_$]")
    sensitive_api_count = sms_api_count + network_api_count + telephony_api_count + file_api_count + command_exec_count

    short_names = re.findall(r"\b(?:class|interface|enum)\s+([A-Za-z_$][\w$]*)", text)
    obfuscated_names = sum(1 for name in short_names if len(name) <= 2)
    obfuscation_score = obfuscated_names / len(short_names) if short_names else 0.0
    return {
        "class_count": class_count,
        "method_count": method_count,
        "sensitive_api_count": sensitive_api_count,
        "sms_api_count": sms_api_count,
        "network_api_count": network_api_count,
        "telephony_api_count": telephony_api_count,
        "file_api_count": file_api_count,
        "command_exec_count": command_exec_count,
        "reflection_count": reflection_count,
        "dynamic_loading_count": dynamic_loading_count,
        "native_library_count": native_library_count,
        "obfuscation_score": obfuscation_score,
        "dynamic_loading_score": min(1.0, dynamic_loading_count / 10.0),
        "reflection_score": min(1.0, reflection_count / 10.0),
    }


def _semantic_input_from_sample(sample_dir: Path, semantic_input: Any) -> Any:
    if semantic_input is not None:
        return semantic_input
    for name in ("semantic_features.json", "semantic.json", "semantic_output.json", "semantic_summary.json"):
        path = sample_dir / name
        if path.exists():
            return path
    return None


def _parse_semantic_input(value: Any) -> tuple[Dict[str, float], str]:
    if value is None:
        return default_semantic_features(), "missing"
    if isinstance(value, Path) or isinstance(value, str) and Path(value).exists():
        try:
            raw = Path(value).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return default_semantic_features(), "malformed"
    elif isinstance(value, Mapping):
        raw = json.dumps(dict(value))
    else:
        raw = str(value)

    extractor = SemanticFeatureExtractor()
    parsed = extractor.parse_json_text(raw)
    if parsed:
        result = default_semantic_features()
        result.update(parsed)
        return result, "parsed"
    try:
        json.loads(raw)
    except json.JSONDecodeError:
        return default_semantic_features(), "malformed"
    return default_semantic_features(), "empty"


def _numeric_vector(fused: Mapping[str, Any], schema: FeatureSchema) -> List[float]:
    vector = []
    for definition in schema.definitions:
        value = fused.get(definition.name, definition.default)
        if isinstance(value, bool):
            value = int(value)
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{definition.name}' is not numeric: {value!r}") from exc
        vector.append(numeric)
    return vector


def validate_feature_record(record: Mapping[str, Any], schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA) -> None:
    """Validate one extension record and raise ValueError with the violated contract."""
    for field in ("apk_hash", "label", "family"):
        if not str(record.get(field, "")).strip():
            raise ValueError(f"Feature record requires a non-empty '{field}'.")
    if record.get("split") not in _ALLOWED_SPLITS:
        raise ValueError("Feature record 'split' must be one of: train, val, test.")
    features = record.get("features")
    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError("Feature record requires a non-empty numeric 'features' vector.")
    if len(features) != len(schema):
        raise ValueError(f"Feature vector has dimension {len(features)}; expected {len(schema)} from schema version {schema.version}.")
    for index, value in enumerate(features):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Feature at index {index} is not numeric: {value!r}")
        if not math.isfinite(float(value)):
            raise ValueError(f"Feature at index {index} is NaN or infinite.")


def validate_feature_records(records: Sequence[Mapping[str, Any]], schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA) -> None:
    if not records:
        raise ValueError("At least one feature record is required.")
    for record in records:
        validate_feature_record(record, schema)


def adapt_preprocessed_sample(
    sample_dir: str | Path,
    sample_record: Mapping[str, Any],
    *,
    split: str | None = None,
    semantic_input: Any = None,
    schema: FeatureSchema = DEFAULT_FEATURE_SCHEMA,
) -> Dict[str, Any]:
    """Convert one preprocessed sample directory into a deterministic extension record."""
    sample_path = Path(sample_dir)
    apk_hash = _sample_value(sample_record, "apk_hash", "hash", "sample_id")
    label = _sample_value(sample_record, "label", "category")
    family = _sample_value(sample_record, "family", "label_family", "label")
    sample_split = split or _sample_value(sample_record, "split")
    metadata = _manifest_from_artifacts(sample_path)
    strings = _read_strings(sample_path / "strings.txt")
    permissions = metadata.get("permissions", [])
    code_metadata = _extract_code_metadata(sample_path)
    static_features = build_static_feature_vector(metadata, strings, permissions, code_metadata)
    semantic_features, semantic_status = _parse_semantic_input(_semantic_input_from_sample(sample_path, semantic_input))
    fused = FeatureFusion().fuse(static_features, semantic_features, {})
    vector = _numeric_vector(fused, schema)
    record = {
        "apk_hash": str(apk_hash or ""),
        "features": vector,
        "label": str(label or ""),
        "family": str(family or ""),
        "split": sample_split,
        "schema_version": schema.version,
        "semantic_features_available": semantic_status == "parsed",
        "semantic_status": semantic_status,
    }
    validate_feature_record(record, schema)
    return record


__all__ = [
    "DEFAULT_FEATURE_SCHEMA",
    "FeatureDefinition",
    "FeatureSchema",
    "SCHEMA_VERSION",
    "adapt_preprocessed_sample",
    "validate_feature_record",
    "validate_feature_records",
]
