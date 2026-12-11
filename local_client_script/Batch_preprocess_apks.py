"""Static-only APK preprocessing using APKTool and JADX."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree

from local_client_script.extension.feature_adapter import DEFAULT_FEATURE_SCHEMA, _extract_code_metadata
from local_client_script.extension.features.static_features import (
    build_static_feature_vector,
    extract_string_features,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "data" / "APKs"
PREPROC_ROOT = BASE_DIR / "data" / "preproc"
APKTOOL_PATH = "apktool"
JADX_PATH = "jadx"
APKTOOL_TIMEOUT = 600
JADX_TIMEOUT = 1800
MIN_APK_SIZE = 0
ANDROID_NS = "{http://schemas.android.com/apk/res/android}"

_ASCII_STRINGS = re.compile(rb"[\x20-\x7e]{4,}")
_UTF16_STRINGS = re.compile(rb"(?:[\x20-\x7e]\x00){4,}")
_URL = re.compile(r"(?:https?|wss?|ftp)://[^\s\"'<>]+|www\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s\"'<>]*", re.IGNORECASE)
_URL_TRAILING = ".,;:!?)]}"
_API_PATTERNS = {
    "SmsManager": r"\bSmsManager\b",
    "sendTextMessage": r"\bsendTextMessage\s*\(",
    "TelephonyManager": r"\bTelephonyManager\b",
    "PhoneStateListener": r"\bPhoneStateListener\b",
    "HttpURLConnection": r"\bHttpURLConnection\b",
    "URLConnection": r"\bURLConnection\b",
    "OkHttp": r"\bOkHttp(?:Client)?\b",
    "Socket": r"\bSocket\b",
    "FileInputStream": r"\bFileInputStream\b",
    "FileOutputStream": r"\bFileOutputStream\b",
    "Runtime.exec": r"\bRuntime\.getRuntime\(\)\.exec\s*\(",
    "ProcessBuilder": r"\bProcessBuilder\b",
    "reflection": r"\b(?:Class\.forName|getDeclaredMethod|getMethod|java\.lang\.reflect)\b",
    "dynamic_loading": r"\b(?:DexClassLoader|PathClassLoader|System\.loadLibrary|System\.load)\b",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_cmd(
    cmd: Sequence[str],
    timeout: int,
    cwd: Path | None = None,
) -> tuple[bool, str]:
    """Run a decompiler without a shell and return its status and captured log."""
    try:
        result = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return False, f"[TIMEOUT after {timeout}s]\n{output}"
    except OSError as exc:
        return False, f"[EXECUTION ERROR] {exc}"
    return result.returncode == 0, result.stdout


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _validate_zip(path: Path) -> str | None:
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            return f"corrupt ZIP member: {bad_member}"
        if "AndroidManifest.xml" not in archive.namelist():
            return "AndroidManifest.xml is missing from the APK archive"
    return None


def _parse_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"decoded AndroidManifest.xml was not produced: {path}")
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"decoded AndroidManifest.xml is unreadable: {exc}") from exc
    if root.tag != "manifest":
        raise ValueError(f"unexpected manifest root element: {root.tag!r}")

    package_name = root.attrib.get("package", "")
    permissions = sorted(
        {
            item.attrib[f"{ANDROID_NS}name"]
            for item in root
            if item.tag.startswith("uses-permission")
            and item.attrib.get(f"{ANDROID_NS}name")
        }
    )
    components: dict[str, list[str]] = {
        "activities": [],
        "services": [],
        "receivers": [],
    }
    exported_components = 0
    has_launcher_activity = False
    has_boot_receiver = False
    has_sms_receiver = False
    application = root.find("application")
    if application is not None:
        component_tags = {
            "activities": ("activity", "activity-alias"),
            "services": ("service",),
            "receivers": ("receiver",),
        }
        for key, tags in component_tags.items():
            for tag in tags:
                for component in application.findall(tag):
                    name = component.attrib.get(f"{ANDROID_NS}name")
                    if name:
                        components[key].append(name)
                    if component.attrib.get(f"{ANDROID_NS}exported", "").lower() == "true":
                        exported_components += 1
                    actions = {
                        action.attrib.get(f"{ANDROID_NS}name")
                        for intent_filter in component.findall("intent-filter")
                        for action in intent_filter.findall("action")
                    }
                    categories = {
                        category.attrib.get(f"{ANDROID_NS}name")
                        for intent_filter in component.findall("intent-filter")
                        for category in intent_filter.findall("category")
                    }
                    if key == "activities":
                        has_launcher_activity |= (
                            "android.intent.action.MAIN" in actions
                            and "android.intent.category.LAUNCHER" in categories
                        )
                    if key == "receivers":
                        has_boot_receiver |= "android.intent.action.BOOT_COMPLETED" in actions
                        has_sms_receiver |= "android.provider.Telephony.SMS_RECEIVED" in actions

    sdk = root.find("uses-sdk")
    return {
        "package_name": package_name,
        "min_sdk": sdk.attrib.get(f"{ANDROID_NS}minSdkVersion", 0) if sdk is not None else 0,
        "target_sdk": sdk.attrib.get(f"{ANDROID_NS}targetSdkVersion", 0) if sdk is not None else 0,
        "permissions": permissions,
        "components": components,
        "exported_components": exported_components,
        "has_launcher_activity": has_launcher_activity,
        "has_boot_receiver": has_boot_receiver,
        "has_sms_receiver": has_sms_receiver,
    }


def _strings_from_bytes(data: bytes) -> list[str]:
    values = [match.decode("ascii", errors="ignore") for match in _ASCII_STRINGS.findall(data)]
    values.extend(
        match.decode("utf-16le", errors="ignore")
        for match in _UTF16_STRINGS.findall(data)
    )
    return values


def _extract_embedded_strings(apk_path: Path, apktool_out: Path, java_src: Path) -> list[str]:
    values: set[str] = set()
    with zipfile.ZipFile(apk_path) as archive:
        for info in archive.infolist():
            if not info.is_dir():
                values.update(_strings_from_bytes(archive.read(info)))

    for root in (apktool_out / "res", java_src):
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".xml", ".java", ".kt"}:
                values.update(_strings_from_bytes(path.read_bytes()))

    return sorted(value.strip() for value in values if value.strip())


def _code_api_calls(java_src: Path) -> tuple[dict[str, int], dict[str, Any]]:
    source_files = sorted(java_src.rglob("*.java")) if java_src.is_dir() else []
    if not source_files:
        return {}, {"source_file_count": 0}
    text = "\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in source_files)
    matches = {
        name: len(re.findall(pattern, text, re.IGNORECASE))
        for name, pattern in _API_PATTERNS.items()
    }
    matches = {name: count for name, count in matches.items() if count}
    metadata = _extract_code_metadata(java_src.parent)
    metadata["source_file_count"] = len(source_files)
    metadata["api_call_matches"] = matches
    return matches, metadata


def _numeric_static_features(static_features: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(static_features)
    for definition in DEFAULT_FEATURE_SCHEMA.definitions:
        if definition.name not in static_features:
            if definition.source == "semantic":
                continue
            raise ValueError(f"Static feature '{definition.name}' is missing.")
        value = static_features[definition.name]
        if isinstance(value, bool):
            numeric = float(int(value))
        elif isinstance(value, (int, float)):
            numeric = float(value)
        else:
            raise ValueError(f"Static feature '{definition.name}' is not numeric: {value!r}")
        if not math.isfinite(numeric):
            raise ValueError(f"Static feature '{definition.name}' is NaN or infinite.")
        normalized[definition.name] = numeric
    return normalized


def _feature_vector(static_features: Mapping[str, Any]) -> list[float]:
    normalized = _numeric_static_features(static_features)
    return [
        float(normalized.get(definition.name, definition.default))
        for definition in DEFAULT_FEATURE_SCHEMA.definitions
    ]


def _feature_record(
    digest: str,
    sample_record: Mapping[str, Any] | None,
    manifest: Mapping[str, Any],
    strings: list[str],
    api_calls: Mapping[str, int],
    code_metadata: Mapping[str, Any],
    source_file_count: int,
) -> dict[str, Any]:
    source = dict(sample_record or {})
    permissions = list(manifest["permissions"])
    static_features = build_static_feature_vector(
        dict(manifest),
        strings,
        permissions,
        dict(code_metadata),
    )
    static_features = _numeric_static_features(static_features)
    urls = sorted(
        {
            match.group(0).rstrip(_URL_TRAILING)
            for value in strings
            for match in _URL.finditer(value)
        }
    )
    has_dex = bool(code_metadata.get("has_dex"))
    return {
        "record_version": "1.0",
        "apk_hash": digest,
        "sha256": digest,
        "sample_id": source.get("sample_id"),
        "label": source.get("label"),
        "family": source.get("family"),
        "dataset": source.get("dataset"),
        "split": source.get("split"),
        "source_record": source,
        "manifest": dict(manifest),
        "requested_permissions": permissions,
        "components": dict(manifest["components"]),
        "strings": strings,
        "urls": urls,
        "string_features": extract_string_features(strings),
        "code_signals": {
            **dict(code_metadata),
            "api_calls": dict(api_calls),
            "decompiled_source_files": source_file_count,
            "has_dex": has_dex,
        },
        "static_features": static_features,
        "features": _feature_vector(static_features),
        "feature_names": list(DEFAULT_FEATURE_SCHEMA.names),
        "schema_version": DEFAULT_FEATURE_SCHEMA.version,
        "semantic_status": "missing",
        "extraction_coverage": {
            "zip_integrity": True,
            "sha256": True,
            "apktool": True,
            "jadx": True,
            "manifest": True,
            "permissions": True,
            "components": True,
            "strings": True,
            "urls": True,
            "code_signals": bool(source_file_count) or not has_dex,
        },
    }


def _append_error(status: dict[str, Any], stage: str, message: str) -> None:
    status["errors"].append({"stage": stage, "message": message})
    status["stage_results"][stage] = {"ok": False, "error": message}


def _persist_early_failure(
    status: dict[str, Any],
    output_root: Path,
    apk: Path,
    sample_record: Mapping[str, Any] | None,
    started: float,
) -> None:
    sample_id = str(sample_record.get("sample_id", "") if sample_record else "")
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._-")[:48]
    path_key = hashlib.sha256(str(apk).encode("utf-8")).hexdigest()[:12]
    error_dir = output_root / "_errors"
    status["output_dir"] = str(error_dir)
    status["duration_seconds"] = round(time.monotonic() - started, 3)
    status["status_path"] = str(error_dir / f"{safe_id or 'input'}-{path_key}.json")
    _write_json(Path(status["status_path"]), status)


def _update_source_record(feature_path: Path, sample_record: Mapping[str, Any] | None) -> None:
    if not feature_path.is_file() or sample_record is None:
        return
    payload = json.loads(feature_path.read_text(encoding="utf-8"))
    payload.update(
        {
            "sample_id": sample_record.get("sample_id"),
            "label": sample_record.get("label"),
            "family": sample_record.get("family"),
            "dataset": sample_record.get("dataset"),
            "split": sample_record.get("split"),
            "source_record": dict(sample_record),
        }
    )
    _write_json(feature_path, payload)


def preprocess_apk(
    apk_path: str | Path,
    *,
    preproc_root: str | Path | None = None,
    apktool_path: str | None = None,
    jadx_path: str | None = None,
    apktool_timeout: int = APKTOOL_TIMEOUT,
    jadx_timeout: int = JADX_TIMEOUT,
    sample_record: Mapping[str, Any] | None = None,
    expected_sha256: str | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Validate, decode, decompile, and extract one APK without executing it."""
    apk = Path(apk_path).resolve()
    output_root = Path(preproc_root or PREPROC_ROOT).resolve()
    apktool_executable = apktool_path or APKTOOL_PATH
    jadx_executable = jadx_path or JADX_PATH
    start = time.monotonic()
    status: dict[str, Any] = {
        "apk_path": str(apk),
        "sample_id": sample_record.get("sample_id") if sample_record else None,
        "sha256": None,
        "status": "failed",
        "errors": [],
        "warnings": [],
        "stage_results": {},
        "stage_durations_seconds": {},
        "static_only": True,
        "tools": {
            "apktool": apktool_executable,
            "jadx": jadx_executable,
            "apktool_timeout_seconds": apktool_timeout,
            "jadx_timeout_seconds": jadx_timeout,
        },
    }

    if apktool_timeout <= 0 or jadx_timeout <= 0:
        _append_error(status, "configuration", "Tool timeouts must be positive.")
        _persist_early_failure(status, output_root, apk, sample_record, start)
        return status
    if not apk.is_file():
        _append_error(status, "input", f"APK file does not exist: {apk}")
        _persist_early_failure(status, output_root, apk, sample_record, start)
        return status

    try:
        digest = sha256_file(apk)
        status["sha256"] = digest
        output_dir = output_root / digest
        output_dir.mkdir(parents=True, exist_ok=True)
        status_path = output_dir / "status.json"
        feature_path = output_dir / "feature_record.json"
        status["output_dir"] = str(output_dir)
        status["status_path"] = str(status_path)

        validation_started = time.monotonic()
        try:
            validation_error = _validate_zip(apk)
        except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
            validation_error = f"corrupt or unreadable APK: {exc}"
        status["stage_durations_seconds"]["zip_validation"] = round(
            time.monotonic() - validation_started, 3
        )
        status["sha256"] = digest
        if validation_error:
            _append_error(status, "zip_validation", validation_error)
            status["stage_results"]["zip_validation"]["sha256"] = digest
            status["duration_seconds"] = round(time.monotonic() - start, 3)
            _write_json(status_path, status)
            return status
        if expected_sha256 and digest.lower() != str(expected_sha256).lower():
            _append_error(
                status,
                "sha256",
                f"SHA-256 mismatch: expected {expected_sha256}, computed {digest}.",
            )
            status["duration_seconds"] = round(time.monotonic() - start, 3)
            _write_json(status_path, status)
            return status
        status["stage_results"]["zip_validation"] = {"ok": True, "sha256": digest}

        if apk.stat().st_size < MIN_APK_SIZE:
            _append_error(status, "input", f"APK is smaller than the configured minimum ({MIN_APK_SIZE} bytes).")
            status["duration_seconds"] = round(time.monotonic() - start, 3)
            _write_json(status_path, status)
            return status

        if resume and status_path.is_file() and feature_path.is_file():
            try:
                previous = json.loads(status_path.read_text(encoding="utf-8"))
                cached_record = json.loads(feature_path.read_text(encoding="utf-8"))
                if isinstance(previous, dict) and isinstance(cached_record, dict):
                    previous_tools = previous.get("tools")
                    tools_match = (
                        isinstance(previous_tools, dict)
                        and previous_tools.get("apktool") == apktool_executable
                        and previous_tools.get("jadx") == jadx_executable
                    )
                    cache_valid = (
                        previous.get("status") == "success"
                        and previous.get("sha256") == digest
                        and tools_match
                        and cached_record.get("sha256") == digest
                        and isinstance(cached_record.get("features"), list)
                        and isinstance(cached_record.get("extraction_coverage"), dict)
                    )
                else:
                    cache_valid = False
                    status["warnings"].append(
                        "Existing resume metadata had an unexpected structure; the APK will be processed again."
                    )
            except (OSError, json.JSONDecodeError):
                cache_valid = False
                status["warnings"].append(
                    "Existing resume metadata was unreadable; the APK will be processed again."
                )
            if cache_valid:
                _update_source_record(feature_path, sample_record)
                previous["resumed"] = True
                previous["sample_id"] = status["sample_id"]
                previous["duration_seconds"] = round(time.monotonic() - start, 3)
                return previous

        for generated_dir in (output_dir / "apktool_out", output_dir / "java_src"):
            if generated_dir.is_dir():
                shutil.rmtree(generated_dir)
        raw_apk = output_dir / "raw.apk"
        if not raw_apk.exists() or sha256_file(raw_apk) != digest:
            shutil.copy2(apk, raw_apk)

        apktool_out = output_dir / "apktool_out"
        java_src = output_dir / "java_src"
        apktool_out.mkdir(parents=True, exist_ok=True)
        java_src.mkdir(parents=True, exist_ok=True)

        apktool_started = time.monotonic()
        apktool_ok, apktool_log = run_cmd(
            [apktool_executable, "d", "-f", "-o", str(apktool_out), str(raw_apk)],
            apktool_timeout,
        )
        (output_dir / "apktool.log").write_text(apktool_log, encoding="utf-8")
        status["stage_durations_seconds"]["apktool"] = round(time.monotonic() - apktool_started, 3)
        status["stage_results"]["apktool"] = {"ok": apktool_ok}
        if not apktool_ok:
            _append_error(status, "apktool", apktool_log.strip() or "APKTool exited unsuccessfully.")

        jadx_started = time.monotonic()
        jadx_ok, jadx_log = run_cmd(
            [jadx_executable, "-d", str(java_src), str(raw_apk)],
            jadx_timeout,
        )
        (output_dir / "jadx.log").write_text(jadx_log, encoding="utf-8")
        status["stage_durations_seconds"]["jadx"] = round(time.monotonic() - jadx_started, 3)
        status["stage_results"]["jadx"] = {"ok": jadx_ok}
        if not jadx_ok:
            _append_error(status, "jadx", jadx_log.strip() or "JADX exited unsuccessfully.")

        manifest: dict[str, Any] | None = None
        if apktool_ok:
            manifest_started = time.monotonic()
            try:
                manifest = _parse_manifest(apktool_out / "AndroidManifest.xml")
                status["stage_results"]["manifest"] = {"ok": True}
            except ValueError as exc:
                _append_error(status, "manifest", str(exc))
            status["stage_durations_seconds"]["manifest"] = round(
                time.monotonic() - manifest_started, 3
            )

        dex_present = False
        with zipfile.ZipFile(raw_apk) as archive:
            dex_present = any(
                name == "classes.dex" or re.fullmatch(r"classes\d+\.dex", name)
                for name in archive.namelist()
            )
        status["stage_results"]["dex"] = {"present": dex_present}

        if jadx_ok:
            java_files = sorted(java_src.rglob("*.java"))
            if dex_present and not java_files:
                _append_error(
                    status,
                    "jadx_output",
                    "JADX succeeded but produced no Java sources for an APK containing DEX code.",
                )
            elif not dex_present:
                status["stage_results"]["jadx_output"] = {
                    "ok": True,
                    "note": "No DEX entries were present in this APK.",
                }
            else:
                status["stage_results"]["jadx_output"] = {
                    "ok": True,
                    "java_source_files": len(java_files),
                }

        if manifest is not None and jadx_ok and not any(
            error["stage"] in {"jadx_output"} for error in status["errors"]
        ):
            feature_started = time.monotonic()
            try:
                strings = _extract_embedded_strings(apk, apktool_out, java_src)
                strings_path = output_dir / "strings.txt"
                strings_path.write_text("\n".join(strings) + ("\n" if strings else ""), encoding="utf-8")
                api_calls, code_metadata = _code_api_calls(java_src)
                source_file_count = int(code_metadata.get("source_file_count", 0))
                code_metadata["has_dex"] = dex_present
                record = _feature_record(
                    digest,
                    sample_record,
                    manifest,
                    strings,
                    api_calls,
                    code_metadata,
                    source_file_count,
                )
                _write_json(feature_path, record)
                status["stage_results"]["feature_extraction"] = {
                    "ok": True,
                    "string_count": len(strings),
                    "url_count": len(record["urls"]),
                    "java_source_files": source_file_count,
                }
            except (OSError, ValueError, zipfile.BadZipFile) as exc:
                _append_error(status, "feature_extraction", str(exc))
            status["stage_durations_seconds"]["feature_extraction"] = round(
                time.monotonic() - feature_started, 3
            )
        elif manifest is None:
            status["stage_results"]["feature_extraction"] = {
                "ok": False,
                "error": "Skipped because manifest extraction failed.",
            }
        elif not jadx_ok:
            status["stage_results"]["feature_extraction"] = {
                "ok": False,
                "error": "Skipped because JADX failed.",
            }

        successful = (
            apktool_ok
            and jadx_ok
            and manifest is not None
            and feature_path.is_file()
            and not status["errors"]
        )
        status["status"] = "success" if successful else "failed"
        status["resumed"] = False
        status["duration_seconds"] = round(time.monotonic() - start, 3)
        _write_json(status_path, status)
        return status
    except (OSError, ValueError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        _append_error(status, "pipeline", str(exc))
        status["duration_seconds"] = round(time.monotonic() - start, 3)
        if status.get("output_dir"):
            status_path = Path(status["output_dir"]) / "status.json"
            status["status_path"] = str(status_path)
            _write_json(status_path, status)
        else:
            _persist_early_failure(status, output_root, apk, sample_record, start)
        return status


def process_single_apk(apk_path: Path) -> tuple[str, str]:
    """Backward-compatible wrapper for the original single-APK entry point."""
    result = preprocess_apk(apk_path)
    return str(apk_path), str(result["status"]).upper()


def find_all_apks(dataset_root: Path) -> list[Path]:
    return sorted(
        (path for path in dataset_root.rglob("*") if path.is_file() and path.suffix.lower() == ".apk"),
        key=lambda path: path.as_posix().lower(),
    )


def summarize_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    successes = [result for result in results if result.get("status") == "success"]
    coverage_keys = (
        "zip_integrity",
        "sha256",
        "apktool",
        "jadx",
        "manifest",
        "permissions",
        "components",
        "strings",
        "urls",
        "code_signals",
    )
    coverage: dict[str, int] = {key: 0 for key in coverage_keys}
    failures: dict[str, int] = {}
    for result in successes:
        path = Path(str(result["output_dir"])) / "feature_record.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        for key in coverage_keys:
            coverage[key] += int(bool(record["extraction_coverage"].get(key)))
    for result in results:
        for error in result.get("errors", []):
            stage = str(error.get("stage", "unknown"))
            failures[stage] = failures.get(stage, 0) + 1
    return {
        "total": len(results),
        "successful": len(successes),
        "failed": len(results) - len(successes),
        "resumed": sum(bool(result.get("resumed")) for result in results),
        "failure_stages": failures,
        "feature_coverage": {
            key: {"covered": count, "successful_apks": len(successes)}
            for key, count in coverage.items()
        },
        "results": list(results),
        "static_only": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static-only APKTool/JADX preprocessing.")
    parser.add_argument("apk_root", nargs="?", type=Path, default=DATASET_ROOT)
    parser.add_argument("preproc_root", nargs="?", type=Path, default=PREPROC_ROOT)
    parser.add_argument("--apktool", default=APKTOOL_PATH, help="APKTool executable path or command.")
    parser.add_argument("--jadx", default=JADX_PATH, help="JADX executable path or command.")
    parser.add_argument("--apktool-timeout", type=int, default=APKTOOL_TIMEOUT, metavar="SECONDS")
    parser.add_argument("--jadx-timeout", type=int, default=JADX_TIMEOUT, metavar="SECONDS")
    parser.add_argument("--limit", "--small-batch", dest="limit", type=int, help="Process at most N APKs.")
    parser.add_argument("--force", action="store_true", help="Re-run tools even when a completed result exists.")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit/--small-batch must be positive.")
    if not args.apk_root.is_dir():
        parser.error(f"APK root directory does not exist: {args.apk_root}")

    apk_paths = find_all_apks(args.apk_root)
    if args.limit is not None:
        apk_paths = apk_paths[: args.limit]
    results = [
        preprocess_apk(
            apk,
            preproc_root=args.preproc_root,
            apktool_path=args.apktool,
            jadx_path=args.jadx,
            apktool_timeout=args.apktool_timeout,
            jadx_timeout=args.jadx_timeout,
            resume=not args.force,
        )
        for apk in apk_paths
    ]
    summary = summarize_results(results)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
