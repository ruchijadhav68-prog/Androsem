"""Manifest-driven, static-only integration for real Android APK datasets.

This module never opens an APK for execution.  It treats APKs as ZIP containers,
checks their integrity, and delegates decompilation to the existing controlled
``Batch_preprocess_apks`` implementation only after explicit tool checks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from local_client_script.extension.research.dataset_contract import family_isolated_split

DATASET_SOURCES = {
    "CIC-AndMal2017": "Official CIC Android malware corpus; source labels required.",
    "Drebin": "Official Drebin corpus; access credentials are required.",
    "CIC-MalDroid2020": "Official CIC Android malware corpus; source labels required.",
    "AndroZoo": "Research corpus; personal API credentials and source metadata are required.",
}
SUPPORTED_DATASETS = set(DATASET_SOURCES)
REQUIRED_FIELDS = ("sample_id", "apk_path", "family", "label", "dataset")
VALID_LABELS = {"benign", "malware"}
CANONICAL_MANIFEST_FIELDS = (
    "apk_filename",
    "relative_path",
    "sha256",
    "family",
    "label",
    "dataset",
    "processing_status",
)


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest without loading a whole APK into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Load JSON (array or JSONL) or CSV APK metadata without inventing labels."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    text = path.read_text(encoding="utf-8")
    parsed = json.loads(text)
    if isinstance(parsed, dict):
        parsed = parsed.get("samples", [])
    if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
        raise ValueError("JSON manifest must be an array of records or an object with a 'samples' array.")
    return [dict(item) for item in parsed]


def _resolve_apk(record: Mapping[str, Any], manifest_path: Path | None = None) -> Path:
    relative = str(record.get("relative_path", "") or "")
    apk = Path(str(record.get("apk_path", "") or relative))
    if apk.is_absolute():
        return apk
    if manifest_path is not None:
        manifest_dir = Path(manifest_path).parent
        candidates = (manifest_dir / apk, manifest_dir.parent / apk)
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return manifest_dir / apk
    return apk


def validate_manifest_records(records: Sequence[Mapping[str, Any]], manifest_path: str | Path | None = None) -> list[str]:
    """Validate declared metadata and reject duplicate declared/computed hashes."""
    errors: list[str] = []
    ids: set[str] = set()
    hashes: set[str] = set()
    paths: set[str] = set()
    base = Path(manifest_path) if manifest_path else None
    for index, record in enumerate(records):
        prefix = f"record {index}"
        missing = [field for field in REQUIRED_FIELDS if not str(record.get(field, "")).strip()]
        if missing:
            errors.append(f"{prefix}: missing required fields: {', '.join(missing)}")
            continue
        sample_id = str(record["sample_id"])
        if sample_id in ids:
            errors.append(f"{prefix}: duplicate sample_id '{sample_id}'")
        ids.add(sample_id)
        relative_path = str(record.get("relative_path", "") or "").strip()
        if relative_path:
            normalized_path = relative_path.replace("\\", "/")
            if normalized_path in paths:
                errors.append(f"{prefix}: repeated APK path '{normalized_path}'")
            paths.add(normalized_path)
        apk_filename = str(record.get("apk_filename", "") or "").strip()
        if apk_filename and not apk_filename.lower().endswith(".apk"):
            errors.append(f"{prefix}: apk_filename must end with '.apk'")
        status = str(record.get("processing_status", "") or "").strip()
        if status and status not in {"ready", "needs_labels", "missing_family", "invalid_label", "invalid_archive", "missing_file", "duplicate", "extracted", "failed"}:
            errors.append(f"{prefix}: unknown processing_status '{status}'")
        if str(record["label"]).lower() not in VALID_LABELS:
            errors.append(f"{prefix}: label must be benign or malware")
        if str(record["dataset"]) not in SUPPORTED_DATASETS:
            errors.append(f"{prefix}: unsupported dataset '{record['dataset']}'")
        if str(record["label"]).lower() == "benign" and str(record["family"]).lower() not in {"benign", "none", "unknown"}:
            errors.append(f"{prefix}: benign samples must use family 'Benign' (or an explicit none/unknown marker)")
        declared = str(record.get("sha256", "")).lower()
        if declared:
            if len(declared) != 64 or any(char not in "0123456789abcdef" for char in declared):
                errors.append(f"{prefix}: sha256 is not a 64-character hexadecimal digest")
            elif declared in hashes:
                errors.append(f"{prefix}: duplicate SHA256 '{declared}'")
            hashes.add(declared)
        apk = _resolve_apk(record, base)
        if apk.exists() and apk.is_file():
            actual = sha256_file(apk)
            if declared and actual != declared:
                errors.append(f"{prefix}: SHA256 does not match {apk}")
    return errors


def validate_apk(path: str | Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Safely inspect an APK as an archive; no Android code is run."""
    apk = Path(path)
    result: dict[str, Any] = {"apk_path": str(apk), "exists": apk.is_file(), "valid": False, "sha256": None, "error": None}
    if not apk.is_file():
        result["error"] = "missing file"
        return result
    try:
        digest = sha256_file(apk)
        result["sha256"] = digest
        if expected_sha256 and digest.lower() != str(expected_sha256).lower():
            result["error"] = "SHA256 mismatch"
            return result
        with zipfile.ZipFile(apk) as archive:
            bad_member = archive.testzip()
            if bad_member:
                result["error"] = f"corrupt ZIP member: {bad_member}"
                return result
            names = set(archive.namelist())
            if "AndroidManifest.xml" not in names:
                result["error"] = "not a valid APK archive: AndroidManifest.xml is missing"
                return result
        result["valid"] = True
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        result["error"] = f"corrupt or unreadable APK: {exc}"
    return result


def validate_dataset(records: Sequence[Mapping[str, Any]], manifest_path: str | Path | None = None) -> list[dict[str, Any]]:
    base = Path(manifest_path) if manifest_path else None
    seen: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    for record in records:
        result = validate_apk(_resolve_apk(record, base), record.get("sha256") or None)
        result["sample_id"] = record.get("sample_id")
        digest = result.get("sha256")
        if digest and digest in seen:
            result["valid"] = False
            result["error"] = f"duplicate APK content; same SHA256 as sample '{seen[digest]}'"
        elif digest:
            seen[digest] = str(record.get("sample_id"))
        results.append(result)
    return results


def dataset_statistics(records: Sequence[Mapping[str, Any]], validation: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    validation_rows = list(validation)
    invalid = sum(1 for row in validation_rows if not row.get("valid"))
    return {
        "total_records": len(records), "datasets": dict(sorted(Counter(str(r.get("dataset", "")) for r in records).items())),
        "labels": dict(sorted(Counter(str(r.get("label", "")).lower() for r in records).items())),
        "families": dict(sorted(Counter(str(r.get("family", "")) for r in records).items())),
        "validation": {"checked": len(validation_rows), "valid": len(validation_rows) - invalid, "invalid": invalid},
    }


def tool_availability(apktool: str = "apktool", jadx: str = "jadx") -> dict[str, Any]:
    return {"apktool": shutil.which(apktool), "jadx": shutil.which(jadx), "static_only": True}


def generate_manifest_template(apk_root: str | Path, output: str | Path, dataset: str) -> list[dict[str, Any]]:
    """Create an unlabelled manifest template; researchers must curate source labels."""
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"dataset must be one of {sorted(SUPPORTED_DATASETS)}")
    root, output = Path(apk_root).resolve(), Path(output)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    records = []
    for apk in sorted((path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".apk"), key=lambda path: path.as_posix().lower()):
        relative = apk.relative_to(root).as_posix()
        digest = sha256_file(apk)
        records.append({
            "sample_id": digest,
            "apk_filename": apk.name,
            "relative_path": relative,
            "apk_path": str(apk),
            "sha256": digest,
            "family": "",
            "label": "",
            "dataset": dataset,
            "processing_status": "needs_labels",
            "metadata": {"source_path": relative, "source_file": "none"},
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def load_label_metadata(path: str | Path) -> list[dict[str, Any]]:
    """Load source-label metadata from JSON or CSV without inferring labels."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Label metadata not found: {path}")
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("samples", payload.get("records"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("Label metadata must be a JSON array or an object with 'samples'/'records'.")
    return [dict(item) for item in payload]


def _metadata_value(record: Mapping[str, Any], *names: str) -> str:
    for name in names:
        value = record.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def prepare_dataset_manifest(
    apk_root: str | Path,
    dataset_source: str,
    metadata_path: str | Path | None,
    output_path: str | Path,
) -> dict[str, Any]:
    """Build and validate a source-labelled APK manifest without executing any APK."""
    root = Path(apk_root).resolve()
    output = Path(output_path)
    if dataset_source not in SUPPORTED_DATASETS:
        raise ValueError(f"dataset_source must be one of {sorted(SUPPORTED_DATASETS)}")
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    apks = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".apk"),
        key=lambda path: path.as_posix().lower(),
    )
    if not apks:
        raise ValueError(f"No APK files found under dataset root: {root}")

    if metadata_path is None:
        records = generate_manifest_template(root, output, dataset_source)
        return {
            "manifest_path": str(output),
            "records": records,
            "statistics": dataset_statistics(records),
            "errors": ["Source metadata is missing; all records require labels before validation."],
        }

    metadata = load_label_metadata(metadata_path)
    if not metadata:
        raise ValueError("Label metadata contains no records.")

    metadata_by_relative: dict[str, dict[str, Any]] = {}
    metadata_by_filename: dict[str, list[dict[str, Any]]] = {}
    metadata_by_id: dict[str, dict[str, Any]] = {}
    seen_metadata_paths: set[str] = set()
    seen_metadata_ids: set[str] = set()
    errors: list[str] = []

    for source_record in metadata:
        sample_id = _metadata_value(source_record, "sample_id", "sha256", "id")
        relative = _metadata_value(source_record, "relative_path", "relative_file_path", "apk_path", "path")
        filename = _metadata_value(source_record, "apk_filename", "filename", "file_name")
        if not filename and relative:
            filename = Path(relative).name
        if relative:
            normalized = relative.replace("\\", "/")
            normalized = str((root / normalized)).replace("\\", "/") if not Path(normalized).is_absolute() else normalized
            normalized = normalized.rstrip("/")
            if normalized in seen_metadata_paths:
                errors.append(f"Repeated metadata record for APK path '{relative}'")
            seen_metadata_paths.add(normalized)
            metadata_by_relative[normalized] = dict(source_record)
        if sample_id:
            if sample_id in seen_metadata_ids:
                errors.append(f"Repeated metadata record for sample_id '{sample_id}'")
            seen_metadata_ids.add(sample_id)
            metadata_by_id[sample_id] = dict(source_record)
        if filename:
            metadata_by_filename.setdefault(filename, []).append(dict(source_record))

    if errors:
        raise ValueError("Invalid label metadata: " + "; ".join(errors))

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_paths: set[str] = set()

    for apk in apks:
        relative = apk.relative_to(root).as_posix()
        absolute = str(apk)
        source_record = metadata_by_relative.get(relative)
        if source_record is None:
            source_record = metadata_by_relative.get(absolute)
        if source_record is None:
            matches = metadata_by_filename.get(apk.name, [])
            if len(matches) == 1:
                source_record = matches[0]
        if source_record is None:
            digest_probe = sha256_file(apk)
            source_record = metadata_by_id.get(digest_probe)
        if source_record is None:
            raise ValueError(f"Missing metadata for APK '{relative}'.")

        digest = sha256_file(apk)
        family = _metadata_value(source_record, "family", "malware_family", "family_label")
        label = _metadata_value(source_record, "label", "binary_label", "category").lower()
        sample_id = _metadata_value(source_record, "sample_id", "id") or digest
        archive = validate_apk(apk, digest)

        status = "ready"
        if label not in VALID_LABELS:
            status = "invalid_label"
        if not family:
            status = "missing_family"
        if label == "benign" and family == "":
            status = "missing_family"
        if not archive["valid"]:
            status = "invalid_archive" if archive["error"] else "missing_file"
        if digest in seen_hashes:
            status = "duplicate"

        seen_hashes.add(digest)
        seen_paths.add(relative)
        records.append({
            "sample_id": sample_id,
            "apk_filename": apk.name,
            "relative_path": relative,
            "apk_path": str(apk),
            "sha256": digest,
            "family": family,
            "label": label,
            "dataset": _metadata_value(source_record, "dataset", "dataset_source") or dataset_source,
            "processing_status": status,
            "metadata": dict(source_record),
        })

    source_paths = set(seen_metadata_paths)
    disk_paths = {str((root / value).resolve()) for value in seen_paths}
    missing_paths = source_paths - disk_paths
    for missing in sorted(missing_paths):
        errors.append(f"Missing APK file: {missing}")

    manifest_errors = validate_manifest_records(records, output)
    if errors:
        manifest_errors.extend(errors)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")

    validation = validate_dataset(records, output)
    for row in validation:
        if not row["valid"]:
            row_status = "duplicate" if str(row.get("error", "")).startswith("duplicate") else "invalid_archive"
            for record in records:
                if record["sha256"] == row.get("sha256"):
                    record["processing_status"] = row_status
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")

    for row in validation:
        if not row["valid"]:
            manifest_errors.append(
                f"sample '{row.get('sample_id')}' failed APK validation: {row.get('error')}"
            )

    report_errors = sorted(set(manifest_errors))
    if report_errors:
        raise ValueError("Dataset preparation validation failed: " + "; ".join(report_errors))
    return {
        "manifest_path": str(output),
        "records": records,
        "statistics": dataset_statistics(records, validation),
        "errors": [],
    }


def load_preparation_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON preparation configuration without downloading or processing data."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset preparation config not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Dataset preparation config must be a JSON object.")
    return payload


def prepare_lofo_split(records: Sequence[Mapping[str, Any]], held_out_family: str, **kwargs: Any) -> dict[str, Any]:
    """Connect manifest records to the existing audited family-isolated splitter."""
    normalized = []
    for record in records:
        item = dict(record)
        item["apk_hash"] = str(item.get("sha256") or item.get("sample_id"))
        item["category"] = "Benign" if str(item.get("label", "")).lower() == "benign" else str(item.get("family", ""))
        normalized.append(item)
    categories = sorted({str(item["category"]) for item in normalized if item["category"]})
    return family_isolated_split(normalized, held_out_family=held_out_family, known_categories=categories, **kwargs)


def preprocess_and_extract(
    records: Sequence[Mapping[str, Any]],
    manifest_path: str | Path,
    preproc_root: str | Path,
    output_root: str | Path,
    apktool: str = "apktool",
    jadx: str = "jadx",
    llm_url: str | None = None,
    *,
    apktool_timeout: int = 600,
    jadx_timeout: int = 1800,
    limit: int | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Run static preprocessing and persist labeled, structured feature records.

    Tool and extraction failures are recorded per APK and do not become empty
    feature vectors. APKTool and JADX only parse the archive; no APK code runs.
    """
    from local_client_script import Batch_preprocess_apks as batch

    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when supplied.")
    base = Path(manifest_path)
    preproc = Path(preproc_root)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    selected_records = list(records[:limit] if limit is not None else records)

    client = None
    extract_semantics = None
    if llm_url:
        from local_client_script.extension.semantic.llm_integration import extract_semantic_features
        from local_client_script.remote_model_client import RemoteLLMClient

        client = RemoteLLMClient(llm_url, use_lora=False)
        extract_semantics = extract_semantic_features

    results: list[dict[str, Any]] = []
    for record in selected_records:
        apk_path = _resolve_apk(record, base)
        result = batch.preprocess_apk(
            apk_path,
            preproc_root=preproc,
            apktool_path=apktool,
            jadx_path=jadx,
            apktool_timeout=apktool_timeout,
            jadx_timeout=jadx_timeout,
            sample_record=record,
            expected_sha256=record.get("sha256") or None,
            resume=not force,
        )
        if result.get("status") != "success":
            results.append(
                {
                    "sample_id": record.get("sample_id"),
                    "status": "failed",
                    "sha256": result.get("sha256"),
                    "duration_seconds": result.get("duration_seconds"),
                    "errors": result.get("errors", []),
                }
            )
            continue

        digest = str(result["sha256"])
        extracted_record_path = preproc / digest / "feature_record.json"
        feature_record = json.loads(extracted_record_path.read_text(encoding="utf-8"))
        if client is not None and extract_semantics is not None:
            semantic = extract_semantics(preproc / digest, client)
            semantic_dir = output.parent / "semantic_features"
            semantic_dir.mkdir(parents=True, exist_ok=True)
            (semantic_dir / f"{digest}.json").write_text(
                json.dumps(semantic, indent=2),
                encoding="utf-8",
            )
            feature_record["semantic_status"] = semantic["semantic_status"]
            if semantic["semantic_status"] == "parsed":
                semantic_features = semantic.get("features", {})
                feature_record["semantic_features"] = dict(semantic_features)
                feature_record["features"] = [
                    float(
                        semantic_features.get(
                            definition.name,
                            feature_record["static_features"].get(
                                definition.name,
                                definition.default,
                            ),
                        )
                    )
                    for definition in batch.DEFAULT_FEATURE_SCHEMA.definitions
                ]
                feature_record["semantic_features_available"] = True
            else:
                feature_record["semantic_features_available"] = False

        (preproc / digest / "feature_record.json").write_text(
            json.dumps(feature_record, indent=2),
            encoding="utf-8",
        )

        sample_id = str(record.get("sample_id") or "unlabeled")
        sample_suffix = "".join(
            character if character.isalnum() or character in "-_." else "_"
            for character in sample_id
        )[:64]
        output_path = output / f"{digest}-{sample_suffix or 'sample'}.json"
        output_path.write_text(json.dumps(feature_record, indent=2), encoding="utf-8")
        results.append(
            {
                "sample_id": record.get("sample_id"),
                "status": "extracted",
                "sha256": digest,
                "feature_record": str(output_path),
                "resumed": bool(result.get("resumed")),
                "duration_seconds": result.get("duration_seconds"),
                "semantic_status": feature_record["semantic_status"],
            }
        )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static-only real APK dataset support for AndroSem.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("availability")
    sub.add_parser("sources")
    prepare = sub.add_parser("prepare"); prepare.add_argument("--dataset-root", type=Path); prepare.add_argument("--dataset-source"); prepare.add_argument("--metadata", type=Path); prepare.add_argument("--output", type=Path); prepare.add_argument("--config", type=Path)
    generate = sub.add_parser("generate-manifest"); generate.add_argument("--apk-root", type=Path, required=True); generate.add_argument("--dataset", required=True); generate.add_argument("--output", type=Path, required=True)
    hash_command = sub.add_parser("hash"); hash_command.add_argument("apk", type=Path)
    for name in ("validate", "stats"):
        command = sub.add_parser(name); command.add_argument("manifest", type=Path)
        if name == "stats": command.add_argument("--output", type=Path)
    split = sub.add_parser("split"); split.add_argument("manifest", type=Path); split.add_argument("--held-out-family", required=True); split.add_argument("--output", type=Path, required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("manifest", type=Path)
    extract.add_argument("--preproc-root", type=Path, default=Path("data/preproc"))
    extract.add_argument("--output", type=Path, default=Path("data/processed/fused_features"))
    extract.add_argument("--apktool", default="apktool", help="APKTool executable path or command.")
    extract.add_argument("--jadx", default="jadx", help="JADX executable path or command.")
    extract.add_argument("--apktool-timeout", type=int, default=600, metavar="SECONDS")
    extract.add_argument("--jadx-timeout", type=int, default=1800, metavar="SECONDS")
    extract.add_argument(
        "--limit",
        "--small-batch",
        dest="limit",
        type=int,
        help="Process at most N manifest records, for a bounded test batch.",
    )
    extract.add_argument("--force", action="store_true", help="Re-run completed APKs instead of resuming.")
    extract.add_argument("--llm-url", help="Trusted existing AndroSem remote LLM endpoint for optional Phase 4 semantic extraction.")
    args = parser.parse_args(argv)
    if args.command == "availability": print(json.dumps(tool_availability(), indent=2)); return 0
    if args.command == "sources": print(json.dumps(DATASET_SOURCES, indent=2)); return 0
    if args.command == "prepare":
        config_payload: dict[str, Any] = {}
        if args.config:
            config_payload = load_preparation_config(args.config)
        dataset_root = args.dataset_root or config_payload.get("dataset_root") or os.environ.get("ANDROSEM_DATASET_ROOT")
        dataset_source = args.dataset_source or config_payload.get("dataset_source")
        metadata_path = args.metadata or config_payload.get("metadata_path") or config_payload.get("metadata")
        output_path = args.output or config_payload.get("manifest_path") or config_payload.get("output")
        if not dataset_root:
            raise SystemExit("prepare requires --dataset-root, --config dataset_root, or ANDROSEM_DATASET_ROOT")
        if not dataset_source:
            raise SystemExit("prepare requires --dataset-source or config dataset_source")
        if not output_path:
            output_path = Path(dataset_root) / "metadata" / "manifest.json"
        report = prepare_dataset_manifest(dataset_root, dataset_source, metadata_path, output_path)
        print(json.dumps(report, indent=2)); return 0
    if args.command == "generate-manifest":
        print(json.dumps(generate_manifest_template(args.apk_root, args.output, args.dataset), indent=2)); return 0
    if args.command == "hash": print(sha256_file(args.apk)); return 0
    records = load_manifest(args.manifest)
    if args.command == "extract":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit/--small-batch must be positive.")
        if args.apktool_timeout <= 0 or args.jadx_timeout <= 0:
            parser.error("Preprocessing timeouts must be positive.")
        if args.limit is not None:
            records = records[:args.limit]
    if args.command == "extract":
        errors = []
    else:
        errors = validate_manifest_records(records, args.manifest)
        if errors:
            print(json.dumps({"valid": False, "errors": errors}, indent=2))
            return 2
    validation = validate_dataset(records, args.manifest) if args.command in {"validate", "stats"} else []
    if args.command == "validate": print(json.dumps(validation, indent=2)); return 0 if all(row["valid"] for row in validation) else 2
    if args.command == "stats":
        report = dataset_statistics(records, validation)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2)); return 0
    if args.command == "split":
        result = prepare_lofo_split(records, args.held_out_family); args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2), encoding="utf-8"); return 0
    results = preprocess_and_extract(
        records,
        args.manifest,
        args.preproc_root,
        args.output,
        apktool=args.apktool,
        jadx=args.jadx,
        llm_url=args.llm_url,
        apktool_timeout=args.apktool_timeout,
        jadx_timeout=args.jadx_timeout,
        limit=args.limit,
        force=args.force,
    )
    successful = sum(result.get("status") == "extracted" for result in results)
    failed = len(results) - successful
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
    coverage = {key: 0 for key in coverage_keys}
    for result in results:
        if result.get("status") != "extracted":
            continue
        feature_record = json.loads(
            Path(result["feature_record"]).read_text(encoding="utf-8")
        )
        for key in coverage_keys:
            coverage[key] += int(
                bool(feature_record["extraction_coverage"].get(key))
            )
    failure_stages: dict[str, int] = {}
    for result in results:
        for error in result.get("errors", []):
            stage = str(error.get("stage", "unknown"))
            failure_stages[stage] = failure_stages.get(stage, 0) + 1
    print(json.dumps({
        "total": len(results),
        "successful": successful,
        "failed": failed,
        "resumed": sum(bool(result.get("resumed")) for result in results),
        "failure_stages": failure_stages,
        "feature_coverage": {
            key: {"covered": count, "successful_apks": successful}
            for key, count in coverage.items()
        },
        "results": results,
        "static_only": True,
    }, indent=2))
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
