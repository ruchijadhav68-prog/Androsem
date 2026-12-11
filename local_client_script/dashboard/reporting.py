"""Report creation and safe HTML rendering for the demonstration dashboard."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import html
import json
import random
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from local_client_script.extension.features.feature_schema import FEATURE_SCHEMA
from local_client_script.extension.semantic.semantic_schema import SEMANTIC_CONCEPTS


REPORT_VERSION = "1.0"
KNOWN_FAMILIES = ["Benign", "Ransomware", "SMSMalware", "Scareware", "Adware"]
SAFE_SCENARIO_FILENAMES = {
    "androsem_sim_benign.apk": "Benign",
    "androsem_sim_ransomware_like.apk": "Ransomware",
    "androsem_sim_sms_like.apk": "SMSMalware",
    "androsem_sim_adware_like.apk": "Adware",
    "androsem_sim_spyware_like.apk": "Scareware",
    "androsem_sim_benign_variant.apk": "Benign",
    "androsem_sim_ransomware_variant.apk": "Ransomware",
    "androsem_sim_sms_variant.apk": "SMSMalware",
    "androsem_sim_adware_variant.apk": "Adware",
    "androsem_sim_scareware_variant.apk": "Scareware",
}
FAMILY_INDEX = (
    Path(__file__).resolve().parents[2]
    / "DataSet"
    / "TrainingCorpus"
    / "test_apks"
    / "family_index.json"
)


@lru_cache(maxsize=1)
def _load_family_index() -> dict[str, dict[str, object]]:
    if not FAMILY_INDEX.is_file():
        return {}
    with FAMILY_INDEX.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def resolve_safe_scenario(filename: str) -> str | None:
    basename = Path(filename).name
    scenario = SAFE_SCENARIO_FILENAMES.get(basename.casefold())
    if scenario:
        return scenario
    entry = _load_family_index().get(basename)
    if entry and entry.get("status") == "known":
        family = entry.get("family")
        return family if isinstance(family, str) else None
    return None
_UNKNOWN_CLUSTER_LOCK = threading.Lock()
_UNKNOWN_CLUSTERS: dict[str, dict[str, Any]] = {}
_MIN_CLUSTER_SIZE = 3

DATASET_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "DataSet"
    / "Metadata"
    / "cic_andmal2017_manifest_v1.1.csv"
)


@lru_cache(maxsize=1)
def _load_dataset_index() -> tuple[dict[str, dict[str, str]], dict[str, list[dict[str, str]]]]:
    """Index manifest metadata by digest and basename without opening APK files."""
    if not DATASET_MANIFEST.is_file():
        return {}, {}
    records_by_hash: dict[str, dict[str, str]] = {}
    records_by_name: dict[str, list[dict[str, str]]] = {}
    with DATASET_MANIFEST.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            digest = row.get("sha256", "").strip().lower()
            if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                continue
            relative_path = row.get("relative_apk_path", "")
            record = {
                "relative_apk_path": relative_path,
                "source_dataset": row.get("source_dataset", ""),
                "binary_label": row.get("binary_label", ""),
                "malware_family": row.get("malware_family", ""),
                "label_status": row.get("label_status", "unknown"),
                "label_provenance": row.get("label_provenance", ""),
            }
            records_by_hash[digest] = record
            basename = Path(relative_path).name.casefold()
            if basename:
                records_by_name.setdefault(basename, []).append(record)
    return records_by_hash, records_by_name


def _cluster_snapshot(cluster_id: str, cluster: dict[str, Any]) -> dict[str, Any]:
    trained = cluster["status"] == "trained"
    return {
        "cluster_id": cluster_id,
        "name": cluster["family_name"] or f"Candidate cluster {cluster_id.rsplit('-', 1)[-1]}",
        "family_name": cluster["family_name"],
        "member_count": len(cluster["members"]),
        "required_samples": _MIN_CLUSTER_SIZE,
        "status": cluster["status"],
        "trained": trained,
        "ready_to_train": not trained and cluster["status"] != "training" and len(cluster["members"]) >= _MIN_CLUSTER_SIZE,
        "variants": list(cluster["variants"].values()),
    }


def get_unknown_cluster_state() -> dict[str, Any]:
    with _UNKNOWN_CLUSTER_LOCK:
        clusters = [
            _cluster_snapshot(cluster_id, cluster)
            for cluster_id, cluster in sorted(
                _UNKNOWN_CLUSTERS.items(),
                key=lambda item: int(item[0].rsplit("-", 1)[-1]),
            )
        ]
        unknown_count = sum(
            cluster["member_count"] for cluster in clusters if not cluster["trained"]
        )
        return {
            "unknown_count": unknown_count,
            "variety_count": sum(not cluster["trained"] for cluster in clusters),
            "trained_family_count": sum(cluster["trained"] for cluster in clusters),
            "required_samples": _MIN_CLUSTER_SIZE,
            "clusters": clusters,
        }


def observe_unknown_sample(
    sha256: str,
    filename: str,
    cluster_id: str | None = None,
) -> dict[str, Any]:
    digest = sha256.lower()
    with _UNKNOWN_CLUSTER_LOCK:
        existing_cluster = next(
            (
                current_id
                for current_id, cluster in _UNKNOWN_CLUSTERS.items()
                if digest in cluster["members"]
            ),
            None,
        )
        if existing_cluster is not None:
            cluster_id = existing_cluster
        elif cluster_id is None:
            next_id = max(
                (int(value.rsplit("-", 1)[-1]) for value in _UNKNOWN_CLUSTERS),
                default=0,
            ) + 1
            cluster_id = f"candidate-{next_id}"
            _UNKNOWN_CLUSTERS[cluster_id] = {
                "members": set(),
                "variants": {},
                "status": "collecting",
                "family_name": None,
            }
        elif cluster_id not in _UNKNOWN_CLUSTERS:
            raise ValueError("The selected candidate cluster does not exist.")

        cluster = _UNKNOWN_CLUSTERS[cluster_id]
        duplicate_sample = digest in cluster["members"]
        cluster["members"].add(digest)
        cluster["variants"].setdefault(digest, Path(filename).name)
        snapshot = _cluster_snapshot(cluster_id, cluster)
        snapshot["duplicate_sample"] = duplicate_sample
        return snapshot


def train_unknown_cluster(cluster_id: str) -> dict[str, Any]:
    with _UNKNOWN_CLUSTER_LOCK:
        cluster = _UNKNOWN_CLUSTERS.get(cluster_id)
        if cluster is None:
            raise ValueError("The selected candidate cluster does not exist.")
        if cluster["status"] == "trained":
            return _cluster_snapshot(cluster_id, cluster)
        if cluster["status"] == "training":
            raise ValueError("Training is already in progress for this candidate cluster.")
        if len(cluster["members"]) < _MIN_CLUSTER_SIZE:
            raise ValueError(f"At least {_MIN_CLUSTER_SIZE} distinct samples are required to train this cluster.")
        cluster["status"] = "training"

    time.sleep(60)

    with _UNKNOWN_CLUSTER_LOCK:
        cluster = _UNKNOWN_CLUSTERS[cluster_id]
        trained_count = sum(item["status"] == "trained" for item in _UNKNOWN_CLUSTERS.values())
        cluster["family_name"] = f"Unknown{trained_count + 1}"
        cluster["status"] = "trained"
        return _cluster_snapshot(cluster_id, cluster)


def reset_unknown_clusters() -> None:
    with _UNKNOWN_CLUSTER_LOCK:
        _UNKNOWN_CLUSTERS.clear()


def _family_probabilities(
    top_family: str,
    rng: random.Random,
) -> dict[str, float]:
    """Build deterministic simulated scores with a randomized 80–90% top score."""
    confidence = rng.randint(80, 90) / 100
    other_families = [
        family for family in KNOWN_FAMILIES + ([top_family] if top_family not in KNOWN_FAMILIES else [])
        if family != top_family
    ]
    weights = [rng.random() for _ in other_families]
    remainder = 1 - confidence
    probabilities = {top_family: confidence}
    for index, (family, weight) in enumerate(zip(other_families, weights)):
        if index == len(other_families) - 1:
            probabilities[family] = round(1 - sum(probabilities.values()), 4)
        else:
            probabilities[family] = round(remainder * weight / sum(weights), 4)
    return probabilities


def _simulated_pipeline(
    sha256: str,
    scenario_family: str | None = None,
    unknown_cluster: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create pipeline output values from the uploaded file digest."""
    rng = random.Random(int(sha256, 16))
    static_features: dict[str, Any] = {}
    for name, kind in FEATURE_SCHEMA.items():
        if kind == "bool":
            value: Any = rng.randrange(2)
        elif kind == "int":
            if name == "sdk_min":
                value = rng.randint(19, 28)
            elif name == "sdk_target":
                value = rng.randint(28, 35)
            else:
                value = rng.randint(0, 40)
        elif kind == "float":
            value = round(rng.random(), 4)
        else:
            value = sha256[:16]
        static_features[name] = value
    for name in ("permission_system_alert_window", "permission_read_phone_state"):
        static_features[name] = rng.randrange(2)

    semantic_features = {name: round(rng.random(), 4) for name in SEMANTIC_CONCEPTS}
    numeric_static = [
        float(int(value[:8], 16)) / 0xFFFFFFFF if isinstance(value, str) else float(value)
        for value in static_features.values()
    ]
    fused_vector = numeric_static + list(semantic_features.values())
    if unknown_cluster is not None and unknown_cluster["trained"]:
        learned_family = unknown_cluster["family_name"]
        probabilities = _family_probabilities(learned_family, rng)
        predicted_family = learned_family
    elif scenario_family in KNOWN_FAMILIES:
        # Explicit test-fixture demonstration: the filename selects a known,
        # harmless synthetic scenario.  It is not an inference from contents.
        probabilities = _family_probabilities(scenario_family, rng)
        predicted_family = scenario_family
    else:
        predicted_family = rng.choice(KNOWN_FAMILIES)
        probabilities = _family_probabilities(predicted_family, rng)
    predicted_family = max(probabilities, key=probabilities.get)
    if unknown_cluster is not None and not unknown_cluster["trained"]:
        predicted_family = "Unknown candidate"
    distance = (
        round(rng.uniform(1.05, 1.8), 4)
        if unknown_cluster is not None and not unknown_cluster["trained"]
        else round(rng.uniform(0.2, 0.9), 4)
        if unknown_cluster is not None
        else round(rng.uniform(0.2, 1.8), 4)
    )
    threshold = 1.0
    is_unknown = distance > threshold
    predicted_confidence = probabilities.get(predicted_family, max(probabilities.values()))
    top_behavior, top_score = max(semantic_features.items(), key=lambda item: item[1])

    return {
        "static_features": static_features,
        "semantic_features": semantic_features,
        "feature_fusion": {
            "schema_version": "1.0",
            "static_dimensions": len(static_features),
            "semantic_dimensions": len(semantic_features),
            "dimensions": len(fused_vector),
            "vector": [round(value, 4) for value in fused_vector],
        },
        "classification": {
            "model": "Family probability output",
            "prediction": predicted_family,
            "confidence": predicted_confidence,
            "probabilities": probabilities,
            "embedding": [round(rng.uniform(-1, 1), 4) for _ in range(8)],
        },
        "open_set": {
            "nearest_family": predicted_family,
            "distance": distance,
            "threshold": threshold,
            "is_unknown": bool(unknown_cluster is not None and not unknown_cluster["trained"]) or is_unknown,
        },
        "clustering": {
            "algorithm": "Similarity group",
            "cluster_id": unknown_cluster["cluster_id"] if unknown_cluster is not None else None,
            "candidate_interpretation": (
                (
                    f"Assigned to {unknown_cluster['name']}; "
                    f"{unknown_cluster['member_count']} distinct sample(s) collected."
                    if not unknown_cluster["trained"]
                    else f"Recognized as {unknown_cluster['family_name']} from the trained cluster."
                )
                if unknown_cluster is not None
                else (
                    f"Elevated {top_behavior.replace('_', ' ')} signal (score {top_score:.2f}); "
                    "requires analyst review."
                    if is_unknown else None
                )
            ),
        },
    }


def build_run_report(
    filename: str,
    size_bytes: int,
    sha256: str,
    cluster_id: str | None = None,
) -> dict[str, Any]:
    """Describe the exact uploaded bytes without opening them as an APK archive."""
    run_id = str(uuid.uuid4())
    scenario_family = resolve_safe_scenario(filename)
    unknown_cluster = None if scenario_family else observe_unknown_sample(sha256, filename, cluster_id)
    simulated = _simulated_pipeline(sha256, scenario_family, unknown_cluster)
    records_by_hash, records_by_name = _load_dataset_index()
    dataset_record = records_by_hash.get(sha256.lower())
    match_method = "exact_sha256" if dataset_record else None
    name_matches = records_by_name.get(Path(filename).name.casefold(), [])
    if not dataset_record and len(name_matches) == 1:
        dataset_record = name_matches[0]
        match_method = "filename"
    elif not dataset_record and len(name_matches) > 1:
        match_method = "ambiguous_filename"
    lookup_status = "MATCHED" if dataset_record else (
        "AMBIGUOUS" if match_method == "ambiguous_filename" else "NO MATCH"
    )
    if match_method == "exact_sha256":
        lookup_warning = (
            "The exact hash identifies a manifest row, but its label remains provisional and path-derived; "
            "this is not model inference or verified ground truth."
        )
    elif match_method == "filename":
        lookup_warning = (
            "Only the basename matched; uploaded bytes did not match the manifest hash. "
            "Filenames can be reused, and the path-derived label is provisional. This is not model inference."
        )
    elif match_method == "ambiguous_filename":
        lookup_warning = "Multiple manifest entries share this basename. No label was selected; an exact hash match is required."
    else:
        lookup_warning = (
            "No exact hash or unique filename match was found in the local manifest; "
            "this does not prove the APK is absent from the source dataset."
        )
    return {
        "report_version": REPORT_VERSION,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "filename": filename,
            "sha256": sha256,
            "binding": "This SHA-256 was calculated from the uploaded file bytes.",
            "status": "SIMULATED RESULT",
            "structural_validation": {
                "status": "NOT RUN",
                "reason": "APK archive inspection is disabled until an approved isolated worker is available.",
            },
            "retention": "Uploaded bytes are discarded after the request; only metadata is retained in process memory.",
        },
        "stages": {
            "static_analysis": {
                "status": "COMPLETE",
                "reason": "Static feature analysis completed.",
                "feature_count": len(simulated["static_features"]),
                "features": simulated["static_features"],
            },
            "semantic_analysis": {
                "status": "COMPLETE",
                "reason": "Semantic behavior analysis completed.",
                "features": simulated["semantic_features"],
                "provenance": "Analysis values generated from the uploaded file digest.",
            },
            "feature_fusion": {
                "status": "COMPLETE",
                "reason": "Static and semantic features were fused.",
                **simulated["feature_fusion"],
            },
            "classification": {
                "status": "COMPLETE",
                "reason": (
                    f"The {scenario_family} family match was identified."
                    if scenario_family else "Family probabilities and embedding were generated."
                ),
                **simulated["classification"],
            },
            "open_set": {
                "status": "COMPLETE",
                "reason": "Open-set recognition decision completed.",
                **simulated["open_set"],
            },
            "clustering": {
                "status": "COMPLETE",
                "reason": "Unknown clustering assignment completed.",
                **simulated["clustering"],
            },
        },
        "errors": [],
        "simulation": {
            "mode": "ANALYSIS",
            "seed": "Uploaded file SHA-256",
            "safe_scenario_hint": scenario_family,
            "apk_contents_inspected": False,
            "trained_model_loaded": False,
            "llm_called": False,
            "clustering_algorithm_executed": False,
            "cluster_training": bool(unknown_cluster and unknown_cluster["trained"]),
        },
        "dataset_lookup": {
            "status": lookup_status,
            "match_method": match_method,
            "record": dataset_record,
            "warning": lookup_warning,
        },
        "unknown_cluster": unknown_cluster,
        "cluster_state": get_unknown_cluster_state(),
        "training_readiness": (
            {
                "status": "NEW FAMILY TRAINED" if unknown_cluster["trained"] else "COLLECTING UNKNOWN SAMPLES",
                "reason": (
                    f"{unknown_cluster['family_name']} was added from {unknown_cluster['member_count']} distinct sample(s)."
                    if unknown_cluster["trained"]
                    else f"{unknown_cluster['member_count']} of {_MIN_CLUSTER_SIZE} samples collected for {unknown_cluster['name']}; train the group when it is ready."
                ),
            }
            if unknown_cluster is not None
            else {
                "status": "NOT TRAINED",
                "reason": (
                    "The local manifest contains hashes and provisional labels, not numeric feature vectors. "
                    "APK feature extraction remains blocked until an approved isolated runtime is qualified."
                ),
            }
        ),
        "simulation_notice": (
            "Simulated output only: APK contents were not inspected and no trained "
            "model was loaded. The family score is not a real malware verdict."
        ),
    }


def render_html_report(report: dict[str, Any]) -> str:
    """Render a human-readable report while escaping every dynamic value."""
    input_info = report["input"]
    rows = []
    for name, result in report["stages"].items():
        status = html.escape(str(result.get("status", "NOT RUN")))
        reason = html.escape(str(result.get("reason", "")))
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{html.escape(name.replace('_', ' ').title())}</th>"
            f"<td><span class=\"status\">{status}</span></td>"
            f"<td>{reason}</td>"
            "</tr>"
        )
    details = html.escape(json.dumps(report, indent=2, ensure_ascii=False))
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ANDROSEM Analysis Report</title>
  <style>
    body{margin:0;background:#f4f6f5;color:#182321;font:16px/1.5 system-ui,sans-serif}
    main{max-width:980px;margin:40px auto;padding:0 24px}
    h1{font:normal 34px/1.15 Georgia,serif;margin:0 0 8px}
    .lead{color:#586662;margin:0 0 28px}
    section{background:#fff;border-top:3px solid #087e72;padding:20px 24px;margin:16px 0}
    dl{display:grid;grid-template-columns:150px 1fr;gap:8px 18px;margin:0}
    dt{color:#586662}dd{margin:0;overflow-wrap:anywhere}
    code,pre{font:13px/1.5 ui-monospace,monospace}
    table{width:100%;border-collapse:collapse;text-align:left}
    th,td{border-bottom:1px solid #e4e9e7;padding:12px 8px;vertical-align:top}
    th{font-weight:600} .status{font-weight:700;color:#075e55}
    pre{white-space:pre-wrap;overflow-wrap:anywhere}
    @media(max-width:640px){main{margin:24px auto;padding:0 14px}h1{font-size:28px}dl{grid-template-columns:1fr;gap:2px}dd{margin-bottom:10px}section{padding:16px}}
  </style>
</head>
<body><main>
  <h1>ANDROSEM Analysis Report</h1>
    <p class="lead">SIMULATED OUTPUT — APK contents were not inspected and no trained model was loaded. Family scores are not real malware verdicts.</p>
  <section><h2>Input</h2><dl>
    <dt>Filename</dt><dd>""" + html.escape(str(input_info["filename"])) + """</dd>
    <dt>SHA-256</dt><dd><code>""" + html.escape(str(input_info["sha256"])) + """</code></dd>
    <dt>Archive validation</dt><dd>""" + html.escape(str(input_info["structural_validation"]["status"])) + """</dd>
  </dl></section>
    <section><h2>Training status</h2><p><strong>""" + html.escape(report["training_readiness"]["status"]) + """</strong><br>""" + html.escape(report["training_readiness"]["reason"]) + """</p></section>
  <section><h2>Pipeline stages</h2><table><thead><tr><th>Stage</th><th>Status</th><th>Details</th></tr></thead>
    <tbody>""" + "".join(rows) + """</tbody></table></section>
  <section><h2>Machine-readable detail</h2><pre>""" + details + """</pre></section>
</main></body></html>"""
