import json
import sys
import zipfile
from pathlib import Path

import pytest

from local_client_script.Batch_preprocess_apks import (
    _feature_vector,
    main as batch_main,
    preprocess_apk,
    summarize_results,
)
from local_client_script.extension.real_data import preprocess_and_extract, sha256_file
from local_client_script.extension.real_data import main as real_data_main


MANIFEST_XML = """<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="com.example.safe">
  <uses-sdk android:minSdkVersion="21" android:targetSdkVersion="34" />
  <uses-permission android:name="android.permission.INTERNET" />
  <uses-permission android:name="android.permission.SEND_SMS" />
  <application>
    <activity android:name=".MainActivity" android:exported="true">
      <intent-filter>
        <action android:name="android.intent.action.MAIN" />
        <category android:name="android.intent.category.LAUNCHER" />
      </intent-filter>
    </activity>
    <service android:name=".SyncService" />
    <receiver android:name=".SmsReceiver">
      <intent-filter><action android:name="android.provider.Telephony.SMS_RECEIVED" /></intent-filter>
    </receiver>
  </application>
</manifest>
"""

JAVA_SOURCE = """package com.example.safe;
class MainActivity {
    void send() {
        SmsManager.getDefault().sendTextMessage("123", null, "hello", null, null);
        HttpURLConnection connection = null;
        Runtime.getRuntime().exec("not-executed");
    }
}
"""


def _write_tool(path: Path, source: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{source}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _apk(path: Path, *, dex: bool = True) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AndroidManifest.xml", b"synthetic binary manifest placeholder")
        archive.writestr("assets/strings.txt", b"endpoint=https://example.test/api\n")
        if dex:
            archive.writestr("classes.dex", b"synthetic DEX placeholder; not executed")
    return path


def _fake_tools(tmp_path: Path, *, manifest: str = MANIFEST_XML):
    apktool_marker = tmp_path / "apktool.calls"
    jadx_marker = tmp_path / "jadx.calls"
    apktool = _write_tool(
        tmp_path / "apktool",
        "import pathlib, sys\n"
        f"marker = pathlib.Path({str(apktool_marker)!r})\n"
        "marker.write_text(marker.read_text() + 'call\\n' if marker.exists() else 'call\\n')\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        f"(out / 'AndroidManifest.xml').write_text({manifest!r}, encoding='utf-8')\n",
    )
    jadx = _write_tool(
        tmp_path / "jadx",
        "import pathlib, sys\n"
        f"marker = pathlib.Path({str(jadx_marker)!r})\n"
        "marker.write_text(marker.read_text() + 'call\\n' if marker.exists() else 'call\\n')\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('-d') + 1]) / 'sources' / 'com' / 'example' / 'safe'\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        f"(out / 'MainActivity.java').write_text({JAVA_SOURCE!r}, encoding='utf-8')\n",
    )
    return apktool, jadx, apktool_marker, jadx_marker


def test_synthetic_apk_extracts_features_and_resumes_without_reprocessing(tmp_path):
    apk = _apk(tmp_path / "sample.apk")
    apktool, jadx, apktool_marker, jadx_marker = _fake_tools(tmp_path)
    source_record = {
        "sample_id": "source-row-1",
        "label": "malware",
        "family": "SyntheticFamily",
        "dataset": "SyntheticFixture",
    }

    result = preprocess_apk(
        apk,
        preproc_root=tmp_path / "preproc",
        apktool_path=str(apktool),
        jadx_path=str(jadx),
        sample_record=source_record,
    )

    assert result["status"] == "success"
    assert result["sha256"] == sha256_file(apk)
    record_path = Path(result["output_dir"]) / "feature_record.json"
    feature_record = json.loads(record_path.read_text(encoding="utf-8"))
    assert feature_record["label"] == "malware"
    assert feature_record["family"] == "SyntheticFamily"
    assert feature_record["dataset"] == "SyntheticFixture"
    assert "android.permission.SEND_SMS" in feature_record["requested_permissions"]
    assert feature_record["components"] == {
        "activities": [".MainActivity"],
        "services": [".SyncService"],
        "receivers": [".SmsReceiver"],
    }
    assert "https://example.test/api" in feature_record["urls"]
    assert feature_record["code_signals"]["api_calls"]["sendTextMessage"] == 1
    assert feature_record["code_signals"]["command_exec_count"] > 0
    assert len(feature_record["features"]) == len(feature_record["feature_names"])
    assert all(
        not isinstance(feature_record["static_features"][name], bool)
        and isinstance(feature_record["static_features"][name], (int, float))
        for name in feature_record["feature_names"]
        if name in feature_record["static_features"]
    )
    feature_by_name = dict(zip(feature_record["feature_names"], feature_record["features"]))
    assert all(
        feature_record["static_features"][name] == feature_by_name[name]
        for name in feature_record["feature_names"]
        if name in feature_record["static_features"]
    )
    from local_client_script.extension.ml.dataset import load_real_feature_records

    loaded, _ = load_real_feature_records(feature_record, feature_mode="static")
    assert loaded[0]["apk_hash"] == result["sha256"]
    assert all(feature_record["extraction_coverage"].values())
    assert len(apktool_marker.read_text().splitlines()) == 1
    assert len(jadx_marker.read_text().splitlines()) == 1

    resumed = preprocess_apk(
        apk,
        preproc_root=tmp_path / "preproc",
        apktool_path=str(apktool),
        jadx_path=str(jadx),
        sample_record={**source_record, "label": "malware"},
    )

    assert resumed["status"] == "success"
    assert resumed["resumed"] is True
    assert len(apktool_marker.read_text().splitlines()) == 1
    assert len(jadx_marker.read_text().splitlines()) == 1


def test_feature_vector_rejects_non_numeric_and_non_finite_producer_values():
    from local_client_script.extension.feature_adapter import DEFAULT_FEATURE_SCHEMA

    valid = {
        definition.name: 0.0
        for definition in DEFAULT_FEATURE_SCHEMA.definitions
    }
    valid["has_launcher_activity"] = True
    assert _feature_vector(valid)[
        list(DEFAULT_FEATURE_SCHEMA.names).index("has_launcher_activity")
    ] == 1.0

    for invalid in ("1", None, float("inf"), float("nan")):
        malformed = dict(valid)
        malformed["sdk_min"] = invalid
        with pytest.raises(ValueError):
            _feature_vector(malformed)


def test_corrupt_apk_is_failed_and_error_is_persisted(tmp_path):
    apk = tmp_path / "corrupt.apk"
    apk.write_bytes(b"not a ZIP archive")
    result = preprocess_apk(apk, preproc_root=tmp_path / "preproc")

    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "zip_validation"
    status_path = tmp_path / "preproc" / result["sha256"] / "status.json"
    saved = json.loads(status_path.read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert "corrupt or unreadable APK" in saved["errors"][0]["message"]


def test_missing_apk_error_is_persisted_without_a_hash(tmp_path):
    result = preprocess_apk(
        tmp_path / "missing.apk",
        preproc_root=tmp_path / "preproc",
        sample_record={"sample_id": "missing-row"},
    )

    assert result["status"] == "failed"
    assert result["sha256"] is None
    status_path = Path(result["status_path"])
    assert status_path.is_file()
    assert json.loads(status_path.read_text(encoding="utf-8"))["errors"][0]["stage"] == "input"


def test_manifest_sha256_mismatch_is_a_recorded_failure(tmp_path):
    apk = _apk(tmp_path / "mismatch.apk")
    apktool, jadx, apktool_marker, jadx_marker = _fake_tools(tmp_path)
    result = preprocess_apk(
        apk,
        preproc_root=tmp_path / "preproc",
        apktool_path=str(apktool),
        jadx_path=str(jadx),
        expected_sha256="0" * 64,
    )

    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "sha256"
    assert not apktool_marker.exists()
    assert not jadx_marker.exists()


def test_failed_manifest_parse_is_not_written_as_empty_features(tmp_path):
    apk = _apk(tmp_path / "bad-manifest.apk")
    apktool, jadx, _, _ = _fake_tools(tmp_path, manifest="<not-a-manifest")
    result = preprocess_apk(
        apk,
        preproc_root=tmp_path / "preproc",
        apktool_path=str(apktool),
        jadx_path=str(jadx),
    )

    assert result["status"] == "failed"
    assert any(error["stage"] == "manifest" for error in result["errors"])
    assert not (Path(result["output_dir"]) / "feature_record.json").exists()


def test_small_batch_preserves_labels_and_reports_failures(tmp_path):
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    valid_apk = _apk(dataset_root / "valid.apk")
    invalid_apk = dataset_root / "invalid.apk"
    invalid_apk.write_bytes(b"broken")
    apktool, jadx, _, _ = _fake_tools(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "sample_id": "good",
                    "apk_path": str(valid_apk),
                    "sha256": sha256_file(valid_apk),
                    "label": "malware",
                    "family": "SampleFamily",
                    "dataset": "SyntheticFixture",
                },
                {
                    "sample_id": "bad",
                    "apk_path": str(invalid_apk),
                    "sha256": sha256_file(invalid_apk),
                    "label": "benign",
                    "family": "Benign",
                    "dataset": "SyntheticFixture",
                },
            ]
        ),
        encoding="utf-8",
    )
    source_records = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = preprocess_and_extract(
        source_records,
        manifest_path,
        tmp_path / "preproc",
        tmp_path / "records",
        apktool=str(apktool),
        jadx=str(jadx),
        limit=1,
    )

    assert len(results) == 1
    assert results[0]["status"] == "extracted"
    saved_record = json.loads(Path(results[0]["feature_record"]).read_text(encoding="utf-8"))
    assert saved_record["sample_id"] == "good"
    assert saved_record["label"] == "malware"
    assert saved_record["family"] == "SampleFamily"
    assert summarize_results(
        [json.loads((tmp_path / "preproc" / saved_record["sha256"] / "status.json").read_text())]
    )["successful"] == 1


def test_batch_cli_small_batch_reports_success_and_failure_counts(tmp_path, capsys):
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    _apk(dataset_root / "a-valid.apk")
    (dataset_root / "b-invalid.apk").write_bytes(b"not an APK")
    apktool, jadx, _, _ = _fake_tools(tmp_path)

    exit_code = batch_main(
        [
            str(dataset_root),
            str(tmp_path / "preproc"),
            "--apktool",
            str(apktool),
            "--jadx",
            str(jadx),
            "--small-batch",
            "2",
        ]
    )
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert report["total"] == 2
    assert report["successful"] == 1
    assert report["failed"] == 1
    assert report["feature_coverage"]["manifest"] == {
        "covered": 1,
        "successful_apks": 1,
    }


def test_manifest_cli_reports_one_success_and_one_failure(tmp_path, capsys):
    valid = _apk(tmp_path / "valid.apk")
    invalid = tmp_path / "invalid.apk"
    invalid.write_bytes(b"damaged ZIP")
    apktool, jadx, _, _ = _fake_tools(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "sample_id": "ok",
                    "apk_path": str(valid),
                    "sha256": sha256_file(valid),
                    "label": "malware",
                    "family": "FamilyA",
                    "dataset": "Drebin",
                },
                {
                    "sample_id": "broken",
                    "apk_path": str(invalid),
                    "sha256": sha256_file(invalid),
                    "label": "benign",
                    "family": "Benign",
                    "dataset": "Drebin",
                },
            ]
        ),
        encoding="utf-8",
    )

    exit_code = real_data_main(
        [
            "extract",
            str(manifest),
            "--preproc-root",
            str(tmp_path / "preproc"),
            "--output",
            str(tmp_path / "records"),
            "--apktool",
            str(apktool),
            "--jadx",
            str(jadx),
            "--small-batch",
            "2",
        ]
    )
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert report["successful"] == 1
    assert report["failed"] == 1
    assert report["feature_coverage"]["strings"] == {
        "covered": 1,
        "successful_apks": 1,
    }
    record_path = Path(report["results"][0]["feature_record"])
    assert json.loads(record_path.read_text(encoding="utf-8"))["label"] == "malware"


def test_jadx_timeout_is_recorded_without_running_apk_code(tmp_path):
    apk = _apk(tmp_path / "timeout.apk")
    apktool, _, _, _ = _fake_tools(tmp_path)
    slow_jadx = _write_tool(
        tmp_path / "slow-jadx",
        "import time\n"
        "time.sleep(2)\n",
    )
    result = preprocess_apk(
        apk,
        preproc_root=tmp_path / "preproc",
        apktool_path=str(apktool),
        jadx_path=str(slow_jadx),
        jadx_timeout=1,
    )

    assert result["status"] == "failed"
    assert any("TIMEOUT" in error["message"] for error in result["errors"])
    assert not (Path(result["output_dir"]) / "feature_record.json").exists()
