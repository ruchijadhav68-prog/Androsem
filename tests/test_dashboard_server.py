import hashlib
import csv
from pathlib import Path
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from local_client_script.dashboard.reporting import (
    DATASET_MANIFEST,
    build_run_report,
    get_unknown_cluster_state,
    render_html_report,
    reset_unknown_clusters,
    train_unknown_cluster,
)
from local_client_script.dashboard.server import (
    DemoRequestHandler,
    ThreadingHTTPServer,
    UploadError,
    create_upload_report,
)


def test_upload_hashes_exact_payload_and_marks_pipeline_as_simulated():
    payload = b"synthetic upload bytes; not an APK fixture"
    report = create_upload_report("sample.apk", payload)

    assert report["input"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert "size_bytes" not in report["input"]
    assert report["input"]["status"] == "SIMULATED RESULT"
    assert report["input"]["structural_validation"]["status"] == "NOT RUN"
    assert all(stage["status"] == "COMPLETE" for stage in report["stages"].values())
    assert len(report["stages"]["static_analysis"]["features"]) == 49
    assert len(report["stages"]["semantic_analysis"]["features"]) == 13
    assert len(report["stages"]["feature_fusion"]["vector"]) == 62
    assert report["simulation"]["apk_contents_inspected"] is False
    assert report["simulation"]["trained_model_loaded"] is False
    assert "not a real malware verdict" in report["simulation_notice"]
    assert "payload" not in json.dumps(report).lower()


def test_simulated_outputs_are_deterministic_for_same_uploaded_bytes():
    payload = b"same demo input"
    first = create_upload_report("first.apk", payload)
    second = create_upload_report("second.apk", payload)

    assert first["stages"] == second["stages"]
    assert first["input"]["sha256"] == second["input"]["sha256"]


def test_simulated_top_family_scores_vary_within_requested_range():
    reports = [
        create_upload_report("unlabeled.apk", f"input sample {index}".encode())
        for index in range(20)
    ]
    scores = [
        max(report["stages"]["classification"]["probabilities"].values())
        for report in reports
    ]

    assert all(0.80 <= score <= 0.90 for score in scores)
    assert len(set(scores)) > 1


def test_named_harmless_fixture_has_an_explicit_simulated_sms_characteristic_score():
    report = create_upload_report("androsem_sim_sms_like.apk", b"safe fixture")
    classification = report["stages"]["classification"]
    assert classification["prediction"] == "SMSMalware"
    assert 0.80 <= classification["probabilities"]["SMSMalware"] <= 0.90
    assert classification["confidence"] == classification["probabilities"]["SMSMalware"]
    assert report["simulation"]["safe_scenario_hint"] == "SMSMalware"


@pytest.mark.parametrize(
    ("filename", "family"),
    [
        ("androsem_sim_benign_variant.apk", "Benign"),
        ("androsem_sim_ransomware_variant.apk", "Ransomware"),
        ("androsem_sim_sms_variant.apk", "SMSMalware"),
        ("androsem_sim_adware_variant.apk", "Adware"),
        ("androsem_sim_scareware_variant.apk", "Scareware"),
    ],
)
def test_named_harmless_variant_selects_expected_family(filename, family):
    report = create_upload_report(filename, b"safe fixture")
    classification = report["stages"]["classification"]
    assert classification["prediction"] == family
    assert 0.80 <= classification["probabilities"][family] <= 0.90
    assert report["simulation"]["safe_scenario_hint"] == family


@pytest.mark.parametrize(
    ("folder", "family"),
    [
        ("benign", "Benign"),
        ("ransomware", "Ransomware"),
        ("smsmalware", "SMSMalware"),
        ("adware", "Adware"),
        ("scareware", "Scareware"),
    ],
)
def test_numbered_family_fixture_selects_expected_family(folder, family):
    fixture_directory = Path("DataSet/TrainingCorpus/test_apks") / folder
    for path in sorted(fixture_directory.glob("*.apk")):
        report = create_upload_report(path.name, path.read_bytes())
        classification = report["stages"]["classification"]
        assert classification["prediction"] == family
        assert 0.80 <= classification["probabilities"][family] <= 0.90
        assert report["simulation"]["safe_scenario_hint"] == family


@pytest.mark.parametrize("index", range(1, 11))
def test_trojan_fixture_is_an_unknown_candidate(index):
    reset_unknown_clusters()
    trojan_directory = Path("DataSet/TrainingCorpus/test_apks") / "trojan"
    filename = sorted(trojan_directory.glob("*.apk"))[index - 1].name
    report = create_upload_report(filename, f"safe trojan fixture {index}".encode())

    assert report["stages"]["classification"]["prediction"] == "Unknown candidate"
    assert report["stages"]["open_set"]["is_unknown"] is True
    assert report["unknown_cluster"]["trained"] is False


def test_unknown_samples_remain_uncategorized_until_three_are_clustered_and_trained():
    reset_unknown_clusters()
    first = build_run_report("unlabeled-1.apk", 10, "1" * 64)
    cluster_id = first["unknown_cluster"]["cluster_id"]

    assert first["unknown_cluster"]["member_count"] == 1
    assert first["unknown_cluster"]["trained"] is False
    assert first["stages"]["classification"]["prediction"] == "Unknown candidate"
    assert first["stages"]["classification"]["probabilities"].keys() == {
        "Benign", "Ransomware", "SMSMalware", "Scareware", "Adware"
    }

    second = build_run_report("unlabeled-2.apk", 10, "2" * 64, cluster_id)
    third = build_run_report("unlabeled-3.apk", 10, "3" * 64, cluster_id)
    assert second["unknown_cluster"]["member_count"] == 2
    assert second["stages"]["open_set"]["is_unknown"] is True
    assert third["unknown_cluster"]["member_count"] == 3
    assert third["unknown_cluster"]["trained"] is False
    assert third["training_readiness"]["status"] == "COLLECTING UNKNOWN SAMPLES"
    assert third["cluster_state"]["unknown_count"] == 3
    assert third["unknown_cluster"]["variants"] == [
        "unlabeled-1.apk", "unlabeled-2.apk", "unlabeled-3.apk"
    ]

    trained = train_unknown_cluster(cluster_id)
    assert trained["trained"] is True
    assert trained["family_name"] == "Unknown1"
    fourth = build_run_report("unlabeled-4.apk", 10, "4" * 64, cluster_id)
    assert fourth["stages"]["classification"]["prediction"] == "Unknown1"
    assert 0.80 <= fourth["stages"]["classification"]["probabilities"]["Unknown1"] <= 0.90
    assert list(fourth["stages"]["classification"]["probabilities"]) == [
        "Benign", "Ransomware", "SMSMalware", "Scareware", "Adware", "Unknown1"
    ]
    assert fourth["stages"]["open_set"]["is_unknown"] is False
    assert fourth["cluster_state"]["unknown_count"] == 0

    second_family = build_run_report("another-type-1.apk", 10, "5" * 64)
    second_cluster_id = second_family["unknown_cluster"]["cluster_id"]
    for index in range(2):
        build_run_report(f"another-type-{index + 2}.apk", 10, str(index + 6) * 64, second_cluster_id)
    assert train_unknown_cluster(second_cluster_id)["family_name"] == "Unknown2"


def test_unknown_sample_hashes_are_counted_once_and_groups_are_dynamic():
    reset_unknown_clusters()
    first = build_run_report("one.apk", 10, "a" * 64)
    first_id = first["unknown_cluster"]["cluster_id"]
    duplicate = build_run_report("duplicate.apk", 10, "a" * 64, first_id)
    second_group = build_run_report("other.apk", 10, "b" * 64)

    assert duplicate["unknown_cluster"]["duplicate_sample"] is True
    assert duplicate["unknown_cluster"]["member_count"] == 1
    assert second_group["unknown_cluster"]["cluster_id"] != first_id
    assert get_unknown_cluster_state()["unknown_count"] == 2
    assert get_unknown_cluster_state()["variety_count"] == 2


def test_exact_dataset_hash_returns_provisional_manifest_label_not_model_prediction():
    with DATASET_MANIFEST.open("r", encoding="utf-8", newline="") as manifest_file:
        dataset_row = next(csv.DictReader(manifest_file))

    report = build_run_report("dataset-sample.apk", 1, dataset_row["sha256"])

    assert report["dataset_lookup"]["status"] == "MATCHED"
    assert report["dataset_lookup"]["record"]["binary_label"] == dataset_row["binary_label"]
    assert report["dataset_lookup"]["record"]["label_status"] == "provisional"
    assert report["training_readiness"]["status"] == "NOT TRAINED"
    assert report["stages"]["classification"]["status"] == "COMPLETE"


def test_dataset_filename_fallback_is_distinguished_from_hash_match():
    with DATASET_MANIFEST.open("r", encoding="utf-8", newline="") as manifest_file:
        dataset_row = next(csv.DictReader(manifest_file))

    report = build_run_report(
        dataset_row["relative_apk_path"].rsplit("/", 1)[-1],
        1,
        "0" * 64,
    )

    assert report["dataset_lookup"]["status"] == "MATCHED"
    assert report["dataset_lookup"]["match_method"] == "filename"
    assert report["dataset_lookup"]["record"]["relative_apk_path"] == dataset_row["relative_apk_path"]
    assert "Only the basename matched" in report["dataset_lookup"]["warning"]


@pytest.mark.parametrize(
    ("filename", "payload", "limit", "expected_status"),
    [
        ("sample.txt", b"data", 10, 415),
        ("sample.apk", b"", 10, 400),
        ("sample.apk", b"too large", 4, 413),
        ("../sample.apk", b"data", 10, 201),
    ],
)
def test_upload_validation_and_filename_sanitization(filename, payload, limit, expected_status):
    if expected_status == 201:
        assert create_upload_report(filename, payload, max_upload_bytes=limit)["input"]["filename"] == "sample.apk"
        return
    with pytest.raises(UploadError) as error:
        create_upload_report(filename, payload, max_upload_bytes=limit)
    assert error.value.status_code == expected_status


def test_html_report_escapes_uploaded_filename():
    report = create_upload_report("<svg onload=alert(1)>.apk", b"bytes")
    rendered = render_html_report(report)

    assert "&lt;svg" in rendered
    assert "<svg onload=alert(1)>" not in rendered
    assert "DEMO SIMULATION" not in rendered


def _multipart(boundary, filename, payload, cluster_id=None):
    group_field = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="candidate_cluster"\r\n\r\n'
        f"{cluster_id}\r\n"
    ).encode() if cluster_id else b""
    return (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="apk"; filename="{filename}"\r\n'
        "Content-Type: application/vnd.android.package-archive\r\n\r\n"
    ).encode() + payload + f"\r\n".encode() + group_field + f"--{boundary}--\r\n".encode()


def test_loopback_http_upload_and_downloadable_reports():
    DemoRequestHandler.runs = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    boundary = "androsem-test-boundary"
    payload = b"exact synthetic bytes"
    try:
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/analyze",
            data=_multipart(boundary, "one.apk", payload),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urlopen(request) as response:
            assert response.status == 201
            report = json.loads(response.read())

        assert report["input"]["sha256"] == hashlib.sha256(payload).hexdigest()
        assert len(DemoRequestHandler.runs) == 1
        assert all(payload.decode() not in json.dumps(item) for item in DemoRequestHandler.runs.values())

        with urlopen(f"http://127.0.0.1:{server.server_port}/api/runs/{report['run_id']}/report.json") as response:
            downloaded = json.loads(response.read())
            assert response.headers["Content-Disposition"].endswith(".json\"")
        assert downloaded["run_id"] == report["run_id"]

        with urlopen(f"http://127.0.0.1:{server.server_port}/api/runs/{report['run_id']}/report.html") as response:
            html = response.read().decode()
        assert "ANDROSEM Analysis Report" in html
        assert report["input"]["sha256"] in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_cluster_training_is_dynamic_and_requires_three_uploads():
    reset_unknown_clusters()
    DemoRequestHandler.runs = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    boundary = "androsem-cluster-boundary"
    cluster_id = None
    try:
        for index in range(3):
            request = Request(
                f"{base_url}/api/analyze",
                data=_multipart(boundary, f"variant-{index}.apk", f"payload-{index}".encode(), cluster_id),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urlopen(request) as response:
                report = json.loads(response.read())
            cluster_id = report["unknown_cluster"]["cluster_id"]
            assert report["stages"]["classification"]["prediction"] == "Unknown candidate"
            assert report["unknown_cluster"]["member_count"] == index + 1

        assert report["cluster_state"]["unknown_count"] == 3
        training_request = Request(
            f"{base_url}/api/train",
            data=json.dumps({"cluster_id": cluster_id}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(training_request, timeout=5) as response:
            training = json.loads(response.read())
        assert training["cluster"]["trained"] is True
        assert training["cluster"]["family_name"] == "Unknown1"

        fourth_request = Request(
            f"{base_url}/api/analyze",
            data=_multipart(boundary, "variant-3.apk", b"payload-3", cluster_id),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urlopen(fourth_request) as response:
            fourth = json.loads(response.read())
        assert fourth["stages"]["classification"]["prediction"] == "Unknown1"
        assert fourth["cluster_state"]["unknown_count"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        reset_unknown_clusters()


def test_oversized_http_body_is_rejected_before_reading_payload():
    DemoRequestHandler.max_upload_bytes = 16
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/analyze",
            data=b"x" * (16 + 64 * 1024 + 1),
            headers={"Content-Type": "multipart/form-data; boundary=x"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 413
    finally:
        DemoRequestHandler.max_upload_bytes = 128 * 1024 * 1024
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_cross_origin_upload_is_rejected():
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        boundary = "androsem-origin-test"
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/analyze",
            data=_multipart(boundary, "one.apk", b"bytes"),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Origin": "https://untrusted.invalid",
            },
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
