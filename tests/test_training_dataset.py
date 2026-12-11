import csv
from pathlib import Path

from local_client_script.extension.telemetry_adapter import split_by_session
from local_client_script.extension.telemetry_cli import main as synthetic_cli_main
from DataSet.TrainingCorpus.generator import generator as MODULE
from DataSet.TrainingCorpus.generator.create_safe_test_apks import (
    MIN_TRAINING_SAMPLES_PER_FAMILY,
    TRAINING_FAMILIES,
    create_training_apk_fixtures,
)
from DataSet.TrainingCorpus.generator.thresholds import ThresholdEngine
import json
import zipfile


def test_generation_is_deterministic_and_complete(tmp_path):
    first = MODULE.generate_dataset(tmp_path / "one", seed=7, sessions_per_profile=3, observations=4)
    second = MODULE.generate_dataset(tmp_path / "two", seed=7, sessions_per_profile=3, observations=4)
    assert first["sha256"] == second["sha256"]
    assert (tmp_path / "one" / "combined_training_dataset.csv").exists()
    with (tmp_path / "one" / "benign.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["source_dataset"] == "AndroSem-Synthetic"
    assert int(row["time_offset_seconds"]) == 0


def test_counters_and_session_split_are_safe_and_isolated():
    generator = MODULE.SyntheticGenerator(seed=2)
    rows = [row for session in range(3) for row in generator.session("ransomware_like", session_number=session, observations=5)]
    assert all(row["cpu_usage_percent"] is None and row["memory_usage_mb"] is None for row in rows)
    assert all(a["file_read_count"] <= b["file_read_count"] for a, b in zip(rows, rows[1:]) if a["simulation_session_id"] == b["simulation_session_id"])
    splits = split_by_session(rows)
    sessions = [{row["simulation_session_id"] for row in records} for records in splits.values()]
    assert not (sessions[0] & sessions[1] or sessions[0] & sessions[2] or sessions[1] & sessions[2])


def test_threshold_crossing_and_recovery_are_recorded():
    engine = ThresholdEngine({"overall_score_threshold": .5, "feature_thresholds": {"file_write_count": 2}})
    crossed = engine.evaluate({"file_write_count": 3}, 5)
    recovered = engine.evaluate({"file_write_count": 0}, 10)
    assert crossed["threshold_exceeded"] and crossed["first_threshold_crossing_offset_seconds"] == 5
    assert crossed["consecutive_threshold_violations"] == 1
    assert recovered["returned_to_normal"] and recovered["consecutive_threshold_violations"] == 0


def test_android_simulator_declares_no_permissions_or_sensitive_apis():
    project = Path(__file__).parents[1] / "AndroidReferenceApp"
    manifest = (project / "app" / "src" / "main" / "AndroidManifest.xml").read_text(encoding="utf-8")
    source = (project / "app" / "src" / "main" / "java" / "org" / "androsem" / "reference" / "MainActivity.kt").read_text(encoding="utf-8")
    assert "uses-permission" not in manifest
    for prohibited in ("SmsManager", "Camera", "MediaRecorder", "LocationManager", "HttpURLConnection", "Socket("):
        assert prohibited not in source


def test_terminal_demo_reports_profile_specific_simulated_activity():
    output = []
    synthetic_cli_main(
        ["--profile", "sms_like", "--apk-name", "chosen-sample.apk", "--observations", "4", "--delay", "0"],
        output_fn=output.append,
        sleeper=lambda _delay: None,
    )
    report = "\n".join(output)
    assert "chosen-sample.apk" in report
    assert "Profile      : sms_like" in report
    assert "simulated_sms_event + " in report
    assert "not an APK scan" in report
    assert "Final cumulative counters:" in report


def test_training_fixture_tree_has_at_least_fifty_inert_samples_per_scenario(tmp_path):
    output = tmp_path / "training"
    generated = create_training_apk_fixtures(output)

    assert len(generated) == len(TRAINING_FAMILIES) * MIN_TRAINING_SAMPLES_PER_FAMILY
    assert (output / "fixtures_manifest.csv").is_file()
    assert "not real or usable model-training data" in (output / "README.txt").read_text()

    for folder_name in TRAINING_FAMILIES.values():
        family_files = sorted((output / folder_name).glob("*.apk"))
        assert len(family_files) >= MIN_TRAINING_SAMPLES_PER_FAMILY
        assert len({path.name for path in family_files}) == len(family_files)
        with zipfile.ZipFile(family_files[0]) as package:
            assert "classes.dex" not in package.namelist()
            metadata = json.loads(package.read("assets/fixture_metadata.json"))
            assert metadata["installable"] is False
            assert metadata["usable_for_model_training"] is False
