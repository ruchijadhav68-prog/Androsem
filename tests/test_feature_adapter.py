import json
from pathlib import Path

import pytest

from local_client_script.extension.feature_adapter import (
    DEFAULT_FEATURE_SCHEMA,
    FeatureSchema,
    adapt_preprocessed_sample,
    validate_feature_record,
    validate_feature_records,
)


ANDROID_NS = "http://schemas.android.com/apk/res/android"


def write_preprocessed_sample(root: Path, *, semantic: str | None = None) -> Path:
    sample_dir = root / "sample-hash"
    apktool_dir = sample_dir / "apktool_out"
    java_dir = sample_dir / "java_src" / "sources"
    apktool_dir.mkdir(parents=True)
    java_dir.mkdir(parents=True)
    (apktool_dir / "AndroidManifest.xml").write_text(
        f'''<manifest xmlns:android="{ANDROID_NS}" package="com.example.app">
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
            <receiver android:name=".SmsReceiver" android:exported="true">
              <intent-filter>
                <action android:name="android.provider.Telephony.SMS_RECEIVED" />
              </intent-filter>
            </receiver>
          </application>
        </manifest>''',
        encoding="utf-8",
    )
    (sample_dir / "strings.txt").write_text(
        "https://example.test\n192.0.2.1\nsend sms payment\n", encoding="utf-8"
    )
    (java_dir / "MainActivity.java").write_text(
        """class MainActivity {\n"
        "  void run() { SmsManager.sendTextMessage(); Runtime.getRuntime().exec(\"x\"); }\n"
        "}\n""",
        encoding="utf-8",
    )
    if semantic is not None:
        (sample_dir / "semantic_features.json").write_text(semantic, encoding="utf-8")
    return sample_dir


def sample_record():
    return {
        "hash": "sample-hash",
        "category": "Adware",
        "family": "FamilyA",
        "split": "train",
    }


def test_valid_preprocessed_sample_produces_extension_record(tmp_path):
    sample_dir = write_preprocessed_sample(
        tmp_path,
        semantic=json.dumps({"sms_behavior": 0.8, "obfuscation": 0.2}),
    )

    record = adapt_preprocessed_sample(sample_dir, sample_record())

    assert record["apk_hash"] == "sample-hash"
    assert record["label"] == "Adware"
    assert record["family"] == "FamilyA"
    assert record["split"] == "train"
    assert len(record["features"]) == len(DEFAULT_FEATURE_SCHEMA)
    assert record["semantic_status"] == "parsed"
    assert record["semantic_features_available"] is True
    validate_feature_record(record)


def test_feature_vector_is_deterministic(tmp_path):
    sample_dir = write_preprocessed_sample(tmp_path)

    first = adapt_preprocessed_sample(sample_dir, sample_record())
    second = adapt_preprocessed_sample(sample_dir, sample_record())

    assert first["features"] == second["features"]
    assert first["schema_version"] == second["schema_version"]


def test_missing_semantic_input_is_explicit_and_zero_filled(tmp_path):
    sample_dir = write_preprocessed_sample(tmp_path)

    record = adapt_preprocessed_sample(sample_dir, sample_record())
    semantic_definitions = [item for item in DEFAULT_FEATURE_SCHEMA.definitions if item.source == "semantic"]

    assert record["semantic_status"] == "missing"
    assert record["semantic_features_available"] is False
    assert all(record["features"][item.index] == item.default for item in semantic_definitions)


def test_malformed_semantic_json_is_not_treated_as_real_semantics(tmp_path):
    sample_dir = write_preprocessed_sample(tmp_path)

    record = adapt_preprocessed_sample(sample_dir, sample_record(), semantic_input="{not-json")

    assert record["semantic_status"] == "malformed"
    assert record["semantic_features_available"] is False


def test_missing_metadata_is_rejected(tmp_path):
    sample_dir = write_preprocessed_sample(tmp_path)
    record = sample_record()
    del record["family"]

    with pytest.raises(ValueError, match="family"):
        adapt_preprocessed_sample(sample_dir, record)


def test_feature_dimension_consistency_is_validated(tmp_path):
    sample_dir = write_preprocessed_sample(tmp_path)
    first = adapt_preprocessed_sample(sample_dir, sample_record())
    second = dict(first, apk_hash="second", features=first["features"][:-1])

    with pytest.raises(ValueError, match="dimension"):
        validate_feature_records([first, second])


def test_nan_and_infinite_features_are_rejected():
    base = {
        "apk_hash": "sample",
        "label": "Adware",
        "family": "FamilyA",
        "split": "train",
        "features": [0.0] * len(DEFAULT_FEATURE_SCHEMA),
    }

    for invalid in (float("nan"), float("inf"), float("-inf")):
        record = dict(base, features=[invalid] + base["features"][1:])
        with pytest.raises(ValueError, match="NaN or infinite"):
            validate_feature_record(record)


def test_schema_serialization_and_deserialization():
    restored = FeatureSchema.from_json(DEFAULT_FEATURE_SCHEMA.to_json())

    assert restored.to_dict() == DEFAULT_FEATURE_SCHEMA.to_dict()
    assert restored.names == DEFAULT_FEATURE_SCHEMA.names
    assert len(restored) == len(DEFAULT_FEATURE_SCHEMA)
