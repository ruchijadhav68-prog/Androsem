# Phase 3: real APK dataset integration

This phase adds a manifest-driven, static-only bridge for CIC-AndMal2017, Drebin, CIC-MalDroid2020, and AndroZoo. No APK in this workflow is executed. It is opened only as an archive, then processed by the repository's existing `apktool`/`jadx` batch preprocessor.

## Layout

Place downloaded data outside Git under `local_client_script/data/`:

```text
local_client_script/data/
  apks/                       # configurable APK dataset root
    benign/
      benign-app.apk
    malware/
      family-a-app.apk
  metadata/
    source_labels.csv         # authoritative labels from the downloaded corpus
    dataset_preparation.json  # optional preparation config
    manifest.json             # generated, source-labelled manifest
    dataset_statistics.json
  preproc/                    # generated later by static preprocessing
  processed/
    fused_features/           # generated feature records
    semantic_features/        # optional Phase 4 semantic records
```

`data/APKs/` and `data/preproc/` remain available for baseline compatibility. The dataset preparation stage does not copy or move APKs; it records paths relative to the configurable dataset root.

Download CIC-AndMal2017 or CIC-MalDroid2020 from the official CIC distribution, Drebin from its official research distribution, or AndroZoo using a personal research API key. Follow each provider's licence and access requirements. Do not infer or manufacture labels: curate each manifest row from the source's supplied metadata.

## Dependencies

Python standard library is sufficient for validation and manifests. Install `apktool` and `jadx` and place both on `PATH` to preprocess/extract. The existing optional ML dependencies remain necessary for model training, not for dataset validation.

From the repository root:

```bash
python -m local_client_script.extension.real_data availability
python -m local_client_script.extension.real_data sources
python -m local_client_script.extension.real_data prepare \
  --dataset-root local_client_script/data/apks \
  --dataset-source Drebin \
  --metadata local_client_script/data/metadata/source_labels.csv \
  --output local_client_script/data/metadata/manifest.json
python -m local_client_script.extension.real_data hash local_client_script/data/apks/malware/family-a-app.apk
```

An optional JSON configuration can replace the repeated path arguments:

```json
{
  "dataset_root": "local_client_script/data/apks",
  "dataset_source": "Drebin",
  "metadata_path": "local_client_script/data/metadata/source_labels.csv",
  "manifest_path": "local_client_script/data/metadata/manifest.json"
}
```

Run it with:

```bash
python -m local_client_script.extension.real_data prepare --config local_client_script/data/metadata/dataset_preparation.json
```

`ANDROSEM_DATASET_ROOT` can provide the dataset root when `--dataset-root` and `--config` are omitted.

The generated template deliberately leaves `family` and `label` blank. Fill those fields only from authoritative dataset labels. Source metadata may be JSON or CSV and should identify each APK by `relative_path` plus source fields such as `family` and `label`. A curated JSON manifest is an array of records such as:

```json
{"sample_id":"source-id","apk_path":"../apks/malware/example.apk","sha256":"<64 hex chars>","family":"<source family>","label":"malware","dataset":"Drebin","metadata":{"source":"official label file"}}
```

`label` must be `benign` or `malware`; benign rows use `family: "Benign"`. CSV manifests with the same columns are also supported.

## Validate, report, split, and extract

```powershell
python -m local_client_script.extension.real_data validate local_client_script/data/metadata/manifest.json
python -m local_client_script.extension.real_data stats local_client_script/data/metadata/manifest.json --output local_client_script/data/metadata/dataset_statistics.json
python -m local_client_script.extension.real_data split local_client_script/data/metadata/manifest.json --held-out-family "<family>" --output local_client_script/data/metadata/lofo.json
python -m local_client_script.extension.real_data extract local_client_script/data/metadata/manifest.json --preproc-root local_client_script/data/preproc --output local_client_script/data/processed/fused_features --apktool /path/to/apktool --jadx /path/to/jadx --apktool-timeout 600 --jadx-timeout 1800 --small-batch 10
```

Validation checks file presence, ZIP/APK integrity, manifest presence, supplied/computed SHA-256 agreement, duplicate APK content, label/family metadata, and dataset statistics. LOFO splitting delegates to the existing `family_isolated_split`: the selected family is test-only, validation is separate from test, and duplicate hashes across splits are rejected.

`extract` verifies each APK's ZIP members and SHA-256, runs APKTool and JADX with independent timeouts, parses APKTool's decoded manifest, extracts requested permissions, activities/services/receivers, embedded strings/URLs, and Java API/code signals, and saves an explicit feature record. It records per-stage errors and elapsed times in `data/preproc/<sha256>/status.json`; logs, the copied input APK, APKTool output, JADX sources, `strings.txt`, and `feature_record.json` stay together in that hash-addressed directory. The output directory receives a copy of each successful structured record. Original `sample_id`, `label`, `family`, `dataset`, split, and source metadata are carried through without label inference.

Preprocessing resumes by default: a ZIP is re-verified, then a completed result with a matching SHA-256 is reused without rerunning either tool. Use `--force` to redo successful results. The `--small-batch N` option (alias `--limit N`) bounds a run to the first N manifest rows. Tool paths may be executable names on `PATH` or absolute paths. Tool-not-found, timeout, invalid ZIP, bad decoded manifest, and decompiler errors are written per APK and are counted in the command's JSON summary; a failed stage never becomes a successful all-zero record.

The equivalent unlabelled directory mode is also available:

```bash
python -m local_client_script.Batch_preprocess_apks local_client_script/data/apks local_client_script/data/preproc --apktool /path/to/apktool --jadx /path/to/jadx --small-batch 10
```

### Example structured feature record

The persisted JSON includes the following fields (feature vectors are omitted from this abbreviated example):

```json
{
  "record_version": "1.0",
  "apk_hash": "<64-character SHA-256>",
  "sample_id": "source-row-17",
  "label": "malware",
  "family": "FamilyFromSourceLabels",
  "dataset": "Drebin",
  "requested_permissions": [
    "android.permission.INTERNET",
    "android.permission.SEND_SMS"
  ],
  "components": {
    "activities": [".MainActivity"],
    "services": [".SyncService"],
    "receivers": [".SmsReceiver"]
  },
  "strings": ["endpoint=https://example.test/api"],
  "urls": ["https://example.test/api"],
  "code_signals": {
    "api_calls": {
      "SmsManager": 1,
      "sendTextMessage": 1,
      "HttpURLConnection": 1,
      "Runtime.exec": 1
    },
    "sms_api_count": 2,
    "network_api_count": 1,
    "command_exec_count": 1,
    "decompiled_source_files": 1
  },
  "semantic_status": "missing",
  "extraction_coverage": {
    "zip_integrity": true,
    "sha256": true,
    "apktool": true,
    "jadx": true,
    "manifest": true,
    "permissions": true,
    "components": true,
    "strings": true,
    "urls": true,
    "code_signals": true
  }
}
```

The full command summary reports total, successful, failed, resumed APK counts and feature coverage; per-APK failures are available in its results array and the corresponding `status.json`.

## Limits and Phase 4

No real APKs are bundled in this repository checkout, so its tests use safe synthetic ZIP fixtures and fake APKTool/JADX executables; synthetic test results do not establish success rates on a real corpus. APKTool/JADX outputs are best-effort for unsupported, damaged, packed, or heavily obfuscated APKs. String and API extraction is heuristic (including regex matches, not a complete API call graph); binary resources and obfuscated code can hide features. This static pipeline does not inspect runtime behavior, execute APKs or decompiled code, verify APK signatures, or establish that a sample is benign or malicious. Follow source-specific licence and access restrictions. Phase 4 should run a documented, source-labelled experiment: curate the official manifests, execute a held-out-family protocol, fit thresholds on validation only, then report test results with provenance and error analysis.
