# AndroSem Dataset Integration Audit

**Audit scope:** read-only inspection of the current APK directory layout,
preprocessing/data-loader code, configuration examples, and relevant tests.
**No APK was opened as an archive, installed, executed, decompiled, or uploaded.**
No raw data, source code, or configuration was modified. No model training or
feature extraction was started.

## Executive summary

The repository can recursively discover APK files in the supplied
`DataSet/Raw/` hierarchy, but recursive discovery does **not** infer labels or
malware families. The label-aware pipeline requires an authoritative metadata
CSV/JSON with a record for each APK. That metadata file and a generated
manifest are currently absent.

Observed tree contents:

- **1,035 files with `.apk` extension** (extension-based inventory only; ZIP
  validity, SHA-256 uniqueness, and APK integrity were not checked).
- **710 benign-path APKs:** 500 under `Benign/benign_2015/`, 210 under
  `Benign/Benign_2016/`.
- **325 malware-path APKs:** 104 under `malware/adware/`, 112 under
  `malware/Scareware/`, and 109 under `malware/SMSmalware/`.
- **32 malware leaf-family directories**, with 4–17 APK paths per directory.
  The smallest observed directories include `adware/selfmite` (4) and
  `Scareware/android.spy.277` (6). These are path-based candidate family
  counts, not source-label verification.
- No non-APK files were found in `DataSet/Raw/` in the inspected tree. No
  `source_labels.csv` or generated manifest was found in the repository's
  dataset metadata location.

**Conclusion:** the current real-data pipeline can process this corpus without
source-code changes **once** authoritative per-APK labels/families and a
supported dataset identifier are provided. It cannot safely create
ablation-ready records from this directory tree alone. The folder names are
not automatically converted into training labels.

## 1. Observed dataset layout

```text
DataSet/
└── Raw/
    ├── Benign/
    │   ├── benign_2015/           # 500 .apk paths
    │   └── Benign_2016/           # 210 .apk paths
    └── malware/
        ├── adware/                # 104 APK paths; 10 leaf directories
        │   ├── dowgin/            # 10
        │   ├── edwin/             # 10
        │   ├── feiwo/             # 15
        │   ├── gooligan/          # 14
        │   ├── kemoge/            # 11
        │   ├── koodous/           # 10
        │   ├── mobidash/          # 10
        │   ├── selfmite/          # 4
        │   ├── shuanet/           # 10
        │   └── youmi/             # 10
        ├── Scareware/             # 112 APK paths; 11 leaf directories
        │   ├── AndroidDefender/   # 17
        │   ├── android.spy.277/   # 6
        │   ├── AvForAndroid/      # 10
        │   ├── avPass/            # 10
        │   ├── fakeApp/           # 10
        │   ├── fakeApp_AL/        # 11
        │   ├── fakeAV/            # 10
        │   ├── fakeJobOffer/      # 9
        │   ├── faketaoBao/        # 9
        │   ├── penetho/           # 10
        │   └── virusShield/       # 10
        └── SMSmalware/            # 109 APK paths; 11 leaf directories
            ├── BeanBot/           # 9
            ├── Biige/             # 11
            ├── FakeInst/          # 10
            ├── Fakemart/          # 10
            ├── Fakenotify/         # 10
            ├── Jifake/            # 10
            ├── MazarBot/          # 9
            ├── Nandrobox/         # 11
            ├── Plankton/          # 10
            ├── SMSsniffer/        # 9
            └── Zsone/             # 10
```

The names and counts above reflect directory paths and filenames only. This
audit did not verify that each path is a valid APK, that malware/benign labels
are correct, that family names match the source corpus, or that APK contents
are unique.

## 2. Existing preprocessing and data contracts

### APK discovery and raw root

`local_client_script/Batch_preprocess_apks.py` defines `find_all_apks()` using
`Path.rglob("*")`, filters files by `.apk` suffix case-insensitively, and sorts
paths. It is recursive and can discover the current nested layout when passed
`DataSet/Raw` explicitly.

The batch command's default root is
`local_client_script/data/APKs` (uppercase `APKs`), not `DataSet/Raw`. The
repository has a `dataset_preparation.example.json` pointing to
`local_client_script/data/apks` (lowercase `apks`) and `Drebin`. Linux paths
are case-sensitive. Use an explicit dataset-root argument rather than that
example configuration for the current corpus.

The direct batch command takes APK paths and outputs hash-addressed extraction
folders, but when used without labelled manifest records it does not produce
the source labels/family metadata required by the real-feature loader and
ablation runner.

### Label-aware preparation and family assignment

`local_client_script/extension/real_data.py` also discovers all `.apk` files
recursively. Its manifest preparation requires metadata for every APK and
matches metadata to files by:

1. Relative path (recommended; unique and unambiguous),
2. Absolute path,
3. Unique filename, or
4. A sample identifier equal to the computed SHA-256.

The source metadata must contain a label and family. The code accepts aliases
for some fields, but a stable CSV contract is recommended:

```csv
sample_id,relative_path,label,family,dataset
source-id-1,Benign/benign_2015/<file>.apk,benign,Benign,<supported-source-tag>
source-id-2,malware/adware/dowgin/<file>.apk,malware,adware/dowgin,<supported-source-tag>
```

These are field-shape examples only, not actual labels or samples. The dataset
source documentation and accepted values in this checkout are:

```text
CIC-AndMal2017
Drebin
CIC-MalDroid2020
AndroZoo
```

The literal identifier `CICMalAnal2017` is **not** in the current accepted
source list. Do not assume it is interchangeable with `CIC-AndMal2017`. Confirm
the corpus's canonical source name from its provenance. If it is the official
CIC-AndMal2017 corpus, use `CIC-AndMal2017` as the CLI tag; otherwise, the
current CLI will reject the literal unknown source until the owner approves a
configuration/code change.

The metadata builder does **not** infer labels or families from directory
names. For a manually curated metadata file, the directory tree suggests this
candidate mapping, which must be checked against authoritative corpus
metadata:

- `Benign/benign_2015/**` and `Benign/Benign_2016/**`: candidate
  `label=benign`, `family=Benign`.
- `malware/<category>/<family>/**`: candidate `label=malware`,
  `family=<category>/<family>` (for example `adware/dowgin`). Keeping the
  category prefix avoids accidental family-name collisions across categories.
- Do not use the broad category (`adware`, `Scareware`, or `SMSmalware`) as
  every APK's family if the aim is family-level open-set evaluation.
- Prefer official source labels/family values over these path-derived
  candidates. Preserve the family string consistently in every record.

Accepted binary labels are `benign` and `malware`. Benign records should use
family `Benign` (the validation code also permits explicit `none` or `unknown`
markers, but `Benign` is the coherent choice for these samples). For malware,
the ablation loader maps `label=malware` to the record's `family` as the
multiclass target. The separate `family` field also drives family grouping and
LOFO holdout selection.

### Extracted feature records and output layout

The label-aware command's expected/generated layout is:

```text
DataSet/Raw/                                  # input APKs; leave untouched
local_client_script/data/metadata/
  source_labels.csv                           # must be prepared from source labels
  manifest.json                               # generated and validated
  dataset_statistics.json                     # optional audit output
local_client_script/data/preproc/
  <sha256>/
    raw.apk                                    # pipeline copy, not the source file
    status.json
    feature_record.json
    apktool.log
    jadx.log
    apktool_out/
    java_src/
    strings.txt
local_client_script/data/processed/
  fused_features/
    <sha256>-<sample-id>.json                  # source labels + static features
  semantic_features/                           # optional; separate semantic records
    <sha256>.json
```

The persisted static record includes `apk_hash`/`sha256`, `label`, `family`,
`dataset`, original source metadata, named `static_features`, ordered
`features`/`feature_names`, strings, manifest/components, code signals,
`semantic_status`, and extraction coverage. Following the Phase 7 fix,
boolean values in the numeric feature map and corresponding vector are
serialized consistently as numeric 0/1.

For static-only preprocessing, no LLM endpoint is needed and records retain
`semantic_status: "missing"`. A semantic or fused ablation later requires
successfully parsed semantic records for each used APK, matched by SHA-256.
The loader supports JSON records (single object, array, `records`/`samples`
wrapper, or directory of JSON files), not CSV feature records.

## 3. Compatibility analysis

| Requirement | Finding | Status |
|---|---|---|
| Recursive APK discovery | Both raw directory discovery and manifest preparation use recursive traversal. | Compatible |
| Current root path | Pass `DataSet/Raw`; neither the batch default nor example config points there. | Explicit argument required |
| Directory case/names | `Benign` and `malware` case variations do not block recursive discovery. | Compatible for discovery |
| Binary labels | Must be `benign`/`malware`; no folder-based label inference occurs. | Source metadata missing |
| Family-level labels | Supported through explicit `family`; malware family names become multiclass labels and LOFO groups. | Supported if curated |
| APK integrity/hash | Preparation computes SHA-256 and checks ZIP/APK manifest; this audit did not run those checks. | Not verified |
| Preprocessing output | `real_data extract` creates labelled JSON records in the requested output directory. | Compatible after manifest preparation |
| Static numeric compatibility | Phase 7 normalizes producer booleans and preserves vector order. | Code-path fix present |
| Semantic input | Optional for static preprocessing; semantic B/C require parsed, matching records. | Needs local trusted inference for semantic study |
| Current corpus source tag | `CICMalAnal2017` is not an accepted literal; accepted list includes `CIC-AndMal2017`. | Confirm canonical source |
| Existing config | Example targets a different root, metadata path, and dataset tag (`Drebin`). | Not directly reusable |

### Can this dataset be processed now without code/config changes?

**Not as an ablation-ready labelled dataset today.** There is no source-label
CSV and no manifest. The pipeline will not assign `benign` or `malware`, nor
will it choose a malware family from the directory structure. Running the
unlabelled batch preprocessor could extract APK features, but would not produce
the source-labelled records needed by `ablation.py`.

**After authoritative labels/family metadata are provided:** the recursive,
manifest-driven static pipeline can process the current tree with explicit
paths and no source-code changes, provided the actual dataset identity is
represented by one of the currently supported source tags. The literal
`CICMalAnal2017` value is currently unsupported. If it is not canonically
`CIC-AndMal2017`, a supported-source configuration/code change would need
approval before manifest generation.

The directory layout is suggestive but not proof that the extracted APK files
match the named families or binary classes. Source-provided metadata must
remain authoritative.

## 4. Missing datasets and class balance

The inspected tree currently contains one benign source layout and three
malware category layouts. The user noted that additional benign and malware
datasets will be obtained later; they are not represented in this observed
tree.

Observed path counts have an overall benign-to-malware ratio of approximately
**2.18:1** (710 vs. 325). For multiclass family evaluation, the imbalance is
more pronounced: 710 benign samples form one classifier family under the
recommended `Benign` mapping, while each of the 32 malware family directories
has only 4–17 APK paths. A majority of malware families have around ten paths.

These counts are not yet unique valid APK counts: duplicates and archive
corruption have not been checked. The current LOFO splitter can technically
make non-empty family partitions at four records per known family under its
default ratios, but `adware/selfmite` is exactly at that floor before invalid
or duplicate APKs are removed. This is a feasibility floor, not adequate
statistical power. Validate and deduplicate first, then inspect post-validation
per-family counts. Use more samples or a justified fold subset if any family
falls below the needed split sizes; do not silently merge distinct source
families.

Adding future datasets requires harmonizing label/family naming without losing
source identity. Keep a `dataset` column/field for provenance. Avoid repeated
APK content across sources and do not allow duplicate SHA-256 records to
appear more than once or cross splits.

## 5. Dependencies and configuration

### Static preprocessing

The label/manifest utilities use Python standard-library functionality. The
existing `.venv` is Python 3.12.3. The required external executables are
available on this host:

- APKTool: `/usr/bin/apktool`, version `2.7.0-dirty`.
- JADX: `/usr/local/bin/jadx`, version `1.5.7`.

The CLI allows explicit `--apktool`, `--jadx`, `--apktool-timeout`,
`--jadx-timeout`, `--preproc-root`, `--output`, and `--small-batch` paths or
settings. No additional Python package installation is indicated for static
preprocessing. No commands in this audit installed or upgraded packages.

### Semantic extraction and model execution

Static feature extraction does not require the LLM service. Optional semantic
extraction requires a reachable, trusted AndroSem `/generate` endpoint; the
client uses the installed `requests` library. Do not direct it to a third-party
endpoint: semantic prompts include APK-derived strings and metadata. The
current server configuration references local Qwen/LoRA paths, while this
environment lacks `peft`, `bitsandbytes`, and `accelerate`; real LLM inference
is therefore not established by this audit. No endpoint was contacted.

The ablation runner later requires PyTorch, present in the existing virtual
environment according to the prior environment audit. This audit did not
train a model or execute ablation.

### Existing configuration

`local_client_script/data/metadata/dataset_preparation.example.json` currently
specifies:

```json
{
  "dataset_root": "local_client_script/data/apks",
  "dataset_source": "Drebin",
  "metadata_path": "local_client_script/data/metadata/source_labels.csv",
  "manifest_path": "local_client_script/data/metadata/manifest.json"
}
```

It is an example, not a config for `DataSet/Raw`: the root and source differ,
and its referenced label CSV is absent. Do not overwrite or repurpose it
without approval; pass explicit arguments or prepare a separate config after
the source identifier is confirmed.

## 6. Safe, reproducible preprocessing procedure

1. Preserve `DataSet/Raw/` unchanged. Obtain the authoritative source label
   metadata and confirm corpus name/version and license/access conditions.
2. Create a separate CSV with one row per APK, keyed by its relative path from
   `DataSet/Raw/`. Include `sample_id`, `relative_path`, binary `label`,
   `family`, and supported `dataset` tag. Use source-authoritative malware
   family names. Use `Benign` as the benign family for the current cohort,
   unless the experimental protocol intentionally defines otherwise.
3. Review metadata coverage before invoking preprocessing. Every discovered
   APK must map to exactly one metadata row, with no repeated paths, IDs, or
   hashes. Do not infer labels from folders without validating them against
   the source's label manifest.
4. Confirm the dataset identifier. If the corpus is indeed
   `CIC-AndMal2017`, use that accepted identifier. If the canonical
   `CICMalAnal2017` identity is different, stop and request an approved source
   identifier before proceeding.
5. Generate and validate the manifest. This reads APKs as ZIP archives for
   integrity checks and computes hashes, but does not install or execute them.
6. Create a separate, stratified smoke manifest from already-curated manifest
   rows (not from raw APK contents), with a small number of benign and malware
   examples and at least one path from each malware category. Run extraction
   to fresh, separate `preproc` and `processed` directories. The normal
   `--small-batch N` option takes the first N sorted manifest records; those
   may all be benign, so it is not automatically stratified.
7. Inspect `status.json`, APKTool/JADX logs, feature coverage, label/family
   preservation, and duplicate hashes. Only if the smoke run is acceptable,
   preprocess the full manifest to the intended real-data output directory.
8. For semantic work, configure a local trusted inference service. The LLM
   receives derived static evidence, not the APK file; keep the endpoint local
   and do not upload APK samples or derived evidence externally. Validate
   semantic record status/schema/hash coverage before fused ablation.
9. Run model experiments only after the user separately approves. This audit
   did not authorize or start training.

### Future manifest preparation command

First prepare `source_labels.csv` from the official source labels; the
following command assumes that file is complete and the canonical supported
identifier has been confirmed:

```bash
.venv/bin/python -m local_client_script.extension.real_data prepare \
  --dataset-root DataSet/Raw \
  --dataset-source CIC-AndMal2017 \
  --metadata local_client_script/data/metadata/source_labels.csv \
  --output local_client_script/data/metadata/cicmalanal2017_manifest.json

.venv/bin/python -m local_client_script.extension.real_data validate \
  local_client_script/data/metadata/cicmalanal2017_manifest.json

.venv/bin/python -m local_client_script.extension.real_data stats \
  local_client_script/data/metadata/cicmalanal2017_manifest.json \
  --output local_client_script/data/metadata/cicmalanal2017_statistics.json
```

If `CIC-AndMal2017` is not the verified canonical tag for these files, **do not
run that command**; the current code will reject an unsupported tag and the
owner must approve the correct source identifier.

### Future stratified smoke-manifest example

After preparing the full authoritative manifest, the following standard
library snippet writes a *separate* five-row smoke manifest. It selects by
already-labelled manifest values and paths and verifies expected labels; it
does not touch APK files or infer labels. Adjust paths only if the actual
verified family metadata differs.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

source = Path("local_client_script/data/metadata/cicmalanal2017_manifest.json")
target = Path("local_client_script/data/metadata/cicmalanal2017_smoke_manifest.json")
records = json.loads(source.read_text(encoding="utf-8"))
selectors = (
    ("Benign/benign_2015/", "benign"),
    ("Benign/Benign_2016/", "benign"),
    ("malware/adware/", "malware"),
    ("malware/Scareware/", "malware"),
    ("malware/SMSmalware/", "malware"),
)
selected = []
for prefix, expected_label in selectors:
    record = next(
        (row for row in records
         if row["relative_path"].startswith(prefix)
         and row["label"].lower() == expected_label),
        None,
    )
    if record is None:
        raise SystemExit(f"No source-labelled record found for {prefix} / {expected_label}")
    selected.append(record)
target.write_text(json.dumps(selected, indent=2), encoding="utf-8")
print(f"Wrote {len(selected)} curated smoke rows to {target}")
PY
```

### Future controlled static preprocessing commands

Run first against the separate smoke manifest and fresh output locations.
These commands invoke APKTool/JADX on the selected APKs for static parsing
only; no APK is installed or executed.

```bash
.venv/bin/python -m local_client_script.extension.real_data extract \
  local_client_script/data/metadata/cicmalanal2017_smoke_manifest.json \
  --preproc-root local_client_script/data/preproc/cicmalanal2017-smoke \
  --output local_client_script/data/processed/cicmalanal2017-smoke/fused_features \
  --apktool /usr/bin/apktool \
  --jadx /usr/local/bin/jadx \
  --apktool-timeout 600 \
  --jadx-timeout 1800
```

After reviewing that run, use the full curated manifest and new, distinct
output paths. Do not reuse the smoke output as the full corpus output:

```bash
.venv/bin/python -m local_client_script.extension.real_data extract \
  local_client_script/data/metadata/cicmalanal2017_manifest.json \
  --preproc-root local_client_script/data/preproc/cicmalanal2017 \
  --output local_client_script/data/processed/cicmalanal2017/fused_features \
  --apktool /usr/bin/apktool \
  --jadx /usr/local/bin/jadx \
  --apktool-timeout 600 \
  --jadx-timeout 1800
```

These commands were **not run** in this audit. The `cicmalanal2017` output
directory names are examples and are not an assertion that the unsupported
dataset source tag is valid.

## 7. Missing components and required changes

### Missing inputs

- Authoritative source-label file covering every APK.
- Verified family labels and documented mapping for benign samples.
- Confirmed canonical dataset/source identifier accepted by this repository.
- A generated, validated manifest with APK hashes and duplicate detection.
- Additional datasets expected by the broader research plan; they have not
  yet been included in this tree.
- For semantic ablations, locally available/configured genuine inference
  service and successful semantic records for every evaluated sample.

### Code/configuration changes

- **No code change is required** to recursively discover the observed `.apk`
  files or to preserve explicit family labels from a valid manifest.
- **Do not change source or existing configuration during this audit.**
- If `CICMalAnal2017` is the intended canonical corpus name and is distinct
  from the currently supported `CIC-AndMal2017`, an approved supported-source
  addition/configuration update will be required. Do not disguise one source
  as another.
- The example config is not suitable for this data root and should remain
  untouched until explicit approval to create a separate dataset config.

## 8. Audit evidence and limits

Read-only checks performed:

- Listed directory names under `DataSet/Raw/`.
- Counted file paths with case-insensitive `.apk` extensions and grouped them
  by directory.
- Searched for source-label CSV and dataset manifest files in `DataSet/` and
  `local_client_script/data/metadata/`.
- Inspected recursive discovery, manifest metadata matching, static record
  schema, ablation loader, semantic integration, example configuration, and
  related tests.
- Checked Python version and APKTool/JADX availability/version.

Observed environment facts:

```text
Python 3.12.3
APKTool /usr/bin/apktool 2.7.0-dirty
JADX /usr/local/bin/jadx 1.5.7
```

Not verified in this audit:

- APK ZIP integrity or SHA-256 hashes.
- Whether each `.apk` file is a valid Android APK.
- Duplicate APK contents.
- Truth/correctness of labels and family assignments.
- APKTool/JADX operation on actual samples.
- LLM inference or semantic outputs.
- Any classifier training or ablation result.

## 9. Recommended next steps

1. Confirm the official dataset name and provenance (`CICMalAnal2017` versus
   the currently supported `CIC-AndMal2017`).
2. Obtain the official metadata mapping each APK path/hash to `benign` or
   `malware` and the malware family. Do not use folder names as labels without
   source confirmation.
3. Build `source_labels.csv` using paths relative to `DataSet/Raw/`; use a
   unique full family label, preferably category-qualified if that matches
   source taxonomy.
4. Prepare, validate, and review manifest statistics. Deduplicate and confirm
   post-validation per-family counts before extracting the full corpus.
5. Run the separate five-record, stratified smoke extraction, then full static
   extraction only after reviewing smoke errors and coverage.
6. Keep static-only records as the valid A input. Run B/C only after genuine
   local semantic inference has produced parsed records with matching SHA-256
   coverage.
7. Ask for approval before any code/configuration changes or model training.

