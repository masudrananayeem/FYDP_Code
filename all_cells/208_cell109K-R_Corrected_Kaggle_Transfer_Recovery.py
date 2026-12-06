# ============================================================
# BI-EDE | Cell 109K-R
# Corrected Kaggle Transfer Recovery
# Verify extracted backup contents and frozen inputs
# ============================================================

import json
import hashlib
import shutil
import pandas as pd
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")

def sha109(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# 1. Locate transfer root

matches = list(
    INPUT.rglob("definitive_transfer_manifest.json")
)

assert len(matches) == 1

ROOT = matches[0].parent

transfer109 = json.loads(
    matches[0].read_text()
)

assert len(transfer109["files"]) == 82

# 2. Extracted backup mappings

extracted109 = {
    "BI-EDE_Cell101_Protocol_20261130T201049_790780Z.zip":
        "definitive_protocol_v1",

    "BI-EDE_Cell102_Retention_20261130T201306_072936Z.zip":
        "checkpoint_retention_v1",

    "BI-EDE_Cell103_Preflight_20261130T201630_728959Z.zip":
        "definitive_preflight_v1",

    "BI-EDE_Cell104_Runner_20261130T202124_679129Z.zip":
        "definitive_runner_v1"
}

# 3. Verify direct files

verified109 = []

for name, expected in transfer109["files"].items():

    if name in extracted109:
        continue

    p = ROOT / name

    assert p.is_file(), name
    assert sha109(p) == expected, name

    verified109.append(name)

assert len(verified109) == 78

print("Direct file integrity: 78/78 PASS")

# 4. Verify extracted backup contents

archive_checks109 = {}

for archive_name, canonical_folder in extracted109.items():

    extracted_folder = (
        ROOT / Path(archive_name).stem
    )

    assert extracted_folder.is_dir()

    prefix = canonical_folder + "/"

    expected_members = {
        name[len(prefix):]: expected

        for name, expected in
        transfer109["files"].items()

        if name.startswith(prefix)
    }

    assert len(expected_members) > 0

    for member, expected in expected_members.items():

        p = extracted_folder / member

        assert p.is_file(), str(p)
        assert sha109(p) == expected, str(p)

    archive_checks109[archive_name] = {
        "verified_members": len(expected_members),
        "content_integrity": "PASS",
        "original_zip_hash_verifiable": False
    }

    print(
        archive_name,
        "| Members:", len(expected_members),
        "| PASS"
    )

assert len(archive_checks109) == 4

print("Extracted backup content integrity: 4/4 PASS")

# 5. Locate development datasets

def unique109(paths, name):

    paths = list(set(paths))

    assert len(paths) == 1, (
        name,
        [str(p) for p in paths]
    )

    return paths[0]

DATA = unique109(
    [
        p.parent
        for p in INPUT.rglob("release_info.json")
        if (p.parent / "manifest.csv").is_file()
        and "bi-ede-source-development" in p.parts
    ],
    "Source development"
)

MASK_RUN = unique109(
    [
        p.parent
        for p in INPUT.rglob(
            "mask_generation_report.json"
        )
        if p.parent.name ==
        "20261130T044749_526056Z"
    ],
    "Original masks"
)

BUNDLE = unique109(
    [
        p.parent.parent
        for p in INPUT.rglob(
            "bundle_integrity.json"
        )
        if p.parent.name == "release"
        and (
            p.parent.parent
            / "pipeline"
            / "fallback_dataset_pipeline.py"
        ).is_file()
    ],
    "Stage 02 bundle"
)

BG = BUNDLE / "backgrounds"
POLICY = BUNDLE / "policy"
PROTO = ROOT / "definitive_protocol_v1"

assert BG.is_dir()
assert POLICY.is_dir()

print("\nDevelopment dataset paths: PASS")

# 6. Verify frozen protocol

protocol_path109 = (
    PROTO / "frozen_training_protocol.json"
)

assert sha109(protocol_path109) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol109 = json.loads(
    protocol_path109.read_text()
)

integrity109 = json.loads(
    (PROTO / "protocol_integrity.json").read_text()
)

for name, expected in integrity109.items():

    assert sha109(PROTO / name) == expected

print("Frozen protocol integrity: PASS")

# 7. Remap Colab paths to Kaggle paths
# Original frozen protocol remains unchanged.

OLD_ROOT109 = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

OLD_BUNDLE109 = Path(
    "/root/.cache/kagglehub/datasets/"
    "mdmahamudulhanhv/"
    "bi-ede-stage02-development-release/versions/1"
)

inputs109 = {}

for name, item in protocol109["input_artifacts"].items():

    old_path = Path(item["path"])

    if old_path.is_relative_to(OLD_ROOT109):

        path = ROOT / old_path.relative_to(
            OLD_ROOT109
        )

    elif old_path.is_relative_to(OLD_BUNDLE109):

        path = BUNDLE / old_path.relative_to(
            OLD_BUNDLE109
        )

    else:

        raise RuntimeError(
            f"Unrecognized frozen path: {old_path}"
        )

    # The pilot search plan is not part of the
    # transferred executable artifacts.
    # Its frozen hash remains in the protocol.

    if name == "hyperparameter_search_plan" and not path.exists():

        print(name, "| NOT TRANSFERRED")
        continue

    assert path.is_file(), path

    assert sha109(path) == item["sha256"], name

    inputs109[name] = path

    print(name, "| PASS")

# 8. Verify registry and development population

registry109 = pd.read_csv(
    PROTO / "run_registry.csv"
)

assert len(registry109) == 30
assert registry109.run_id.is_unique

for row in registry109.itertuples(index=False):

    assert sha109(
        PROTO / row.config_path
    ) == row.config_sha256

convnext109 = registry109[
    registry109.backbone == "convnext_tiny"
].copy()

assert len(convnext109) == 9

manifest109 = pd.read_csv(
    inputs109["revised_mask_manifest"]
)

assert len(manifest109) == 2504
assert manifest109.file_id.is_unique

assert manifest109.proposed_split.value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

print("\nRegistry integrity: 30/30 PASS")
print("Proposed Kaggle allocation: 9 ConvNeXt runs")
print("Development population: PASS")

# 9. Save recovery evidence

REPORT109 = WORK / "BI-EDE_Kaggle_Preflight"
REPORT109.mkdir(exist_ok=True)

report109 = {
    "direct_files_verified": 78,
    "direct_file_hash_mismatches": 0,

    "extracted_backup_verification":
        archive_checks109,

    "original_archive_hashes_verifiable": False,

    "protocol_sha256": sha109(protocol_path109),

    "remapped_inputs": {
        name: str(path)
        for name, path in inputs109.items()
    },

    "not_transferred_inputs": sorted(
        set(protocol109["input_artifacts"])
        - set(inputs109)
    ),

    "source_root": str(DATA),
    "mask_root": str(MASK_RUN),
    "stage02_bundle": str(BUNDLE),
    "research_root": str(ROOT),

    "planned_kaggle_run_ids":
        convnext109.run_id.tolist(),

    "runtime_integration_pending": True,
    "training_started": False,
    "test_data_accessed": False
}

report_path109 = (
    REPORT109 / "transfer_recovery_report.json"
)

report_path109.write_text(
    json.dumps(report109, indent=2)
)

print("\nRECOVERED PATHS")
print("ROOT:", ROOT)
print("DATA:", DATA)
print("MASK_RUN:", MASK_RUN)
print("BUNDLE:", BUNDLE)

print("\nRecovery report:", report_path109)
print("Report SHA256:", sha109(report_path109))

print(
    "Working storage free GiB:",
    round(
        shutil.disk_usage(WORK).free / 1024**3,
        2
    )
)

print("\nSTATUS: CELL 109K-R COMPLETE")
print("DIRECT FILE INTEGRITY: 78/78 PASS")
print("EXTRACTED BACKUP CONTENTS: 4/4 PASS")
print("FROZEN PROTOCOL: PRESERVED")
print("REGISTRY: 30/30 VERIFIED")
print("DEVELOPMENT PATHS: RECOVERED")
print("RUNTIME INTEGRATION: PENDING")
print("KAGGLE TRAINING: NOT STARTED")
print("TEST DATA: LOCKED")
