# BI-EDE | Scientific Cell 44
# Recovery Amendment and Conditional Stage 01 Release

import json
import hashlib
import zipfile

from pathlib import Path
from datetime import datetime, timezone

OUT = Path("/kaggle/working/BI-EDE_Audit_Recovery")

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# 1. Verify recovery artifacts

recovery_path = OUT / "manifest_recovery_report.json"

recovery = json.loads(recovery_path.read_text())

for name, meta in recovery["artifacts"].items():
    assert sha(OUT / name) == meta["sha256"]

assert recovery["source_retained_images"] == 2947
assert recovery["source_excluded_images"] == 468
assert recovery["external_images"] == 1568

assert recovery["original_inventory_linkage_verified"]
assert recovery["source_partition_reconstructed"]
assert not recovery["source_target_exact_file_overlap"]

print("Recovery artifact integrity: PASS")

# 2. Record additional supervisor approval

amendment = {
    "amendment_id": "09",
    "protocol_version": "2.2",
    "title": "Audit Artifact Loss and Recovery",

    "recorded_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "approval_status": "supervisor_approved_researcher_reported",
    "independent_approval_document_verified": False,

    "missing_original_evidence": "Detailed Cell 26-33 audit artifacts",

    "retained_source_manifest_recovered": True,
    "excluded_source_ids_recovered": True,
    "external_manifest_checksum_verified": True,

    "original_exclusion_reasons_fully_recovered": False,
    "detailed_near_duplicate_evidence_fully_recovered": False,

    "repeat_expensive_duplicate_screening": False,

    "dataset_partition_changed": False,
    "research_methodology_changed": False,

    "disclose_artifact_loss_in_thesis": True
}

amendment_path = OUT / "protocol_amendment_09.json"

amendment_path.write_text(
    json.dumps(amendment, indent=4)
)

print("Amendment 09 approval: RECORDED")

# 3. Conditional Stage 01 release

release = {
    "cell": 44,
    "run_id": RUN,
    "protocol_version": "2.2",

    "approved_amendments": 9,

    "stage01_status": "CONDITIONAL_TECHNICAL_RELEASE",

    "original_unconditional_quality_gate_passed": False,

    "source_only_stage02_preparation_authorized": True,
    "definitive_training_authorized": False,

    "source_train": 1823,
    "source_selection": 445,
    "source_fusion": 236,
    "source_internal_test": 443,
    "target_external_test": 1568,

    "development_manifest_sha256":
        recovery["development_manifest_sha256"],

    "internal_manifest_sha256":
        recovery["internal_manifest_sha256"],

    "external_manifest_sha256":
        "06c727d05beadb443a6fdb397e74549ddb713f4733391fa2271a275249d44b23",

    "backbones": [
        "MobileNetV3-Small",
        "EfficientNet-B0",
        "ConvNeXt-Tiny"
    ],

    "training_regimes": ["T1", "T2", "T3", "T4"],
    "seeds": [42, 123, 2026],
    "planned_definitive_runs": 30,

    "internal_test_access_authorized": False,
    "external_test_access_authorized": False,

    "remaining_limitations": [
        "Unresolved pathological label uncertainty",
        "Fungal subtype equivalence unavailable",
        "Actual plant identifiers unavailable",
        "Residual near-duplicate and leakage risk",
        "Partial loss of original audit evidence",
        "Original source archive byte identity unverified",
        "Incomplete collection metadata",
        "Literature novelty not conclusively established"
    ],

    "recovery_report_sha256": sha(recovery_path),
    "amendment_09_sha256": sha(amendment_path)
}

release_path = OUT / "stage01_conditional_release.json"

release_path.write_text(
    json.dumps(release, indent=4)
)

assert json.loads(release_path.read_text()) == release

# 4. Final recovery milestone backup

BACKUP = Path(
    f"/kaggle/working/BI-EDE_Stage01_Final_Release_{RUN}.zip"
)

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            z.write(path, path.relative_to(OUT))

with zipfile.ZipFile(BACKUP) as z:
    assert z.testzip() is None
    print("Backup files:", len(z.namelist()))

print("\nSaved artifact verification: PASS")
print("Release record:", release_path)
print("Backup:", BACKUP)
print("SHA256:", sha(BACKUP))

print("\nSTATUS: CELL 44 COMPLETE")
print("STAGE 01: CONDITIONAL TECHNICAL RELEASE")
print("STAGE 02 SOURCE-ONLY PREPARATION: AUTHORIZED")
print("DEFINITIVE TRAINING: NOT YET AUTHORIZED")
print("TEST DATA: LOCKED")
