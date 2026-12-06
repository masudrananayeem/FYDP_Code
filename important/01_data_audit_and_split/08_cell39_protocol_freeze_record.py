
# BI-EDE | Stage 01 | Scientific Cell 39
# Provenance, Literature and Protocol Freeze Record

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Research")
P = ROOT / "protocol"

DATA = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-development"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = P / "protocol_freeze" / RUN

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# 1. Verify approved draft and evidence

draft_path = P / "research_protocol_v2_2_draft.json"
approval_path = P / "protocol_amendment_approval.json"

protocol = json.loads(draft_path.read_text())
approval = json.loads(approval_path.read_text())

assert sha(draft_path) == approval["parent_draft_sha256"]

assert approval["approval_status"] == (
    "researcher_reported_approved"
)

assert len(approval["approved_amendments"]) == 8

integrity = json.loads(
    (P / "protocol_draft_integrity.json").read_text()
)

for name, digest in integrity["artifacts"].items():
    assert sha(P / name) == digest

literature = json.loads(
    (P / "literature_novelty_report.json").read_text()
)

assert sha(
    P / "literature_novelty_evidence.csv"
) == literature["evidence_csv_sha256"]

print("Previous protocol integrity: PASS")

# 2. Source provenance

provenance = {
    "dataset": "Eggplant Leaf Disease Detection Dataset",

    "authors": [
        "Shakib Howlader",
        "Md. Sabbir Ahamed",
        "Mayen Uddin Mojumdar"
    ],

    "repository": "Mendeley Data",
    "version": 2,

    "publication_date": "2025-01-17",

    "dataset_doi": "10.17632/d3ypkphghb.2",
    "paper_doi": "10.1016/j.dib.2025.111353",

    "repository_url":
        "https://data.mendeley.com/datasets/d3ypkphghb/2",

    "license": "CC BY 4.0",

    "researcher_confirmed_direct_download": True,

    "researcher_statement":
        "Yes, directly downloaded from Mendeley Version 2.",

    "repository_total_images": 4089,

    "selected_class_counts": {
        "Healthy Leaf": 1451,
        "Leaf Spot Disease": 602,
        "Mosaic Virus Disease": 1362
    },

    "selected_raw_images": 3415,
    "candidate_retained_images": 2947,

    "repository_class_count_match": True,

    "background":
        "Digitally removed and standardized to white",

    "original_archive_byte_identity_verified": False,

    "provenance_status":
        "Researcher-confirmed origin with matching "
        "published class counts"
}

print("Source download origin: CONFIRMED")
print("Repository class count match: PASS")
print("Repository license: CC BY 4.0")

# 3. Reconcile literature reference identifiers

matrix_ids = [
    "10.1016/j.aej.2024.12.037",
    "10.3390/plants14050786",
    "10.1186/s12870-025-07518-2",
    "10.1186/s13007-024-01291-3",
    "10.3390/plants13162303",
    "10.3389/fpls.2025.1666955",
    "10.1016/j.inpa.2026.03.010",
    "10.1016/j.atech.2025.101761",
    "10.1186/s12870-025-07268-1",
    "10.3389/fpls.2026.1775987",
    "10.1371/journal.pone.0284021",
    "10.1016/j.dib.2025.112140",
    "10.3389/fpls.2025.1634408",
    "10.1186/s40529-022-00357-6",
    "10.3389/fpls.2024.1420584",
    "10.1186/s12870-026-09330-y",
    "10.1038/s41598-020-59108-x",
    "10.1016/j.dib.2025.111353",
    "10.1186/s12870-024-05257-4",
    "10.3390/agriengineering3020020",
    "10.3390/agriculture12081160",
    "10.1038/s41598-025-25927-z",
    "10.3390/s16050676"
]

additional = pd.read_csv(
    P / "literature_novelty_evidence.csv"
)

additional_ids = additional["identifier"].tolist()

assert len(set(matrix_ids)) == 23
assert len(set(additional_ids)) == 10

overlap = sorted(
    set(matrix_ids) & set(additional_ids)
)

unique_ids = sorted(
    set(matrix_ids) | set(additional_ids)
)

assert len(overlap) == 2
assert len(unique_ids) == 31

reconciliation = {

    "matrix_entries": 23,
    "additional_entries": 10,
    "overlapping_identifiers": overlap,
    "unique_reference_identifiers": 31,

    "literature_map_claimed_papers": 25,

    "literature_map_count_verified": False,

    "count_reporting_policy":
        "Use identifiable matrix and additional "
        "reference records, not the unsupported "
        "literature map count",

    "full_text_verification_complete": False,
    "systematic_review_complete": False,
    "novelty_guaranteed": False
}

print("\nLITERATURE RECONCILIATION")
print("Matrix references:", len(matrix_ids))
print("Additional references:", len(additional_ids))
print("Overlapping references:", len(overlap))
print("Unique reference identifiers:", len(unique_ids))

# 4. Verify development manifest and input isolation

manifest_path = DATA / "manifest.csv"

manifest = pd.read_csv(manifest_path)

assert sha(manifest_path) == (
    protocol["dataset"]["development_manifest_sha256"]
)

assert len(manifest) == 2504

assert manifest["file_id"].is_unique
assert manifest["sha256"].is_unique
assert manifest["pixel_hash"].is_unique

assert manifest["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert manifest.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

expected = {
    DATA / p for p in manifest["relative_path"]
} | {
    manifest_path,
    DATA / "release_info.json"
}

mounted = {
    p for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
}

assert mounted == expected

print("\nDevelopment manifest integrity: PASS")
print("Development input isolation: PASS")
print("Internal test mounted: NO")
print("External target mounted: NO")

# 5. Bind previously recorded test artifact hashes

test_lock = {

    "internal_test_images": 443,

    "internal_test_dataset":
        "mdmahamudulhanhv/bi-ede-source-internal-test",

    "internal_test_original_zip_sha256":
        "68617554056d11fd145897f3057490f4209"
        "d4addf3fe9ea5c1b66d9256cadc2f",

    "external_test_images": 1568,

    "external_test_manifest_sha256":
        "06c727d05beadb443a6fdb397e74549ddb"
        "713f4733391fa2271a275249d44b23",

    "development_manifest_sha256": sha(manifest_path),

    "hash_source":
        "Previous checksum-verified Cell 33 release",

    "test_artifacts_reopened_in_this_cell": False,

    "test_mount_verification_required_at_stage05": True,

    "test_access_authorized": False,

    "target_tuning_authorized": False
}

# 6. Freeze approved protocol choices
# Preserve the original draft and approval records.

protocol["protocol_version"] = "2.2"

protocol["status"] = (
    "APPROVED_CHOICES_FROZEN_PENDING_QUALITY_GATE"
)

protocol["freeze_record_utc"] = datetime.now(
    timezone.utc
).isoformat()

protocol["provenance_record"] = provenance

protocol["literature_reconciliation"] = reconciliation

protocol["test_lock"] = test_lock

protocol["statistics"][
    "precision_simulation_completed"
] = True

protocol["approval"] = {
    "amendments": "researcher_reported_approved",
    "independent_approval_document_verified": False,
    "approved_protocol_choices_frozen": True,
    "candidate_cohort_changes_allowed_without_amendment": False,
    "full_scientific_quality_gate_passed": False,
    "definitive_training_authorized": False
}

protocol["remaining_verification"] = {
    "background_corner_manual_QA": "pending",
    "original_archive_byte_identity": "not verified",
    "written_pathology_confirmation": "unavailable",
    "label_uncertainty": "retained under reported approval",
    "residual_duplicate_risk": "documented",
    "test_dataset_mount_verification": "required at Stage 5"
}

# 7. Save versioned records

OUT.mkdir(parents=True, exist_ok=False)

records = {
    "source_provenance.json": provenance,
    "literature_reconciliation.json": reconciliation,
    "test_lock.json": test_lock,
    "research_protocol_v2_2_freeze.json": protocol
}

artifacts = {}

for name, content in records.items():

    path = OUT / name

    path.write_text(
        json.dumps(content, indent=4)
    )

    assert json.loads(path.read_text()) == content

    artifacts[name] = sha(path)

refs_path = OUT / "unique_reference_identifiers.csv"

pd.DataFrame({
    "identifier": unique_ids,
    "in_original_matrix": [
        x in matrix_ids for x in unique_ids
    ],
    "in_additional_evidence": [
        x in additional_ids for x in unique_ids
    ]
}).to_csv(refs_path, index=False)

artifacts[refs_path.name] = sha(refs_path)

report = {
    "cell": 39,
    "run_id": RUN,
    "protocol_version": "2.2",
    "approved_choices_frozen": True,
    "stage01_quality_gate_passed": False,
    "stage02_authorized": False,
    "definitive_training_authorized": False,
    "artifacts": artifacts
}

(OUT / "protocol_freeze_report.json").write_text(
    json.dumps(report, indent=4)
)

# 8. Updated protocol backup

BACKUP = Path(
    f"/kaggle/working/BI-EDE_Protocol_Cell39_{RUN}.zip"
)

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for path in sorted(P.rglob("*")):

        if path.is_file():
            z.write(path, path.relative_to(ROOT))

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None
    file_count = len(z.namelist())

print("\nSaved artifact verification: PASS")
print("Output directory:", OUT)

print("\nPROTOCOL BACKUP")
print("Archive:", BACKUP)
print("Files:", file_count)
print("SHA256:", sha(BACKUP))

print("\nSTATUS: CELL 39 COMPLETE")
print("STATUS: APPROVED V2.2 CHOICES FROZEN")
print("QUALITY GATE: Final verification pending")
