
# BI-EDE | Stage 01 | Scientific Cell 41
# Technical Closeout and Quality Gate Record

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

FREEZE = P / (
    "protocol_freeze/20261129T215843_422143Z"
)

QA = ROOT / (
    "background_corner_qa/"
    "20261129T220006_654404Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "stage01_closeout" / RUN

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify frozen protocol

freeze_report = json.loads(
    (FREEZE / "protocol_freeze_report.json")
    .read_text()
)

for name, digest in freeze_report["artifacts"].items():
    assert sha(FREEZE / name) == digest

protocol = json.loads(
    (FREEZE / "research_protocol_v2_2_freeze.json")
    .read_text()
)

approval = json.loads(
    (P / "protocol_amendment_approval.json")
    .read_text()
)

assert approval["approval_status"] == (
    "researcher_reported_approved"
)

assert len(approval["approved_amendments"]) == 8

print("Protocol integrity: PASS")
print("Amendment approval record: PASS")

# 2. Verify background QA artifacts

qa_report = json.loads(
    (QA / "background_qa_report.json").read_text()
)

worksheet = QA / "background_qa_worksheet.csv"

assert sha(worksheet) == (
    qa_report["worksheet_sha256"]
)

qa = pd.read_csv(worksheet)

assert len(qa) == 36

assert qa["review_id"].is_unique

assert set(qa["review_id"]) == {
    f"BGQA_{i:03d}" for i in range(1, 37)
}

assert qa["accepted_corner_count"].eq(4).all()

assert qa.groupby(
    "canonical_label"
).size().to_dict() == {
    "Healthy": 12,
    "Fungal": 12,
    "Mosaic Virus": 12
}

assert qa["accepted_corner_count"].sum() == 144

for class_id in [0, 1, 2]:

    assert (
        QA / f"background_qa_class_{class_id}.png"
    ).is_file()

# Record visual review of submitted screenshots

qa["manual_decision"] = (
    "pass_no_visible_foreground"
)

qa["review_method"] = (
    "AI-assisted visual inspection of submitted "
    "contact-sheet screenshots"
)

qa["independent_expert_verified"] = False

qa["review_recorded_utc"] = datetime.now(
    timezone.utc
).isoformat()

print("\nBACKGROUND CORNER QA")

print("Reviewed images:", len(qa))

print(
    "Reviewed corners:",
    qa["accepted_corner_count"].sum()
)

print("Visible foreground contamination: 0 detected")
print("Sample-based visual QA: PASS")

# 3. Verify mounted development dataset

manifest_path = DATA / "manifest.csv"

assert sha(manifest_path) == (
    protocol["dataset"]["development_manifest_sha256"]
)

manifest = pd.read_csv(manifest_path)

assert len(manifest) == 2504

assert manifest["file_id"].is_unique
assert manifest["sha256"].is_unique
assert manifest["pixel_hash"].is_unique

assert set(qa["file_id"]).issubset(
    set(manifest["file_id"])
)

expected_counts = {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert manifest[
    "proposed_split"
].value_counts().to_dict() == expected_counts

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
print("Group isolation: PASS")
print("Development input isolation: PASS")
print("Internal test mounted: NO")
print("External target mounted: NO")

# 4. Verify validation class coverage

counts = pd.crosstab(
    manifest["canonical_label"],
    manifest["proposed_split"]
)

assert counts["selection"].ge(60).all()
assert counts["fusion"].ge(30).all()

print("\nDEVELOPMENT CLASS DISTRIBUTION")
print(counts.to_string())

print("\nSelection minimum: PASS")
print("Fusion minimum: PASS")

# 5. Check availability of earlier audit artifacts

WORK = Path("/kaggle/working")

audit_locations = {
    "source_manifests": ROOT / "manifests",
    "target_integrity_audit":
        WORK / "BI-EDE_Target_Audit",
    "target_local_audit":
        WORK / "BI-EDE_Target_Local_Audit",
    "target_grouping":
        WORK / "BI-EDE_Target_Grouping",
    "eligibility_audit":
        WORK / "BI-EDE_Eligibility_Audit",
    "source_split_probe":
        WORK / "BI-EDE_Provisional_Split",
    "candidate_release":
        WORK / "BI-EDE_Candidate_Release"
}

availability = {
    name: path.exists()
    for name, path in audit_locations.items()
}

print("\nEARLIER AUDIT FOLDER AVAILABILITY")

for name, available in availability.items():
    print(name, ":", available)

# 6. Save completed QA record

OUT.mkdir(parents=True, exist_ok=False)

qa_path = OUT / "background_qa_final_decisions.csv"

qa.to_csv(qa_path, index=False)

assert len(pd.read_csv(qa_path)) == 36

# 7. Stage 01 technical closeout

closeout = {

    "cell": 41,
    "stage": "01",
    "run_id": RUN,
    "protocol_version": "2.2",

    "approved_amendments": 8,

    "approval_status":
        "researcher_reported_approved",

    "independent_approval_document_verified": False,

    "dataset_counts": {
        "source_raw": 3415,
        "source_exclusions": 468,
        "source_retained_candidates": 2947,

        "source_train": 1823,
        "source_selection": 445,
        "source_fusion": 236,
        "source_internal_test": 443,

        "target_raw": 1570,
        "target_exclusions": 2,
        "target_external_candidates": 1568
    },

    "technical_checks": {

        "protocol_integrity": True,
        "development_manifest_integrity": True,
        "development_input_isolation": True,
        "group_isolation": True,

        "selection_minimum_pass": True,
        "fusion_minimum_pass": True,

        "source_download_origin_reported": True,

        "background_qa_images": 36,
        "background_qa_corners": 144,

        "visible_corner_contamination_detected": 0,

        "sample_based_background_qa_pass": True,

        "whole_dataset_background_purity_proven": False
    },

    "literature_unique_reference_identifiers": 31,

    "remaining_scientific_limitations": [

        "Original source archive not independently "
        "verified byte for byte",

        "Fungal etiological equivalence not confirmed",

        "Co-infection and ambiguous labels unresolved",

        "True plant and leaf identifiers unavailable",

        "Conservative groups are similarity proxies",

        "Residual duplicate and leakage risk remains",

        "Collection metadata incomplete",

        "Background QA based on a limited sample",

        "Literature review not exhaustive",

        "Novelty and model effectiveness not established"
    ],

    "earlier_audit_folder_availability": availability,

    "earlier_audit_integrity_reverified": False,

    "development_manifest_sha256": sha(manifest_path),

    "protocol_sha256": sha(
        FREEZE / "research_protocol_v2_2_freeze.json"
    ),

    "qa_decisions_sha256": sha(qa_path),

    "qa_sheet_hashes": {
        p.name: sha(p)
        for p in sorted(QA.glob("*.png"))
    },

    "stage01_planned_technical_checks_completed": True,

    "approved_protocol_choices_frozen": True,

    "original_v2_1_unconditional_quality_gate_passed":
        False,

    "definitive_training_authorized": False,

    "internal_test_access_authorized": False,
    "external_test_access_authorized": False
}

report_path = OUT / "stage01_closeout_report.json"

report_path.write_text(
    json.dumps(closeout, indent=4)
)

assert json.loads(
    report_path.read_text()
) == closeout

# 8. Compact milestone backup

BACKUP = Path(
    f"/kaggle/working/BI-EDE_Stage01_Closeout_{RUN}.zip"
)

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for folder in [P, QA, OUT]:

        for path in sorted(folder.rglob("*")):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT)
                )

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None
    file_count = len(z.namelist())

print("\nSaved artifact verification: PASS")

print("\nSTAGE 01 MILESTONE BACKUP")
print("Archive:", BACKUP)
print("Files:", file_count)
print("SHA256:", sha(BACKUP))

print("\nOutput directory:", OUT)

print("\nSTATUS: CELL 41 COMPLETE")
print("STATUS: STAGE 01 TECHNICAL CLOSEOUT SAVED")
print("PROTOCOL: V2.2 APPROVED CHOICES FROZEN")
print("SCIENTIFIC LIMITATIONS: DOCUMENTED")
print("TEST DATA ACCESS: LOCKED")
