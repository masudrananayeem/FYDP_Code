# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | Task S1.09
# Cell 12: Human Review Decision Recording
# Priority Batch 01
# ============================================================

import json
import hashlib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

HASH_DIR = (
    PROJECT_DIR / "manifests/duplicate_audit"
)

ALIGNMENT_DIR = (
    HASH_DIR
    / "alignment_review"
    / "20261129T104427_499241Z"
)

VALIDATION_DIR = (
    HASH_DIR
    / "evidence_validation"
    / "20261129T111457_036573Z"
)

HUMAN_PATH = (
    ALIGNMENT_DIR / "human_review_worksheet.csv"
)

EVIDENCE_PATH = (
    VALIDATION_DIR / "duplicate_evidence_validation.csv"
)

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# ------------------------------------------------------------
# 1. Verify previous research artifacts
# ------------------------------------------------------------

with open(
    ALIGNMENT_DIR / "alignment_review_report.json"
) as f:
    alignment_report = json.load(f)

with open(
    VALIDATION_DIR / "evidence_validation_report.json"
) as f:
    validation_report = json.load(f)

assert sha256_file(HUMAN_PATH) == (
    alignment_report["human_worksheet_sha256"]
)

assert sha256_file(EVIDENCE_PATH) == (
    validation_report["results_sha256"]
)

assert sha256_file(EVIDENCE_PATH) == (
    "0120d4d16f5ead1e6cf6b336649fdf071"
    "f22e617e92b6930ee85661b3d6337a1"
)

human = pd.read_csv(HUMAN_PATH)
evidence = pd.read_csv(EVIDENCE_PATH)

assert len(human) == 450
assert human["review_id"].is_unique
assert len(evidence) == 22

print("=" * 65)
print("BI-EDE | HUMAN REVIEW DECISION RECORDING")
print("=" * 65)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 2. Researcher-reported human decisions
# Preserve original submitted notes.
# ------------------------------------------------------------

decisions = [
    {
        "review_id": "REV_00003",
        "human_relationship":
            "same_image_or_derivative",
        "human_review_notes":
            "2 ta same leaf image zooom in zoom ut and same",
        "proposed_grouping":
            "same_duplicate_group",
        "adjudication_status":
            "pending_final_grouping"
    },
    {
        "review_id": "REV_00007",
        "human_relationship":
            "same_leaf_different_photo",
        "human_review_notes":
            "2 ta same leaf image zooom in zoom ut and same",
        "proposed_grouping":
            "same_leaf_group",
        "adjudication_status":
            "derivative_status_requires_clarification"
    },
    {
        "review_id": "REV_00012",
        "human_relationship":
            "unrelated",
        "human_review_notes":
            "পাতার ভাঁজ, ডাঁটা এবং distinctive texture different",
        "proposed_grouping":
            "conservative_hold",
        "adjudication_status":
            "unresolved_parent_association"
    }
]

decision_df = pd.DataFrame(decisions)

assert decision_df["review_id"].is_unique

assert set(decision_df["review_id"]) == set(
    evidence.loc[
        evidence["review_priority"].eq(
            "high_priority_review"
        ),
        "review_id"
    ]
)

allowed = {
    "same_image_or_derivative",
    "same_leaf_different_photo",
    "unrelated",
    "uncertain"
}

assert decision_df[
    "human_relationship"
].isin(allowed).all()

# ------------------------------------------------------------
# 3. Combine human decisions with pair identities
# ------------------------------------------------------------

identity_columns = [
    "review_id",
    "file_id_a",
    "file_id_b",
    "relative_path_a",
    "relative_path_b"
]

record = human[identity_columns].merge(
    decision_df,
    on="review_id",
    validate="one_to_one"
)

assert len(record) == 3

metric_columns = [
    "review_id",
    "file_id_a",
    "file_id_b",
    "ransac_inliers",
    "inlier_ratio",
    "affine_condition_number",
    "foreground_iou_in_support",
    "foreground_gray_correlation",
    "evidence_flags"
]

record = record.merge(
    evidence[metric_columns],
    on=["review_id", "file_id_a", "file_id_b"],
    validate="one_to_one"
)

assert len(record) == 3

# ------------------------------------------------------------
# 4. Record review provenance
# ------------------------------------------------------------

record["human_reviewer_id"] = "researcher_01"

record["review_source"] = (
    "Researcher-submitted Cell 11 review decisions"
)

record["recorded_timestamp_utc"] = (
    datetime.now(timezone.utc).isoformat()
)

record["original_resolution_verification"] = (
    "not_independently_verified"
)

record["final_duplicate_decision"] = "pending"

record["final_exclusion_decision"] = "pending"

record["disease_label_verification"] = "pending"

# ------------------------------------------------------------
# 5. Save separate review records
# ------------------------------------------------------------

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR / "human_adjudication" / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

OUTPUT_PATH = (
    OUTPUT_DIR / "priority_batch01_human_review.csv"
)

record.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nRECORDED HUMAN DECISIONS")

print(
    record[[
        "review_id",
        "human_relationship",
        "proposed_grouping",
        "adjudication_status"
    ]].to_string(index=False)
)

# ------------------------------------------------------------
# 6. Verify original records remain unchanged
# ------------------------------------------------------------

assert sha256_file(HUMAN_PATH) == (
    alignment_report["human_worksheet_sha256"]
)

assert sha256_file(EVIDENCE_PATH) == (
    validation_report["results_sha256"]
)

saved = pd.read_csv(OUTPUT_PATH)

assert len(saved) == 3

assert saved["final_duplicate_decision"].eq(
    "pending"
).all()

# ------------------------------------------------------------
# 7. Save execution report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "12",
    "run_id": RUN_ID,
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "previous_artifact_verification": "PASS",
    "total_review_queue": len(human),
    "human_decisions_recorded": len(record),
    "pairs_without_recorded_human_decision":
        len(human) - len(record),
    "human_reported_same_image_derivative": 1,
    "human_reported_same_leaf_different_photo": 1,
    "human_reported_unrelated": 1,
    "unresolved_parent_associations": 1,
    "final_duplicate_decisions": 0,
    "final_exclusion_decisions": 0,
    "original_review_worksheet_unchanged": True,
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,
    "review_csv_sha256": sha256_file(OUTPUT_PATH),
    "quality_gate": "pending_remaining_adjudication"
}

with open(
    OUTPUT_DIR / "human_review_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("FINAL HUMAN REVIEW REPORT")
print("=" * 65)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: HUMAN REVIEW DECISIONS RECORDED")
print("QUALITY GATE: Adjudication pending.")
