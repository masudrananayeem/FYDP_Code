
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 12: Human Review Decision Recording
# Priority Batch 01 - Corrected Decisions
# ============================================================

import json
import hashlib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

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
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# ------------------------------------------------------------
# 2. Verify previous research artifacts
# ------------------------------------------------------------

required_files = [
    HUMAN_PATH,
    EVIDENCE_PATH,
    ALIGNMENT_DIR / "alignment_review_report.json",
    VALIDATION_DIR / "evidence_validation_report.json"
]

for path in required_files:
    assert path.is_file(), f"Missing artifact: {path}"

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
), "Human review worksheet checksum mismatch."

assert sha256_file(EVIDENCE_PATH) == (
    validation_report["results_sha256"]
), "Evidence CSV checksum mismatch."

assert sha256_file(EVIDENCE_PATH) == (
    "0120d4d16f5ead1e6cf6b336649fdf071"
    "f22e617e92b6930ee85661b3d6337a1"
)

human = pd.read_csv(HUMAN_PATH)
evidence = pd.read_csv(EVIDENCE_PATH)

assert len(human) == 450
assert human["review_id"].is_unique

assert len(evidence) == 22
assert evidence["review_id"].is_unique

print("=" * 70)
print("BI-EDE | HUMAN REVIEW DECISION RECORDING")
print("=" * 70)

print("Previous artifact integrity: PASS")
print("Total human review queue:", len(human))
print("Quantitatively validated pairs:", len(evidence))

# ------------------------------------------------------------
# 3. Corrected researcher-reported human decisions
# Preserve the researcher's original submitted notes.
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
            "same_image_or_derivative",

        "human_review_notes":
            "2 ta same leaf image zooom in zoom ut and same",

        "proposed_grouping":
            "same_duplicate_group",

        "adjudication_status":
            "pending_final_grouping"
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

assert len(decision_df) == 3
assert decision_df["review_id"].is_unique

expected_review_ids = {
    "REV_00003",
    "REV_00007",
    "REV_00012"
}

assert set(
    decision_df["review_id"]
) == expected_review_ids

assert set(decision_df["review_id"]) == set(
    evidence.loc[
        evidence["review_priority"].eq(
            "high_priority_review"
        ),
        "review_id"
    ]
)

allowed_relationships = {
    "same_image_or_derivative",
    "same_leaf_different_photo",
    "unrelated",
    "uncertain"
}

assert decision_df[
    "human_relationship"
].isin(allowed_relationships).all()

assert decision_df[
    "human_review_notes"
].fillna("").str.strip().ne("").all()

print("Human decision structure: PASS")

# ------------------------------------------------------------
# 4. Combine human decisions with verified pair identities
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
    on=[
        "review_id",
        "file_id_a",
        "file_id_b"
    ],
    validate="one_to_one"
)

assert len(record) == 3

expected_pairs = {
    "REV_00003": (
        "SRC_002166",
        "SRC_002155"
    ),

    "REV_00007": (
        "SRC_002464",
        "SRC_002463"
    ),

    "REV_00012": (
        "SRC_002617",
        "SRC_002606"
    )
}

for row in record.itertuples(index=False):

    assert (
        row.file_id_a,
        row.file_id_b
    ) == expected_pairs[row.review_id]

print("Review pair identity verification: PASS")

# ------------------------------------------------------------
# 5. Record human review provenance
# ------------------------------------------------------------

record["human_reviewer_id"] = "researcher_01"

record["review_source"] = (
    "Researcher-submitted corrected Cell 11 review decisions"
)

record["decision_revision"] = "corrected_submission"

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
# 6. Create separate timestamped output directory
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

print("\nRESEARCHER REVIEW NOTES")

for row in record.itertuples(index=False):

    print("\nReview ID:", row.review_id)
    print("Image A:", row.file_id_a)
    print("Image B:", row.file_id_b)
    print("Human decision:", row.human_relationship)
    print("Notes:", row.human_review_notes)
    print("Proposed grouping:", row.proposed_grouping)

# ------------------------------------------------------------
# 7. Calculate human decision distribution
# ------------------------------------------------------------

relationship_counts = (
    record["human_relationship"]
    .value_counts()
    .to_dict()
)

same_image_count = int(
    relationship_counts.get(
        "same_image_or_derivative", 0
    )
)

same_leaf_count = int(
    relationship_counts.get(
        "same_leaf_different_photo", 0
    )
)

unrelated_count = int(
    relationship_counts.get(
        "unrelated", 0
    )
)

uncertain_count = int(
    relationship_counts.get(
        "uncertain", 0
    )
)

assert same_image_count == 2
assert same_leaf_count == 0
assert unrelated_count == 1
assert uncertain_count == 0

print("\nHUMAN RELATIONSHIP DISTRIBUTION")

print(
    record["human_relationship"]
    .value_counts()
    .to_string()
)

print("\nPROPOSED GROUPING DISTRIBUTION")

print(
    record["proposed_grouping"]
    .value_counts()
    .to_string()
)

# ------------------------------------------------------------
# 8. Verify saved records and previous artifacts
# ------------------------------------------------------------

assert sha256_file(HUMAN_PATH) == (
    alignment_report["human_worksheet_sha256"]
)

assert sha256_file(EVIDENCE_PATH) == (
    validation_report["results_sha256"]
)

saved = pd.read_csv(OUTPUT_PATH)

assert len(saved) == 3
assert saved["review_id"].is_unique

assert saved[
    "human_relationship"
].tolist() == record[
    "human_relationship"
].tolist()

assert saved[
    "human_review_notes"
].tolist() == record[
    "human_review_notes"
].tolist()

assert saved[
    "final_duplicate_decision"
].eq("pending").all()

assert saved[
    "final_exclusion_decision"
].eq("pending").all()

print("\nSaved review record verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 9. Calculate current human review progress
# ------------------------------------------------------------

total_review_queue = len(human)

human_decisions_recorded = len(record)

remaining_human_reviews = (
    total_review_queue
    - human_decisions_recorded
)

review_progress_percent = (
    human_decisions_recorded
    / total_review_queue
    * 100
)

unresolved_parent_count = int(
    record["adjudication_status"]
    .eq("unresolved_parent_association")
    .sum()
)

print("\nHUMAN REVIEW PROGRESS")

print("Total review queue:", total_review_queue)

print(
    "Human decisions recorded:",
    human_decisions_recorded
)

print(
    "Remaining human reviews:",
    remaining_human_reviews
)

print(
    "Review coverage (%):",
    round(review_progress_percent, 4)
)

# ------------------------------------------------------------
# 10. Document unresolved methodological issues
# ------------------------------------------------------------

review_policy = {

    "REV_00003": {
        "researcher_decision":
            "same_image_or_derivative",

        "proposed_action":
            "candidate_duplicate_group",

        "final_action":
            "pending"
    },

    "REV_00007": {
        "researcher_decision":
            "same_image_or_derivative",

        "proposed_action":
            "candidate_duplicate_group",

        "final_action":
            "pending"
    },

    "REV_00012": {
        "researcher_decision":
            "unrelated",

        "remaining_issue":
            "Filename-based augmentation-parent association unresolved",

        "geometric_evidence":
            "Unreliable affine transformation",

        "proposed_action":
            "conservative_hold",

        "final_action":
            "pending_additional_verification"
    },

    "automatic_image_deletion": False,

    "automatic_label_change": False,

    "expert_disease_label_verification":
        "pending"
}

with open(
    OUTPUT_DIR / "review_decision_policy.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        review_policy,
        f,
        indent=4,
        ensure_ascii=False
    )

# ------------------------------------------------------------
# 11. Save final execution report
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

    "decision_revision":
        "corrected_submission",

    "previous_artifact_verification": "PASS",

    "pair_identity_verification": "PASS",

    "saved_review_verification": "PASS",

    "total_review_queue":
        total_review_queue,

    "human_decisions_recorded":
        human_decisions_recorded,

    "pairs_without_recorded_human_decision":
        remaining_human_reviews,

    "human_review_coverage_percent":
        round(review_progress_percent, 4),

    "human_reported_same_image_derivative":
        same_image_count,

    "human_reported_same_leaf_different_photo":
        same_leaf_count,

    "human_reported_unrelated":
        unrelated_count,

    "human_reported_uncertain":
        uncertain_count,

    "proposed_duplicate_groups": int(
        record["proposed_grouping"]
        .eq("same_duplicate_group")
        .sum()
    ),

    "unresolved_parent_associations":
        unresolved_parent_count,

    "final_duplicate_decisions": 0,

    "final_exclusion_decisions": 0,

    "original_review_worksheet_unchanged": True,

    "previous_evidence_unchanged": True,

    "original_images_modified": 0,

    "original_images_deleted": 0,

    "labels_changed": 0,

    "review_csv_sha256":
        sha256_file(OUTPUT_PATH),

    "quality_gate":
        "pending_remaining_adjudication"
}

REPORT_PATH = (
    OUTPUT_DIR / "human_review_report.json"
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4,
        ensure_ascii=False
    )

# ------------------------------------------------------------
# 12. Final execution summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL HUMAN REVIEW REPORT")
print("=" * 70)

print(
    json.dumps(
        report,
        indent=4,
        ensure_ascii=False
    )
)

print("\nGENERATED RESEARCH ARTIFACTS")

for path in sorted(OUTPUT_DIR.iterdir()):

    print("-", path.name)

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: HUMAN REVIEW DECISIONS RECORDED")

print("QUALITY GATE: Adjudication pending.")
