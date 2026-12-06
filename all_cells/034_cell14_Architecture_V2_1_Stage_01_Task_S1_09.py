
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 14: Consolidated Human Review Recording
# ============================================================

import json
import hashlib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from PIL import Image, ImageOps
from IPython.display import display

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

REVIEW_DIR = HASH_DIR / "expanded_review"

VALIDATION_DIR = (
    HASH_DIR
    / "evidence_validation"
    / "20261129T111457_036573Z"
)

PREVIOUS_HUMAN_DIR = (
    HASH_DIR
    / "human_adjudication"
    / "20261129T112554_391766Z"
)

QUEUE_PATH = (
    REVIEW_DIR / "manual_review_template.csv"
)

EVIDENCE_PATH = (
    VALIDATION_DIR / "duplicate_evidence_validation.csv"
)

PREVIOUS_HUMAN_PATH = (
    PREVIOUS_HUMAN_DIR
    / "priority_batch01_human_review.csv"
)

INVENTORY_PATH = (
    MANIFEST_DIR / "archive_inventory.csv"
)

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

# ------------------------------------------------------------
# 2. Verify previous research artifacts
# ------------------------------------------------------------

screening_report = read_json(
    REVIEW_DIR / "expanded_screening_report.json"
)

validation_report = read_json(
    VALIDATION_DIR / "evidence_validation_report.json"
)

human_report = read_json(
    PREVIOUS_HUMAN_DIR / "human_review_report.json"
)

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

required_hashes = {
    QUEUE_PATH:
        screening_report["review_queue_sha256"],

    EVIDENCE_PATH:
        validation_report["results_sha256"],

    PREVIOUS_HUMAN_PATH:
        human_report["review_csv_sha256"],

    INVENTORY_PATH:
        inventory_report["inventory_sha256"]
}

for path, expected_hash in required_hashes.items():

    assert path.is_file(), f"Missing: {path}"

    assert sha256_file(path) == expected_hash, (
        f"Checksum mismatch: {path.name}"
    )

assert sha256_file(PREVIOUS_HUMAN_PATH) == (
    "8243b3822b57106cbf93402ede166a2bc"
    "787c7ad6f0e3d114159274479cb0ee7"
)

print("=" * 70)
print("BI-EDE | CONSOLIDATED HUMAN REVIEW")
print("=" * 70)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load previous records
# ------------------------------------------------------------

queue = pd.read_csv(QUEUE_PATH)
evidence = pd.read_csv(EVIDENCE_PATH)
previous = pd.read_csv(PREVIOUS_HUMAN_PATH)
inventory = pd.read_csv(INVENTORY_PATH)

assert len(queue) == 450
assert len(evidence) == 22
assert len(previous) == 3

assert queue["review_id"].is_unique
assert evidence["review_id"].is_unique
assert previous["review_id"].is_unique

keys = [
    "review_id",
    "file_id_a",
    "file_id_b"
]

assert evidence[keys].equals(
    queue.iloc[:22][keys].reset_index(drop=True)
)

assert len(
    previous[keys].merge(
        evidence[keys],
        on=keys,
        validate="one_to_one"
    )
) == 3

assert set(previous["review_id"]) == {
    "REV_00003",
    "REV_00007",
    "REV_00012"
}

print("Previous pair identity verification: PASS")

# ------------------------------------------------------------
# 4. Researcher-submitted Cell 13 decisions
# ------------------------------------------------------------

# Original notes are preserved without correction.

same_image_ids = [
    "REV_00001",
    "REV_00002",
    "REV_00004",
    "REV_00006",
    "REV_00008",
    "REV_00009",
    "REV_00010",
    "REV_00013",
    "REV_00014",
    "REV_00015",
    "REV_00016",
    "REV_00017",
    "REV_00018",
    "REV_00019",
    "REV_00020",
    "REV_00021",
    "REV_00022"
]

same_image_note = (
    "eki image crop or resize/ resulattion/angel cahange hoice"
)

decisions = []

for review_id in same_image_ids:

    decisions.append({
        "review_id": review_id,
        "human_relationship": "same_image_or_derivative",
        "human_review_notes": same_image_note,
        "proposed_grouping": "same_duplicate_group",
        "adjudication_status": "pending_final_grouping"
    })

decisions.append({
    "review_id": "REV_00005",
    "human_relationship": "unrelated",
    "human_review_notes": "different image",
    "proposed_grouping": "conservative_hold",
    "adjudication_status": "unresolved_evidence_disagreement"
})

decision_df = pd.DataFrame(decisions)

assert len(decision_df) == 18
assert decision_df["review_id"].is_unique

assert not (
    set(decision_df["review_id"])
    & set(previous["review_id"])
)

assert set(decision_df["review_id"]).issubset(
    set(evidence["review_id"])
)

print("New human decisions:", len(decision_df))

# ------------------------------------------------------------
# 5. Attach verified pair identities and metrics
# ------------------------------------------------------------

identity_columns = [
    "review_id",
    "file_id_a",
    "file_id_b",
    "relative_path_a",
    "relative_path_b"
]

new_review = queue[identity_columns].merge(
    decision_df,
    on="review_id",
    validate="one_to_one"
)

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

new_review = new_review.merge(
    evidence[metric_columns],
    on=keys,
    validate="one_to_one"
)

assert len(new_review) == 18

# ------------------------------------------------------------
# 6. Human review provenance
# ------------------------------------------------------------

new_review["human_reviewer_id"] = "researcher_01"

new_review["review_source"] = (
    "Researcher-submitted Cell 13 decisions"
)

new_review["decision_revision"] = "initial_submission"

new_review["recorded_timestamp_utc"] = (
    datetime.now(timezone.utc).isoformat()
)

new_review["original_resolution_verification"] = (
    "not_independently_verified"
)

new_review["final_duplicate_decision"] = "pending"
new_review["final_exclusion_decision"] = "pending"
new_review["disease_label_verification"] = "pending"

# ------------------------------------------------------------
# 7. Consolidate previous and current decisions
# ------------------------------------------------------------

consolidated = pd.concat(
    [previous, new_review],
    ignore_index=True
).sort_values("review_id").reset_index(drop=True)

assert len(consolidated) == 21
assert consolidated["review_id"].is_unique

assert len(
    consolidated[keys].merge(
        evidence[keys],
        on=keys,
        validate="one_to_one"
    )
) == 21

pending_first_batch = evidence[
    ~evidence["review_id"].isin(
        consolidated["review_id"]
    )
].copy()

assert pending_first_batch["review_id"].tolist() == [
    "REV_00011"
]

counts = (
    consolidated["human_relationship"]
    .value_counts()
    .to_dict()
)

assert counts.get("same_image_or_derivative", 0) == 19
assert counts.get("unrelated", 0) == 2

holds = consolidated[
    consolidated["proposed_grouping"].eq(
        "conservative_hold"
    )
].copy()

assert set(holds["review_id"]) == {
    "REV_00005",
    "REV_00012"
}

print("Consolidated review verification: PASS")

print("\nHUMAN RELATIONSHIP DISTRIBUTION")

print(
    consolidated["human_relationship"]
    .value_counts()
    .to_string()
)

print("\nCONSOLIDATED DECISIONS")

print(
    consolidated[[
        "review_id",
        "human_relationship",
        "proposed_grouping"
    ]].to_string(index=False)
)

# ------------------------------------------------------------
# 8. Save separate research artifacts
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

NEW_REVIEW_PATH = (
    OUTPUT_DIR / "cell13_human_review.csv"
)

CONSOLIDATED_PATH = (
    OUTPUT_DIR / "first_batch_consolidated_review.csv"
)

HOLD_PATH = (
    OUTPUT_DIR / "unresolved_review_pairs.csv"
)

PENDING_PATH = (
    OUTPUT_DIR / "pending_first_batch_pairs.csv"
)

new_review.to_csv(
    NEW_REVIEW_PATH,
    index=False,
    encoding="utf-8-sig"
)

consolidated.to_csv(
    CONSOLIDATED_PATH,
    index=False,
    encoding="utf-8-sig"
)

holds.to_csv(
    HOLD_PATH,
    index=False,
    encoding="utf-8-sig"
)

pending_first_batch.to_csv(
    PENDING_PATH,
    index=False
)

saved = pd.read_csv(CONSOLIDATED_PATH)

assert len(saved) == 21
assert saved["review_id"].is_unique

for column in [
    "review_id",
    "human_relationship",
    "human_review_notes",
    "proposed_grouping"
]:

    assert saved[column].tolist() == (
        consolidated[column].tolist()
    )

assert saved["final_duplicate_decision"].eq(
    "pending"
).all()

assert saved["final_exclusion_decision"].eq(
    "pending"
).all()

print("\nSaved consolidated review: PASS")

# ------------------------------------------------------------
# 9. Verify previous artifacts remain unchanged
# ------------------------------------------------------------

for path, expected_hash in required_hashes.items():

    assert sha256_file(path) == expected_hash

print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 10. Save final execution report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "14",
    "run_id": RUN_ID,
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "previous_artifact_verification": "PASS",
    "previous_human_decisions": len(previous),
    "new_human_decisions": len(new_review),
    "total_human_decisions": len(consolidated),

    "first_batch_total": len(evidence),

    "first_batch_pending":
        len(pending_first_batch),

    "pending_first_batch_ids":
        pending_first_batch["review_id"].tolist(),

    "human_reported_same_image_derivative":
        int(counts.get("same_image_or_derivative", 0)),

    "human_reported_unrelated":
        int(counts.get("unrelated", 0)),

    "unresolved_review_pairs": len(holds),

    "unresolved_review_ids":
        holds["review_id"].tolist(),

    "total_review_queue": len(queue),

    "remaining_human_reviews":
        len(queue) - len(consolidated),

    "overall_review_coverage_percent": round(
        len(consolidated) / len(queue) * 100, 4
    ),

    "first_batch_review_coverage_percent": round(
        len(consolidated) / len(evidence) * 100, 4
    ),

    "final_duplicate_decisions": 0,
    "final_exclusion_decisions": 0,
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "previous_artifacts_unchanged": True,

    "consolidated_review_sha256":
        sha256_file(CONSOLIDATED_PATH),

    "quality_gate": "pending_remaining_adjudication"
}

with open(
    OUTPUT_DIR / "consolidated_review_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("FINAL CONSOLIDATED REVIEW REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: CONSOLIDATED HUMAN REVIEW SAVED")
print("QUALITY GATE: Adjudication pending.")

# ------------------------------------------------------------
# 11. Display the missing pair at original resolution
# ------------------------------------------------------------

SOURCE_DIR = Path(inventory_report["source_path"])

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

missing_pair = pending_first_batch.iloc[0]

print("\n" + "=" * 70)
print("PENDING HUMAN REVIEW: REV_00011")
print("=" * 70)

for role, file_id in [
    ("A", missing_pair["file_id_a"]),
    ("B", missing_pair["file_id_b"])
]:

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == record["sha256"]

    with Image.open(path) as img:

        original = ImageOps.exif_transpose(
            img
        ).convert("RGB")

        print("\nImage:", role)
        print("File ID:", file_id)
        print("Native dimensions:", original.size)
        print("Source integrity: PASS")

        display(original)

print("\nSTATUS: REV_00011 READY FOR HUMAN REVIEW")
