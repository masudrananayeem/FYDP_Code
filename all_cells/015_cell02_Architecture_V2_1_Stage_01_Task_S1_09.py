
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Visual Review Cell 02
# Preliminary First-Batch Review Documentation
# ============================================================

import pandas as pd
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

REVIEW_DIR = (
    PROJECT_DIR
    / "manifests"
    / "duplicate_audit"
    / "expanded_review"
)

QUEUE_PATH = (
    REVIEW_DIR / "manual_review_template.csv"
)

BATCH_PATH = (
    REVIEW_DIR / "first_review_batch.csv"
)

REPORT_PATH = (
    REVIEW_DIR / "expanded_screening_report.json"
)

for path in [QUEUE_PATH, BATCH_PATH, REPORT_PATH]:
    assert path.is_file(), f"Missing file: {path}"

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# ------------------------------------------------------------
# 2. Verify existing review artifacts
# ------------------------------------------------------------

with open(REPORT_PATH) as f:
    previous_report = json.load(f)

assert sha256_file(QUEUE_PATH) == (
    previous_report["review_queue_sha256"]
), "Original review queue has changed."

queue = pd.read_csv(QUEUE_PATH)
batch = pd.read_csv(BATCH_PATH)

assert len(queue) == 450
assert len(batch) == 22
assert batch["review_id"].is_unique

expected_ids = [
    f"REV_{i:05d}"
    for i in range(1, 23)
]

assert batch["review_id"].tolist() == expected_ids

key_columns = [
    "review_id",
    "file_id_a",
    "file_id_b"
]

assert batch[key_columns].equals(
    queue.iloc[:22][key_columns]
    .reset_index(drop=True)
)

print("=" * 65)
print("BI-EDE | PRELIMINARY VISUAL REVIEW")
print("=" * 65)

print("Review artifact verification: PASS")
print("Total manual review queue:", len(queue))
print("First batch size:", len(batch))

# ------------------------------------------------------------
# 3. Record preliminary visual observations
# ------------------------------------------------------------

# These are AI-assisted observations of comparison sheets.
# They are NOT final expert or human-adjudicated decisions.

observations = [

    (1, "probable_near_duplicate", "high",
     "Matching outline, veins and damage pattern"),

    (2, "probable_near_duplicate", "high",
     "Matching mosaic pattern, lesions and veins"),

    (3, "probable_derivative", "high",
     "Matching outline and veins; scale and framing differ"),

    (4, "probable_derivative", "moderate",
     "Possible cropped or zoomed version"),

    (5, "probable_derivative", "high",
     "Matching central vein and lobes; geometry differs"),

    (6, "probable_derivative", "high",
     "Matching distinctive lobes and curved boundary"),

    (7, "probable_derivative", "high",
     "Similar yellowing pattern; scaling and cropping"),

    (8, "probable_derivative", "high",
     "Matching veins and lobes; possible horizontal flip"),

    (9, "probable_derivative", "high",
     "Matching outline and dark marks; possible flip"),

    (10, "probable_derivative", "moderate",
     "Possible reflection, rotation and framing changes"),

    (11, "probable_derivative", "high",
     "Matching folds and distinctive leaf structure"),

    (12, "probable_derivative", "moderate",
     "Possible rotation, zoom and cropping"),

    (13, "probable_derivative", "high",
     "Matching petiole and veins; altered framing"),

    (14, "probable_derivative", "moderate",
     "Possible flip and cropped leaf region"),

    (15, "probable_derivative", "moderate",
     "Possible rotated and distorted version"),

    (16, "probable_derivative", "high",
     "Matching distinctive yellow-green symptom pattern"),

    (17, "probable_derivative", "high",
     "Matching outline and vein branching"),

    (18, "probable_derivative", "high",
     "Matching petiole and geometry after possible rotation"),

    (19, "probable_derivative", "moderate",
     "Possible rotation and geometric distortion"),

    (20, "probable_derivative", "high",
     "Matching lobes and prominent vein structure"),

    (21, "probable_derivative", "high",
     "Matching curled leaf structure and adjacent foliage"),

    (22, "probable_derivative", "high",
     "Matching mosaic pattern and petiole; possible flip")
]

observation_df = pd.DataFrame(
    observations,
    columns=[
        "review_number",
        "preliminary_relationship",
        "qualitative_confidence",
        "preliminary_notes"
    ]
)

observation_df["review_id"] = (
    observation_df["review_number"]
    .map(lambda n: f"REV_{n:05d}")
)

observation_df = observation_df.drop(
    columns=["review_number"]
)

review = batch.merge(
    observation_df,
    on="review_id",
    validate="one_to_one"
)

assert len(review) == 22

# ------------------------------------------------------------
# 4. Preserve review provenance and uncertainty
# ------------------------------------------------------------

review["assessment_method"] = (
    "AI-assisted comparison-sheet visual assessment"
)

review["full_resolution_verified"] = False

review["human_reviewer_confirmation"] = "pending"

review["expert_label_verification"] = "pending"

review["final_duplicate_decision"] = "pending"

review["final_exclusion_decision"] = "pending"

review["review_timestamp_utc"] = (
    datetime.now(timezone.utc).isoformat()
)

# ------------------------------------------------------------
# 5. Save separate preliminary review artifact
# ------------------------------------------------------------

OUTPUT_PATH = (
    REVIEW_DIR
    / "first_batch_preliminary_review.csv"
)

if OUTPUT_PATH.exists():
    raise FileExistsError(
        "Preliminary review already exists. "
        "Preserve the existing record."
    )

review.to_csv(
    OUTPUT_PATH,
    index=False
)

# Confirm that original review queue is unchanged.

assert sha256_file(QUEUE_PATH) == (
    previous_report["review_queue_sha256"]
)

# ------------------------------------------------------------
# 6. Review summary
# ------------------------------------------------------------

print("\nPRELIMINARY RELATIONSHIP DISTRIBUTION")

print(
    review["preliminary_relationship"]
    .value_counts()
    .to_string()
)

print("\nCONFIDENCE DISTRIBUTION")

print(
    review["qualitative_confidence"]
    .value_counts()
    .to_string()
)

print("\nPAIRS REQUIRING CLOSER INSPECTION")

print(
    review.loc[
        review["qualitative_confidence"]
        .eq("moderate"),
        [
            "review_id",
            "file_id_a",
            "file_id_b",
            "preliminary_notes"
        ]
    ].to_string(index=False)
)

# ------------------------------------------------------------
# 7. Save review report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "visual_review_02",
    "timestamp_utc": (
        datetime.now(timezone.utc).isoformat()
    ),
    "total_review_queue": len(queue),
    "preliminary_reviewed_pairs": len(review),
    "remaining_pairs_without_preliminary_review": (
        len(queue) - len(review)
    ),
    "probable_near_duplicates": int(
        review["preliminary_relationship"]
        .eq("probable_near_duplicate").sum()
    ),
    "probable_augmented_derivatives": int(
        review["preliminary_relationship"]
        .eq("probable_derivative").sum()
    ),
    "high_confidence_observations": int(
        review["qualitative_confidence"]
        .eq("high").sum()
    ),
    "moderate_confidence_observations": int(
        review["qualitative_confidence"]
        .eq("moderate").sum()
    ),
    "assessment_method": (
        "AI-assisted comparison-sheet inspection"
    ),
    "full_resolution_verification": "pending",
    "human_reviewer_confirmation": "pending",
    "final_duplicate_decisions": 0,
    "final_exclusion_decisions": 0,
    "original_images_deleted": 0,
    "original_images_modified": 0,
    "labels_changed": 0,
    "original_review_queue_unchanged": True,
    "preliminary_review_sha256": (
        sha256_file(OUTPUT_PATH)
    ),
    "quality_gate": "pending_final_review"
}

with open(
    REVIEW_DIR / "first_batch_review_report.json",
    "w"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("FINAL PRELIMINARY REVIEW REPORT")
print("=" * 65)

print(json.dumps(report, indent=4))

print("\nSaved artifacts:")
print(OUTPUT_PATH)
print(REVIEW_DIR / "first_batch_review_report.json")

print("\nSTATUS: PRELIMINARY REVIEW DOCUMENTED")
print("QUALITY GATE: Final verification pending.")
