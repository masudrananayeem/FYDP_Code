
# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | Task S1.09
# Visual Review Cell 02 - Verification & Recovery
# ============================================================

import pandas as pd
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

REVIEW_DIR = Path(
    "/kaggle/working/BI-EDE_Research/"
    "manifests/duplicate_audit/expanded_review"
)

CSV_PATH = REVIEW_DIR / "first_batch_preliminary_review.csv"
REPORT_PATH = REVIEW_DIR / "first_batch_review_report.json"
QUEUE_PATH = REVIEW_DIR / "manual_review_template.csv"
BATCH_PATH = REVIEW_DIR / "first_review_batch.csv"

SCREENING_REPORT = (
    REVIEW_DIR / "expanded_screening_report.json"
)

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

print("=" * 65)
print("BI-EDE | PRELIMINARY REVIEW VERIFICATION")
print("=" * 65)

# 1. Verify required files

for path in [
    CSV_PATH, QUEUE_PATH, BATCH_PATH, SCREENING_REPORT
]:
    assert path.is_file(), f"Missing: {path.name}"

with open(SCREENING_REPORT) as f:
    screening = json.load(f)

assert sha256_file(QUEUE_PATH) == (
    screening["review_queue_sha256"]
)

print("Original review queue integrity: PASS")

# 2. Load existing review

review = pd.read_csv(CSV_PATH)
batch = pd.read_csv(BATCH_PATH)
queue = pd.read_csv(QUEUE_PATH)

assert len(queue) == 450
assert len(batch) == 22
assert len(review) == 22
assert review["review_id"].is_unique

expected_ids = [
    f"REV_{i:05d}" for i in range(1, 23)
]

assert review["review_id"].tolist() == expected_ids

key_columns = [
    "review_id",
    "file_id_a",
    "file_id_b"
]

assert review[key_columns].equals(
    batch[key_columns].reset_index(drop=True)
)

assert batch[key_columns].equals(
    queue.iloc[:22][key_columns].reset_index(drop=True)
)

print("Review pair identity verification: PASS")

# 3. Verify preliminary observations

expected_relationships = (
    ["probable_near_duplicate"] * 2
    + ["probable_derivative"] * 20
)

assert review[
    "preliminary_relationship"
].tolist() == expected_relationships

moderate_ids = {
    "REV_00004",
    "REV_00010",
    "REV_00012",
    "REV_00014",
    "REV_00015",
    "REV_00019"
}

expected_confidence = [
    "moderate" if rid in moderate_ids else "high"
    for rid in expected_ids
]

assert review[
    "qualitative_confidence"
].tolist() == expected_confidence

assert review[
    "preliminary_notes"
].fillna("").str.strip().ne("").all()

assert review[
    "final_duplicate_decision"
].eq("pending").all()

assert review[
    "final_exclusion_decision"
].eq("pending").all()

print("Preliminary review structure: PASS")

print("\nRELATIONSHIP DISTRIBUTION")
print(
    review["preliminary_relationship"]
    .value_counts().to_string()
)

print("\nCONFIDENCE DISTRIBUTION")
print(
    review["qualitative_confidence"]
    .value_counts().to_string()
)

# 4. Verify existing JSON report if available

csv_hash = sha256_file(CSV_PATH)

if REPORT_PATH.is_file():

    with open(REPORT_PATH) as f:
        report = json.load(f)

    assert report["preliminary_review_sha256"] == csv_hash
    assert report["preliminary_reviewed_pairs"] == 22
    assert report["final_duplicate_decisions"] == 0
    assert report["final_exclusion_decisions"] == 0

    print("\nExisting JSON report integrity: PASS")
    report_status = "verified"

else:

    print("\nJSON report missing.")
    print("Existing CSV preserved.")
    report_status = "missing_recovery_required"

# 5. Final verification summary

print("\n" + "=" * 65)
print("FINAL VERIFICATION SUMMARY")
print("=" * 65)

print("Total review queue:", len(queue))
print("Preliminary reviewed pairs:", len(review))
print("Remaining preliminary reviews:", len(queue) - len(review))
print("Preliminary CSV SHA-256:", csv_hash)
print("JSON report status:", report_status)
print("Existing CSV overwritten: NO")
print("Original images modified: NO")
print("Labels changed: NO")
print("Stage 01 quality gate: PENDING")

if report_status == "verified":
    print("\nSTATUS: PRELIMINARY REVIEW VERIFICATION PASS")
else:
    print("\nSTATUS: JSON REPORT RECOVERY REQUIRED")
