
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 15: First-Batch Human Review Consolidation
# Includes Verified Checkpoint Backup
# ============================================================

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"

HASH_DIR = (
    PROJECT_DIR / "manifests/duplicate_audit"
)

REVIEW_DIR = HASH_DIR / "expanded_review"

VALIDATION_DIR = (
    HASH_DIR
    / "evidence_validation"
    / "20261129T132031_421277Z"
)

PREVIOUS_DIR = (
    HASH_DIR
    / "human_adjudication"
    / "20261129T132410_715591Z"
)

PREVIOUS_PATH = (
    PREVIOUS_DIR
    / "first_batch_consolidated_review.csv"
)

EVIDENCE_PATH = (
    VALIDATION_DIR
    / "duplicate_evidence_validation.csv"
)

QUEUE_PATH = (
    REVIEW_DIR / "manual_review_template.csv"
)

def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

def read_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save_json(path, content):

    with open(path, "x", encoding="utf-8") as f:

        json.dump(
            content,
            f,
            indent=4,
            ensure_ascii=False
        )

print("=" * 70)
print("BI-EDE | FIRST-BATCH REVIEW CONSOLIDATION")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous artifacts
# ------------------------------------------------------------

previous_report = read_json(
    PREVIOUS_DIR / "consolidated_review_report.json"
)

validation_report = read_json(
    VALIDATION_DIR / "evidence_validation_report.json"
)

screening_report = read_json(
    REVIEW_DIR / "expanded_screening_report.json"
)

required_hashes = {

    PREVIOUS_PATH:
        "2e60b2cdab1d2aa05416517c97a109cb5bffe10a9b7dace18f46a1e2427915d9",

    EVIDENCE_PATH:
        "0120d4d16f5ead1e6cf6b336649fdf071f22e617e92b6930ee85661b3d6337a1",

    QUEUE_PATH:
        "04a333070b63eb8063458d56bcbf1ad1a2231bc28c38ed8421ce21c67abde478"
}

for path, expected_hash in required_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == expected_hash, (
        f"Checksum mismatch: {path.name}"
    )

assert sha256_file(PREVIOUS_PATH) == (
    previous_report["consolidated_review_sha256"]
)

assert sha256_file(EVIDENCE_PATH) == (
    validation_report["results_sha256"]
)

assert sha256_file(QUEUE_PATH) == (
    screening_report["review_queue_sha256"]
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load previous review records
# ------------------------------------------------------------

previous = pd.read_csv(PREVIOUS_PATH)
evidence = pd.read_csv(EVIDENCE_PATH)
queue = pd.read_csv(QUEUE_PATH)

assert len(previous) == 21
assert len(evidence) == 22
assert len(queue) == 450

assert previous["review_id"].is_unique
assert evidence["review_id"].is_unique
assert queue["review_id"].is_unique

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
) == 21

missing_ids = (
    set(evidence["review_id"])
    - set(previous["review_id"])
)

assert missing_ids == {"REV_00011"}

print("Previous review identity: PASS")
print("Previous recorded decisions:", len(previous))

# ------------------------------------------------------------
# 4. Record REV_00011 human decision
# ------------------------------------------------------------

review_id = "REV_00011"

identity_columns = [
    "review_id",
    "file_id_a",
    "file_id_b",
    "relative_path_a",
    "relative_path_b"
]

new_review = queue.loc[
    queue["review_id"].eq(review_id),
    identity_columns
].copy()

assert len(new_review) == 1

assert new_review.iloc[0]["file_id_a"] == (
    "SRC_002561"
)

assert new_review.iloc[0]["file_id_b"] == (
    "SRC_002550"
)

new_review["human_relationship"] = (
    "same_image_or_derivative"
)

# Preserve the researcher's original note.

new_review["human_review_notes"] = (
    "same leaf  and asame image"
)

new_review["proposed_grouping"] = (
    "same_duplicate_group"
)

new_review["adjudication_status"] = (
    "pending_final_grouping"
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

assert len(new_review) == 1

new_review["human_reviewer_id"] = "researcher_01"

new_review["review_source"] = (
    "Researcher-submitted REV_00011 decision"
)

new_review["decision_revision"] = (
    "initial_submission"
)

new_review["recorded_timestamp_utc"] = (
    datetime.now(timezone.utc).isoformat()
)

new_review["original_resolution_verification"] = (
    "not_independently_verified"
)

new_review["final_duplicate_decision"] = "pending"
new_review["final_exclusion_decision"] = "pending"
new_review["disease_label_verification"] = "pending"

print("\nNEW HUMAN DECISION")

print(
    new_review[[
        "review_id",
        "file_id_a",
        "file_id_b",
        "human_relationship",
        "human_review_notes"
    ]].to_string(index=False)
)

# ------------------------------------------------------------
# 5. Consolidate all 22 first-batch decisions
# ------------------------------------------------------------

consolidated = pd.concat(
    [previous, new_review],
    ignore_index=True
).sort_values(
    "review_id"
).reset_index(drop=True)

assert len(consolidated) == 22
assert consolidated["review_id"].is_unique

assert consolidated[keys].equals(
    evidence[keys].reset_index(drop=True)
)

counts = (
    consolidated["human_relationship"]
    .value_counts()
    .to_dict()
)

assert counts.get(
    "same_image_or_derivative", 0
) == 20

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

assert consolidated[
    "final_duplicate_decision"
].eq("pending").all()

assert consolidated[
    "final_exclusion_decision"
].eq("pending").all()

print("\nFirst-batch consolidation: PASS")

print("\nHUMAN RELATIONSHIP DISTRIBUTION")

print(
    consolidated["human_relationship"]
    .value_counts()
    .to_string()
)

# ------------------------------------------------------------
# 6. Prepare the remaining candidate review queue
# ------------------------------------------------------------

remaining = queue[
    ~queue["review_id"].isin(
        consolidated["review_id"]
    )
].copy()

assert len(remaining) == 428

assert not (
    set(remaining["review_id"])
    & set(consolidated["review_id"])
)

assert (
    set(remaining["review_id"])
    | set(consolidated["review_id"])
) == set(queue["review_id"])

print("\nRemaining queue verification: PASS")
print("Remaining candidate pairs:", len(remaining))

# ------------------------------------------------------------
# 7. Save research artifacts
# ------------------------------------------------------------

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR
    / "human_adjudication"
    / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

CONSOLIDATED_PATH = (
    OUTPUT_DIR
    / "first_batch_complete_human_review.csv"
)

HOLD_PATH = (
    OUTPUT_DIR
    / "unresolved_review_pairs.csv"
)

REMAINING_PATH = (
    OUTPUT_DIR
    / "remaining_review_queue.csv"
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

remaining.to_csv(
    REMAINING_PATH,
    index=False,
    encoding="utf-8-sig"
)

saved = pd.read_csv(CONSOLIDATED_PATH)

assert len(saved) == 22

for column in [
    "review_id",
    "human_relationship",
    "human_review_notes",
    "proposed_grouping",
    "final_duplicate_decision"
]:

    assert saved[column].tolist() == (
        consolidated[column].tolist()
    )

assert len(pd.read_csv(REMAINING_PATH)) == 428
assert len(pd.read_csv(HOLD_PATH)) == 2

for path, expected_hash in required_hashes.items():

    assert sha256_file(path) == expected_hash

print("Saved research artifact verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 8. Save scientific execution report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "15",

    "run_id": RUN_ID,

    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "previous_artifact_verification": "PASS",

    "first_batch_total": 22,
    "first_batch_human_decisions": 22,

    "first_batch_submission_coverage_percent":
        100.0,

    "human_reported_same_image_derivative": 20,
    "human_reported_unrelated": 2,

    "proposed_duplicate_pair_links": 20,

    "unresolved_review_pairs": 2,

    "unresolved_review_ids":
        holds["review_id"].tolist(),

    "total_review_queue": 450,

    "remaining_human_reviews": 428,

    "overall_review_coverage_percent": round(
        22 / 450 * 100, 4
    ),

    "final_duplicate_decisions": 0,
    "final_exclusion_decisions": 0,

    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "consolidated_review_sha256":
        sha256_file(CONSOLIDATED_PATH),

    "remaining_queue_sha256":
        sha256_file(REMAINING_PATH),

    "unresolved_pairs_sha256":
        sha256_file(HOLD_PATH),

    "quality_gate":
        "pending_remaining_adjudication"
}

save_json(
    OUTPUT_DIR / "first_batch_completion_report.json",
    report
)

print("\n" + "=" * 70)
print("FINAL FIRST-BATCH REVIEW REPORT")
print("=" * 70)

print(
    json.dumps(
        report,
        indent=4,
        ensure_ascii=False
    )
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: FIRST-BATCH HUMAN DECISIONS SAVED")

# ============================================================
# 9. AUTOMATIC VERIFIED CHECKPOINT BACKUP
# ============================================================

print("\n" + "=" * 70)
print("BI-EDE | CELL 15 CHECKPOINT BACKUP")
print("=" * 70)

BACKUP_PATH = WORK_DIR / (
    f"BI-EDE_Stage01_Cell15_{RUN_ID}.zip"
)

CHECKSUM_PATH = Path(
    str(BACKUP_PATH) + ".sha256"
)

assert not BACKUP_PATH.exists()
assert not CHECKSUM_PATH.exists()

files = sorted(
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
)

file_records = []

for path in files:

    file_records.append({

        "relative_path": str(
            path.relative_to(WORK_DIR)
        ),

        "size_bytes": path.stat().st_size,

        "sha256": sha256_file(path)
    })

backup_manifest = {

    "project": "BI-EDE",

    "architecture_version": "2.1",

    "stage": "01",

    "research_day": "02",

    "latest_scientific_cell": "15",

    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "human_adjudication_run": RUN_ID,

    "total_research_files": len(files),

    "human_decisions_recorded": 22,

    "remaining_human_reviews": 428,

    "quality_gate":
        "pending_remaining_adjudication",

    "source_images_included": False,

    "files": file_records
}

# Create ZIP without changing original research files.

with zipfile.ZipFile(
    BACKUP_PATH,
    mode="x",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as archive:

    for path in files:

        archive.write(
            path,
            arcname=str(
                path.relative_to(WORK_DIR)
            )
        )

    archive.writestr(
        "backup_manifest.json",
        json.dumps(
            backup_manifest,
            indent=4
        )
    )

print("ZIP archive created.")

# ------------------------------------------------------------
# 10. Verify the complete backup
# ------------------------------------------------------------

with zipfile.ZipFile(
    BACKUP_PATH, "r"
) as archive:

    assert archive.testzip() is None

    assert json.loads(
        archive.read("backup_manifest.json")
    ) == backup_manifest

    expected_names = {
        item["relative_path"]
        for item in file_records
    } | {"backup_manifest.json"}

    assert set(
        archive.namelist()
    ) == expected_names

    assert len(
        archive.namelist()
    ) == len(files) + 1

    for item in file_records:

        content = archive.read(
            item["relative_path"]
        )

        assert len(content) == item["size_bytes"]

        assert hashlib.sha256(
            content
        ).hexdigest() == item["sha256"]

print("ZIP integrity verification: PASS")
print("Per-file SHA-256 verification: PASS")

archive_hash = sha256_file(BACKUP_PATH)

with open(
    CHECKSUM_PATH,
    "x",
    encoding="utf-8"
) as f:

    f.write(
        f"{archive_hash}  {BACKUP_PATH.name}\n"
    )

# ------------------------------------------------------------
# 11. Final checkpoint summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL CELL 15 CHECKPOINT REPORT")
print("=" * 70)

print("Latest scientific cell: 15")
print("Research files backed up:", len(files))

print("Human decisions recorded: 22")
print("Remaining human reviews: 428")
print("Unresolved first-batch pairs: 2")

print(
    "Archive size (MiB):",
    round(
        BACKUP_PATH.stat().st_size / 1024**2,
        3
    )
)

print("Archive SHA-256:", archive_hash)

print("\nBackup file:")
print(BACKUP_PATH)

print("\nChecksum file:")
print(CHECKSUM_PATH)

print("\nOriginal images modified: 0")
print("Original images deleted: 0")
print("Labels changed: 0")

print("\nSTATUS: CELL 15 CHECKPOINT BACKUP PASS")
print("QUALITY GATE: Remaining adjudication pending.")
