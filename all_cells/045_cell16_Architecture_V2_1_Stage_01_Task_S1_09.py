
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 16: Reusable Batch-Based Human Review System
# ============================================================

import json
import hashlib
import zipfile
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime, timezone
from PIL import Image, ImageOps
from IPython.display import display

# ------------------------------------------------------------
# 1. Reviewer configuration
# ------------------------------------------------------------

BATCH_SIZE = 20
PAIRS_PER_SHEET = 5
PREVIEW_SIZE = 700

# First execution: keep this empty.
#
# Decision format:
# REVIEW_ID | DECISION_CODE | OBSERVATION
#
# A = same_image_or_derivative
# B = same_leaf_different_photo
# C = unrelated
# D = uncertain

SUBMITTED_DECISIONS = """

"""

# Add IDs here for native-resolution inspection if needed.

NATIVE_REVIEW_IDS = []

REVIEWER_ID = "researcher_01"

# ------------------------------------------------------------
# 2. Research paths
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"
REVIEW_DIR = HASH_DIR / "expanded_review"

ADJUDICATION_DIR = HASH_DIR / "human_adjudication"

BATCH_ROOT = HASH_DIR / "batch_human_review"

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"

QUEUE_PATH = REVIEW_DIR / "manual_review_template.csv"

EXPECTED_FIRST_BATCH_HASH = (
    "cccb6805738e6b65386de12ee646fe13d7"
    "b88dcfffd036f9d2e5df248e1c99ec"
)

EXPECTED_REMAINING_HASH = (
    "7dbf8c290fd1304e19229f1db456339715"
    "2286c01e7097d724ffec27b722726b"
)

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

print("=" * 70)
print("BI-EDE | REUSABLE HUMAN REVIEW SYSTEM")
print("=" * 70)

assert PROJECT_DIR.is_dir(), (
    "Research directory missing. Restore checkpoint first."
)

# ------------------------------------------------------------
# 3. Discover verified Cell 15 checkpoint
# ------------------------------------------------------------

candidates = [
    path for path in ADJUDICATION_DIR.rglob(
        "first_batch_complete_human_review.csv"
    )
    if sha256_file(path) == EXPECTED_FIRST_BATCH_HASH
]

assert len(candidates) >= 1, (
    "Verified Cell 15 checkpoint not found."
)

FIRST_BATCH_PATH = sorted(candidates)[0]

FIRST_BATCH_DIR = FIRST_BATCH_PATH.parent

REMAINING_PATH = (
    FIRST_BATCH_DIR / "remaining_review_queue.csv"
)

first_report = read_json(
    FIRST_BATCH_DIR / "first_batch_completion_report.json"
)

assert first_report["cell"] == "15"

assert sha256_file(REMAINING_PATH) == (
    EXPECTED_REMAINING_HASH
)

assert sha256_file(FIRST_BATCH_PATH) == (
    first_report["consolidated_review_sha256"]
)

assert sha256_file(REMAINING_PATH) == (
    first_report["remaining_queue_sha256"]
)

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

screening_report = read_json(
    REVIEW_DIR / "expanded_screening_report.json"
)

assert sha256_file(INVENTORY_PATH) == (
    inventory_report["inventory_sha256"]
)

assert sha256_file(QUEUE_PATH) == (
    screening_report["review_queue_sha256"]
)

SOURCE_DIR = Path(inventory_report["source_path"])

assert SOURCE_DIR.is_dir()

print("Cell 15 checkpoint discovery: PASS")
print("Previous artifact integrity: PASS")
print("Checkpoint directory:", FIRST_BATCH_DIR)

# ------------------------------------------------------------
# 4. Load research records
# ------------------------------------------------------------

inventory = pd.read_csv(INVENTORY_PATH)
queue = pd.read_csv(QUEUE_PATH)
first_batch = pd.read_csv(FIRST_BATCH_PATH)
remaining = pd.read_csv(REMAINING_PATH)

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

assert len(queue) == 450
assert len(first_batch) == 22
assert len(remaining) == 428

assert queue["review_id"].is_unique
assert first_batch["review_id"].is_unique
assert remaining["review_id"].is_unique

keys = [
    "review_id",
    "file_id_a",
    "file_id_b"
]

assert len(
    first_batch[keys].merge(
        queue[keys],
        on=keys,
        validate="one_to_one"
    )
) == 22

assert len(
    remaining[keys].merge(
        queue[keys],
        on=keys,
        validate="one_to_one"
    )
) == 428

assert set(first_batch["review_id"]).isdisjoint(
    remaining["review_id"]
)

assert (
    set(first_batch["review_id"])
    | set(remaining["review_id"])
) == set(queue["review_id"])

# ------------------------------------------------------------
# 5. Load all previously saved Cell 16 batches
# ------------------------------------------------------------

completed_ids = set(first_batch["review_id"])

previous_batch_records = []

batch_reports = sorted(
    BATCH_ROOT.glob("*/batch_review_report.json")
)

for report_path in batch_reports:

    report = read_json(report_path)

    assert report["cell"] == "16"

    csv_path = report_path.parent / "batch_decisions.csv"

    assert sha256_file(csv_path) == (
        report["batch_csv_sha256"]
    )

    saved = pd.read_csv(csv_path)

    assert saved["review_id"].is_unique

    assert len(saved) == report["new_decisions"]

    assert len(
        saved[keys].merge(
            remaining[keys],
            on=keys,
            validate="one_to_one"
        )
    ) == len(saved)

    saved_ids = set(saved["review_id"])

    assert completed_ids.isdisjoint(saved_ids), (
        "Repeated human decisions detected."
    )

    completed_ids.update(saved_ids)

    previous_batch_records.append(saved)

pending = remaining[
    ~remaining["review_id"].isin(completed_ids)
].copy()

pending = pending.sort_values(
    "review_id"
).reset_index(drop=True)

current_batch = pending.head(BATCH_SIZE).copy()

print("Previous batch integrity: PASS")
print("Human decisions already recorded:", len(completed_ids))
print("Remaining reviews:", len(pending))

# ------------------------------------------------------------
# 6. Verified source-image loader
# ------------------------------------------------------------

def load_verified_image(file_id):

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == record["sha256"]

    with Image.open(path) as img:

        return ImageOps.exif_transpose(
            img
        ).convert("RGB")

# ------------------------------------------------------------
# 7. Parse researcher-submitted decisions
# ------------------------------------------------------------

decision_mapping = {
    "A": "same_image_or_derivative",
    "B": "same_leaf_different_photo",
    "C": "unrelated",
    "D": "uncertain"
}

submitted = []

for line in SUBMITTED_DECISIONS.strip().splitlines():

    if not line.strip():
        continue

    parts = line.split("|", 2)

    assert len(parts) == 3, (
        f"Invalid decision format: {line}"
    )

    review_id, code, note = [
        part.strip() for part in parts
    ]

    code = code.upper()

    assert code in decision_mapping, (
        f"Invalid decision code: {code}"
    )

    assert note, (
        f"Observation required: {review_id}"
    )

    submitted.append({
        "review_id": review_id,
        "human_relationship": decision_mapping[code],
        "human_review_notes": note
    })

# ------------------------------------------------------------
# 8. Save submitted human decisions
# ------------------------------------------------------------

if submitted:

    decisions = pd.DataFrame(submitted)

    assert decisions["review_id"].is_unique

    assert set(decisions["review_id"]).issubset(
        set(current_batch["review_id"])
    ), "Submit only currently displayed, unreviewed IDs."

    identity_columns = [
        "review_id",
        "file_id_a",
        "file_id_b",
        "relative_path_a",
        "relative_path_b"
    ]

    records = current_batch[
        identity_columns
    ].merge(
        decisions,
        on="review_id",
        validate="one_to_one"
    )

    assert len(records) == len(decisions)

    action_mapping = {
        "same_image_or_derivative":
            "candidate_duplicate_group",

        "same_leaf_different_photo":
            "candidate_same_leaf_group",

        "unrelated":
            "no_link_proposed_pending_final_review",

        "uncertain":
            "conservative_hold"
    }

    records["proposed_grouping"] = (
        records["human_relationship"]
        .map(action_mapping)
    )

    records["human_reviewer_id"] = REVIEWER_ID

    records["recorded_timestamp_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )

    records["review_source"] = (
        "Researcher-submitted Cell 16 decision"
    )

    records["original_resolution_verification"] = (
        "not_independently_verified"
    )

    records["final_duplicate_decision"] = "pending"
    records["final_exclusion_decision"] = "pending"
    records["disease_label_verification"] = "pending"

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output_dir = BATCH_ROOT / run_id

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    batch_path = output_dir / "batch_decisions.csv"

    records.to_csv(
        batch_path,
        index=False,
        encoding="utf-8-sig"
    )

    verified = pd.read_csv(batch_path)

    assert len(verified) == len(records)

    for col in [
        "review_id",
        "human_relationship",
        "human_review_notes"
    ]:
        assert verified[col].tolist() == records[col].tolist()

    completed_ids.update(records["review_id"])

    report = {
        "project": "BI-EDE",
        "architecture_version": "2.1",
        "stage": "01",
        "task": "S1.09",
        "cell": "16",
        "run_id": run_id,
        "new_decisions": len(records),
        "total_human_decisions": len(completed_ids),
        "remaining_reviews": 450 - len(completed_ids),
        "batch_csv_sha256": sha256_file(batch_path),
        "decision_distribution":
            records["human_relationship"]
            .value_counts().to_dict(),
        "final_exclusions": 0,
        "labels_changed": 0
    }

    save_json(
        output_dir / "batch_review_report.json",
        report
    )

    print("\nBATCH DECISION RECORDING: PASS")

    print(json.dumps(
        report, indent=4, ensure_ascii=False
    ))

    # --------------------------------------------------------
    # 9. Automatic verified checkpoint after submission
    # --------------------------------------------------------

    backup_path = WORK_DIR / (
        f"BI-EDE_Stage01_Cell16_{run_id}.zip"
    )

    files = sorted(
        p for p in PROJECT_DIR.rglob("*")
        if p.is_file()
    )

    file_records = [
        {
            "relative_path": str(
                path.relative_to(WORK_DIR)
            ),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path)
        }
        for path in files
    ]

    backup_manifest = {
        "project": "BI-EDE",
        "architecture_version": "2.1",
        "stage": "01",
        "latest_scientific_cell": "16",
        "human_decisions_recorded": len(completed_ids),
        "remaining_human_reviews": 450 - len(completed_ids),
        "total_research_files": len(files),
        "quality_gate": "pending_remaining_adjudication",
        "files": file_records
    }

    with zipfile.ZipFile(
        backup_path,
        mode="x",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for path in files:

            archive.write(
                path,
                arcname=str(path.relative_to(WORK_DIR))
            )

        archive.writestr(
            "backup_manifest.json",
            json.dumps(backup_manifest, indent=4)
        )

    with zipfile.ZipFile(backup_path) as archive:

        assert archive.testzip() is None

        assert json.loads(
            archive.read("backup_manifest.json")
        ) == backup_manifest

        assert len(archive.namelist()) == len(files) + 1

        for item in file_records:

            content = archive.read(
                item["relative_path"]
            )

            assert len(content) == item["size_bytes"]

            assert hashlib.sha256(
                content
            ).hexdigest() == item["sha256"]

    archive_hash = sha256_file(backup_path)

    checksum_path = Path(str(backup_path) + ".sha256")

    checksum_path.write_text(
        f"{archive_hash}  {backup_path.name}\n",
        encoding="utf-8"
    )

    print("\nCHECKPOINT BACKUP: PASS")
    print("Per-file checksum verification: PASS")
    print("Research files backed up:", len(files))
    print("Backup file:", backup_path)
    print("Checksum file:", checksum_path)
    print("Archive SHA-256:", archive_hash)

    print("\nIMPORTANT:")
    print("Download the new backup.")
    print("Clear SUBMITTED_DECISIONS before next execution.")

# ------------------------------------------------------------
# 10. Display native-resolution images if requested
# ------------------------------------------------------------

elif NATIVE_REVIEW_IDS:

    assert set(NATIVE_REVIEW_IDS).issubset(
        set(current_batch["review_id"])
    )

    for review_id in NATIVE_REVIEW_IDS:

        row = current_batch.loc[
            current_batch["review_id"].eq(review_id)
        ].iloc[0]

        print("\nNATIVE REVIEW:", review_id)

        for role, file_id in [
            ("A", row["file_id_a"]),
            ("B", row["file_id_b"])
        ]:

            image = load_verified_image(file_id)

            print("Image:", role)
            print("File ID:", file_id)
            print("Native dimensions:", image.size)

            display(image)

# ------------------------------------------------------------
# 11. Display next unreviewed batch
# ------------------------------------------------------------

else:

    print("\nCURRENT REVIEW BATCH")

    print(
        current_batch[keys].to_string(index=False)
    )

    sheet_count = 0

    for start in range(
        0, len(current_batch), PAIRS_PER_SHEET
    ):

        sheet = current_batch.iloc[
            start:start + PAIRS_PER_SHEET
        ]

        sheet_count += 1

        fig, axes = plt.subplots(
            len(sheet),
            2,
            figsize=(12, 3.5 * len(sheet)),
            squeeze=False
        )

        for index, row in enumerate(
            sheet.itertuples(index=False)
        ):

            image_a = load_verified_image(row.file_id_a)
            image_b = load_verified_image(row.file_id_b)

            image_a.thumbnail(
                (PREVIEW_SIZE, PREVIEW_SIZE),
                Image.Resampling.LANCZOS
            )

            image_b.thumbnail(
                (PREVIEW_SIZE, PREVIEW_SIZE),
                Image.Resampling.LANCZOS
            )

            axes[index, 0].imshow(image_a)
            axes[index, 1].imshow(image_b)

            axes[index, 0].set_title(
                f"{row.review_id} | A | {row.file_id_a}"
            )

            axes[index, 1].set_title(
                f"{row.review_id} | B | {row.file_id_b}"
            )

            axes[index, 0].axis("off")
            axes[index, 1].axis("off")

        fig.suptitle(
            f"BI-EDE | Review Sheet {sheet_count:02d}"
        )

        fig.tight_layout()

        plt.show()
        plt.close(fig)

    print("\nDECISION TEMPLATE")

    for review_id in current_batch["review_id"]:

        print(f"{review_id} |  | ")

    print("\nComparison sheets displayed:", sheet_count)

# ------------------------------------------------------------
# 12. Final review progress
# ------------------------------------------------------------

assert sha256_file(FIRST_BATCH_PATH) == (
    EXPECTED_FIRST_BATCH_HASH
)

assert sha256_file(REMAINING_PATH) == (
    EXPECTED_REMAINING_HASH
)

print("\n" + "=" * 70)
print("HUMAN REVIEW PROGRESS")
print("=" * 70)

print("Total review queue: 450")
print("Human decisions recorded:", len(completed_ids))
print("Remaining reviews:", 450 - len(completed_ids))

print(
    "Review coverage (%):",
    round(len(completed_ids) / 450 * 100, 4)
)

print("Original images modified: 0")
print("Original images deleted: 0")
print("Labels changed: 0")

if len(completed_ids) == 450:
    print("\nSTATUS: INITIAL REVIEW QUEUE COMPLETED")
elif submitted:
    print("\nSTATUS: BATCH DECISIONS SAVED")
else:
    print("\nSTATUS: NEXT BATCH READY FOR HUMAN REVIEW")

print("QUALITY GATE: Final adjudication pending.")
