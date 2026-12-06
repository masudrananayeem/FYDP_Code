
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 13: Remaining First-Batch Human Review
# ============================================================

import json
import hashlib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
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

HUMAN_DIR = (
    HASH_DIR
    / "human_adjudication"
    / "20261129T112554_391766Z"
)

INVENTORY_PATH = (
    MANIFEST_DIR / "archive_inventory.csv"
)

QUEUE_PATH = (
    REVIEW_DIR / "manual_review_template.csv"
)

EVIDENCE_PATH = (
    VALIDATION_DIR / "duplicate_evidence_validation.csv"
)

HUMAN_PATH = (
    HUMAN_DIR / "priority_batch01_human_review.csv"
)

PAIRS_PER_SHEET = 5
PREVIEW_SIZE = 700

# Add review IDs here if native-resolution
# inspection is needed, then rerun this cell.
#
# Example:
# NATIVE_REVIEW_IDS = ["REV_00004"]

NATIVE_REVIEW_IDS = []

# ------------------------------------------------------------
# 2. Verify previous research artifacts
# ------------------------------------------------------------

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

screening_report = read_json(
    REVIEW_DIR / "expanded_screening_report.json"
)

validation_report = read_json(
    VALIDATION_DIR / "evidence_validation_report.json"
)

human_report = read_json(
    HUMAN_DIR / "human_review_report.json"
)

required_hashes = {
    INVENTORY_PATH:
        inventory_report["inventory_sha256"],

    QUEUE_PATH:
        screening_report["review_queue_sha256"],

    EVIDENCE_PATH:
        validation_report["results_sha256"],

    HUMAN_PATH:
        human_report["review_csv_sha256"]
}

for path, expected_hash in required_hashes.items():

    assert path.is_file(), f"Missing: {path}"

    assert sha256_file(path) == expected_hash, (
        f"Checksum mismatch: {path.name}"
    )

assert sha256_file(HUMAN_PATH) == (
    "8243b3822b57106cbf93402ede166a2bc"
    "787c7ad6f0e3d114159274479cb0ee7"
)

SOURCE_DIR = Path(inventory_report["source_path"])

assert SOURCE_DIR.is_dir()

print("=" * 70)
print("BI-EDE | REMAINING FIRST-BATCH HUMAN REVIEW")
print("=" * 70)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load review records
# ------------------------------------------------------------

inventory = pd.read_csv(INVENTORY_PATH)
queue = pd.read_csv(QUEUE_PATH)
evidence = pd.read_csv(EVIDENCE_PATH)
human = pd.read_csv(HUMAN_PATH)

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

assert len(queue) == 450
assert len(evidence) == 22
assert len(human) == 3

assert queue["review_id"].is_unique
assert evidence["review_id"].is_unique
assert human["review_id"].is_unique

keys = [
    "review_id",
    "file_id_a",
    "file_id_b"
]

assert evidence[keys].equals(
    queue.iloc[:22][keys].reset_index(drop=True)
)

verified_human = human[keys].merge(
    evidence[keys],
    on=keys,
    validate="one_to_one"
)

assert len(verified_human) == 3

completed_ids = set(human["review_id"])

assert completed_ids == {
    "REV_00003",
    "REV_00007",
    "REV_00012"
}

remaining = evidence[
    ~evidence["review_id"].isin(completed_ids)
].copy()

remaining = remaining.reset_index(drop=True)

assert len(remaining) == 19

assert remaining["review_priority"].eq(
    "standard_review"
).all()

print("Review pair identity verification: PASS")
print("Total first-batch pairs:", len(evidence))
print("Previously recorded decisions:", len(human))
print("Remaining first-batch pairs:", len(remaining))

print("\nREMAINING REVIEW IDS")

print(
    remaining[keys].to_string(index=False)
)

# ------------------------------------------------------------
# 4. Load verified source image
# ------------------------------------------------------------

def load_verified_image(file_id):

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file(), f"Missing image: {path}"

    assert sha256_file(path) == record["sha256"], (
        f"Source content mismatch: {file_id}"
    )

    with Image.open(path) as img:

        return ImageOps.exif_transpose(
            img
        ).convert("RGB")

# ------------------------------------------------------------
# 5. Display side-by-side comparison sheets
# ------------------------------------------------------------

# Disease labels and matching scores are omitted
# from the sheets to reduce reviewer anchoring.
#
# Only display copies are resized.
# Original source files remain unchanged.

sheet_count = 0

if not NATIVE_REVIEW_IDS:

    for start in range(
        0,
        len(remaining),
        PAIRS_PER_SHEET
    ):

        batch = remaining.iloc[
            start:start + PAIRS_PER_SHEET
        ]

        sheet_count += 1

        fig, axes = plt.subplots(
            len(batch),
            2,
            figsize=(12, 3.5 * len(batch)),
            squeeze=False
        )

        for index, row in enumerate(
            batch.itertuples(index=False)
        ):

            image_a = load_verified_image(
                row.file_id_a
            )

            image_b = load_verified_image(
                row.file_id_b
            )

            image_a.thumbnail(
                (PREVIEW_SIZE, PREVIEW_SIZE),
                Image.Resampling.LANCZOS
            )

            image_b.thumbnail(
                (PREVIEW_SIZE, PREVIEW_SIZE),
                Image.Resampling.LANCZOS
            )

            axes[index, 0].imshow(image_a)

            axes[index, 0].set_title(
                f"{row.review_id} | A | {row.file_id_a}",
                fontsize=11
            )

            axes[index, 1].imshow(image_b)

            axes[index, 1].set_title(
                f"{row.review_id} | B | {row.file_id_b}",
                fontsize=11
            )

            axes[index, 0].axis("off")
            axes[index, 1].axis("off")

        fig.suptitle(
            f"BI-EDE | HUMAN REVIEW SHEET {sheet_count:02d}",
            fontsize=15
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.97]
        )

        plt.show()
        plt.close(fig)

    assert sheet_count == 4

# ------------------------------------------------------------
# 6. Optional native-resolution inspection
# ------------------------------------------------------------

else:

    assert set(NATIVE_REVIEW_IDS).issubset(
        set(remaining["review_id"])
    )

    for review_id in NATIVE_REVIEW_IDS:

        row = remaining.loc[
            remaining["review_id"].eq(review_id)
        ].iloc[0]

        print("\n" + "=" * 70)
        print("NATIVE REVIEW:", review_id)
        print("=" * 70)

        for role, file_id in [
            ("A", row["file_id_a"]),
            ("B", row["file_id_b"])
        ]:

            image = load_verified_image(file_id)

            print("\nImage:", role)
            print("File ID:", file_id)
            print("Native dimensions:", image.size)

            display(image)

# ------------------------------------------------------------
# 7. Verify previous artifacts remain unchanged
# ------------------------------------------------------------

for path, expected_hash in required_hashes.items():

    assert sha256_file(path) == expected_hash

# ------------------------------------------------------------
# 8. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL HUMAN REVIEW PREPARATION SUMMARY")
print("=" * 70)

print("Total human review queue:", len(queue))
print("First-batch pairs:", len(evidence))
print("Previously recorded decisions:", len(human))
print("Remaining first-batch pairs:", len(remaining))
print("Comparison sheets displayed:", sheet_count)
print("Native review pairs:", len(NATIVE_REVIEW_IDS))
print("Previous artifacts unchanged: PASS")
print("New human decisions recorded: 0")
print("Original images modified: 0")
print("Original images deleted: 0")
print("Labels changed: 0")

print("\nSTATUS: HUMAN REVIEW MATERIALS READY")
print("QUALITY GATE: Human adjudication pending.")
