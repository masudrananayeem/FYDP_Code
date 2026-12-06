
# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | Task S1.09
# Cell 11: Native-Resolution Human Review
# Priority Batch 01
# ============================================================

import json
import hashlib
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from IPython.display import display

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

MANIFEST_DIR = PROJECT_DIR / "manifests"

HASH_DIR = MANIFEST_DIR / "duplicate_audit"

VALIDATION_DIR = (
    HASH_DIR
    / "evidence_validation"
    / "20261129T111457_036573Z"
)

RESULT_PATH = (
    VALIDATION_DIR
    / "duplicate_evidence_validation.csv"
)

INVENTORY_PATH = (
    MANIFEST_DIR / "archive_inventory.csv"
)

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify previous artifacts

EXPECTED_HASH = (
    "0120d4d16f5ead1e6cf6b336649fdf071"
    "f22e617e92b6930ee85661b3d6337a1"
)

assert sha256_file(RESULT_PATH) == EXPECTED_HASH

with open(
    MANIFEST_DIR / "inventory_summary.json"
) as f:
    inventory_report = json.load(f)

assert sha256_file(INVENTORY_PATH) == (
    inventory_report["inventory_sha256"]
)

SOURCE_DIR = Path(
    inventory_report["source_path"]
)

inventory = pd.read_csv(INVENTORY_PATH)

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

evidence = pd.read_csv(RESULT_PATH)

priority = evidence[
    evidence["review_priority"].eq(
        "high_priority_review"
    )
].copy()

expected_ids = [
    "REV_00003",
    "REV_00007",
    "REV_00012"
]

assert priority["review_id"].tolist() == expected_ids

print("=" * 65)
print("BI-EDE | NATIVE-RESOLUTION HUMAN REVIEW")
print("=" * 65)

print("Previous artifact integrity: PASS")
print("Priority review pairs:", len(priority))

# 2. Display original images
# No resizing, alignment or image enhancement.

for row in priority.itertuples(index=False):

    print("\n" + "=" * 65)
    print("REVIEW ID:", row.review_id)
    print("=" * 65)

    for role, file_id in [
        ("A", row.file_id_a),
        ("B", row.file_id_b)
    ]:

        record = lookup.loc[file_id]

        path = SOURCE_DIR / record["relative_path"]

        assert path.is_file()

        assert sha256_file(path) == record["sha256"]

        with Image.open(path) as img:

            original = ImageOps.exif_transpose(
                img
            ).convert("RGB")

            print("\nIMAGE", role)
            print("File ID:", file_id)
            print("Width:", original.width)
            print("Height:", original.height)
            print("Source integrity: PASS")

            display(original)

    print("\nHuman decision: PENDING")

print("\n" + "=" * 65)
print("Original images displayed: 6")
print("Images resized by analysis code: NO")
print("Images modified: 0")
print("Labels changed: 0")
print("Human decisions recorded: 0")

print("\nSTATUS: PRIORITY IMAGES READY FOR HUMAN REVIEW")
