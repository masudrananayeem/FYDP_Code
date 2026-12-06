
# ============================================================
# BI-EDE RESEARCH PROJECT
# Stage 01: Research Protocol & Dataset Engineering
# Task S1.05 | Cell 02: Dataset Inventory & Integrity Audit
# ============================================================

import hashlib
import json
import warnings
import pandas as pd

from pathlib import Path
from PIL import Image
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

INPUT_DIR = Path("/kaggle/input")
PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"

MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CLASSES = {
    "Healthy Leaf",
    "Leaf Spot Disease",
    "Mosaic Virus Disease"
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".gif"
}

# ------------------------------------------------------------
# 2. Automatically locate the source dataset
# ------------------------------------------------------------

candidates = [
    p for p in INPUT_DIR.rglob("Public dataset")
    if p.is_dir()
    and all((p / c).is_dir() for c in EXPECTED_CLASSES)
]

if len(candidates) != 1:
    raise RuntimeError(
        f"Expected exactly one source dataset. "
        f"Found: {len(candidates)}"
    )

SOURCE_DIR = candidates[0]

print("=" * 65)
print("BI-EDE | SOURCE DATASET INVENTORY")
print("=" * 65)

print("\nSource dataset path:")
print(SOURCE_DIR)

# ------------------------------------------------------------
# 3. Inspect class folders
# ------------------------------------------------------------

actual_classes = {
    p.name for p in SOURCE_DIR.iterdir()
    if p.is_dir()
}

print("\nDetected class folders:")

for class_name in sorted(actual_classes):
    print(" -", class_name)

if actual_classes != EXPECTED_CLASSES:
    raise RuntimeError(
        "Unexpected class folder structure. "
        "Manual review required."
    )

# ------------------------------------------------------------
# 4. SHA-256 hashing function
# ------------------------------------------------------------

def calculate_sha256(file_path):

    sha = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

# ------------------------------------------------------------
# 5. Collect all files recursively
# ------------------------------------------------------------

all_files = sorted(
    p for p in SOURCE_DIR.rglob("*")
    if p.is_file()
)

print("\nTotal files discovered:", len(all_files))

records = []

# ------------------------------------------------------------
# 6. Image integrity and metadata inspection
# ------------------------------------------------------------

for index, file_path in enumerate(all_files, start=1):

    relative_path = file_path.relative_to(SOURCE_DIR)

    record = {
        "file_id": f"SRC_{index:06d}",
        "relative_path": relative_path.as_posix(),
        "domain": "source",
        "original_label": (
            relative_path.parts[0]
            if len(relative_path.parts) > 1
            else None
        ),
        "extension": file_path.suffix.lower(),
        "file_size_bytes": None,
        "sha256": None,
        "width": None,
        "height": None,
        "channels": None,
        "color_mode": None,
        "image_format": None,
        "exif_orientation": None,
        "frame_count": None,
        "status": "pending",
        "error": None,
        "augmentation_status": "unverified"
    }

    try:

        record["file_size_bytes"] = (
            file_path.stat().st_size
        )

        record["sha256"] = calculate_sha256(file_path)

        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:

            record["status"] = "unrecognized_extension"

        else:

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning
                )

                # Verify image file integrity
                with Image.open(file_path) as img:

                    record["width"] = img.width
                    record["height"] = img.height
                    record["color_mode"] = img.mode
                    record["channels"] = len(img.getbands())
                    record["image_format"] = img.format
                    record["exif_orientation"] = (
                        img.getexif().get(274)
                    )
                    record["frame_count"] = getattr(
                        img, "n_frames", 1
                    )

                    img.verify()

                # Reopen and fully decode image
                with Image.open(file_path) as img:

                    img.load()

                    record["status"] = "valid"

    except Exception as error:

        record["status"] = "read_error"
        record["error"] = str(error)

    records.append(record)

    if index % 250 == 0 or index == len(all_files):

        print(
            f"Inspected: {index}/{len(all_files)} files"
        )

# ------------------------------------------------------------
# 7. Create inventory dataframe
# ------------------------------------------------------------

inventory_df = pd.DataFrame(records)

inventory_path = (
    MANIFEST_DIR / "archive_inventory.csv"
)

inventory_df.to_csv(inventory_path, index=False)

# ------------------------------------------------------------
# 8. Generate class-wise summary
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CLASS-WISE FILE INVENTORY")
print("=" * 65)

class_summary = pd.crosstab(
    inventory_df["original_label"].fillna("ROOT"),
    inventory_df["status"],
    margins=True,
    margins_name="TOTAL"
)

print(class_summary.to_string())

# ------------------------------------------------------------
# 9. Image format summary
# ------------------------------------------------------------

print("\nIMAGE FORMAT DISTRIBUTION")

valid_df = inventory_df[
    inventory_df["status"] == "valid"
].copy()

print(
    valid_df["image_format"]
    .value_counts()
    .to_string()
)

print("\nCOLOR MODE DISTRIBUTION")

print(
    valid_df["color_mode"]
    .value_counts()
    .to_string()
)

# ------------------------------------------------------------
# 10. Image dimension inventory
# ------------------------------------------------------------

print("\nIMAGE DIMENSION SUMMARY")

if not valid_df.empty:

    print(
        valid_df[["width", "height"]]
        .describe()
        .round(2)
        .to_string()
    )

# ------------------------------------------------------------
# 11. Report files requiring investigation
# ------------------------------------------------------------

review_df = inventory_df[
    inventory_df["status"] != "valid"
].copy()

review_path = MANIFEST_DIR / "files_requiring_review.csv"

review_df.to_csv(review_path, index=False)

print("\nFILES REQUIRING REVIEW:", len(review_df))

if not review_df.empty:

    print(
        review_df[
            ["relative_path", "status", "error"]
        ].head(20).to_string(index=False)
    )

# ------------------------------------------------------------
# 12. Save reproducibility report
# ------------------------------------------------------------

summary = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "task": "S1.05",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "source_path": str(SOURCE_DIR),
    "total_files": int(len(inventory_df)),
    "valid_images": int(len(valid_df)),
    "read_errors": int(
        (inventory_df["status"] == "read_error").sum()
    ),
    "unrecognized_extensions": int(
        (
            inventory_df["status"]
            == "unrecognized_extension"
        ).sum()
    ),
    "class_file_counts": {
        str(k): int(v)
        for k, v in inventory_df[
            "original_label"
        ].fillna("ROOT").value_counts().items()
    },
    "inventory_sha256": calculate_sha256(inventory_path),
    "raw_vs_augmented_status": "unverified",
    "original_zip_checksum": "not_available_in_current_mount",
    "quality_gate": "pending_manual_review"
}

summary_path = (
    MANIFEST_DIR / "inventory_summary.json"
)

with open(summary_path, "w") as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 65)
print("FINAL INVENTORY REPORT")
print("=" * 65)

print(json.dumps(summary, indent=4))

print("\nSaved artifacts:")
print("1.", inventory_path)
print("2.", review_path)
print("3.", summary_path)

print("\nSTATUS: INVENTORY EXECUTED")
print("S1.05 quality gate: Pending output review.")
