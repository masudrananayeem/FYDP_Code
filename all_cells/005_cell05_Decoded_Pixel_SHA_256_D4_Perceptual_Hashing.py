
# ============================================================
# BI-EDE RESEARCH PROJECT
# Stage 01: Research Protocol & Dataset Engineering
# Task S1.09 | Cell 05
# Decoded-Pixel SHA-256 & D4 Perceptual Hashing
# ============================================================

import hashlib
import json
import struct
import io
import time
import warnings

import numpy as np
import pandas as pd
import cv2

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

MANIFEST_DIR = PROJECT_DIR / "manifests"
REVIEW_DIR = MANIFEST_DIR / "expert_review"

HASH_DIR = MANIFEST_DIR / "duplicate_audit"

HASH_DIR.mkdir(
    parents=True, exist_ok=True
)

INVENTORY_PATH = (
    MANIFEST_DIR / "archive_inventory.csv"
)

SUMMARY_PATH = (
    MANIFEST_DIR / "inventory_summary.json"
)

PARENT_REVIEW_PATH = (
    REVIEW_DIR / "augmentation_parent_review.csv"
)

HASH_IMAGE_SIZE = 32
HASH_DCT_SIZE = 8

for path in [
    INVENTORY_PATH,
    SUMMARY_PATH,
    PARENT_REVIEW_PATH
]:
    assert path.is_file(), f"Missing file: {path}"

with open(SUMMARY_PATH) as f:
    inventory_summary = json.load(f)

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

assert SOURCE_DIR.is_dir()

# ------------------------------------------------------------
# 2. Verify previous inventory
# ------------------------------------------------------------

inventory_hash = hashlib.sha256(
    INVENTORY_PATH.read_bytes()
).hexdigest()

assert (
    inventory_hash ==
    inventory_summary["inventory_sha256"]
), "Inventory hash mismatch."

df = pd.read_csv(INVENTORY_PATH)

df = df[df["status"] == "valid"].copy()

assert len(df) == inventory_summary["valid_images"]
assert df["file_id"].is_unique
assert df["relative_path"].is_unique
assert df["sha256"].notna().all()

print("=" * 70)
print("BI-EDE | ADVANCED DUPLICATE HASHING")
print("=" * 70)

print("Inventory verification: PASS")
print("Total valid images:", len(df))
print("Source directory:", SOURCE_DIR)

# ------------------------------------------------------------
# 3. Decoded-pixel hashing
# ------------------------------------------------------------

def decoded_pixel_hash(rgb_image):

    pixels = np.ascontiguousarray(
        np.asarray(rgb_image, dtype=np.uint8)
    )

    height, width, channels = pixels.shape

    sha = hashlib.sha256()

    # Include dimensions and channels in the hash.
    sha.update(
        struct.pack(
            ">III",
            height,
            width,
            channels
        )
    )

    sha.update(memoryview(pixels).cast("B"))

    return sha.hexdigest()

# ------------------------------------------------------------
# 4. Perceptual hashing using DCT
# ------------------------------------------------------------

def perceptual_hash(gray_array):

    gray_array = np.ascontiguousarray(
        gray_array,
        dtype=np.float32
    )

    coefficients = cv2.dct(gray_array)

    low_frequencies = coefficients[
        :HASH_DCT_SIZE,
        :HASH_DCT_SIZE
    ].flatten()

    # Exclude the DC coefficient.
    # Result: 63-bit perceptual hash.

    frequencies = low_frequencies[1:]

    median = np.median(frequencies)

    bits = frequencies > median

    hash_value = 0

    for bit in bits:
        hash_value = (
            (hash_value << 1) | int(bit)
        )

    # Preserve leading zeros.
    return f"{hash_value:016x}"

# ------------------------------------------------------------
# 5. Eight D4 geometric transformations
# ------------------------------------------------------------

D4_NAMES = [
    "identity",
    "rotate_90",
    "rotate_180",
    "rotate_270",
    "flip",
    "flip_rotate_90",
    "flip_rotate_180",
    "flip_rotate_270"
]

HASH_COLUMNS = [
    f"phash_{name}"
    for name in D4_NAMES
]

def d4_transforms(array):

    rotations = [
        np.rot90(array, k)
        for k in range(4)
    ]

    flipped = np.fliplr(array)

    flipped_rotations = [
        np.rot90(flipped, k)
        for k in range(4)
    ]

    return rotations + flipped_rotations

def calculate_d4_hashes(rgb_image):

    gray = rgb_image.convert("L")

    gray = gray.resize(
        (HASH_IMAGE_SIZE, HASH_IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    gray_array = np.asarray(
        gray,
        dtype=np.float32
    )

    return {
        name: perceptual_hash(transformed)
        for name, transformed in zip(
            D4_NAMES,
            d4_transforms(gray_array)
        )
    }

# ------------------------------------------------------------
# 6. Hamming distance
# ------------------------------------------------------------

def hamming_distance(hash_a, hash_b):

    return (
        int(hash_a, 16) ^
        int(hash_b, 16)
    ).bit_count()

def minimum_d4_distance(hashes_a, hashes_b):

    return min(
        hamming_distance(a, b)
        for a in hashes_a
        for b in hashes_b
    )

# ------------------------------------------------------------
# 7. Hashing unit tests
# ------------------------------------------------------------

rng = np.random.default_rng(42)

test_array = rng.integers(
    0, 256,
    size=(HASH_IMAGE_SIZE, HASH_IMAGE_SIZE),
    dtype=np.uint8
)

original_hashes = {
    perceptual_hash(arr)
    for arr in d4_transforms(test_array)
}

for transformed in d4_transforms(test_array):

    transformed_hashes = {
        perceptual_hash(arr)
        for arr in d4_transforms(transformed)
    }

    assert original_hashes == transformed_hashes

assert hamming_distance(
    "0000000000000000",
    "0000000000000000"
) == 0

assert hamming_distance(
    "0000000000000000",
    "0000000000000001"
) == 1

test_rgb = Image.fromarray(
    np.zeros((8, 8, 3), dtype=np.uint8)
)

assert decoded_pixel_hash(
    test_rgb
) == decoded_pixel_hash(
    test_rgb.copy()
)

print("\nHASHING UNIT TESTS")
print("D4 transformation test: PASS")
print("Hamming distance test: PASS")
print("Pixel hash consistency test: PASS")

# ------------------------------------------------------------
# 8. Compute hashes for all source images
# ------------------------------------------------------------

records = []
hash_cache = {}

cache_hits = 0

print("\nPROCESSING SOURCE IMAGES")

for index, row in enumerate(
    df.itertuples(index=False),
    start=1
):

    image_path = (
        SOURCE_DIR / row.relative_path
    )

    record = {
        "file_id": row.file_id,
        "relative_path": row.relative_path,
        "original_label": row.original_label,
        "file_sha256": row.sha256,
        "pixel_hash": None,
        "oriented_width": None,
        "oriented_height": None,
        "hash_status": "pending",
        "error": ""
    }

    for column in HASH_COLUMNS:
        record[column] = None

    try:

        assert image_path.is_file()

        # Verify original file hash.
        image_bytes = image_path.read_bytes()

        current_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        assert current_hash == row.sha256, (
            "Source file hash mismatch"
        )

        # Exact byte duplicates reuse calculations
        # only after individual file verification.

        if current_hash in hash_cache:

            record.update(
                hash_cache[current_hash]
            )

            cache_hits += 1

        else:

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning
                )

                with Image.open(
                    io.BytesIO(image_bytes)
                ) as img:

                    img.load()

                    oriented = ImageOps.exif_transpose(
                        img
                    )

                    rgb = oriented.convert("RGB")

                    pixel_sha = decoded_pixel_hash(
                        rgb
                    )

                    d4_hashes = calculate_d4_hashes(
                        rgb
                    )

                    computed = {
                        "pixel_hash": pixel_sha,
                        "oriented_width": rgb.width,
                        "oriented_height": rgb.height,
                        "hash_status": "valid"
                    }

                    for name, value in d4_hashes.items():

                        computed[
                            f"phash_{name}"
                        ] = value

                    hash_cache[current_hash] = computed

                    record.update(computed)

        del image_bytes

    except Exception as error:

        record["hash_status"] = "error"
        record["error"] = str(error)

    records.append(record)

    if index % 100 == 0 or index == len(df):

        elapsed = (
            time.perf_counter() - START_TIME
        )

        print(
            f"Processed: {index}/{len(df)}"
            f" | Elapsed: {elapsed / 60:.2f} min"
        )

# ------------------------------------------------------------
# 9. Save full hash inventory
# ------------------------------------------------------------

hash_df = pd.DataFrame(records)

hash_inventory_path = (
    HASH_DIR / "source_image_hashes.csv"
)

hash_df.to_csv(
    hash_inventory_path,
    index=False
)

error_df = hash_df[
    hash_df["hash_status"] != "valid"
].copy()

error_df.to_csv(
    HASH_DIR / "hashing_errors.csv",
    index=False
)

print("\nHASH COMPUTATION SUMMARY")

print(
    hash_df["hash_status"]
    .value_counts()
    .to_string()
)

print("Exact-file cache hits:", cache_hits)

if not error_df.empty:

    print(
        error_df[
            ["relative_path", "error"]
        ].head(20).to_string(index=False)
    )

    raise RuntimeError(
        "Hashing errors detected. "
        "Review errors before continuing."
    )

assert hash_df["pixel_hash"].notna().all()

assert (
    hash_df[HASH_COLUMNS]
    .notna()
    .all()
    .all()
)

# ------------------------------------------------------------
# 10. Decoded-pixel duplicate detection
# ------------------------------------------------------------

pixel_duplicates = hash_df[
    hash_df.duplicated(
        "pixel_hash",
        keep=False
    )
].copy()

pixel_group_records = []

for index, (pixel_hash, group) in enumerate(
    pixel_duplicates.groupby(
        "pixel_hash",
        sort=True
    ),
    start=1
):

    labels = sorted(
        group["original_label"].unique()
    )

    unique_file_hashes = (
        group["file_sha256"].nunique()
    )

    pixel_group_records.append({
        "pixel_group_id": f"PIXEL_{index:05d}",
        "pixel_hash": pixel_hash,
        "image_count": len(group),
        "unique_file_hashes": unique_file_hashes,
        "cross_class_conflict": len(labels) > 1,
        "different_file_same_pixels": (
            unique_file_hashes > 1
        ),
        "original_labels": " | ".join(labels),
        "file_ids": " | ".join(group["file_id"]),
        "relative_paths": " | ".join(
            group["relative_path"]
        ),
        "review_status": "pending"
    })

pixel_groups_df = pd.DataFrame(
    pixel_group_records,
    columns=[
        "pixel_group_id",
        "pixel_hash",
        "image_count",
        "unique_file_hashes",
        "cross_class_conflict",
        "different_file_same_pixels",
        "original_labels",
        "file_ids",
        "relative_paths",
        "review_status"
    ]
)

additional_pixel_groups = pixel_groups_df[
    pixel_groups_df[
        "different_file_same_pixels"
    ].astype(bool)
].copy()

pixel_conflicts = pixel_groups_df[
    pixel_groups_df[
        "cross_class_conflict"
    ].astype(bool)
].copy()

print("\nDECODED-PIXEL DUPLICATE AUDIT")

print(
    "Unique decoded-pixel hashes:",
    hash_df["pixel_hash"].nunique()
)

print(
    "Images in pixel duplicate groups:",
    len(pixel_duplicates)
)

print(
    "Total pixel duplicate groups:",
    len(pixel_groups_df)
)

print(
    "Groups with different file hashes "
    "but identical pixels:",
    len(additional_pixel_groups)
)

print(
    "Cross-class pixel duplicate groups:",
    len(pixel_conflicts)
)

pixel_groups_df.to_csv(
    HASH_DIR / "pixel_duplicate_groups.csv",
    index=False
)

additional_pixel_groups.to_csv(
    HASH_DIR / "additional_pixel_duplicates.csv",
    index=False
)

pixel_conflicts.to_csv(
    HASH_DIR / "pixel_label_conflicts.csv",
    index=False
)

# ------------------------------------------------------------
# 11. Suspected augmentation parent comparison
# ------------------------------------------------------------

parents_df = pd.read_csv(
    PARENT_REVIEW_PATH
)

hash_lookup = hash_df.set_index(
    "file_id",
    verify_integrity=True
)

parent_records = []

for row in parents_df.itertuples(index=False):

    if row.parent_candidate_count != 1:
        continue

    child_id = row.file_id

    parent_id = str(
        row.candidate_parent_ids
    ).strip()

    assert child_id in hash_lookup.index
    assert parent_id in hash_lookup.index

    child = hash_lookup.loc[child_id]
    parent = hash_lookup.loc[parent_id]

    child_hashes = [
        child[c] for c in HASH_COLUMNS
    ]

    parent_hashes = [
        parent[c] for c in HASH_COLUMNS
    ]

    distance = minimum_d4_distance(
        child_hashes,
        parent_hashes
    )

    parent_records.append({
        "child_id": child_id,
        "parent_id": parent_id,
        "child_path": child["relative_path"],
        "parent_path": parent["relative_path"],
        "minimum_d4_hamming_distance": distance,
        "verified_derivative": "pending",
        "review_decision": "pending"
    })

parent_comparison = pd.DataFrame(
    parent_records,
    columns=[
        "child_id",
        "parent_id",
        "child_path",
        "parent_path",
        "minimum_d4_hamming_distance",
        "verified_derivative",
        "review_decision"
    ]
)

parent_comparison.to_csv(
    HASH_DIR / "augmentation_parent_phash.csv",
    index=False
)

print("\nAUGMENTATION PARENT COMPARISON")

print(
    "Candidate parent pairs compared:",
    len(parent_comparison)
)

if not parent_comparison.empty:

    print(
        parent_comparison[[
            "child_id",
            "parent_id",
            "minimum_d4_hamming_distance"
        ]].to_string(index=False)
    )

    print("\nPARENT DISTANCE STATISTICS")

    print(
        parent_comparison[
            "minimum_d4_hamming_distance"
        ].describe().round(2).to_string()
    )

print("\nNo similarity threshold applied.")
print("No parent relationship automatically confirmed.")

# ------------------------------------------------------------
# 12. Save hashing configuration
# ------------------------------------------------------------

hash_config = {
    "pixel_hash_algorithm": "SHA-256",
    "pixel_hash_encoding": (
        "big-endian height, width, channels "
        "followed by contiguous RGB bytes"
    ),
    "exif_orientation_corrected": True,
    "phash_algorithm": "DCT median threshold",
    "phash_input_size": HASH_IMAGE_SIZE,
    "phash_low_frequency_size": HASH_DCT_SIZE,
    "phash_effective_bits": 63,
    "phash_storage": "16-character hexadecimal",
    "dc_coefficient_excluded": True,
    "resize_method": "Pillow LANCZOS",
    "d4_transformations": D4_NAMES,
    "similarity_metric": "minimum D4 Hamming distance",
    "similarity_threshold": None,
    "threshold_calibration": "pending",
    "opencv_version": cv2.__version__,
    "numpy_version": np.__version__,
    "manual_review_required": True
}

with open(
    HASH_DIR / "hashing_config.json",
    "w"
) as f:

    json.dump(hash_config, f, indent=4)

# ------------------------------------------------------------
# 13. Final audit report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "task": "S1.09",
    "cell": "05",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "total_images": int(len(hash_df)),
    "successfully_hashed": int(
        (hash_df["hash_status"] == "valid").sum()
    ),
    "hashing_errors": int(len(error_df)),
    "unique_file_hashes": int(
        hash_df["file_sha256"].nunique()
    ),
    "unique_pixel_hashes": int(
        hash_df["pixel_hash"].nunique()
    ),
    "exact_file_cache_hits": cache_hits,
    "pixel_duplicate_groups": int(
        len(pixel_groups_df)
    ),
    "additional_pixel_duplicate_groups": int(
        len(additional_pixel_groups)
    ),
    "cross_class_pixel_duplicate_groups": int(
        len(pixel_conflicts)
    ),
    "d4_hashes_per_image": len(D4_NAMES),
    "augmentation_parent_pairs_compared": int(
        len(parent_comparison)
    ),
    "threshold_calibration": "pending",
    "near_duplicate_candidate_search": "pending",
    "manual_review": "pending",
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "hash_inventory_sha256": hashlib.sha256(
        hash_inventory_path.read_bytes()
    ).hexdigest(),
    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),
    "quality_gate": "pending_review"
}

with open(
    HASH_DIR / "hashing_summary.json",
    "w"
) as f:

    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("FINAL HASHING AUDIT REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nSAVED ARTIFACTS")

for path in sorted(HASH_DIR.iterdir()):
    print(" -", path.name)

print("\nSTATUS: HASH COMPUTATION COMPLETE")
print("QUALITY GATE: Pending similarity review.")
