
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture Version: 2.1
# Day 02 | Stage 01 | Task S1.09 | Cell 06
# Similarity Calibration & Near-Duplicate Candidate Search
# ============================================================

import hashlib
import json
import io
import csv
import time
import math

import numpy as np
import pandas as pd
import cv2

from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance
from datetime import datetime, timezone

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"
CALIBRATION_DIR = HASH_DIR / "similarity_calibration"

CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLES_PER_CLASS = 40
CALIBRATION_PER_CLASS = 20
REQUIRED_SYNTHETIC_RECALL = 0.95

BLOCK_SIZE = 128
HASH_IMAGE_SIZE = 32
HASH_DCT_SIZE = 8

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
    f"phash_{name}" for name in D4_NAMES
]

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"
HASH_PATH = HASH_DIR / "source_image_hashes.csv"

# ------------------------------------------------------------
# 2. Verify restored research artifacts
# ------------------------------------------------------------

def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

with open(
    PROJECT_DIR / "configs/day02_restore_report.json"
) as file:

    restore_report = json.load(file)

assert restore_report["verified_files"] == 29

assert restore_report["restore_verification"] in {
    "PASS",
    "PASS_WITH_EXTRACTED_BACKUP"
}

with open(
    MANIFEST_DIR / "inventory_summary.json"
) as file:

    inventory_summary = json.load(file)

with open(
    HASH_DIR / "hashing_summary.json"
) as file:

    hash_summary = json.load(file)

assert sha256_file(INVENTORY_PATH) == (
    inventory_summary["inventory_sha256"]
)

assert sha256_file(HASH_PATH) == (
    hash_summary["hash_inventory_sha256"]
)

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

assert SOURCE_DIR.is_dir()

inventory_df = pd.read_csv(
    INVENTORY_PATH,
    dtype={"sha256": str}
)

hash_df = pd.read_csv(
    HASH_PATH,
    dtype={
        **{column: str for column in HASH_COLUMNS},
        "pixel_hash": str,
        "file_sha256": str
    }
)

assert len(hash_df) == 3415
assert len(inventory_df) == 3415
assert hash_df["file_id"].is_unique
assert hash_df["hash_status"].eq("valid").all()
assert hash_df["pixel_hash"].nunique() == 3281

for column in HASH_COLUMNS:

    assert hash_df[column].str.fullmatch(
        r"[0-9a-f]{16}"
    ).all()

comparison = hash_df.merge(
    inventory_df[
        ["file_id", "relative_path", "sha256"]
    ],
    on="file_id",
    suffixes=("", "_original"),
    validate="one_to_one"
)

assert len(comparison) == 3415

assert comparison["relative_path"].eq(
    comparison["relative_path_original"]
).all()

assert comparison["file_sha256"].eq(
    comparison["sha256"]
).all()

print("=" * 70)
print("BI-EDE | SIMILARITY CALIBRATION")
print("=" * 70)

print("Restored artifact verification: PASS")
print("Hash inventory verification: PASS")

# ------------------------------------------------------------
# 3. Reverify mounted source image contents
# ------------------------------------------------------------

print("\nSOURCE CONTENT VERIFICATION")

for index, row in enumerate(
    inventory_df.itertuples(index=False),
    start=1
):

    image_path = SOURCE_DIR / row.relative_path

    assert image_path.is_file()

    assert sha256_file(image_path) == row.sha256, (
        f"Source content changed: {row.relative_path}"
    )

    if index % 500 == 0 or index == len(inventory_df):

        print(
            f"Verified: {index}/{len(inventory_df)}"
        )

print("Source image content verification: PASS")

# ------------------------------------------------------------
# 4. Reproduce Cell 5 perceptual hashing method
# ------------------------------------------------------------

def perceptual_hash(gray_array):

    gray_array = np.ascontiguousarray(
        gray_array,
        dtype=np.float32
    )

    coefficients = cv2.dct(gray_array)

    frequencies = coefficients[
        :HASH_DCT_SIZE,
        :HASH_DCT_SIZE
    ].flatten()[1:]

    bits = frequencies > np.median(frequencies)

    value = 0

    for bit in bits:
        value = (value << 1) | int(bit)

    return value

def d4_hashes(image):

    gray = image.convert("L").resize(
        (HASH_IMAGE_SIZE, HASH_IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    array = np.asarray(gray, dtype=np.float32)

    flipped = np.fliplr(array)

    transformations = (
        [np.rot90(array, k) for k in range(4)]
        +
        [np.rot90(flipped, k) for k in range(4)]
    )

    return [
        perceptual_hash(item)
        for item in transformations
    ]

def minimum_d4_distance(hashes_a, hashes_b):

    return min(
        (int(a) ^ int(b)).bit_count()
        for a in hashes_a
        for b in hashes_b
    )

# ------------------------------------------------------------
# 5. Select source-only calibration samples
# ------------------------------------------------------------

# Exclude known exact/pixel duplicate groups and suspected
# augmented images from calibration sample selection.
# They remain in the full duplicate search.

parent_review = pd.read_csv(
    MANIFEST_DIR
    / "expert_review"
    / "augmentation_parent_review.csv"
)

suspected_ids = set(parent_review["file_id"])

calibration_pool = hash_df[
    ~hash_df.duplicated("pixel_hash", keep=False)
    &
    ~hash_df["file_id"].isin(suspected_ids)
].copy()

rng = np.random.default_rng(SEED)

sample_records = []

for label, group in calibration_pool.groupby(
    "original_label", sort=True
):

    group = group.sort_values("file_id")

    assert len(group) >= SAMPLES_PER_CLASS

    positions = rng.choice(
        len(group),
        size=SAMPLES_PER_CLASS,
        replace=False
    )

    selected = group.iloc[positions].copy()

    for index, row in enumerate(
        selected.itertuples(index=False)
    ):

        subset = (
            "calibration"
            if index < CALIBRATION_PER_CLASS
            else "sensitivity_check"
        )

        sample_records.append({
            "file_id": row.file_id,
            "original_label": label,
            "relative_path": row.relative_path,
            "pixel_hash": row.pixel_hash,
            "subset": subset
        })

sample_df = pd.DataFrame(sample_records)

assert len(sample_df) == 120
assert sample_df["pixel_hash"].is_unique

sample_df.to_csv(
    CALIBRATION_DIR / "calibration_sample_manifest.csv",
    index=False
)

print("\nCALIBRATION SAMPLE DISTRIBUTION")

print(
    pd.crosstab(
        sample_df["original_label"],
        sample_df["subset"]
    ).to_string()
)

# ------------------------------------------------------------
# 6. Controlled synthetic transformations
# ------------------------------------------------------------

def jpeg_resize(image):

    reduced = image.copy()

    reduced.thumbnail(
        (256, 256),
        Image.Resampling.LANCZOS
    )

    buffer = io.BytesIO()

    reduced.save(
        buffer,
        format="JPEG",
        quality=70
    )

    buffer.seek(0)

    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")

def center_crop(image):

    width, height = image.size

    return image.crop((
        int(width * 0.10),
        int(height * 0.10),
        int(width * 0.90),
        int(height * 0.90)
    ))

def create_transformations(image):

    # Core transformations determine the provisional threshold.
    # Hard transformations test known limitations separately.

    return [
        (
            "rotation_90",
            "core",
            image.transpose(Image.Transpose.ROTATE_90)
        ),
        (
            "horizontal_flip",
            "core",
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ),
        (
            "resize_jpeg70",
            "core",
            jpeg_resize(image)
        ),
        (
            "brightness_085",
            "core",
            ImageEnhance.Brightness(image).enhance(0.85)
        ),
        (
            "rotation_17",
            "hard",
            image.rotate(
                17,
                resample=Image.Resampling.BICUBIC,
                expand=False,
                fillcolor=(255, 255, 255)
            )
        ),
        (
            "center_crop_80_percent",
            "hard",
            center_crop(image)
        )
    ]

# ------------------------------------------------------------
# 7. Compute synthetic positive-pair distances
# ------------------------------------------------------------

hash_lookup = hash_df.set_index(
    "file_id", verify_integrity=True
)

calibration_records = []

print("\nCOMPUTING SYNTHETIC PAIR DISTANCES")

for index, row in enumerate(
    sample_df.itertuples(index=False),
    start=1
):

    image_path = SOURCE_DIR / row.relative_path

    with Image.open(image_path) as image:

        original = ImageOps.exif_transpose(
            image
        ).convert("RGB")

    stored_hashes = [
        int(hash_lookup.loc[row.file_id, column], 16)
        for column in HASH_COLUMNS
    ]

    # Confirm the hashing implementation reproduces Cell 5.

    assert d4_hashes(original) == stored_hashes, (
        f"Hash reproduction mismatch: {row.file_id}"
    )

    base = original.copy()

    base.thumbnail(
        (768, 768),
        Image.Resampling.LANCZOS
    )

    for name, family, transformed in (
        create_transformations(base)
    ):

        transformed_hashes = d4_hashes(transformed)

        distance = minimum_d4_distance(
            stored_hashes,
            transformed_hashes
        )

        calibration_records.append({
            "file_id": row.file_id,
            "original_label": row.original_label,
            "subset": row.subset,
            "transformation": name,
            "family": family,
            "minimum_d4_distance": distance
        })

    if index % 30 == 0 or index == len(sample_df):

        print(
            f"Calibration images: "
            f"{index}/{len(sample_df)}"
        )

calibration_df = pd.DataFrame(
    calibration_records
)

assert len(calibration_df) == 720

# ------------------------------------------------------------
# 8. Derive provisional similarity threshold
# ------------------------------------------------------------

core_calibration = calibration_df[
    calibration_df["subset"].eq("calibration")
    &
    calibration_df["family"].eq("core")
]

threshold_requirements = {}

for name, group in core_calibration.groupby(
    "transformation"
):

    distances = np.sort(
        group["minimum_d4_distance"].to_numpy()
    )

    required_index = (
        math.ceil(
            REQUIRED_SYNTHETIC_RECALL * len(distances)
        ) - 1
    )

    threshold_requirements[name] = int(
        distances[required_index]
    )

# Smallest threshold meeting the prespecified
# empirical recall requirement for every core family.

PROVISIONAL_THRESHOLD = max(
    threshold_requirements.values()
)

assert 0 <= PROVISIONAL_THRESHOLD <= 63

calibration_df["within_threshold"] = (
    calibration_df["minimum_d4_distance"]
    <= PROVISIONAL_THRESHOLD
)

summary_df = calibration_df.groupby([
    "subset",
    "family",
    "transformation"
]).agg(
    pairs=("minimum_d4_distance", "count"),
    min_distance=("minimum_d4_distance", "min"),
    median_distance=("minimum_d4_distance", "median"),
    max_distance=("minimum_d4_distance", "max"),
    synthetic_recall=("within_threshold", "mean")
).reset_index()

summary_df["synthetic_recall"] = (
    summary_df["synthetic_recall"].round(4)
)

print("\nCALIBRATION RESULTS")
print(summary_df.to_string(index=False))

print("\nPer-transformation threshold requirements:")

print(json.dumps(
    threshold_requirements,
    indent=4
))

print(
    "\nPROVISIONAL HAMMING THRESHOLD:",
    PROVISIONAL_THRESHOLD
)

print(
    "Threshold is provisional."
    " Real-pair precision is not verified."
)

calibration_df.to_csv(
    CALIBRATION_DIR / "calibration_distances.csv",
    index=False
)

summary_df.to_csv(
    CALIBRATION_DIR / "calibration_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 9. Create unique pixel representatives
# ------------------------------------------------------------

# Exact pixel duplicates are represented once in the search.
# Full group membership is preserved for later resolution.

representatives = (
    hash_df
    .sort_values("file_id")
    .drop_duplicates("pixel_hash")
    .reset_index(drop=True)
)

assert len(representatives) == 3281

representative_lookup = dict(zip(
    representatives["pixel_hash"],
    representatives["file_id"]
))

membership_df = hash_df[
    ["file_id", "pixel_hash", "original_label"]
].copy()

membership_df["representative_id"] = (
    membership_df["pixel_hash"]
    .map(representative_lookup)
)

membership_df.to_csv(
    CALIBRATION_DIR / "pixel_representative_map.csv",
    index=False
)

group_labels = (
    membership_df
    .groupby("representative_id")["original_label"]
    .agg(lambda values: " | ".join(sorted(set(values))))
    .to_dict()
)

hash_matrix = np.array([
    [
        int(row[column], 16)
        for column in HASH_COLUMNS
    ]
    for _, row in representatives.iterrows()
], dtype=np.uint64)

assert hash_matrix.shape == (3281, 8)

assert hasattr(np, "bitwise_count"), (
    "NumPy bitwise_count unavailable."
)

# ------------------------------------------------------------
# 10. Exhaustive D4 candidate search
# ------------------------------------------------------------

# Compare every unique representative pair.
# Calculate minimum Hamming distance across all 64
# orientation combinations.

file_ids = representatives["file_id"].tolist()
paths = representatives["relative_path"].tolist()

n = len(representatives)

distance_histogram = np.zeros(
    64, dtype=np.int64
)

candidate_count = 0
cross_class_candidates = 0
pairs_compared = 0

candidate_path = (
    CALIBRATION_DIR / "near_duplicate_candidates.csv"
)

print("\nSTARTING ALL-PAIRS D4 SEARCH")
print("Unique representatives:", n)
print("Provisional threshold:", PROVISIONAL_THRESHOLD)

with open(
    candidate_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "candidate_id",
        "file_id_a",
        "file_id_b",
        "relative_path_a",
        "relative_path_b",
        "group_labels_a",
        "group_labels_b",
        "minimum_d4_distance",
        "cross_class_candidate",
        "manual_review_status"
    ])

    for start in range(0, n, BLOCK_SIZE):

        stop = min(start + BLOCK_SIZE, n)

        left = hash_matrix[start:stop]
        right = hash_matrix[start:]

        minimum_distances = np.full(
            (len(left), len(right)),
            63,
            dtype=np.uint8
        )

        for orientation_a in range(8):

            for orientation_b in range(8):

                xor_values = np.bitwise_xor(
                    left[:, orientation_a, None],
                    right[None, :, orientation_b]
                )

                distances = np.bitwise_count(
                    xor_values
                )

                np.minimum(
                    minimum_distances,
                    distances,
                    out=minimum_distances
                )

        # Exclude self-comparisons and repeated pairs.

        upper_triangle = (
            np.arange(start, stop)[:, None]
            <
            np.arange(start, n)[None, :]
        )

        pair_distances = minimum_distances[
            upper_triangle
        ]

        pairs_compared += int(
            pair_distances.size
        )

        distance_histogram += np.bincount(
            pair_distances.astype(np.int64),
            minlength=64
        )

        rows, columns = np.where(
            upper_triangle
            &
            (
                minimum_distances
                <= PROVISIONAL_THRESHOLD
            )
        )

        for local_a, local_b in zip(rows, columns):

            global_a = start + int(local_a)
            global_b = start + int(local_b)

            id_a = file_ids[global_a]
            id_b = file_ids[global_b]

            labels_a = group_labels[id_a]
            labels_b = group_labels[id_b]

            combined_labels = (
                set(labels_a.split(" | "))
                |
                set(labels_b.split(" | "))
            )

            cross_class = len(combined_labels) > 1

            candidate_count += 1
            cross_class_candidates += int(cross_class)

            writer.writerow([
                f"NEAR_{candidate_count:08d}",
                id_a,
                id_b,
                paths[global_a],
                paths[global_b],
                labels_a,
                labels_b,
                int(
                    minimum_distances[local_a, local_b]
                ),
                cross_class,
                "pending"
            ])

        print(
            f"Search progress: {stop}/{n}"
            f" | Candidates: {candidate_count}"
        )

expected_pairs = n * (n - 1) // 2

assert pairs_compared == expected_pairs

assert int(
    distance_histogram.sum()
) == expected_pairs

assert candidate_count == int(
    distance_histogram[:PROVISIONAL_THRESHOLD + 1].sum()
)

# ------------------------------------------------------------
# 11. Save complete distance distribution
# ------------------------------------------------------------

distance_df = pd.DataFrame({
    "hamming_distance": np.arange(64),
    "pair_count": distance_histogram
})

distance_df["cumulative_pair_count"] = (
    distance_df["pair_count"].cumsum()
)

distance_df.to_csv(
    CALIBRATION_DIR / "pair_distance_distribution.csv",
    index=False
)

print("\nPAIR DISTANCE SUMMARY")

print(
    distance_df[
        distance_df["pair_count"] > 0
    ].to_string(index=False)
)

# ------------------------------------------------------------
# 12. Preserve all suspected augmentation pairs
# ------------------------------------------------------------

# High-distance filename-matched pairs must still
# be reviewed. The threshold cannot clear them.

forced_review = pd.read_csv(
    HASH_DIR / "augmentation_parent_phash.csv"
)

forced_review["within_provisional_threshold"] = (
    forced_review["minimum_d4_hamming_distance"]
    <= PROVISIONAL_THRESHOLD
)

forced_review["mandatory_manual_review"] = True

forced_review.to_csv(
    CALIBRATION_DIR / "forced_augmentation_review.csv",
    index=False
)

print("\nSUSPECTED AUGMENTATION REVIEW")

print("Mandatory parent-child pairs:", len(forced_review))

print(
    "Outside provisional threshold:",
    int(
        (~forced_review["within_provisional_threshold"]).sum()
    )
)

# ------------------------------------------------------------
# 13. Final audit report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "06",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "source_images_verified": len(inventory_df),
    "source_content_verification": "PASS",
    "source_only_calibration": True,
    "calibration_seed": SEED,
    "selected_source_images": len(sample_df),
    "synthetic_positive_pairs": len(calibration_df),
    "required_core_synthetic_recall": (
        REQUIRED_SYNTHETIC_RECALL
    ),
    "threshold_requirements": threshold_requirements,
    "provisional_hamming_threshold": (
        PROVISIONAL_THRESHOLD
    ),
    "unique_pixel_representatives": n,
    "expected_pair_comparisons": expected_pairs,
    "actual_pair_comparisons": pairs_compared,
    "near_duplicate_candidate_pairs": candidate_count,
    "cross_class_candidate_pairs": (
        cross_class_candidates
    ),
    "mandatory_augmentation_pairs": len(forced_review),
    "candidate_file_sha256": sha256_file(candidate_path),
    "confirmed_near_duplicates": "pending_manual_review",
    "real_pair_precision": "not_estimated",
    "final_threshold": "not_frozen",
    "original_images_deleted": 0,
    "original_images_modified": 0,
    "labels_changed": 0,
    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),
    "quality_gate": "pending_manual_review"
}

with open(
    CALIBRATION_DIR / "similarity_audit_report.json",
    "w"
) as file:

    json.dump(report, file, indent=4)

print("\n" + "=" * 70)
print("FINAL SIMILARITY AUDIT REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nSAVED ARTIFACTS")

for path in sorted(CALIBRATION_DIR.iterdir()):
    print(" -", path.name)

print("\nSTATUS: CANDIDATE SEARCH COMPLETE")
print("QUALITY GATE: Manual review required.")
