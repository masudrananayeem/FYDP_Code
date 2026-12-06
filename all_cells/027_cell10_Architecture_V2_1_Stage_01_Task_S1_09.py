
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 10: Duplicate Evidence Validation
# Affine Quality and Foreground Consistency Audit
# ============================================================

import ast
import json
import hashlib
import time

import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

MATCH_DIR = (
    HASH_DIR
    / "geometric_matching"
    / "20261129T103816_524550Z"
)

ALIGNMENT_DIR = (
    HASH_DIR
    / "alignment_review"
    / "20261129T104427_499241Z"
)

REVIEW_DIR = HASH_DIR / "expanded_review"

MAX_IMAGE_SIDE = 1024
NORMALIZED_SCALE = 1000.0

# Provisional review-priority settings.
# These are NOT automatic duplicate acceptance thresholds.

MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.50
MIN_SPATIAL_COVERAGE = 0.02
MAX_CONDITION_NUMBER = 10.0
WHITE_THRESHOLD = 235
MIN_SHARED_FOREGROUND_PIXELS = 100

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR / "evidence_validation" / RUN_ID
)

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

MATCH_PATH = (
    MATCH_DIR / "geometric_matching_results.csv"
)

ALIGNMENT_PATH = (
    ALIGNMENT_DIR / "alignment_evidence.csv"
)

HUMAN_PATH = (
    ALIGNMENT_DIR / "human_review_worksheet.csv"
)

QUEUE_PATH = (
    REVIEW_DIR / "manual_review_template.csv"
)

INVENTORY_PATH = (
    MANIFEST_DIR / "archive_inventory.csv"
)

match_report = read_json(
    MATCH_DIR / "geometric_matching_report.json"
)

alignment_report = read_json(
    ALIGNMENT_DIR / "alignment_review_report.json"
)

screening_report = read_json(
    REVIEW_DIR / "expanded_screening_report.json"
)

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

required_hashes = {
    MATCH_PATH: match_report["results_sha256"],

    ALIGNMENT_PATH:
        alignment_report["alignment_evidence_sha256"],

    HUMAN_PATH:
        alignment_report["human_worksheet_sha256"],

    QUEUE_PATH:
        screening_report["review_queue_sha256"],

    INVENTORY_PATH:
        inventory_report["inventory_sha256"]
}

for path, expected_hash in required_hashes.items():

    assert path.is_file(), f"Missing: {path}"

    assert sha256_file(path) == expected_hash, (
        f"Checksum mismatch: {path.name}"
    )

assert sha256_file(MATCH_PATH) == (
    "dc64c2270628b2137767bb916aa6c62960"
    "fe23befc3a7b91c37f8a55cf838c62"
)

print("=" * 70)
print("BI-EDE | DUPLICATE EVIDENCE VALIDATION")
print("=" * 70)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load and verify pair identities
# ------------------------------------------------------------

matches = pd.read_csv(MATCH_PATH)
alignment = pd.read_csv(ALIGNMENT_PATH)
queue = pd.read_csv(QUEUE_PATH)
human = pd.read_csv(HUMAN_PATH)

inventory = pd.read_csv(
    INVENTORY_PATH,
    dtype={"sha256": str}
)

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

SOURCE_DIR = Path(inventory_report["source_path"])

assert SOURCE_DIR.is_dir()

assert len(matches) == 22
assert len(alignment) == 22
assert len(queue) == 450
assert len(human) == 450

keys = [
    "review_id",
    "file_id_a",
    "file_id_b"
]

assert matches[keys].equals(
    alignment[keys]
)

assert matches[keys].equals(
    queue.iloc[:22][keys].reset_index(drop=True)
)

assert human[keys].equals(queue[keys])

assert human["human_relationship"].eq(
    "pending"
).all()

print("Pair identity verification: PASS")
print("First batch:", len(matches))
print("Human review queue:", len(human))

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

# ------------------------------------------------------------
# 4. Load verified source images
# ------------------------------------------------------------

def load_verified_image(file_id):

    row = lookup.loc[file_id]

    path = SOURCE_DIR / row["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == row["sha256"], (
        f"Source content mismatch: {file_id}"
    )

    with Image.open(path) as img:

        rgb = ImageOps.exif_transpose(
            img
        ).convert("RGB")

        rgb.thumbnail(
            (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
            Image.Resampling.LANCZOS
        )

        return np.array(rgb)

# ------------------------------------------------------------
# 5. Provisional foreground approximation
# ------------------------------------------------------------

# The source images have digitally removed white backgrounds.
# This simple mask is ONLY for duplicate evidence inspection.
# It is not the Stage 02 segmentation algorithm.

def foreground_mask(image):

    return (
        np.min(image, axis=2) < WHITE_THRESHOLD
    )

# ------------------------------------------------------------
# 6. Convert affine matrix to pixel coordinates
# ------------------------------------------------------------

def to_pixel_matrix(matrix, image_a, image_b):

    scale_a = (
        NORMALIZED_SCALE / max(image_a.shape[:2])
    )

    scale_b = (
        NORMALIZED_SCALE / max(image_b.shape[:2])
    )

    result = matrix.copy()

    result[:, :2] *= scale_a / scale_b
    result[:, 2] /= scale_b

    return result

# ------------------------------------------------------------
# 7. Foreground similarity measurements
# ------------------------------------------------------------

def foreground_metrics(image_a, image_b, matrix_px):

    height, width = image_b.shape[:2]

    aligned_a = cv2.warpAffine(
        image_a,
        matrix_px,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=(255, 255, 255)
    )

    mask_a = foreground_mask(image_a)

    mask_b = foreground_mask(image_b)

    warped_mask_a = cv2.warpAffine(
        mask_a.astype(np.uint8),
        matrix_px,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderValue=0
    ).astype(bool)

    support = cv2.warpAffine(
        np.ones(
            image_a.shape[:2],
            dtype=np.uint8
        ),
        matrix_px,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderValue=0
    ).astype(bool)

    shared = (
        warped_mask_a & mask_b & support
    )

    union = (
        (warped_mask_a | mask_b) & support
    )

    intersection_count = int(shared.sum())
    union_count = int(union.sum())

    foreground_iou = (
        intersection_count / union_count
        if union_count > 0
        else None
    )

    # How much of parent foreground is inside
    # the geometrically mapped child-image support?

    reference_coverage = (
        float((mask_b & support).sum() / mask_b.sum())
        if mask_b.any()
        else None
    )

    correlation = None

    if (
        intersection_count
        >= MIN_SHARED_FOREGROUND_PIXELS
    ):

        gray_a = cv2.cvtColor(
            aligned_a,
            cv2.COLOR_RGB2GRAY
        )

        gray_b = cv2.cvtColor(
            image_b,
            cv2.COLOR_RGB2GRAY
        )

        values_a = gray_a[shared].astype(
            np.float64
        )

        values_b = gray_b[shared].astype(
            np.float64
        )

        if (
            values_a.std() > 1e-8
            and values_b.std() > 1e-8
        ):

            correlation = float(
                np.corrcoef(
                    values_a,
                    values_b
                )[0, 1]
            )

    return {
        "foreground_iou_in_support": foreground_iou,
        "reference_foreground_coverage": reference_coverage,
        "shared_foreground_pixels": intersection_count,
        "foreground_gray_correlation": correlation,
        "mapped_canvas_fraction": float(support.mean())
    }

# ------------------------------------------------------------
# 8. Validate all 22 candidate pairs
# ------------------------------------------------------------

records = []

print("\nVALIDATING GEOMETRIC EVIDENCE")

for row in matches.itertuples(index=False):

    flags = []

    if row.ransac_inliers < MIN_INLIERS:
        flags.append("low_inlier_count")

    if row.inlier_ratio < MIN_INLIER_RATIO:
        flags.append("low_inlier_ratio")

    if min(
        row.coverage_a,
        row.coverage_b
    ) < MIN_SPATIAL_COVERAGE:

        flags.append("low_spatial_coverage")

    determinant = None
    condition_number = None

    foreground = {
        "foreground_iou_in_support": None,
        "reference_foreground_coverage": None,
        "shared_foreground_pixels": 0,
        "foreground_gray_correlation": None,
        "mapped_canvas_fraction": None
    }

    if not row.geometric_fit_available:

        flags.append("geometric_fit_unavailable")

    else:

        matrix = np.asarray(
            ast.literal_eval(row.affine_matrix),
            dtype=np.float64
        )

        assert matrix.shape == (2, 3)
        assert np.isfinite(matrix).all()

        linear = matrix[:, :2]

        determinant = float(
            np.linalg.det(linear)
        )

        singular_values = np.linalg.svd(
            linear,
            compute_uv=False
        )

        if singular_values[-1] <= 1e-8:

            flags.append(
                "near_singular_transformation"
            )

        else:

            condition_number = float(
                singular_values[0]
                / singular_values[-1]
            )

            if (
                condition_number
                > MAX_CONDITION_NUMBER
            ):

                flags.append(
                    "extreme_geometric_distortion"
                )

        image_a = load_verified_image(
            row.file_id_a
        )

        image_b = load_verified_image(
            row.file_id_b
        )

        if row.orientation == "horizontal_flip":

            image_a = cv2.flip(
                image_a, 1
            )

        matrix_px = to_pixel_matrix(
            matrix,
            image_a,
            image_b
        )

        foreground = foreground_metrics(
            image_a,
            image_b,
            matrix_px
        )

        if (
            foreground["shared_foreground_pixels"]
            < MIN_SHARED_FOREGROUND_PIXELS
        ):

            flags.append(
                "insufficient_shared_foreground"
            )

    priority = (
        "high_priority_review"
        if flags
        else "standard_review"
    )

    records.append({
        "review_id": row.review_id,
        "file_id_a": row.file_id_a,
        "file_id_b": row.file_id_b,
        "minimum_d4_distance":
            row.minimum_d4_distance,
        "ransac_inliers": row.ransac_inliers,
        "inlier_ratio": row.inlier_ratio,
        "coverage_a": row.coverage_a,
        "coverage_b": row.coverage_b,
        "affine_determinant": determinant,
        "affine_condition_number":
            condition_number,
        **foreground,
        "evidence_flags": (
            ";".join(flags)
            if flags
            else "none"
        ),
        "review_priority": priority,
        "human_decision": "pending",
        "final_duplicate_decision": "pending"
    })

    print(
        row.review_id,
        "| Inliers:", row.ransac_inliers,
        "| Condition:",
        round(condition_number, 3)
        if condition_number is not None
        else "NA",
        "| Priority:", priority
    )

# ------------------------------------------------------------
# 9. Validate and save results
# ------------------------------------------------------------

results = pd.DataFrame(records)

assert len(results) == 22
assert results["review_id"].is_unique

for column in [
    "foreground_iou_in_support",
    "reference_foreground_coverage",
    "mapped_canvas_fraction"
]:

    assert results[column].dropna().between(
        0, 1
    ).all()

assert results[
    "foreground_gray_correlation"
].dropna().between(
    -1.000001, 1.000001
).all()

RESULT_PATH = (
    OUTPUT_DIR
    / "duplicate_evidence_validation.csv"
)

results.to_csv(
    RESULT_PATH,
    index=False
)

priority_review = results[
    results["review_priority"].eq(
        "high_priority_review"
    )
].copy()

priority_review.to_csv(
    OUTPUT_DIR / "priority_review_pairs.csv",
    index=False
)

# ------------------------------------------------------------
# 10. Display scientific summary
# ------------------------------------------------------------

columns = [
    "review_id",
    "ransac_inliers",
    "inlier_ratio",
    "affine_condition_number",
    "foreground_iou_in_support",
    "reference_foreground_coverage",
    "foreground_gray_correlation"
]

print("\nDUPLICATE EVIDENCE SUMMARY")

print(
    results[columns]
    .round(4)
    .to_string(index=False)
)

print("\nREVIEW PRIORITY DISTRIBUTION")

print(
    results["review_priority"]
    .value_counts()
    .to_string()
)

print("\nHIGH PRIORITY REVIEW PAIRS")

print(
    priority_review[[
        "review_id",
        "file_id_a",
        "file_id_b",
        "evidence_flags"
    ]].to_string(index=False)
)

print("\nREV_00012 SPECIAL INSPECTION")

print(
    results.loc[
        results["review_id"].eq("REV_00012"),
        columns + ["evidence_flags"]
    ].to_string(index=False)
)

# ------------------------------------------------------------
# 11. Save methodology
# ------------------------------------------------------------

config = {
    "maximum_image_side": MAX_IMAGE_SIDE,
    "minimum_inliers_for_standard_review":
        MIN_INLIERS,
    "minimum_inlier_ratio":
        MIN_INLIER_RATIO,
    "minimum_spatial_coverage":
        MIN_SPATIAL_COVERAGE,
    "maximum_condition_number":
        MAX_CONDITION_NUMBER,
    "white_threshold":
        WHITE_THRESHOLD,
    "minimum_shared_foreground_pixels":
        MIN_SHARED_FOREGROUND_PIXELS,
    "foreground_method":
        "provisional near-white background exclusion",
    "threshold_purpose":
        "human review prioritization only",
    "thresholds_statistically_calibrated": False,
    "automatic_duplicate_decision": False
}

with open(
    OUTPUT_DIR / "validation_config.json",
    "w"
) as f:

    json.dump(config, f, indent=4)

# ------------------------------------------------------------
# 12. Verify previous artifacts remain unchanged
# ------------------------------------------------------------

for path, expected_hash in required_hashes.items():

    assert sha256_file(path) == expected_hash

# ------------------------------------------------------------
# 13. Final execution report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "10",
    "run_id": RUN_ID,
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "previous_artifact_verification": "PASS",
    "pairs_validated": len(results),
    "high_priority_review_pairs":
        len(priority_review),
    "standard_review_pairs":
        len(results) - len(priority_review),
    "human_review_queue": len(human),
    "human_decisions_completed": 0,
    "final_duplicate_decisions": 0,
    "previous_artifacts_unchanged": True,
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,
    "results_sha256": sha256_file(RESULT_PATH),
    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),
    "quality_gate": "pending_human_adjudication"
}

with open(
    OUTPUT_DIR / "evidence_validation_report.json",
    "w"
) as f:

    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("FINAL DUPLICATE EVIDENCE VALIDATION REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: DUPLICATE EVIDENCE VALIDATION EXECUTED")
print("QUALITY GATE: Human adjudication pending.")
