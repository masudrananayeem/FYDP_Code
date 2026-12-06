
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 08: Supplementary Geometric Feature Matching
# SIFT + Mutual Feature Matching + RANSAC Affine Verification
# ============================================================

import hashlib
import json
import time
import cv2

import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone
from IPython.display import display

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"
REVIEW_DIR = HASH_DIR / "expanded_review"

REVIEW_PATH = (
    REVIEW_DIR / "first_batch_preliminary_review.csv"
)

REVIEW_REPORT_PATH = (
    REVIEW_DIR / "first_batch_review_report.json"
)

SEED = 42
MAX_IMAGE_SIDE = 1024
MAX_FEATURES = 2500
LOWE_RATIO = 0.75
RANSAC_THRESHOLD = 4.0
NORMALIZED_COORDINATE_SCALE = 1000.0

cv2.setNumThreads(1)
cv2.setRNGSeed(SEED)

assert hasattr(cv2, "SIFT_create"), (
    "SIFT is unavailable in the current OpenCV build."
)

# Create a separate run directory.
# Previous research evidence will not be overwritten.

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = HASH_DIR / "geometric_matching" / RUN_ID
MATCH_DIR = OUTPUT_DIR / "match_visualizations"

MATCH_DIR.mkdir(parents=True, exist_ok=False)

# ------------------------------------------------------------
# 2. Verify previous research artifacts
# ------------------------------------------------------------

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

with open(REVIEW_REPORT_PATH) as f:
    previous_review = json.load(f)

assert sha256_file(REVIEW_PATH) == (
    previous_review["preliminary_review_sha256"]
)

with open(
    MANIFEST_DIR / "inventory_summary.json"
) as f:
    inventory_summary = json.load(f)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"

assert sha256_file(INVENTORY_PATH) == (
    inventory_summary["inventory_sha256"]
)

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

assert SOURCE_DIR.is_dir()

review = pd.read_csv(REVIEW_PATH)

assert len(review) == 22
assert review["review_id"].is_unique

assert review[
    "final_duplicate_decision"
].eq("pending").all()

inventory = pd.read_csv(
    INVENTORY_PATH,
    dtype={"sha256": str}
)

lookup = inventory.set_index(
    "file_id", verify_integrity=True
)

for row in review.itertuples(index=False):

    assert lookup.loc[
        row.file_id_a, "relative_path"
    ] == row.relative_path_a

    assert lookup.loc[
        row.file_id_b, "relative_path"
    ] == row.relative_path_b

print("=" * 70)
print("BI-EDE | GEOMETRIC FEATURE MATCHING")
print("=" * 70)

print("Previous review integrity: PASS")
print("Source inventory integrity: PASS")
print("Pair identity verification: PASS")
print("Review pairs:", len(review))
print("OpenCV version:", cv2.__version__)

# ------------------------------------------------------------
# 3. Load source images without modifying them
# ------------------------------------------------------------

image_cache = {}

def load_image(file_id):

    if file_id in image_cache:
        return image_cache[file_id]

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

        image = cv2.cvtColor(
            np.asarray(rgb),
            cv2.COLOR_RGB2BGR
        )

    image_cache[file_id] = image

    return image

# ------------------------------------------------------------
# 4. SIFT feature extraction
# ------------------------------------------------------------

sift = cv2.SIFT_create(
    nfeatures=MAX_FEATURES,
    contrastThreshold=0.02
)

matcher = cv2.BFMatcher(cv2.NORM_L2)

def extract_features(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    keypoints, descriptors = (
        sift.detectAndCompute(gray, None)
    )

    return keypoints, descriptors

# ------------------------------------------------------------
# 5. Lowe ratio and mutual feature matching
# ------------------------------------------------------------

def ratio_matches(desc_a, desc_b):

    if desc_a is None or desc_b is None:
        return []

    if len(desc_a) < 2 or len(desc_b) < 2:
        return []

    candidates = matcher.knnMatch(
        desc_a,
        desc_b,
        k=2
    )

    accepted = []

    for pair in candidates:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < LOWE_RATIO * n.distance:
            accepted.append(m)

    return accepted

def mutual_matches(desc_a, desc_b):

    forward = ratio_matches(desc_a, desc_b)
    backward = ratio_matches(desc_b, desc_a)

    reverse_pairs = {
        (m.trainIdx, m.queryIdx)
        for m in backward
    }

    return [
        m for m in forward
        if (m.queryIdx, m.trainIdx) in reverse_pairs
    ]

# ------------------------------------------------------------
# 6. Spatial coverage helper
# ------------------------------------------------------------

def spatial_coverage(points, image):

    if len(points) < 3:
        return 0.0

    hull = cv2.convexHull(
        np.asarray(points, dtype=np.float32)
    )

    area = cv2.contourArea(hull)

    height, width = image.shape[:2]

    return float(area / (height * width))

# ------------------------------------------------------------
# 7. Evaluate a single orientation
# ------------------------------------------------------------

def evaluate_orientation(image_a, image_b, flipped):

    current_a = (
        cv2.flip(image_a, 1)
        if flipped
        else image_a
    )

    kp_a, desc_a = extract_features(current_a)
    kp_b, desc_b = extract_features(image_b)

    matches = mutual_matches(desc_a, desc_b)

    result = {
        "orientation": (
            "horizontal_flip"
            if flipped
            else "original"
        ),
        "keypoints_a": len(kp_a),
        "keypoints_b": len(kp_b),
        "mutual_matches": len(matches),
        "ransac_inliers": 0,
        "inlier_ratio": 0.0,
        "coverage_a": 0.0,
        "coverage_b": 0.0,
        "median_reprojection_error": None,
        "affine_matrix": None,
        "geometric_fit_available": False
    }

    inlier_matches = []

    if len(matches) >= 6:

        points_a = np.float32([
            kp_a[m.queryIdx].pt
            for m in matches
        ])

        points_b = np.float32([
            kp_b[m.trainIdx].pt
            for m in matches
        ])

        scale_a = (
            NORMALIZED_COORDINATE_SCALE
            / max(current_a.shape[:2])
        )

        scale_b = (
            NORMALIZED_COORDINATE_SCALE
            / max(image_b.shape[:2])
        )

        normalized_a = points_a * scale_a
        normalized_b = points_b * scale_b

        cv2.setRNGSeed(SEED)

        matrix, inlier_mask = cv2.estimateAffine2D(
            normalized_a,
            normalized_b,
            method=cv2.RANSAC,
            ransacReprojThreshold=RANSAC_THRESHOLD,
            maxIters=5000,
            confidence=0.999,
            refineIters=10
        )

        if (
            matrix is not None
            and inlier_mask is not None
            and np.isfinite(matrix).all()
            and abs(np.linalg.det(matrix[:, :2])) > 1e-8
        ):

            mask = inlier_mask.ravel().astype(bool)

            inlier_count = int(mask.sum())

            if inlier_count >= 3:

                predicted = (
                    normalized_a @ matrix[:, :2].T
                    + matrix[:, 2]
                )

                errors = np.linalg.norm(
                    predicted - normalized_b,
                    axis=1
                )

                result.update({
                    "ransac_inliers": inlier_count,
                    "inlier_ratio": (
                        inlier_count / len(matches)
                    ),
                    "coverage_a": spatial_coverage(
                        points_a[mask], current_a
                    ),
                    "coverage_b": spatial_coverage(
                        points_b[mask], image_b
                    ),
                    "median_reprojection_error": float(
                        np.median(errors[mask])
                    ),
                    "affine_matrix": matrix.tolist(),
                    "geometric_fit_available": True
                })

                inlier_matches = [
                    m for m, keep in zip(matches, mask)
                    if keep
                ]

    return {
        "metrics": result,
        "image_a": current_a,
        "image_b": image_b,
        "keypoints_a": kp_a,
        "keypoints_b": kp_b,
        "inlier_matches": inlier_matches
    }

# ------------------------------------------------------------
# 8. Compare original and flipped orientations
# ------------------------------------------------------------

def evaluate_pair(image_a, image_b):

    attempts = [
        evaluate_orientation(image_a, image_b, False),
        evaluate_orientation(image_a, image_b, True)
    ]

    def ranking(attempt):

        m = attempt["metrics"]

        error = m["median_reprojection_error"]

        return (
            m["ransac_inliers"],
            m["inlier_ratio"],
            -(error if error is not None else float("inf")),
            m["mutual_matches"]
        )

    best = max(attempts, key=ranking)

    return best, attempts

# ------------------------------------------------------------
# 9. Positive-control sanity check
# ------------------------------------------------------------

# These are deliberately generated transformations.
# They are sanity checks, NOT independent calibration.

control_records = []

control_ids = review.iloc[
    [2, 9, 15]
]["file_id_b"].tolist()

print("\nPOSITIVE CONTROL SANITY CHECK")

for file_id in control_ids:

    parent = load_image(file_id)

    height, width = parent.shape[:2]

    rotation = cv2.getRotationMatrix2D(
        (width / 2, height / 2),
        17,
        0.85
    )

    transformed = cv2.warpAffine(
        parent,
        rotation,
        (width, height),
        borderValue=(255, 255, 255)
    )

    transformed = cv2.flip(transformed, 1)

    transformed = cv2.resize(
        transformed,
        (256, 256),
        interpolation=cv2.INTER_AREA
    )

    best, _ = evaluate_pair(
        transformed,
        parent
    )

    metrics = best["metrics"]

    control_records.append({
        "file_id": file_id,
        "control_type": "known_synthetic_derivative",
        **metrics
    })

    print(
        file_id,
        "| Mutual matches:", metrics["mutual_matches"],
        "| Inliers:", metrics["ransac_inliers"]
    )

# ------------------------------------------------------------
# 10. Random reference-pair sanity check
# ------------------------------------------------------------

# Random pairs are NOT verified true negatives.
# They provide descriptive reference scores only.

hash_path = HASH_DIR / "source_image_hashes.csv"

with open(HASH_DIR / "hashing_summary.json") as f:
    hashing_summary = json.load(f)

assert sha256_file(hash_path) == (
    hashing_summary["hash_inventory_sha256"]
)

hash_df = pd.read_csv(
    hash_path,
    dtype={"pixel_hash": str}
)

used_ids = (
    set(review["file_id_a"])
    | set(review["file_id_b"])
)

reference_pool = hash_df[
    ~hash_df.duplicated("pixel_hash", keep=False)
    & ~hash_df["file_id"].isin(used_ids)
].sort_values("file_id")

rng = np.random.default_rng(SEED)

reference_ids = rng.choice(
    reference_pool["file_id"].to_numpy(),
    size=12,
    replace=False
)

print("\nRANDOM REFERENCE PAIR CHECK")

for index in range(0, 12, 2):

    id_a = str(reference_ids[index])
    id_b = str(reference_ids[index + 1])

    best, _ = evaluate_pair(
        load_image(id_a),
        load_image(id_b)
    )

    metrics = best["metrics"]

    control_records.append({
        "file_id_a": id_a,
        "file_id_b": id_b,
        "control_type": "random_unverified_pair",
        **metrics
    })

    print(
        id_a, id_b,
        "| Inliers:", metrics["ransac_inliers"]
    )

pd.DataFrame(control_records).to_csv(
    OUTPUT_DIR / "sanity_check_results.csv",
    index=False
)

# ------------------------------------------------------------
# 11. Process the first 22 real candidate pairs
# ------------------------------------------------------------

records = []
orientation_records = []

print("\nPROCESSING FIRST REVIEW BATCH")

for row in review.itertuples(index=False):

    image_a = load_image(row.file_id_a)
    image_b = load_image(row.file_id_b)

    best, attempts = evaluate_pair(
        image_a, image_b
    )

    metrics = best["metrics"]

    for attempt in attempts:

        orientation_records.append({
            "review_id": row.review_id,
            **attempt["metrics"]
        })

    record = {
        "review_id": row.review_id,
        "file_id_a": row.file_id_a,
        "file_id_b": row.file_id_b,
        "minimum_d4_distance": (
            row.minimum_d4_distance
        ),
        "preliminary_relationship": (
            row.preliminary_relationship
        ),
        **metrics,
        "final_duplicate_decision": "pending",
        "final_exclusion_decision": "pending"
    }

    records.append(record)

    # Save visualization of geometrically consistent matches.

    visualization = cv2.drawMatches(
        best["image_a"],
        best["keypoints_a"],
        best["image_b"],
        best["keypoints_b"],
        best["inlier_matches"],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    image_path = (
        MATCH_DIR / f"{row.review_id}_matches.jpg"
    )

    assert cv2.imwrite(
        str(image_path),
        visualization,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    print(
        row.review_id,
        "| Matches:", metrics["mutual_matches"],
        "| Inliers:", metrics["ransac_inliers"],
        "| Ratio:", round(metrics["inlier_ratio"], 3),
        "| Orientation:", metrics["orientation"]
    )

# ------------------------------------------------------------
# 12. Save detailed matching results
# ------------------------------------------------------------

results = pd.DataFrame(records)

assert len(results) == 22
assert results["review_id"].is_unique

assert results["ransac_inliers"].le(
    results["mutual_matches"]
).all()

assert results["inlier_ratio"].between(
    0, 1
).all()

assert results["coverage_a"].between(
    0, 1
).all()

assert results["coverage_b"].between(
    0, 1
).all()

RESULT_PATH = (
    OUTPUT_DIR / "geometric_matching_results.csv"
)

results.to_csv(
    RESULT_PATH,
    index=False
)

pd.DataFrame(orientation_records).to_csv(
    OUTPUT_DIR / "all_orientation_results.csv",
    index=False
)

# ------------------------------------------------------------
# 13. Print result summary
# ------------------------------------------------------------

print("\nGEOMETRIC MATCHING SUMMARY")

columns = [
    "review_id",
    "minimum_d4_distance",
    "mutual_matches",
    "ransac_inliers",
    "inlier_ratio",
    "coverage_a",
    "coverage_b",
    "median_reprojection_error",
    "orientation"
]

print(
    results[columns]
    .round(4)
    .to_string(index=False)
)

print("\nGEOMETRIC FIT AVAILABILITY")

print(
    results["geometric_fit_available"]
    .value_counts()
    .to_string()
)

print("\nINLIER COUNT STATISTICS")

print(
    results["ransac_inliers"]
    .describe()
    .round(3)
    .to_string()
)

# ------------------------------------------------------------
# 14. Save methodological configuration
# ------------------------------------------------------------

config = {
    "feature_detector": "SIFT",
    "maximum_image_side": MAX_IMAGE_SIDE,
    "maximum_features": MAX_FEATURES,
    "sift_contrast_threshold": 0.02,
    "descriptor_matching": "mutual Lowe ratio matching",
    "lowe_ratio": LOWE_RATIO,
    "geometric_model": "full affine transformation",
    "ransac_threshold": RANSAC_THRESHOLD,
    "ransac_coordinate_scale": NORMALIZED_COORDINATE_SCALE,
    "minimum_matches_for_fit": 6,
    "ransac_max_iterations": 5000,
    "ransac_confidence": 0.999,
    "orientations": ["original", "horizontal_flip"],
    "seed": SEED,
    "opencv_version": cv2.__version__,
    "automatic_duplicate_threshold": None,
    "manual_review_required": True
}

with open(
    OUTPUT_DIR / "geometric_matching_config.json", "w"
) as f:
    json.dump(config, f, indent=4)

# ------------------------------------------------------------
# 15. Final execution report
# ------------------------------------------------------------

assert sha256_file(REVIEW_PATH) == (
    previous_review["preliminary_review_sha256"]
)

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "08",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "run_id": RUN_ID,
    "review_pairs_processed": len(results),
    "positive_control_pairs": 3,
    "random_unverified_reference_pairs": 6,
    "pairs_with_geometric_fit": int(
        results["geometric_fit_available"].sum()
    ),
    "pairs_without_geometric_fit": int(
        (~results["geometric_fit_available"]).sum()
    ),
    "visualizations_generated": len(
        list(MATCH_DIR.glob("*_matches.jpg"))
    ),
    "previous_review_unchanged": True,
    "full_resolution_verification": "pending",
    "final_duplicate_decisions": 0,
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,
    "results_sha256": sha256_file(RESULT_PATH),
    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),
    "quality_gate": "pending_geometric_evidence_review"
}

with open(
    OUTPUT_DIR / "geometric_matching_report.json", "w"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("FINAL GEOMETRIC MATCHING REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: GEOMETRIC MATCHING EXECUTED")
print("QUALITY GATE: Evidence review required.")

# Display two representative matching results.
# Selection fixed in advance, not based on scores.

for review_id in ["REV_00001", "REV_00003"]:

    print("\nMATCH VISUALIZATION:", review_id)

    with Image.open(
        MATCH_DIR / f"{review_id}_matches.jpg"
    ) as img:

        preview = img.copy()
        preview.thumbnail((1200, 700))
        display(preview)
