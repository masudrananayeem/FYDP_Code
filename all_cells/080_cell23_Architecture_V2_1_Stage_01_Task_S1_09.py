
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Scientific Cell 23
# Automated Geometric Verification and Reserve Audit
# ============================================================

import json
import time
import hashlib
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone
from PIL import Image, ImageOps

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

CELL17_DIR = (
    HASH_DIR
    / "consolidated_evidence_audit"
    / "20261129T144104_688912Z"
)

CELL22_DIR = (
    HASH_DIR
    / "supplementary_local_feature_search"
    / "20261129T161002_634650Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"
HASH_PATH = HASH_DIR / "source_image_hashes.csv"

SEED = 42
MAX_SIDE = 768
MAX_FEATURES = 700

LOWE_RATIO = 0.78
RANSAC_THRESHOLD = 4.0

RESERVE_PER_STRATUM = 50
NEGATIVE_CONTROL_COUNT = 60

cv2.setNumThreads(2)
cv2.setRNGSeed(SEED)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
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

def pair_key(a, b):

    return tuple(sorted([str(a), str(b)]))

print("=" * 70)
print("BI-EDE | AUTOMATED GEOMETRIC VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 2. Previous artifact verification
# ------------------------------------------------------------

report17 = read_json(
    CELL17_DIR / "consolidated_evidence_report.json"
)

report22 = read_json(
    CELL22_DIR / "supplementary_search_report.json"
)

assert report17["cell"] == "17"
assert report22["cell"] == "22"
assert report22["domain"] == "source_only"

expected_hashes = {

    INVENTORY_PATH:
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce",

    HASH_PATH:
        "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da"
}

for folder, report in [
    (CELL17_DIR, report17),
    (CELL22_DIR, report22)
]:

    for name, metadata in report["artifacts"].items():

        path = folder / name

        expected_hashes[path] = metadata["sha256"]

        assert len(pd.read_csv(path)) == metadata["rows"]

for path, digest in expected_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == digest, (
        f"Checksum mismatch: {path}"
    )

assert sha256_file(
    CELL22_DIR / "all_supplementary_candidates.csv"
) == (
    "2152233b71fed2ed4b61340b64994f82e033847d351d963a33ab4810134e990b"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load research records
# ------------------------------------------------------------

inventory = pd.read_csv(INVENTORY_PATH)
hashes = pd.read_csv(HASH_PATH)

human = pd.read_csv(
    CELL17_DIR / "consolidated_human_review.csv"
)

candidates = pd.read_csv(
    CELL22_DIR / "all_supplementary_candidates.csv"
)

directed = pd.read_csv(
    CELL22_DIR / "directed_ranked_candidates.csv"
)

query_audit = pd.read_csv(
    CELL22_DIR / "source_query_audit.csv"
)

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

SOURCE_DIR = Path(
    inventory_report["source_path"]
)

assert SOURCE_DIR.is_dir()

assert len(inventory) == 3415
assert len(hashes) == 3415
assert len(human) == 450
assert len(candidates) == 32185
assert len(directed) == 32813
assert len(query_audit) == 3281

assert candidates["candidate_id"].is_unique

assert not candidates.duplicated(
    ["file_id_a", "file_id_b"]
).any()

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

# ------------------------------------------------------------
# 4. Decoded-pixel representative mapping
# ------------------------------------------------------------

reference_ids = set(
    query_audit["query_id"]
)

reference_hashes = hashes.loc[
    hashes["file_id"].isin(reference_ids)
]

assert len(reference_hashes) == 3281
assert reference_hashes["pixel_hash"].is_unique

pixel_to_rep = (
    reference_hashes.set_index(
        "pixel_hash"
    )["file_id"].to_dict()
)

rep_lookup = {

    row.file_id:
        pixel_to_rep[row.pixel_hash]

    for row in hashes.itertuples(index=False)
}

assert len(rep_lookup) == 3415

# ------------------------------------------------------------
# 5. Select all priority and Rank-1 candidates
# ------------------------------------------------------------

priority = candidates.loc[
    candidates["priority_geometry_candidate"]
].copy()

assert len(priority) == 165

priority_pairs = {

    pair_key(row.file_id_a, row.file_id_b)

    for row in priority.itertuples(index=False)
}

# Include top-score ties, not only rank == 1.

maximum_scores = directed.groupby(
    "query_id"
)["vote_score"].transform("max")

rank_one = directed.loc[
    directed["vote_score"].ge(
        maximum_scores - 1e-7
    )
]

rank_one_pairs = {

    pair_key(row.query_id, row.candidate_id)

    for row in rank_one.itertuples(index=False)
}

candidate_pairs = [

    pair_key(row.file_id_a, row.file_id_b)

    for row in candidates.itertuples(index=False)
]

assert priority_pairs.issubset(
    set(candidate_pairs)
)

assert rank_one_pairs.issubset(
    set(candidate_pairs)
)

selected_pairs = (
    priority_pairs | rank_one_pairs
)

print("\nCANDIDATE SELECTION")

print("All supplementary pairs:", len(candidates))
print("Priority pairs:", len(priority_pairs))
print("Rank-1 pairs including ties:", len(rank_one_pairs))

print(
    "Priority and Rank-1 unique union:",
    len(selected_pairs)
)

# ------------------------------------------------------------
# 6. Stratified reserve candidate audit
# ------------------------------------------------------------

reserve_pool = candidates.loc[
    [
        key not in selected_pairs
        for key in candidate_pairs
    ]
].copy()

reserve_pool["rank_band"] = np.where(

    reserve_pool["best_local_rank"].le(5),

    "rank_2_to_5",

    "rank_6_to_10"
)

reserve_samples = []
stratum_records = []

for index, ((rank_band, cross_class), group) in enumerate(

    reserve_pool.groupby([
        "rank_band",
        "cross_class_candidate"
    ])

):

    n = min(
        RESERVE_PER_STRATUM,
        len(group)
    )

    sampled = group.sample(
        n=n,
        random_state=SEED + index
    ).copy()

    reserve_samples.append(sampled)

    stratum_records.append({

        "rank_band": rank_band,
        "cross_class_candidate": bool(cross_class),

        "population_pairs": len(group),
        "sampled_pairs": n,

        "sampling_fraction":
            n / len(group)
    })

reserve_sample = pd.concat(
    reserve_samples,
    ignore_index=True
)

reserve_strata = pd.DataFrame(
    stratum_records
)

reserve_pairs = {

    pair_key(row.file_id_a, row.file_id_b)

    for row in reserve_sample.itertuples(index=False)
}

assert reserve_pairs.isdisjoint(
    selected_pairs
)

selected_pairs.update(
    reserve_pairs
)

print("\nRESERVE AUDIT SAMPLE")

print(reserve_strata.to_string(index=False))

print(
    "\nTotal sampled reserve pairs:",
    len(reserve_pairs)
)

# ------------------------------------------------------------
# 7. Known human-reviewed controls
# ------------------------------------------------------------

positive_controls = human.loc[
    human["human_relationship"].eq(
        "same_image_or_derivative"
    )
].copy()

negative_pool = human.loc[

    human["human_relationship"].eq("unrelated")

    & ~human["proposed_grouping"].eq(
        "conservative_hold"
    )

].copy()

assert len(positive_controls) == 24
assert len(negative_pool) == 424

negative_controls = negative_pool.sample(
    n=NEGATIVE_CONTROL_COUNT,
    random_state=SEED
).copy()

control_records = []

for group, control_type in [

    (positive_controls, "human_reported_positive"),

    (negative_controls, "human_reported_unrelated")

]:

    for row in group.itertuples(index=False):

        a, b = pair_key(

            rep_lookup[row.file_id_a],

            rep_lookup[row.file_id_b]

        )

        assert a != b

        control_records.append({

            "review_id": row.review_id,
            "file_id_a": a,
            "file_id_b": b,

            "control_type": control_type
        })

controls = pd.DataFrame(
    control_records
)

control_pairs = {

    pair_key(row.file_id_a, row.file_id_b)

    for row in controls.itertuples(index=False)
}

assert len(controls) == 84

work_pairs = sorted(
    selected_pairs | control_pairs
)

print("\nGEOMETRIC VERIFICATION SCOPE")

print("Selected supplementary pairs:", len(selected_pairs))

print("Human-reported positive controls:", 24)
print("Human-reported unrelated controls:", 60)

print(
    "Total unique pairs to evaluate:",
    len(work_pairs)
)

# ------------------------------------------------------------
# 8. SIFT feature extraction with caching
# ------------------------------------------------------------

sift = cv2.SIFT_create(

    nfeatures=MAX_FEATURES,

    contrastThreshold=0.02
)

matcher = cv2.BFMatcher(
    cv2.NORM_L2
)

def extract_features(gray):

    h, w = gray.shape

    keypoints, descriptors = (
        sift.detectAndCompute(gray, None)
    )

    area = (
        w * h
        * (1000.0 / max(w, h)) ** 2
    )

    if descriptors is None:

        return (

            np.empty(
                (0, 2),
                dtype=np.float32
            ),

            np.empty(
                (0, 128),
                dtype=np.uint8
            ),

            area
        )

    if len(descriptors) > MAX_FEATURES:

        order = np.argsort(

            [-kp.response for kp in keypoints],

            kind="stable"

        )[:MAX_FEATURES]

        keypoints = [
            keypoints[i]
            for i in order
        ]

        descriptors = descriptors[order]

    points = np.asarray(

        [kp.pt for kp in keypoints],

        dtype=np.float32
    )

    points *= (
        1000.0 / max(w, h)
    )

    raw = descriptors.astype(
        np.uint8
    )

    if not np.array_equal(

        raw.astype(np.float32),

        descriptors

    ):

        raw = descriptors.astype(
            np.float32
        )

    return points, raw, area

@lru_cache(maxsize=3281)
def cached_features(file_id):

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == record["sha256"], (
        f"Source integrity failure: {file_id}"
    )

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        ).convert("L")

        image.thumbnail(

            (MAX_SIDE, MAX_SIDE),

            Image.Resampling.LANCZOS
        )

        gray = np.asarray(image)

    normal = extract_features(gray)

    flipped = extract_features(

        np.ascontiguousarray(
            np.fliplr(gray)
        )
    )

    return normal, flipped

# ------------------------------------------------------------
# 9. Mutual Lowe ratio matching
# ------------------------------------------------------------

def mutual_matches(desc_a, desc_b):

    if len(desc_a) < 2 or len(desc_b) < 2:
        return []

    desc_a = np.ascontiguousarray(
        desc_a, dtype=np.float32
    )

    desc_b = np.ascontiguousarray(
        desc_b, dtype=np.float32
    )

    forward = matcher.knnMatch(
        desc_a, desc_b, k=2
    )

    accepted = []

    for pair in forward:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < LOWE_RATIO * n.distance:

            accepted.append(m)

    if len(accepted) < 3:
        return []

    # Reverse matching for forward-accepted descriptors.

    subset = sorted({
        m.trainIdx for m in accepted
    })

    reverse = matcher.knnMatch(

        desc_b[subset],

        desc_a,

        k=2
    )

    reverse_lookup = {}

    for pair in reverse:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < LOWE_RATIO * n.distance:

            reverse_lookup[
                subset[m.queryIdx]
            ] = m.trainIdx

    return [

        m for m in accepted

        if reverse_lookup.get(
            m.trainIdx
        ) == m.queryIdx
    ]

# ------------------------------------------------------------
# 10. Geometric verification
# ------------------------------------------------------------

def spatial_coverage(points, area):

    if len(points) < 3:
        return 0.0

    hull = cv2.convexHull(
        points.astype(np.float32)
    )

    return float(

        cv2.contourArea(hull)
        / max(area, 1.0)
    )

def geometry_metrics(features_a, features_b):

    points_a, desc_a, area_a = features_a
    points_b, desc_b, area_b = features_b

    matches = mutual_matches(
        desc_a, desc_b
    )

    n = len(matches)

    result = {

        "mutual_matches": n,
        "ransac_inliers": 0,
        "inlier_ratio": 0.0,

        "coverage_a": 0.0,
        "coverage_b": 0.0,

        "affine_condition_number": None,
        "affine_determinant": None,

        "median_reprojection_error": None,

        "affine_available": False,

        "screening_category":
            "no_geometric_support"
    }

    if n < 3:
        return result

    pa = np.asarray(

        [points_a[m.queryIdx] for m in matches],

        dtype=np.float32
    )

    pb = np.asarray(

        [points_b[m.trainIdx] for m in matches],

        dtype=np.float32
    )

    cv2.setRNGSeed(SEED)

    matrix, inlier_mask = cv2.estimateAffine2D(

        pa,
        pb,

        method=cv2.RANSAC,

        ransacReprojThreshold=RANSAC_THRESHOLD,

        maxIters=2000,

        confidence=0.99,

        refineIters=10
    )

    if matrix is None or inlier_mask is None:
        return result

    if not np.isfinite(matrix).all():
        return result

    mask = inlier_mask.ravel().astype(bool)

    inliers = int(mask.sum())

    if inliers < 3:
        return result

    linear = matrix[:, :2]

    condition = float(
        np.linalg.cond(linear)
    )

    determinant = float(
        np.linalg.det(linear)
    )

    coverage_a = spatial_coverage(
        pa[mask], area_a
    )

    coverage_b = spatial_coverage(
        pb[mask], area_b
    )

    minimum_coverage = min(
        coverage_a,
        coverage_b
    )

    predicted = (

        pa[mask] @ linear.T

        + matrix[:, 2]
    )

    errors = np.linalg.norm(

        predicted - pb[mask],

        axis=1
    )

    ratio = inliers / n

    stable_affine = (

        np.isfinite(condition)

        and condition <= 15

        and abs(determinant) > 1e-8
    )

    # Screening categories are review triggers,
    # not duplicate classification decisions.

    strong = (

        inliers >= 6

        and ratio >= 0.30

        and minimum_coverage >= 0.003

        and stable_affine
    )

    weak = (

        inliers >= 10

        or (

            inliers >= 4

            and ratio >= 0.50

            and minimum_coverage >= 0.001

            and stable_affine
        )
    )

    if strong:

        category = "geometric_review_trigger"

    elif weak:

        category = "weak_review_trigger"

    else:

        category = "limited_geometric_support"

    result.update({

        "ransac_inliers": inliers,

        "inlier_ratio": ratio,

        "coverage_a": coverage_a,

        "coverage_b": coverage_b,

        "affine_condition_number":
            condition,

        "affine_determinant":
            determinant,

        "median_reprojection_error":
            float(np.median(errors)),

        "affine_available": True,

        "screening_category": category
    })

    for r in range(2):

        for c in range(3):

            result[f"affine_{r}{c}"] = float(
                matrix[r, c]
            )

    return result

def evaluate_pair(a, b):

    features_a, _ = cached_features(a)

    features_b, features_b_flip = (
        cached_features(b)
    )

    orientation_results = []

    for orientation, features in [

        ("original", features_b),

        ("horizontal_flip", features_b_flip)

    ]:

        metrics = geometry_metrics(
            features_a,
            features
        )

        metrics["orientation"] = orientation

        orientation_results.append(
            metrics
        )

    category_order = {

        "geometric_review_trigger": 3,

        "weak_review_trigger": 2,

        "limited_geometric_support": 1,

        "no_geometric_support": 0
    }

    best = max(

        orientation_results,

        key=lambda item: (

            category_order[
                item["screening_category"]
            ],

            item["ransac_inliers"],

            item["inlier_ratio"],

            min(
                item["coverage_a"],
                item["coverage_b"]
            )
        )
    ).copy()

    best["file_id_a"] = a
    best["file_id_b"] = b

    best["priority_selected"] = (
        (a, b) in priority_pairs
    )

    best["rank_one_selected"] = (
        (a, b) in rank_one_pairs
    )

    best["reserve_sample_selected"] = (
        (a, b) in reserve_pairs
    )

    best["control_pair"] = (
        (a, b) in control_pairs
    )

    return best

# ------------------------------------------------------------
# 11. Initialize research output directory
# ------------------------------------------------------------

OUTPUT_DIR = (

    HASH_DIR

    / "supplementary_geometry_audit"

    / RUN_ID
)

OUTPUT_DIR.mkdir(

    parents=True,

    exist_ok=False
)

reserve_sample.to_csv(

    OUTPUT_DIR / "reserve_sample_manifest.csv",

    index=False
)

reserve_strata.to_csv(

    OUTPUT_DIR / "reserve_sampling_strata.csv",

    index=False
)

controls.to_csv(

    OUTPUT_DIR / "control_manifest.csv",

    index=False
)

pd.DataFrame(

    work_pairs,

    columns=["file_id_a", "file_id_b"]

).to_csv(

    OUTPUT_DIR / "geometry_work_manifest.csv",

    index=False
)

print("\nOutput directory:", OUTPUT_DIR)

# ------------------------------------------------------------
# 12. Execute controls first
# ------------------------------------------------------------

results = {}

print("\nEvaluating human-reviewed controls.")

for a, b in sorted(control_pairs):

    results[(a, b)] = evaluate_pair(a, b)

control_geometry = controls.merge(

    pd.DataFrame(results.values()),

    on=["file_id_a", "file_id_b"],

    validate="many_to_one"
)

control_geometry["review_trigger"] = (

    control_geometry["screening_category"].isin([

        "geometric_review_trigger",

        "weak_review_trigger"
    ])
)

control_summary = (

    control_geometry.groupby("control_type")

    .agg(

        evaluated_pairs=(
            "review_id", "count"
        ),

        triggered_pairs=(
            "review_trigger", "sum"
        ),

        median_inliers=(
            "ransac_inliers", "median"
        )

    )

    .reset_index()
)

control_summary["trigger_rate"] = (

    control_summary["triggered_pairs"]

    / control_summary["evaluated_pairs"]
)

print("\nCONTROL VERIFICATION SUMMARY")

print(
    control_summary.to_string(index=False)
)

control_geometry.to_csv(

    OUTPUT_DIR / "control_geometry_results.csv",

    index=False
)

control_summary.to_csv(

    OUTPUT_DIR / "control_geometry_summary.csv",

    index=False
)

missed_controls = control_geometry.loc[

    control_geometry["control_type"].eq(
        "human_reported_positive"
    )

    & ~control_geometry["review_trigger"]

].copy()

missed_controls.to_csv(

    OUTPUT_DIR / "missed_positive_controls.csv",

    index=False
)

print(
    "Positive controls without review trigger:",
    len(missed_controls)
)

# ------------------------------------------------------------
# 13. Automated supplementary geometric verification
# ------------------------------------------------------------

print("\nStarting supplementary geometric verification.")

partial_path = (

    OUTPUT_DIR

    / "geometry_progress_snapshot.csv"
)

for i, (a, b) in enumerate(

    work_pairs,

    start=1

):

    if (a, b) not in results:

        results[(a, b)] = evaluate_pair(a, b)

    if i % 100 == 0 or i == len(work_pairs):

        print(

            f"Geometry pairs completed: "

            f"{i}/{len(work_pairs)}"
        )

        # Preserve progress periodically inside
        # the current Kaggle working session.

        temp_path = partial_path.with_suffix(
            ".tmp"
        )

        pd.DataFrame(

            results.values()

        ).to_csv(

            temp_path,

            index=False
        )

        temp_path.replace(partial_path)

geometry = pd.DataFrame(
    results.values()
)

assert len(geometry) == len(work_pairs)

assert not geometry.duplicated(
    ["file_id_a", "file_id_b"]
).any()

print("\nGeometric screening execution: PASS")

# ------------------------------------------------------------
# 14. Join results to complete candidate inventory
# ------------------------------------------------------------

scope = candidates.merge(

    geometry,

    on=["file_id_a", "file_id_b"],

    how="left",

    validate="one_to_one"
)

assert len(scope) == 32185

scope["geometry_evaluated"] = (

    scope["screening_category"].notna()
)

scope["screening_category"] = (

    scope["screening_category"]

    .fillna("not_geometry_tested")
)

scope["review_recommended"] = (

    scope["priority_geometry_candidate"]

    | scope["screening_category"].isin([

        "geometric_review_trigger",

        "weak_review_trigger"
    ])
)

# All priority candidates are retained for review,
# even when geometry is weak or unavailable.

review_queue = scope.loc[

    scope["review_recommended"]

].copy()

review_queue = review_queue.sort_values(

    [

        "priority_geometry_candidate",

        "ransac_inliers",

        "maximum_local_vote_score"

    ],

    ascending=[False, False, False]

).reset_index(drop=True)

review_queue["geometry_review_id"] = [

    f"GEO_{i:05d}"

    for i in range(
        1, len(review_queue) + 1
    )
]

review_queue["human_relationship"] = "pending"

review_queue["human_review_notes"] = ""

untested = scope.loc[

    ~scope["geometry_evaluated"]

].copy()

tested_no_trigger = scope.loc[

    scope["geometry_evaluated"]

    & ~scope["review_recommended"]

].copy()

assert len(scope) == (

    len(review_queue)

    + len(untested)

    + len(tested_no_trigger)
)

# ------------------------------------------------------------
# 15. Scientific results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SUPPLEMENTARY GEOMETRY RESULTS")
print("=" * 70)

print(
    scope["screening_category"]
    .value_counts()
    .to_string()
)

print(
    "\nTotal supplementary candidates:",
    len(scope)
)

print(
    "Geometry-evaluated candidates:",
    int(scope["geometry_evaluated"].sum())
)

print(
    "Recommended human review pairs:",
    len(review_queue)
)

print(
    "Cross-class recommended pairs:",
    int(
        review_queue[
            "cross_class_candidate"
        ].sum()
    )
)

print(
    "Tested candidates without review recommendation:",
    len(tested_no_trigger)
)

print(
    "Not geometry-tested candidates:",
    len(untested)
)

print(
    "Positive controls without review trigger:",
    len(missed_controls)
)

# ------------------------------------------------------------
# 16. Save final scientific artifacts
# ------------------------------------------------------------

tables = {

    "geometry_pair_results.csv":
        geometry,

    "complete_candidate_geometry_scope.csv":
        scope,

    "targeted_human_review_queue.csv":
        review_queue,

    "untested_reserve_candidates.csv":
        untested,

    "tested_candidates_without_review_trigger.csv":
        tested_no_trigger
}

for name, table in tables.items():

    path = OUTPUT_DIR / name

    table.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    assert len(pd.read_csv(path)) == len(table)

artifact_checksums = {

    path.name: sha256_file(path)

    for path in sorted(OUTPUT_DIR.iterdir())

    if path.is_file()
}

for path, digest in expected_hashes.items():

    assert sha256_file(path) == digest

print("\nSaved artifact verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 17. Final scientific report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",

    "architecture_version": "2.1",

    "stage": "01",
    "task": "S1.09",
    "cell": "23",

    "run_id": RUN_ID,

    "domain": "source_only",

    "seed": SEED,

    "opencv_version": cv2.__version__,

    "max_image_side": MAX_SIDE,

    "maximum_features": MAX_FEATURES,

    "lowe_ratio": LOWE_RATIO,

    "ransac_threshold_normalized_pixels":
        RANSAC_THRESHOLD,

    "total_supplementary_candidates":
        len(scope),

    "priority_pairs":
        len(priority_pairs),

    "rank_one_pairs_including_ties":
        len(rank_one_pairs),

    "reserve_sample_pairs":
        len(reserve_pairs),

    "selected_supplementary_pairs":
        len(selected_pairs),

    "unique_geometry_pairs_including_controls":
        len(geometry),

    "geometry_evaluated_supplementary_pairs":
        int(scope["geometry_evaluated"].sum()),

    "positive_controls": 24,

    "unrelated_controls": 60,

    "positive_controls_without_review_trigger":
        len(missed_controls),

    "positive_control_trigger_rate":
        (24 - len(missed_controls)) / 24,

    "screening_category_distribution":
        scope["screening_category"]
        .value_counts().to_dict(),

    "recommended_human_review_pairs":
        len(review_queue),

    "recommended_cross_class_pairs":
        int(
            review_queue[
                "cross_class_candidate"
            ].sum()
        ),

    "tested_without_review_recommendation":
        len(tested_no_trigger),

    "untested_reserve_pairs":
        len(untested),

    "untested_pairs_declared_unrelated":
        0,

    "new_confirmed_duplicate_links":
        0,

    "final_exclusions":
        0,

    "target_images_accessed":
        0,

    "original_images_modified":
        0,

    "original_images_deleted":
        0,

    "labels_changed":
        0,

    "supplementary_duplicate_search_completed":
        False,

    "previous_artifacts_unchanged":
        True,

    "runtime_minutes":
        round(
            (time.perf_counter() - START_TIME)
            / 60,
            3
        ),

    "artifacts":
        artifact_checksums,

    "quality_gate":
        "pending_targeted_review_and_geometry_qc"
}

REPORT_PATH = (

    OUTPUT_DIR

    / "geometry_verification_report.json"
)

with open(

    REPORT_PATH,

    "x",

    encoding="utf-8"

) as f:

    json.dump(

        report,

        f,

        indent=4
    )

assert read_json(REPORT_PATH) == report

print("\n" + "=" * 70)
print("FINAL GEOMETRIC VERIFICATION REPORT")
print("=" * 70)

print(
    json.dumps(report, indent=4)
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: GEOMETRIC SCREENING COMPLETE")

print(
    "QUALITY GATE:",
    report["quality_gate"]
)
