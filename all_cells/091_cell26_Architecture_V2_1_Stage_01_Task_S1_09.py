
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Scientific Cell 26
# Targeted Alignment Evidence and Contradiction Audit
# ============================================================

import json
import time
import hashlib
import zipfile
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from datetime import datetime, timezone
from PIL import Image, ImageOps, ImageDraw, ImageFont

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

CELL17_DIR = (
    HASH_DIR / "consolidated_evidence_audit"
    / "20261129T144104_688912Z"
)

CELL23_DIR = (
    HASH_DIR / "supplementary_geometry_audit"
    / "20261129T164231_217288Z"
)

CELL25_DIR = (
    HASH_DIR / "supplementary_human_adjudication"
    / "20261129T180942_190916Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"
HASH_PATH = HASH_DIR / "source_image_hashes.csv"

SEED = 42
MAX_SIDE = 1000
MAX_FEATURES = 2000
LOWE_RATIO = 0.75
RANSAC_THRESHOLD = 4.0
WHITE_THRESHOLD = 235

MAX_AFFINE_CONDITION = 20
MIN_SHARED_FOREGROUND_PIXELS = 100

cv2.setNumThreads(2)
cv2.setRNGSeed(SEED)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR / "targeted_alignment_audit" / RUN_ID
)

SHEET_DIR = (
    WORK_DIR / "BI-EDE_Targeted_QC_Sheets" / RUN_ID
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

def save_json(path, data):

    with open(path, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def pair_key(a, b):
    return tuple(sorted([str(a), str(b)]))

print("=" * 70)
print("BI-EDE | TARGETED ALIGNMENT AND CONTRADICTION AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous scientific artifacts
# ------------------------------------------------------------

report17 = read_json(
    CELL17_DIR / "consolidated_evidence_report.json"
)

report23 = read_json(
    CELL23_DIR / "geometry_verification_report.json"
)

report25 = read_json(
    CELL25_DIR / "supplementary_adjudication_report.json"
)

assert report17["cell"] == "17"
assert report23["cell"] == "23"
assert report25["cell"] == "25"

expected_hashes = {

    INVENTORY_PATH:
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce",

    HASH_PATH:
        "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da"
}

for folder, report in [

    (CELL17_DIR, report17),
    (CELL23_DIR, report23),
    (CELL25_DIR, report25)

]:

    for name, metadata in report["artifacts"].items():

        digest = (
            metadata["sha256"]
            if isinstance(metadata, dict)
            else metadata
        )

        expected_hashes[folder / name] = digest

for path, digest in expected_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == digest, (
        f"Checksum mismatch: {path}"
    )

DECISIONS_PATH = (
    CELL25_DIR / "supplementary_human_decisions.csv"
)

assert sha256_file(DECISIONS_PATH) == (
    "015ed35baf526715dfb76fc3e8e60b1b7f7c3cbf0e3b5da45b9e8758b1bebc4d"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load research records
# ------------------------------------------------------------

inventory = pd.read_csv(INVENTORY_PATH)
hashes = pd.read_csv(HASH_PATH)

previous = pd.read_csv(
    CELL17_DIR / "consolidated_human_review.csv"
)

membership = pd.read_csv(
    CELL17_DIR / "provisional_group_membership.csv"
)

decisions = pd.read_csv(DECISIONS_PATH)

qc = pd.read_csv(
    CELL25_DIR / "targeted_qc_queue.csv"
)

controls = pd.read_csv(
    CELL25_DIR / "flagged_control_qc_queue.csv"
)

previous_conflicts = pd.read_csv(
    CELL25_DIR / "previous_review_graph_conflicts.csv"
)

reserve_outcomes = pd.read_csv(
    CELL25_DIR / "reserve_sample_human_outcomes.csv"
)

old_geometry = pd.read_csv(
    CELL23_DIR / "geometry_pair_results.csv"
)

assert len(inventory) == 3415
assert len(hashes) == 3415
assert len(previous) == 450
assert len(membership) == 3415
assert len(decisions) == 670
assert len(qc) == 222
assert len(controls) == 12
assert len(previous_conflicts) == 3
assert len(reserve_outcomes) == 200

assert decisions["geometry_review_id"].is_unique

lookup = inventory.set_index(
    "file_id", verify_integrity=True
)

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

SOURCE_DIR = Path(
    inventory_report["source_path"]
)

assert SOURCE_DIR.is_dir()

# ------------------------------------------------------------
# 4. Map decoded-pixel equivalent images
# ------------------------------------------------------------

pixel_rep = (

    hashes.sort_values("file_id")
    .drop_duplicates("pixel_hash")
    .set_index("pixel_hash")["file_id"]
    .to_dict()
)

rep_lookup = {

    row.file_id: pixel_rep[row.pixel_hash]

    for row in hashes.itertuples(index=False)
}

assert len(rep_lookup) == 3415
assert len(set(rep_lookup.values())) == 3281

# ------------------------------------------------------------
# 5. Reconstruct hypothetical graph for QC only
# ------------------------------------------------------------

parent = {
    fid: fid
    for fid in lookup.index
}

def find(fid):

    while parent[fid] != fid:

        parent[fid] = parent[parent[fid]]
        fid = parent[fid]

    return fid

def union(a, b):

    ra, rb = find(a), find(b)

    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

for _, group in membership.groupby(
    "provisional_duplicate_group"
):

    members = sorted(group["file_id"])

    for member in members[1:]:
        union(members[0], member)

for row in decisions.loc[
    decisions["decision_code"].eq("A")
].itertuples(index=False):

    union(row.file_id_a, row.file_id_b)

roots = {
    fid: find(fid)
    for fid in lookup.index
}

assert len(set(roots.values())) == 2895

contradicted_roots = set()

for frame, positive_label in [
    (previous, "same_image_or_derivative"),
    (decisions, "same_image_or_derivative")
]:

    for row in frame.itertuples(index=False):

        if (
            row.human_relationship == "unrelated"
            and roots[row.file_id_a] == roots[row.file_id_b]
        ):
            contradicted_roots.add(
                roots[row.file_id_a]
            )

assert len(contradicted_roots) == 3

component_context = membership.copy()

component_context["hypothetical_root"] = (
    component_context["file_id"].map(roots)
)

component_context = component_context.loc[
    component_context["hypothetical_root"].isin(
        contradicted_roots
    )
].copy()

print("Hypothetical graph verification: PASS")
print("Contradicted components:", len(contradicted_roots))

# ------------------------------------------------------------
# 6. Consolidate targeted QC evidence
# ------------------------------------------------------------

reserve_positives = reserve_outcomes.loc[

    reserve_outcomes["human_relationship"].eq(
        "same_image_or_derivative"
    )

]

assert len(reserve_positives) == 4

reserve_decisions = decisions.loc[

    decisions["geometry_review_id"].isin(
        reserve_positives["geometry_review_id"]
    )

]

assert len(reserve_decisions) == 4

holds = previous.loc[
    previous["proposed_grouping"].eq(
        "conservative_hold"
    )
]

assert set(holds["review_id"]) == {
    "REV_00005",
    "REV_00012"
}

prior_positive_context = previous.loc[

    previous["human_relationship"].eq(
        "same_image_or_derivative"
    )

    & previous["file_id_a"].map(roots).isin(
        contradicted_roots
    )
].copy()

entries = defaultdict(list)

def register(frame, id_column, reason):

    for row in frame.itertuples(index=False):

        a, b = pair_key(
            rep_lookup[row.file_id_a],
            rep_lookup[row.file_id_b]
        )

        assert a != b

        entries[(a, b)].append({

            "source_review_id":
                getattr(row, id_column),

            "original_file_id_a":
                row.file_id_a,

            "original_file_id_b":
                row.file_id_b,

            "reason": reason
        })

register(
    qc,
    "geometry_review_id",
    "targeted_geometry_qc"
)

register(
    controls,
    "review_id",
    "flagged_previous_unrelated_control"
)

register(
    reserve_decisions,
    "geometry_review_id",
    "reserve_positive_reassessment"
)

register(
    previous_conflicts,
    "review_id",
    "previous_graph_contradiction"
)

register(
    holds,
    "review_id",
    "existing_conservative_hold"
)

register(
    prior_positive_context,
    "review_id",
    "previous_positive_in_contradicted_component"
)

# Explicitly include all supplementary links associated
# with the contradicted components.

contradicted_links = decisions.loc[

    decisions["decision_code"].eq("A")

    & decisions["file_id_a"].map(roots).isin(
        contradicted_roots
    )
]

register(
    contradicted_links,
    "geometry_review_id",
    "supplementary_graph_contradiction"
)

urgent_reasons = {

    "previous_graph_contradiction",
    "previous_positive_in_contradicted_component",
    "supplementary_graph_contradiction",
    "reserve_positive_reassessment",
    "existing_conservative_hold"
}

def sort_pair(item):

    key, records = item

    urgent = any(
        r["reason"] in urgent_reasons
        for r in records
    )

    return (not urgent, key)

work_records = []
evidence_records = []

for i, (key, records) in enumerate(

    sorted(entries.items(), key=sort_pair),
    start=1

):

    a, b = key
    qc_id = f"QC_{i:05d}"

    reasons = sorted({
        r["reason"] for r in records
    })

    urgent = bool(
        set(reasons) & urgent_reasons
    )

    work_records.append({

        "qc_id": qc_id,
        "file_id_a": a,
        "file_id_b": b,

        "relative_path_a":
            lookup.loc[a, "relative_path"],

        "relative_path_b":
            lookup.loc[b, "relative_path"],

        "qc_reasons": " | ".join(reasons),

        "source_review_ids": " | ".join(
            sorted({
                r["source_review_id"]
                for r in records
            })
        ),

        "urgent_reassessment": urgent,

        "final_duplicate_decision": "pending"
    })

    for record in records:

        evidence_records.append({

            "qc_id": qc_id,
            "representative_a": a,
            "representative_b": b,
            **record
        })

work = pd.DataFrame(work_records)
evidence_mapping = pd.DataFrame(evidence_records)

assert work["qc_id"].is_unique

assert not work.duplicated(
    ["file_id_a", "file_id_b"]
).any()

assert set(evidence_mapping["source_review_id"]).issuperset(
    qc["geometry_review_id"]
)

print("\nTARGETED ALIGNMENT SCOPE")

print("Original QC pairs:", len(qc))
print("Previous flagged controls:", len(controls))
print("Reserve positives:", len(reserve_decisions))
print("Previous unresolved pairs:", len(holds))
print("Prior graph contradictions:", len(previous_conflicts))

print("Unique alignment pairs:", len(work))

print(
    "Urgent reassessment pairs:",
    int(work["urgent_reassessment"].sum())
)

# ------------------------------------------------------------
# 7. Initialize output directories
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True, exist_ok=False
)

SHEET_DIR.mkdir(
    parents=True, exist_ok=False
)

work.to_csv(
    OUTPUT_DIR / "alignment_work_manifest.csv",
    index=False
)

evidence_mapping.to_csv(
    OUTPUT_DIR / "alignment_evidence_mapping.csv",
    index=False
)

component_context.to_csv(
    OUTPUT_DIR / "contradicted_component_context.csv",
    index=False
)

print("\nOutput directory:", OUTPUT_DIR)
print("Alignment sheets:", SHEET_DIR)

# ------------------------------------------------------------
# 8. Verified higher-resolution image loader
# ------------------------------------------------------------

sift = cv2.SIFT_create(
    nfeatures=MAX_FEATURES,
    contrastThreshold=0.02
)

matcher = cv2.BFMatcher(
    cv2.NORM_L2
)

def extract_features(rgb):

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    keypoints, descriptors = (
        sift.detectAndCompute(gray, None)
    )

    if descriptors is None:

        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 128), dtype=np.float32)
        )

    if len(descriptors) > MAX_FEATURES:

        order = np.argsort(
            [-kp.response for kp in keypoints],
            kind="stable"
        )[:MAX_FEATURES]

        keypoints = [
            keypoints[i] for i in order
        ]

        descriptors = descriptors[order]

    points = np.asarray(
        [kp.pt for kp in keypoints],
        dtype=np.float32
    )

    return (
        points,
        np.ascontiguousarray(
            descriptors, dtype=np.float32
        )
    )

@lru_cache(maxsize=32)
def load_image(file_id):

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == record["sha256"], (
        f"Source checksum mismatch: {file_id}"
    )

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        rgb = np.asarray(image)

    h, w = rgb.shape[:2]

    native_width = w
    native_height = h

    scale = MAX_SIDE / max(w, h)

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    rgb = cv2.resize(

        rgb,

        (nw, nh),

        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_CUBIC
        )
    )

    flipped = np.ascontiguousarray(
        np.fliplr(rgb)
    )

    return {

        "rgb": rgb,
        "flipped": flipped,

        "features": extract_features(rgb),

        "flipped_features":
            extract_features(flipped),

        "native_width": native_width,
        "native_height": native_height
    }

# ------------------------------------------------------------
# 9. Mutual Lowe ratio feature matching
# ------------------------------------------------------------

def mutual_matches(desc_a, desc_b):

    if min(len(desc_a), len(desc_b)) < 2:
        return []

    forward = matcher.knnMatch(
        desc_a, desc_b, k=2
    )

    good = []

    for pair in forward:

        if len(pair) == 2:

            m, n = pair

            if m.distance < LOWE_RATIO * n.distance:
                good.append(m)

    if len(good) < 3:
        return []

    subset = sorted({
        m.trainIdx for m in good
    })

    reverse = matcher.knnMatch(
        desc_b[subset], desc_a, k=2
    )

    reverse_lookup = {}

    for pair in reverse:

        if len(pair) == 2:

            m, n = pair

            if m.distance < LOWE_RATIO * n.distance:

                reverse_lookup[
                    subset[m.queryIdx]
                ] = m.trainIdx

    return [

        m for m in good

        if reverse_lookup.get(
            m.trainIdx
        ) == m.queryIdx
    ]

def coverage(points, shape):

    if len(points) < 3:
        return 0.0

    hull = cv2.convexHull(
        points.astype(np.float32)
    )

    return float(
        cv2.contourArea(hull)
        / (shape[0] * shape[1])
    )

# ------------------------------------------------------------
# 10. Estimate affine alignment
# ------------------------------------------------------------

def estimate_geometry(
    features_a,
    features_b,
    shape_a,
    shape_b
):

    pa, da = features_a
    pb, db = features_b

    matches = mutual_matches(da, db)

    result = {

        "mutual_matches": len(matches),
        "ransac_inliers": 0,
        "inlier_ratio": 0.0,
        "coverage_a": 0.0,
        "coverage_b": 0.0,
        "affine_condition_number": None,
        "affine_determinant": None,
        "median_reprojection_error": None,
        "alignment_usable": False
    }

    if len(matches) < 3:
        return result, None

    a = np.asarray(
        [pa[m.queryIdx] for m in matches],
        dtype=np.float32
    )

    b = np.asarray(
        [pb[m.trainIdx] for m in matches],
        dtype=np.float32
    )

    cv2.setRNGSeed(SEED)

    matrix, mask = cv2.estimateAffine2D(

        a, b,

        method=cv2.RANSAC,

        ransacReprojThreshold=RANSAC_THRESHOLD,

        maxIters=3000,
        confidence=0.99,
        refineIters=10
    )

    if (
        matrix is None
        or mask is None
        or not np.isfinite(matrix).all()
    ):
        return result, None

    mask = mask.ravel().astype(bool)

    n = int(mask.sum())

    if n < 3:
        return result, None

    linear = matrix[:, :2]

    condition = float(
        np.linalg.cond(linear)
    )

    determinant = float(
        np.linalg.det(linear)
    )

    predicted = (
        a[mask] @ linear.T + matrix[:, 2]
    )

    errors = np.linalg.norm(
        predicted - b[mask], axis=1
    )

    usable = (

        np.isfinite(condition)

        and condition <= MAX_AFFINE_CONDITION

        and abs(determinant) > 1e-8
    )

    result.update({

        "ransac_inliers": n,

        "inlier_ratio":
            n / len(matches),

        "coverage_a":
            coverage(a[mask], shape_a),

        "coverage_b":
            coverage(b[mask], shape_b),

        "affine_condition_number":
            condition,

        "affine_determinant":
            determinant,

        "median_reprojection_error":
            float(np.median(errors)),

        "alignment_usable": bool(usable)
    })

    for r in range(2):
        for c in range(3):

            result[f"affine_{r}{c}"] = float(
                matrix[r, c]
            )

    return result, matrix

# ------------------------------------------------------------
# 11. Foreground alignment metrics
# ------------------------------------------------------------

def foreground_mask(rgb):

    return rgb.min(axis=2) < WHITE_THRESHOLD

def alignment_metrics(a, b, matrix):

    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]

    # Matrix maps coordinates from A to B.
    # WARP_INVERSE_MAP samples B into A's canvas.

    aligned_b = cv2.warpAffine(

        b, matrix, (wa, ha),

        flags=(
            cv2.INTER_LINEAR
            | cv2.WARP_INVERSE_MAP
        ),

        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    support_a = cv2.warpAffine(

        np.ones((hb, wb), dtype=np.uint8),

        matrix,

        (wa, ha),

        flags=(
            cv2.INTER_NEAREST
            | cv2.WARP_INVERSE_MAP
        ),

        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0

    ).astype(bool)

    mask_a = foreground_mask(a)
    mask_b = foreground_mask(b)

    warped_mask_b = cv2.warpAffine(

        mask_b.astype(np.uint8),

        matrix,

        (wa, ha),

        flags=(
            cv2.INTER_NEAREST
            | cv2.WARP_INVERSE_MAP
        ),

        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0

    ).astype(bool)

    support_b = cv2.warpAffine(

        np.ones((ha, wa), dtype=np.uint8),

        matrix,

        (wb, hb),

        flags=cv2.INTER_NEAREST,

        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0

    ).astype(bool)

    intersection = (

        mask_a
        & warped_mask_b
        & support_a
    )

    union_mask = (

        (mask_a | warped_mask_b)

        & support_a
    )

    shared = int(intersection.sum())

    union_count = int(union_mask.sum())

    iou = (
        shared / union_count
        if union_count > 0
        else None
    )

    foreground_coverage_a = (

        int((mask_a & support_a).sum())
        / max(int(mask_a.sum()), 1)
    )

    foreground_coverage_b = (

        int((mask_b & support_b).sum())
        / max(int(mask_b.sum()), 1)
    )

    gray_a = cv2.cvtColor(
        a, cv2.COLOR_RGB2GRAY
    )

    gray_b = cv2.cvtColor(
        aligned_b, cv2.COLOR_RGB2GRAY
    )

    correlation = None
    mean_abs_error = None

    if shared >= MIN_SHARED_FOREGROUND_PIXELS:

        x = gray_a[intersection].astype(
            np.float64
        )

        y = gray_b[intersection].astype(
            np.float64
        )

        mean_abs_error = float(
            np.mean(np.abs(x - y))
        )

        if x.std() > 1e-8 and y.std() > 1e-8:

            correlation = float(
                np.corrcoef(x, y)[0, 1]
            )

    overlay = cv2.addWeighted(
        a, 0.5, aligned_b, 0.5, 0
    )

    overlay[~support_a] = 220

    metrics = {

        "foreground_iou_in_support": iou,

        "foreground_coverage_a":
            foreground_coverage_a,

        "foreground_coverage_b":
            foreground_coverage_b,

        "shared_foreground_pixels":
            shared,

        "foreground_gray_correlation":
            correlation,

        "foreground_gray_mae":
            mean_abs_error,

        "mapped_canvas_fraction":
            float(support_a.mean())
    }

    return metrics, aligned_b, overlay

# ------------------------------------------------------------
# 12. Generate alignment comparison sheets
# ------------------------------------------------------------

try:

    font = ImageFont.truetype(
        "DejaVuSans.ttf", 22
    )

    header_font = ImageFont.truetype(
        "DejaVuSans.ttf", 26
    )

except OSError:

    font = ImageFont.load_default()
    header_font = font

PANEL_WIDTH = 680
PANEL_HEIGHT = 720

def make_sheet(row, a, b, aligned, overlay):

    canvas = Image.new(

        "RGB",

        (
            PANEL_WIDTH * 2,
            PANEL_HEIGHT * 2 + 60
        ),

        "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(

        (15, 12),

        f"BI-EDE | {row.qc_id} | "
        f"{row.file_id_a} vs {row.file_id_b}",

        fill="black",
        font=header_font
    )

    panels = [

        ("A - Source image", a),

        ("B - Source image", b),

        ("B aligned to A", aligned),

        ("50:50 alignment overlay", overlay)
    ]

    for i, (label, array) in enumerate(panels):

        x = (i % 2) * PANEL_WIDTH
        y = 60 + (i // 2) * PANEL_HEIGHT

        draw.text(

            (x + 15, y + 10),

            label,

            fill="black",
            font=font
        )

        if array is None:

            draw.text(

                (x + 20, y + 100),

                "Usable alignment unavailable",

                fill="black",
                font=font
            )

            continue

        image = Image.fromarray(array)

        image.thumbnail(

            (640, 640),

            Image.Resampling.LANCZOS
        )

        canvas.paste(

            image,

            (
                x + (PANEL_WIDTH - image.width) // 2,
                y + 45 + (640 - image.height) // 2
            )
        )

    path = SHEET_DIR / f"{row.qc_id}.jpg"

    canvas.save(
        path,
        quality=92,
        subsampling=0
    )

    canvas.close()

    with Image.open(path) as image:
        image.verify()

    return {

        "qc_id": row.qc_id,

        "filename": path.name,

        "size_bytes": path.stat().st_size,

        "sha256": sha256_file(path)
    }

# ------------------------------------------------------------
# 13. Execute all targeted alignments
# ------------------------------------------------------------

results = []
orientation_records = []
sheet_records = []

print("\nStarting targeted alignment evidence generation.")

for i, row in enumerate(
    work.itertuples(index=False),
    start=1
):

    image_a = load_image(row.file_id_a)
    image_b = load_image(row.file_id_b)

    a = image_a["rgb"]

    possibilities = []

    for orientation, b, features_b in [

        (
            "original",
            image_b["rgb"],
            image_b["features"]
        ),

        (
            "horizontal_flip",
            image_b["flipped"],
            image_b["flipped_features"]
        )
    ]:

        metrics, matrix = estimate_geometry(

            image_a["features"],

            features_b,

            a.shape,

            b.shape
        )

        metrics["orientation"] = orientation

        orientation_records.append({

            "qc_id": row.qc_id,
            **metrics
        })

        possibilities.append(
            (metrics, matrix, b)
        )

    best, matrix, selected_b = max(

        possibilities,

        key=lambda item: (

            item[0]["alignment_usable"],

            item[0]["ransac_inliers"],

            item[0]["inlier_ratio"],

            min(
                item[0]["coverage_a"],
                item[0]["coverage_b"]
            )
        )
    )

    metrics = {

        "foreground_iou_in_support": None,
        "foreground_coverage_a": None,
        "foreground_coverage_b": None,
        "shared_foreground_pixels": None,
        "foreground_gray_correlation": None,
        "foreground_gray_mae": None,
        "mapped_canvas_fraction": None
    }

    aligned = None
    overlay = None

    if best["alignment_usable"]:

        metrics, aligned, overlay = (
            alignment_metrics(
                a, selected_b, matrix
            )
        )

    record = {

        "qc_id": row.qc_id,

        "file_id_a": row.file_id_a,
        "file_id_b": row.file_id_b,

        "native_width_a":
            image_a["native_width"],

        "native_height_a":
            image_a["native_height"],

        "native_width_b":
            image_b["native_width"],

        "native_height_b":
            image_b["native_height"],

        **best,
        **metrics
    }

    results.append(record)

    sheet_records.append(

        make_sheet(

            row,
            a,
            image_b["rgb"],
            aligned,
            overlay
        )
    )

    if i % 25 == 0 or i == len(work):

        print(
            f"Alignment pairs completed: "
            f"{i}/{len(work)}"
        )

        temp = (
            OUTPUT_DIR
            / "alignment_progress.tmp"
        )

        pd.DataFrame(results).to_csv(
            temp,
            index=False
        )

        temp.replace(

            OUTPUT_DIR
            / "alignment_progress_snapshot.csv"
        )

load_image.cache_clear()

alignment = pd.DataFrame(results)

orientations = pd.DataFrame(
    orientation_records
)

sheet_manifest = pd.DataFrame(
    sheet_records
)

assert len(alignment) == len(work)

assert len(orientations) == 2 * len(work)

assert len(sheet_manifest) == len(work)

assert alignment["qc_id"].is_unique

print("\nTargeted alignment execution: PASS")

# ------------------------------------------------------------
# 14. Compare previous and new geometric evidence
# ------------------------------------------------------------

old_geometry_subset = old_geometry[

    [
        "file_id_a",
        "file_id_b",
        "ransac_inliers",
        "inlier_ratio",
        "screening_category"
    ]
].rename(columns={

    "ransac_inliers":
        "previous_ransac_inliers",

    "inlier_ratio":
        "previous_inlier_ratio",

    "screening_category":
        "previous_screening_category"
})

review = work.merge(

    alignment,

    on=[
        "qc_id",
        "file_id_a",
        "file_id_b"
    ],

    validate="one_to_one"

).merge(

    old_geometry_subset,

    on=["file_id_a", "file_id_b"],

    how="left",

    validate="one_to_one"
)

assert len(review) == len(work)

# Evidence flags only.
# None of these determines the final relationship.

review["alignment_unavailable"] = (

    ~review["alignment_usable"]
)

review["few_inliers"] = (

    review["ransac_inliers"].lt(12)
)

review["limited_spatial_coverage"] = (

    review[
        ["coverage_a", "coverage_b"]
    ].min(axis=1).lt(0.02)
)

review["low_foreground_overlap"] = (

    review["foreground_iou_in_support"]
    .lt(0.80)
    .fillna(False)
)

review["low_texture_correlation"] = (

    review["foreground_gray_correlation"]
    .lt(0.60)
    .fillna(False)
)

review["limited_mapped_foreground"] = (

    review[
        [
            "foreground_coverage_a",
            "foreground_coverage_b"
        ]
    ].min(axis=1).lt(0.50)
)

review["insufficient_shared_pixels"] = (

    review["shared_foreground_pixels"]
    .fillna(0)
    .lt(MIN_SHARED_FOREGROUND_PIXELS)
)

review["human_reassessment"] = "pending"
review["human_reassessment_notes"] = ""
review["final_duplicate_decision"] = "pending"
review["final_exclusion_decision"] = "pending"

urgent = review.loc[
    review["urgent_reassessment"]
].copy()

reserve_qc_ids = set(

    evidence_mapping.loc[

        evidence_mapping["reason"].eq(
            "reserve_positive_reassessment"
        ),

        "qc_id"
    ]
)

reserve_qc = review.loc[
    review["qc_id"].isin(reserve_qc_ids)
].copy()

assert len(reserve_qc) == len(reserve_qc_ids)

# ------------------------------------------------------------
# 15. Print scientific QC summary
# ------------------------------------------------------------

flags = [

    "alignment_unavailable",
    "few_inliers",
    "limited_spatial_coverage",
    "low_foreground_overlap",
    "low_texture_correlation",
    "limited_mapped_foreground",
    "insufficient_shared_pixels"
]

flag_counts = {

    flag: int(review[flag].sum())

    for flag in flags
}

print("\n" + "=" * 70)
print("TARGETED ALIGNMENT RESULTS")
print("=" * 70)

print("Unique pairs evaluated:", len(review))

print(
    "Usable affine alignments:",
    int(review["alignment_usable"].sum())
)

print("Comparison sheets:", len(sheet_manifest))
print("Urgent reassessment pairs:", len(urgent))
print("Unique reserve-positive QC pairs:", len(reserve_qc))

print("\nEVIDENCE FLAG COUNTS")

for flag, count in flag_counts.items():
    print(f"{flag}: {count}")

display_columns = [

    "qc_id",
    "source_review_ids",
    "ransac_inliers",
    "foreground_iou_in_support",
    "foreground_gray_correlation",
    "foreground_coverage_a",
    "foreground_coverage_b"
]

print("\nURGENT REASSESSMENT EVIDENCE")

print(

    urgent[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nRESERVE POSITIVE EVIDENCE")

print(

    reserve_qc[display_columns]
    .round(4)
    .to_string(index=False)
)

# ------------------------------------------------------------
# 16. Save scientific artifacts
# ------------------------------------------------------------

tables = {

    "alignment_metrics.csv":
        alignment,

    "all_orientation_metrics.csv":
        orientations,

    "comparison_sheet_manifest.csv":
        sheet_manifest,

    "targeted_reassessment_worksheet.csv":
        review,

    "urgent_reassessment_queue.csv":
        urgent,

    "reserve_positive_alignment_evidence.csv":
        reserve_qc
}

for name, table in tables.items():

    path = OUTPUT_DIR / name

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    assert len(pd.read_csv(path)) == len(table)

for row in sheet_manifest.itertuples(index=False):

    assert sha256_file(
        SHEET_DIR / row.filename
    ) == row.sha256

for path, digest in expected_hashes.items():

    assert sha256_file(path) == digest

artifact_checksums = {

    path.name: sha256_file(path)

    for path in sorted(OUTPUT_DIR.iterdir())

    if path.is_file()
}

print("\nSaved artifact verification: PASS")
print("Comparison sheet verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 17. Scientific execution report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "26",
    "run_id": RUN_ID,

    "domain": "source_only",

    "source_qc_pairs": 222,
    "flagged_previous_controls": 12,
    "reserve_positive_submissions": 4,

    "contradicted_components": 3,
    "previous_unresolved_pairs": 2,

    "unique_alignment_pairs": len(review),

    "urgent_reassessment_pairs": len(urgent),

    "unique_reserve_positive_qc_pairs":
        len(reserve_qc),

    "usable_affine_alignments":
        int(review["alignment_usable"].sum()),

    "comparison_sheets": len(sheet_manifest),

    "working_max_side": MAX_SIDE,
    "small_images_upscaled": True,

    "maximum_sift_features": MAX_FEATURES,
    "lowe_ratio": LOWE_RATIO,
    "ransac_threshold": RANSAC_THRESHOLD,
    "foreground_white_threshold": WHITE_THRESHOLD,

    "max_affine_condition":
        MAX_AFFINE_CONDITION,

    "minimum_shared_foreground_pixels":
        MIN_SHARED_FOREGROUND_PIXELS,

    "evidence_flags": flag_counts,

    "comparison_sheet_directory":
        str(SHEET_DIR),

    "comparison_sheets_in_checkpoint": False,

    "disease_labels_displayed_on_sheets": False,

    "original_resolution_review_completed": False,

    "new_human_reassessments": 0,

    "previous_human_decisions_changed": 0,

    "new_duplicate_links_approved": 0,

    "actual_duplicate_grouping_changed": False,

    "untested_reserve_pairs": 28924,

    "target_images_accessed": 0,

    "final_exclusions": 0,

    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "previous_artifacts_unchanged": True,

    "runtime_minutes_before_backup":
        round(
            (time.perf_counter() - START_TIME) / 60,
            3
        ),

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_targeted_visual_reassessment"
}

REPORT_PATH = (
    OUTPUT_DIR / "targeted_alignment_report.json"
)

save_json(REPORT_PATH, report)

assert read_json(REPORT_PATH) == report

print("\nFINAL TARGETED ALIGNMENT REPORT")

print(json.dumps(report, indent=4))

# ============================================================
# 18. Verified checkpoint backup
# ============================================================

BACKUP_PATH = WORK_DIR / (
    f"BI-EDE_Stage01_Cell26_{RUN_ID}.zip"
)

CHECKSUM_PATH = Path(
    str(BACKUP_PATH) + ".sha256"
)

files = sorted(

    p for p in PROJECT_DIR.rglob("*")

    if p.is_file()
)

records = [

    {
        "relative_path":
            str(p.relative_to(WORK_DIR)),

        "size_bytes": p.stat().st_size,

        "sha256": sha256_file(p)
    }

    for p in files
]

backup_manifest = {

    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "latest_scientific_cell": "26",
    "run_id": RUN_ID,

    "total_research_files": len(files),

    "total_pair_level_submissions": 1120,

    "source_images_included": False,
    "comparison_sheets_included": False,

    "quality_gate": report["quality_gate"],

    "files": records
}

with zipfile.ZipFile(

    BACKUP_PATH,

    mode="x",

    compression=zipfile.ZIP_DEFLATED,

    compresslevel=4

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
            backup_manifest, indent=4
        )
    )

with zipfile.ZipFile(BACKUP_PATH) as archive:

    assert archive.testzip() is None

    assert json.loads(

        archive.read("backup_manifest.json")

    ) == backup_manifest

    assert set(archive.namelist()) == (

        {r["relative_path"] for r in records}

        | {"backup_manifest.json"}
    )

    assert len(archive.namelist()) == len(files) + 1

    for record in records:

        digest = hashlib.sha256()
        size = 0

        with archive.open(
            record["relative_path"]
        ) as f:

            for chunk in iter(
                lambda: f.read(1024 * 1024), b""
            ):

                digest.update(chunk)
                size += len(chunk)

        assert size == record["size_bytes"]

        assert digest.hexdigest() == record["sha256"]

archive_hash = sha256_file(BACKUP_PATH)

with open(
    CHECKSUM_PATH,
    "x",
    encoding="utf-8"
) as f:

    f.write(
        f"{archive_hash}  {BACKUP_PATH.name}\n"
    )

print("\n" + "=" * 70)
print("CELL 26 CHECKPOINT BACKUP")
print("=" * 70)

print("ZIP integrity verification: PASS")
print("Per-file SHA-256 verification: PASS")
print("Research files backed up:", len(files))

print(
    "Archive size (MiB):",
    round(
        BACKUP_PATH.stat().st_size / 1024**2,
        3
    )
)

print("Archive SHA-256:", archive_hash)
print("Backup file:", BACKUP_PATH)
print("Checksum file:", CHECKSUM_PATH)

print("\nResearch output directory:", OUTPUT_DIR)
print("Comparison sheet directory:", SHEET_DIR)

print("\nSTATUS: TARGETED ALIGNMENT AUDIT COMPLETE")
print("STATUS: CELL 26 CHECKPOINT BACKUP PASS")
print("QUALITY GATE: Targeted visual reassessment pending.")
