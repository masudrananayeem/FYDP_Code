
# BI-EDE | Stage 01 | Scientific Cell 29
# Target internal and cross-domain local-feature audit

import cv2
import io
import gc
import json
import time
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from functools import lru_cache
from datetime import datetime, timezone

START = time.perf_counter()

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Research"
D = ROOT / "manifests/duplicate_audit"

C28 = (
    WORK / "BI-EDE_Target_Audit"
    / "20261129T184648_510539Z"
)

C21 = (
    D / "direct_descriptor_calibration"
    / "20261129T160049_814211Z"
)

SOURCE = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-dataset-raw/Public dataset"
)

TARGET = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-target-dataset-raw/primary dataset"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = WORK / "BI-EDE_Target_Local_Audit" / RUN

cv2.setNumThreads(2)
cv2.setRNGSeed(42)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Verify existing research artifacts

report28 = json.loads(
    (C28 / "target_audit_report.json").read_text()
)

for name, meta in report28["artifacts"].items():
    assert sha(C28 / name) == meta["sha256"]

BANK = C21 / "direct_descriptor_bank.npz"

assert sha(BANK) == (
    "e4d42f0bde89056a8cf7f7e8bd0b07471d279a88349f36e6564a237038d73911"
)

source = pd.read_csv(
    C28 / "source_hash_reference.csv"
).set_index("file_id", verify_integrity=True)

target = pd.read_csv(
    C28 / "target_valid_images.csv"
).set_index("file_id", verify_integrity=True)

hash_internal = pd.read_csv(
    C28 / "target_internal_hash_candidates.csv"
)

hash_cross = pd.read_csv(
    C28 / "cross_domain_hash_candidates.csv"
)

assert len(source) == 3281
assert len(target) == 1570
assert len(hash_internal) == 3
assert len(hash_cross) == 0

print("Previous artifact integrity: PASS")

# 2. Image loading and feature extraction

sift_geo = cv2.SIFT_create(
    nfeatures=700,
    contrastThreshold=0.02
)

sift_query = cv2.SIFT_create(
    nfeatures=350,
    contrastThreshold=0.02
)

def root_sift(desc):

    desc = np.asarray(
        desc, dtype=np.float32
    )

    return np.ascontiguousarray(
        np.sqrt(
            desc / (
                desc.sum(axis=1, keepdims=True)
                + 1e-12
            )
        )
    )

def read_rgb(fid, side):

    is_source = fid.startswith("SRC_")

    record = (
        source.loc[fid]
        if is_source
        else target.loc[fid]
    )

    base = SOURCE if is_source else TARGET

    raw = (
        base / record["relative_path"]
    ).read_bytes()

    assert hashlib.sha256(raw).hexdigest() == (
        record["sha256"]
    ), fid

    with Image.open(io.BytesIO(raw)) as im:

        # Consistent with Cell 28:
        # use the first frame of MPO/JPEG.

        im.seek(0)

        rgb = np.asarray(
            ImageOps.exif_transpose(im)
            .convert("RGB")
        )

    h, w = rgb.shape[:2]
    scale = side / max(h, w)

    return cv2.resize(
        rgb,
        (
            max(1, round(w * scale)),
            max(1, round(h * scale))
        ),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_CUBIC
        )
    )

def features(rgb, extractor, limit):

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    kp, desc = extractor.detectAndCompute(
        gray, None
    )

    if desc is None:
        return (
            np.empty((0, 2), np.float32),
            np.empty((0, 128), np.float32)
        )

    order = np.argsort(
        [-k.response for k in kp],
        kind="stable"
    )[:limit]

    pts = np.asarray(
        [kp[i].pt for i in order],
        dtype=np.float32
    )

    return pts, root_sift(desc[order])

# 3. Reuse the existing source descriptor bank

with np.load(BANK, allow_pickle=False) as z:

    source_ids = z["file_ids"].astype(str)

    source_offsets = (
        z["descriptor_offsets"].astype(np.int64)
    )

    source_desc = root_sift(
        z["raw_sift_descriptors"]
    )

assert len(source_ids) == 3281
assert set(source_ids) == set(source.index)

assert len(source_offsets) == len(source_ids) + 1
assert source_offsets[0] == 0
assert source_offsets[-1] == len(source_desc)

source_owner = np.repeat(
    np.arange(len(source_ids)),
    np.diff(source_offsets)
)

print("Reused source descriptors:", len(source_desc))

# 4. Extract target features solely for duplicate audit

target_ids = target.index.to_numpy(dtype=str)

target_geo = {}
target_queries = {}
target_reference = []
target_owner = []

missing = []

for i, fid in enumerate(target_ids):

    rgb = read_rgb(fid, 768)

    pts, desc = features(
        rgb, sift_geo, 700
    )

    target_geo[fid] = (
        pts, desc, rgb.shape[:2]
    )

    target_reference.append(desc[:350])

    target_owner.extend(
        [i] * min(350, len(desc))
    )

    small = read_rgb(fid, 512)

    _, q1 = features(
        small, sift_query, 350
    )

    _, q2 = features(
        np.ascontiguousarray(
            np.fliplr(small)
        ),
        sift_query,
        350
    )

    target_queries[fid] = (q1, q2)

    if len(q1) == 0 and len(q2) == 0:
        missing.append(fid)

    if (i + 1) % 250 == 0:
        print(
            f"Target features: {i+1}/1570"
        )

target_desc = np.ascontiguousarray(
    np.vstack(target_reference)
)

target_owner = np.asarray(
    target_owner, dtype=np.int32
)

del target_reference
gc.collect()

assert len(target_desc) > 0

print("Target reference descriptors:", len(target_desc))
print("Target queries without descriptors:", len(missing))

# 5. Direct descriptor voting

def retrieve(index, query, owners, ids, exclude, k):

    if len(query) == 0:
        return {}

    idx, distances = index.knnSearch(
        query,
        k,
        params={"checks": 96}
    )

    valid = idx >= 0

    safe_idx = np.maximum(idx, 0)
    image_owner = owners[safe_idx]

    if exclude is not None:
        valid &= image_owner != exclude

    if not valid.any():
        return {}

    query_number = np.broadcast_to(
        np.arange(len(query))[:, None],
        idx.shape
    )

    # One nearest vote per query descriptor
    # per reference image.

    keys = (
        query_number[valid] * len(ids)
        + image_owner[valid]
    )

    weights = (
        1.0 / (1.0 + distances[valid])
    )

    order = np.argsort(keys, kind="stable")

    keys = keys[order]
    weights = weights[order]

    starts = np.flatnonzero(
        np.r_[True, keys[1:] != keys[:-1]]
    )

    best_weights = np.maximum.reduceat(
        weights, starts
    )

    owner_ids = keys[starts] % len(ids)

    scores = np.bincount(
        owner_ids,
        weights=best_weights,
        minlength=len(ids)
    ) / len(query)

    order = sorted(
        np.flatnonzero(scores > 0),
        key=lambda j: (-scores[j], str(ids[j]))
    )[:3]

    return {
        str(ids[j]): float(scores[j])
        for j in order
    }

def run_search(bank, owners, ids, domain, k):

    cv2.setRNGSeed(42)

    index = cv2.flann_Index(
        bank,
        dict(algorithm=1, trees=4)
    )

    records = []
    no_candidates = []

    positions = {
        str(fid): i
        for i, fid in enumerate(ids)
    }

    for i, fid in enumerate(target_ids):

        combined = {}

        exclude = (
            positions[fid]
            if domain == "target_internal"
            else None
        )

        for query in target_queries[fid]:

            hits = retrieve(
                index, query,
                owners, ids,
                exclude, k
            )

            for candidate, score in hits.items():

                combined[candidate] = max(
                    combined.get(candidate, 0),
                    score
                )

        ranked = sorted(
            combined,
            key=lambda x: (-combined[x], x)
        )[:3]

        if not ranked:
            no_candidates.append(fid)

        for rank, candidate in enumerate(
            ranked, start=1
        ):

            records.append({
                "domain": domain,
                "query_id": fid,
                "reference_id": candidate,
                "retrieval_rank": rank,
                "vote_score": combined[candidate]
            })

        if (i + 1) % 250 == 0:
            print(
                f"{domain}: {i+1}/1570"
            )

    del index
    gc.collect()

    return records, no_candidates

# 6. Cross-domain search

print("\nCROSS-DOMAIN LOCAL RETRIEVAL")

cross_ranked, cross_missing = run_search(
    source_desc,
    source_owner,
    source_ids,
    "cross_domain",
    8
)

del source_desc, source_owner
gc.collect()

# 7. Target internal search

print("\nTARGET INTERNAL LOCAL RETRIEVAL")

internal_ranked, internal_missing = run_search(
    target_desc,
    target_owner,
    target_ids,
    "target_internal",
    24
)

del target_desc, target_owner
del target_queries
gc.collect()

ranked = pd.DataFrame(
    cross_ranked + internal_ranked
)

# 8. Build geometric verification queue
# Rank 1 is always selected, without score floor.
# Rank 2-3 are retained as untested reserve candidates.

def pair_key(a, b):

    if a.startswith("SRC_"):
        return a, b

    if b.startswith("SRC_"):
        return b, a

    return tuple(sorted((a, b)))

candidates = {}

for r in ranked.itertuples(index=False):

    a, b = pair_key(
        r.query_id, r.reference_id
    )

    item = candidates.setdefault(
        (a, b), {
            "domain": r.domain,
            "best_rank": r.retrieval_rank,
            "best_vote_score": r.vote_score,
            "forced_hash_candidate": False
        }
    )

    item["best_rank"] = min(
        item["best_rank"], r.retrieval_rank
    )

    item["best_vote_score"] = max(
        item["best_vote_score"],
        r.vote_score
    )

for frame, a_col, b_col, domain in [
    (
        hash_internal,
        "target_id_a", "target_id_b",
        "target_internal"
    ),
    (
        hash_cross,
        "source_id", "target_id",
        "cross_domain"
    )
]:

    for r in frame.itertuples(index=False):

        a, b = pair_key(
            getattr(r, a_col),
            getattr(r, b_col)
        )

        item = candidates.setdefault(
            (a, b), {
                "domain": domain,
                "best_rank": 999,
                "best_vote_score": 0.0,
                "forced_hash_candidate": False
            }
        )

        item["forced_hash_candidate"] = True

scope = pd.DataFrame([

    {
        "candidate_id": f"LEAK_{i:06d}",
        "file_id_a": a,
        "file_id_b": b,
        **meta
    }

    for i, ((a, b), meta) in enumerate(
        sorted(candidates.items()), start=1
    )
])

scope["geometry_selected"] = (

    scope["best_rank"].eq(1)
    | scope["forced_hash_candidate"]
)

selected = scope.loc[
    scope["geometry_selected"]
].copy()

print("\nGEOMETRIC AUDIT SCOPE")

print(
    selected["domain"]
    .value_counts().to_string()
)

print("Selected unique pairs:", len(selected))

# 9. Higher-resolution geometric verification

matcher = cv2.BFMatcher(
    cv2.NORM_L2
)

@lru_cache(maxsize=64)
def geo(fid, flip=False):

    if fid.startswith("TGT_") and not flip:
        return target_geo[fid]

    rgb = read_rgb(fid, 768)

    if flip:
        rgb = np.ascontiguousarray(
            np.fliplr(rgb)
        )

    pts, desc = features(
        rgb, sift_geo, 700
    )

    return pts, desc, rgb.shape[:2]

def ratio_matches(a, b):

    if min(len(a), len(b)) < 2:
        return {}

    result = {}

    for pair in matcher.knnMatch(a, b, k=2):

        if len(pair) == 2:

            m, n = pair

            if m.distance < 0.75 * n.distance:
                result[m.queryIdx] = m.trainIdx

    return result

def coverage(points, shape):

    if len(points) < 3:
        return 0.0

    return float(
        cv2.contourArea(
            cv2.convexHull(
                points.astype(np.float32)
            )
        ) / (shape[0] * shape[1])
    )

def geometric_match(a, b, flip):

    pa, da, sa = geo(a)
    pb, db, sb = geo(b, flip)

    forward = ratio_matches(da, db)
    reverse = ratio_matches(db, da)

    mutual = [
        (x, y)
        for x, y in forward.items()
        if reverse.get(y) == x
    ]

    result = {
        "orientation": (
            "horizontal_flip"
            if flip else "original"
        ),
        "mutual_matches": len(mutual),
        "ransac_inliers": 0,
        "inlier_ratio": 0.0,
        "coverage_a": 0.0,
        "coverage_b": 0.0,
        "affine_condition": np.nan,
        "affine_determinant": np.nan,
        "stable_affine": False
    }

    if len(mutual) < 3:
        return result, None

    x = np.asarray(
        [pa[i] for i, j in mutual],
        dtype=np.float32
    )

    y = np.asarray(
        [pb[j] for i, j in mutual],
        dtype=np.float32
    )

    cv2.setRNGSeed(42)

    mat, mask = cv2.estimateAffine2D(
        x, y,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.1,
        maxIters=2000,
        confidence=0.99
    )

    if mat is None or mask is None:
        return result, None

    if not np.isfinite(mat).all():
        return result, None

    mask = mask.ravel().astype(bool)
    n = int(mask.sum())

    linear = mat[:, :2]

    condition = float(
        np.linalg.cond(linear)
    )

    determinant = float(
        np.linalg.det(linear)
    )

    stable = bool(
        np.isfinite(condition)
        and condition <= 15
        and abs(determinant) > 1e-8
    )

    result.update({
        "ransac_inliers": n,
        "inlier_ratio": n / len(mutual),
        "coverage_a": coverage(x[mask], sa),
        "coverage_b": coverage(y[mask], sb),
        "affine_condition": condition,
        "affine_determinant": determinant,
        "stable_affine": stable
    })

    return result, mat

# 10. Foreground-restricted cross-domain evidence

def foreground_evidence(a, b, mat, flip):

    source_rgb = read_rgb(a, 768)
    target_rgb = read_rgb(b, 768)

    if flip:
        target_rgb = np.ascontiguousarray(
            np.fliplr(target_rgb)
        )

    h, w = source_rgb.shape[:2]

    aligned = cv2.warpAffine(
        target_rgb, mat, (w, h),
        flags=(
            cv2.INTER_LINEAR
            | cv2.WARP_INVERSE_MAP
        )
    )

    support = cv2.warpAffine(
        np.ones(
            target_rgb.shape[:2],
            dtype=np.uint8
        ),
        mat, (w, h),
        flags=(
            cv2.INTER_NEAREST
            | cv2.WARP_INVERSE_MAP
        )
    ).astype(bool)

    foreground = (
        source_rgb.min(axis=2) < 235
    )

    shared = foreground & support

    coverage = (
        int(shared.sum())
        / max(int(foreground.sum()), 1)
    )

    corr = np.nan

    if shared.sum() >= 100:

        x = cv2.cvtColor(
            source_rgb, cv2.COLOR_RGB2GRAY
        )[shared].astype(float)

        y = cv2.cvtColor(
            aligned, cv2.COLOR_RGB2GRAY
        )[shared].astype(float)

        if x.std() > 0 and y.std() > 0:
            corr = float(
                np.corrcoef(x, y)[0, 1]
            )

    return coverage, corr

# 11. Evaluate candidates

results = []

for i, r in enumerate(
    selected.itertuples(index=False),
    start=1
):

    options = [

        geometric_match(
            r.file_id_a, r.file_id_b, flip
        )

        for flip in [False, True]
    ]

    best, mat = max(
        options,
        key=lambda item: (
            item[0]["stable_affine"],
            item[0]["ransac_inliers"],
            item[0]["inlier_ratio"]
        )
    )

    n = best["ransac_inliers"]
    ratio = best["inlier_ratio"]

    spatial = min(
        best["coverage_a"],
        best["coverage_b"]
    )

    strong = (

        best["stable_affine"]
        and n >= 6
        and ratio >= 0.30
        and spatial >= 0.003
    )

    weak = (

        best["stable_affine"]
        and (
            n >= 10
            or (
                n >= 4
                and ratio >= 0.50
                and spatial >= 0.001
            )
        )
    )

    review = bool(
        strong
        or weak
        or n >= 6
        or r.forced_hash_candidate
    )

    fg_coverage = np.nan
    fg_corr = np.nan

    if (
        r.domain == "cross_domain"
        and review
        and best["stable_affine"]
    ):

        fg_coverage, fg_corr = (
            foreground_evidence(
                r.file_id_a,
                r.file_id_b,
                mat,
                best["orientation"]
                == "horizontal_flip"
            )
        )

    results.append({

        "candidate_id": r.candidate_id,

        **best,

        "source_foreground_mapped_coverage":
            fg_coverage,

        "source_foreground_gray_correlation":
            fg_corr,

        "review_required": review,

        "final_relationship": "pending"
    })

    if i % 250 == 0 or i == len(selected):

        print(
            f"Geometry: {i}/{len(selected)}"
        )

geometry = pd.DataFrame(results)

audit = scope.merge(
    geometry,
    on="candidate_id",
    how="left",
    validate="one_to_one"
)

review_queue = audit.loc[
    audit["review_required"].eq(True)
].copy()

reserve = audit.loc[
    ~audit["geometry_selected"]
].copy()

# 12. Save separate private audit artifacts

OUT.mkdir(parents=True, exist_ok=False)

tables = {

    "local_retrieval_ranked.csv": ranked,

    "complete_local_candidate_scope.csv": audit,

    "geometry_results.csv": geometry,

    "targeted_leakage_review_queue.csv":
        review_queue,

    "untested_local_reserve.csv": reserve,

    "retrieval_missing_candidates.csv":
        pd.DataFrame(
            [
                {"domain": "cross_domain", "file_id": x}
                for x in cross_missing
            ] + [
                {"domain": "target_internal", "file_id": x}
                for x in internal_missing
            ],
            columns=["domain", "file_id"]
        )
}

artifacts = {}

for name, frame in tables.items():

    path = OUT / name

    frame.to_csv(path, index=False)

    assert len(pd.read_csv(path)) == len(frame)

    artifacts[name] = {
        "rows": len(frame),
        "sha256": sha(path)
    }

assert len(geometry) == len(selected)

report = {

    "cell": "29",
    "stage": "01",
    "run_id": RUN,

    "source_reference_images": len(source),
    "target_images": len(target),

    "target_queries_without_descriptors": len(missing),

    "cross_domain_queries_without_candidates":
        len(cross_missing),

    "target_internal_queries_without_candidates":
        len(internal_missing),

    "cross_domain_geometry_pairs": int(
        selected["domain"].eq("cross_domain").sum()
    ),

    "target_internal_geometry_pairs": int(
        selected["domain"].eq("target_internal").sum()
    ),

    "cross_domain_review_candidates": int(
        review_queue["domain"].eq("cross_domain").sum()
    ),

    "target_internal_review_candidates": int(
        review_queue["domain"].eq("target_internal").sum()
    ),

    "total_review_candidates": len(review_queue),

    "untested_ranked_reserve_pairs": len(reserve),

    "target_descriptive_eda_performed": False,
    "target_tuning_performed": False,

    "first_frame_mpo_policy": True,
    "manual_adjudication_completed": False,
    "exhaustive_overlap_detection": False,
    "final_leakage_gate_passed": False,

    "final_exclusions": 0,

    "runtime_minutes": round(
        (time.perf_counter() - START) / 60, 3
    ),

    "artifacts": artifacts
}

(OUT / "local_leakage_audit_report.json").write_text(
    json.dumps(report, indent=4)
)

print("\n" + "=" * 65)
print("LOCAL-FEATURE LEAKAGE AUDIT SUMMARY")
print("=" * 65)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUT)
print("Saved artifact verification: PASS")
print("STATUS: CELL 29 COMPLETE")
print("QUALITY GATE: Candidate adjudication pending")
