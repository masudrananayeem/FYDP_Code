
# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | S1.09 | Scientific Cell 21
# Direct RootSIFT Descriptor Retrieval
# FLANN Approximate Nearest Neighbors + Image Voting
# ============================================================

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

CELL18_DIR = (
    HASH_DIR
    / "foreground_similarity_calibration"
    / "20261129T150053_611932Z"
)

CELL20_DIR = (
    HASH_DIR
    / "local_feature_retrieval_calibration"
    / "20261129T153345_611456Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"

SEED = 42
SENSITIVITY_SEED = 2026

MAX_SIDE = 768
SYNTHETIC_MAX_SIDE = 512
MAX_FEATURES = 350

FLANN_TREES = 4
FLANN_CHECKS = 96
NEIGHBORS_PER_DESCRIPTOR = 8

TOP_K_VALUES = [1, 5, 10, 20, 50, 100]

MINIMUM_RECALL = 0.95
TIE_TOLERANCE = 1e-7

cv2.setNumThreads(2)
cv2.setRNGSeed(SEED)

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

print("=" * 70)
print("BI-EDE | DIRECT LOCAL DESCRIPTOR RETRIEVAL")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous artifacts
# ------------------------------------------------------------

report18 = read_json(
    CELL18_DIR / "foreground_calibration_report.json"
)

report20 = read_json(
    CELL20_DIR / "local_feature_calibration_report.json"
)

assert report18["cell"] == "18"
assert report20["cell"] == "20"

assert report20["sensitivity_gate_passed"] is False

expected_hashes = {
    INVENTORY_PATH:
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce"
}

for folder, report in [
    (CELL18_DIR, report18),
    (CELL20_DIR, report20)
]:

    for name, digest in report["artifacts"].items():

        expected_hashes[folder / name] = digest

for path, digest in expected_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == digest, (
        f"Checksum mismatch: {path}"
    )

assert sha256_file(
    CELL20_DIR / "local_feature_bank.npz"
) == (
    "7aeb676a2f2836bb3056037f0a572a8c067714b25735440691654117221da898"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load source records
# ------------------------------------------------------------

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

SOURCE_DIR = Path(
    inventory_report["source_path"]
)

assert SOURCE_DIR.is_dir()

inventory = pd.read_csv(INVENTORY_PATH)

representatives = pd.read_csv(
    CELL18_DIR / "pixel_representatives.csv"
)

previous_samples = pd.read_csv(
    CELL18_DIR / "calibration_sample_manifest.csv"
)

assert len(inventory) == 3415
assert len(representatives) == 3281
assert len(previous_samples) == 120

assert representatives["file_id"].is_unique
assert previous_samples["file_id"].is_unique

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

file_ids = representatives[
    "file_id"
].tolist()

bank_index = {
    file_id: i
    for i, file_id in enumerate(file_ids)
}

# ------------------------------------------------------------
# 4. New sensitivity sample selection
# ------------------------------------------------------------

calibration = previous_samples.loc[
    previous_samples["calibration_split"].eq(
        "calibration"
    )
].copy()

assert len(calibration) == 60

eligible = representatives.loc[
    representatives["group_size"].eq(1)
    & ~representatives["contains_unresolved_pair_member"]
    & ~representatives["file_id"].isin(
        previous_samples["file_id"]
    )
].copy()

rng = np.random.default_rng(
    SENSITIVITY_SEED
)

new_samples = []

for label, group in eligible.groupby(
    "original_label"
):

    ids = sorted(
        group["file_id"].tolist()
    )

    assert len(ids) >= 20

    selected = rng.choice(
        ids,
        size=20,
        replace=False
    )

    for file_id in selected:

        new_samples.append({
            "file_id": str(file_id),
            "original_label": label,
            "calibration_split": "sensitivity"
        })

sensitivity = pd.DataFrame(new_samples)

assert len(sensitivity) == 60

assert set(
    sensitivity["file_id"]
).isdisjoint(
    previous_samples["file_id"]
)

samples = pd.concat(
    [calibration, sensitivity],
    ignore_index=True
)

assert len(samples) == 120
assert samples["file_id"].is_unique

print("\nCALIBRATION SAMPLE DISTRIBUTION")

print(
    samples.groupby([
        "calibration_split",
        "original_label"
    ]).size().to_string()
)

print("\nFresh sensitivity sample verification: PASS")

# ------------------------------------------------------------
# 5. Verified source image loader
# ------------------------------------------------------------

def load_source(file_id, max_side):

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

        image.thumbnail(
            (max_side, max_side),
            Image.Resampling.LANCZOS
        )

        return image

# ------------------------------------------------------------
# 6. Local descriptor extraction
# ------------------------------------------------------------

sift = cv2.SIFT_create(
    nfeatures=MAX_FEATURES,
    contrastThreshold=0.02
)

def extract_sift(image):

    image = image.copy()

    image.thumbnail(
        (MAX_SIDE, MAX_SIDE),
        Image.Resampling.LANCZOS
    )

    gray = np.asarray(
        image.convert("L")
    )

    keypoints, descriptors = (
        sift.detectAndCompute(gray, None)
    )

    if descriptors is None:

        return np.empty(
            (0, 128),
            dtype=np.float32
        )

    if len(descriptors) > MAX_FEATURES:

        order = np.argsort(
            [-kp.response for kp in keypoints],
            kind="stable"
        )[:MAX_FEATURES]

        descriptors = descriptors[order]

    return np.ascontiguousarray(
        descriptors,
        dtype=np.float32
    )

def rootsift(descriptors):

    result = descriptors.astype(
        np.float32,
        copy=True
    )

    result /= (
        result.sum(
            axis=1,
            keepdims=True
        ) + 1e-12
    )

    np.sqrt(
        result,
        out=result
    )

    return np.ascontiguousarray(
        result
    )

# ------------------------------------------------------------
# 7. Build descriptor bank
# ------------------------------------------------------------

raw_chunks = []
feature_records = []
offsets = [0]

for i, row in enumerate(
    representatives.itertuples(index=False),
    start=1
):

    image = load_source(
        row.file_id,
        MAX_SIDE
    )

    descriptors = extract_sift(image)

    # OpenCV's standard SIFT descriptors are quantized.
    # Verify lossless uint8 conversion before storage.

    assert np.isfinite(descriptors).all()

    assert (
        (descriptors >= 0)
        & (descriptors <= 255)
    ).all()

    raw = descriptors.astype(np.uint8)

    assert np.array_equal(
        raw.astype(np.float32),
        descriptors
    ), "SIFT storage conversion is not lossless."

    raw_chunks.append(raw)

    offsets.append(
        offsets[-1] + len(raw)
    )

    feature_records.append({
        "file_id": row.file_id,
        "original_label": row.original_label,
        "descriptor_count": len(raw),
        "descriptor_start": offsets[-2],
        "descriptor_end": offsets[-1]
    })

    if i % 250 == 0:

        print(
            f"Direct descriptors extracted: "
            f"{i}/{len(representatives)}"
        )

raw_bank = np.concatenate(
    raw_chunks,
    axis=0
)

del raw_chunks

offsets = np.asarray(
    offsets,
    dtype=np.int64
)

feature_manifest = pd.DataFrame(
    feature_records
)

assert raw_bank.shape[1] == 128
assert offsets[-1] == len(raw_bank)
assert len(offsets) == 3282

counts = np.diff(offsets)

owners = np.repeat(
    np.arange(
        len(file_ids),
        dtype=np.int32
    ),
    counts
)

assert len(owners) == len(raw_bank)

print("\nDirect descriptor extraction: PASS")
print("Descriptor bank shape:", raw_bank.shape)

print(
    "Images without descriptors:",
    int(np.sum(counts == 0))
)

# ------------------------------------------------------------
# 8. Construct FLANN retrieval index
# ------------------------------------------------------------

root_bank = rootsift(raw_bank)

assert root_bank.dtype == np.float32

assert root_bank.flags["C_CONTIGUOUS"]

flann = cv2.flann_Index(
    root_bank,
    dict(
        algorithm=1,
        trees=FLANN_TREES
    )
)

print("\nFLANN index construction: PASS")
print("Indexed descriptors:", len(root_bank))

# ------------------------------------------------------------
# 9. Descriptor-level image voting
# ------------------------------------------------------------

def direct_query_scores(image):

    descriptors = extract_sift(image)

    number_of_queries = len(descriptors)

    if number_of_queries == 0:

        return np.zeros(
            len(file_ids),
            dtype=np.float64
        ), 0

    query = rootsift(descriptors)

    indices, distances = flann.knnSearch(
        query,
        NEIGHBORS_PER_DESCRIPTOR,
        params={
            "checks": FLANN_CHECKS
        }
    )

    query_ids = np.repeat(
        np.arange(number_of_queries),
        indices.shape[1]
    )

    descriptor_ids = indices.ravel()
    distances = distances.ravel()

    valid = (
        (descriptor_ids >= 0)
        & (descriptor_ids < len(owners))
        & np.isfinite(distances)
        & (distances >= 0)
    )

    descriptor_ids = descriptor_ids[valid]
    query_ids = query_ids[valid]
    distances = distances[valid]

    image_owners = owners[
        descriptor_ids
    ]

    # One vote per query descriptor per reference image.
    # If several matches occur in the same reference,
    # retain only its nearest match.

    keys = (
        query_ids.astype(np.int64)
        * len(file_ids)
        + image_owners
    )

    order = np.lexsort(
        (distances, keys)
    )

    sorted_keys = keys[order]

    _, first = np.unique(
        sorted_keys,
        return_index=True
    )

    chosen = order[first]

    weights = 1.0 / (
        1.0 + distances[chosen]
    )

    scores = np.bincount(
        image_owners[chosen],
        weights=weights,
        minlength=len(file_ids)
    ).astype(np.float64)

    scores /= number_of_queries

    return scores, number_of_queries

def query_with_flip(image):

    scores_a, count_a = (
        direct_query_scores(image)
    )

    scores_b, count_b = (
        direct_query_scores(
            ImageOps.mirror(image)
        )
    )

    return (
        np.maximum(scores_a, scores_b),
        count_a,
        count_b
    )

# ------------------------------------------------------------
# 10. Synthetic transformations
# ------------------------------------------------------------

def foreground_crop(image):

    image = image.copy().convert("RGB")

    image.thumbnail(
        (
            SYNTHETIC_MAX_SIDE,
            SYNTHETIC_MAX_SIDE
        ),
        Image.Resampling.LANCZOS
    )

    array = np.asarray(image)

    mask = (
        array.min(axis=2) < 235
    ).astype(np.uint8)

    count, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    if count <= 1:
        return image

    largest = 1 + int(
        np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )
    )

    x, y, w, h, _ = stats[largest]

    if w < 8 or h < 8:
        return image

    return image.crop((
        int(x),
        int(y),
        int(x + w),
        int(y + h)
    ))

def center_crop(image, fraction=0.80):

    w, h = image.size

    nw = max(1, round(w * fraction))
    nh = max(1, round(h * fraction))

    x = (w - nw) // 2
    y = (h - nh) // 2

    return image.crop((
        x, y,
        x + nw,
        y + nh
    ))

def synthetic_views(image):

    w, h = image.size

    foreground = foreground_crop(image)

    fw, fh = foreground.size

    cw = max(1, round(fw * 0.80))
    ch = max(1, round(fh * 0.80))

    return {

        "center_crop_80":
            center_crop(foreground),

        "offcenter_crop_80":
            foreground.crop((
                0, 0, cw, ch
            )),

        "rotation_17":
            image.rotate(
                17,
                resample=Image.Resampling.BICUBIC,
                expand=True,
                fillcolor=(255, 255, 255)
            ),

        "asymmetric_white_padding":
            ImageOps.expand(
                image,
                border=(
                    max(1, round(w * 0.15)),
                    max(1, round(h * 0.10)),
                    max(1, round(w * 0.25)),
                    max(1, round(h * 0.20))
                ),
                fill="white"
            ),

        "horizontal_flip":
            ImageOps.mirror(image)
    }

# ------------------------------------------------------------
# 11. Retrieval calibration
# ------------------------------------------------------------

results = []

for i, row in enumerate(
    samples.itertuples(index=False),
    start=1
):

    image = load_source(
        row.file_id,
        SYNTHETIC_MAX_SIDE
    )

    true_index = bank_index[
        row.file_id
    ]

    for transformation, variant in (
        synthetic_views(image).items()
    ):

        scores, count_a, count_b = (
            query_with_flip(variant)
        )

        true_score = float(
            scores[true_index]
        )

        best_rank = 1 + int(
            np.sum(
                scores > true_score + TIE_TOLERANCE
            )
        )

        worst_rank = int(
            np.sum(
                scores >= true_score - TIE_TOLERANCE
            )
        )

        assert 1 <= best_rank <= worst_rank
        assert worst_rank <= len(file_ids)

        results.append({
            "file_id": row.file_id,
            "original_label": row.original_label,
            "calibration_split":
                row.calibration_split,
            "transformation": transformation,
            "true_match_vote_score": true_score,
            "best_tied_rank": best_rank,
            "worst_tied_rank": worst_rank,
            "query_original_features": count_a,
            "query_flipped_features": count_b
        })

    if i % 10 == 0:

        print(
            f"Synthetic retrieval images: {i}/120"
        )

results = pd.DataFrame(results)

assert len(results) == 600

# ------------------------------------------------------------
# 12. Retrieval performance summary
# ------------------------------------------------------------

summary_records = []

for (split, transform), group in (
    results.groupby([
        "calibration_split",
        "transformation"
    ])
):

    assert len(group) == 60

    record = {
        "split": split,
        "transformation": transform,
        "n": len(group),

        "median_vote_score": round(
            float(
                group["true_match_vote_score"].median()
            ),
            4
        ),

        "median_rank": float(
            group["worst_tied_rank"].median()
        ),

        "maximum_rank": int(
            group["worst_tied_rank"].max()
        )
    }

    for k in TOP_K_VALUES:

        record[f"recall_at_{k}"] = round(
            float(
                group["worst_tied_rank"].le(k).mean()
            ),
            4
        )

    summary_records.append(record)

summary = pd.DataFrame(summary_records)

print("\n" + "=" * 70)
print("DIRECT DESCRIPTOR RETRIEVAL RESULTS")
print("=" * 70)

print(summary.to_string(index=False))

# ------------------------------------------------------------
# 13. Calibration-only rule selection
# ------------------------------------------------------------

cal_summary = summary.loc[
    summary["split"].eq("calibration")
]

sens_summary = summary.loc[
    summary["split"].eq("sensitivity")
]

selected_k = None

for k in TOP_K_VALUES:

    if cal_summary[
        f"recall_at_{k}"
    ].ge(MINIMUM_RECALL).all():

        selected_k = k
        break

sensitivity_gate_passed = False

if selected_k is not None:

    sensitivity_gate_passed = bool(
        sens_summary[
            f"recall_at_{selected_k}"
        ].ge(MINIMUM_RECALL).all()
    )

print("\nRETRIEVAL RULE SELECTION")

print(
    "Required recall:",
    MINIMUM_RECALL
)

print(
    "Calibration-selected Top-K:",
    selected_k
)

print(
    "Fresh sensitivity gate passed:",
    sensitivity_gate_passed
)

# ------------------------------------------------------------
# 14. Save research artifacts
# ------------------------------------------------------------

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR
    / "direct_descriptor_calibration"
    / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

tables = {

    "direct_feature_manifest.csv":
        feature_manifest,

    "calibration_sample_manifest.csv":
        samples,

    "direct_retrieval_results.csv":
        results,

    "direct_retrieval_summary.csv":
        summary
}

for name, table in tables.items():

    table.to_csv(
        OUTPUT_DIR / name,
        index=False,
        encoding="utf-8-sig"
    )

    assert len(
        pd.read_csv(OUTPUT_DIR / name)
    ) == len(table)

# Save quantized raw descriptors.
# RootSIFT and the FLANN index can be reconstructed
# without decoding all source images again.

BANK_PATH = (
    OUTPUT_DIR / "direct_descriptor_bank.npz"
)

np.savez_compressed(
    BANK_PATH,
    raw_sift_descriptors=raw_bank,
    descriptor_offsets=offsets,
    file_ids=np.asarray(file_ids, dtype=str)
)

with np.load(
    BANK_PATH,
    allow_pickle=False
) as saved:

    assert np.array_equal(
        saved["raw_sift_descriptors"],
        raw_bank
    )

    assert np.array_equal(
        saved["descriptor_offsets"],
        offsets
    )

    assert saved["file_ids"].tolist() == file_ids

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
# 15. Final scientific report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "21",
    "run_id": RUN_ID,

    "domain": "source_only",

    "method":
        "direct_RootSIFT_FLANN_image_voting",

    "opencv_version": cv2.__version__,
    "numpy_version": np.__version__,

    "seed": SEED,

    "sensitivity_seed": SENSITIVITY_SEED,

    "max_image_side": MAX_SIDE,

    "synthetic_max_side":
        SYNTHETIC_MAX_SIDE,

    "max_features_per_image":
        MAX_FEATURES,

    "sift_contrast_threshold": 0.02,

    "flann_algorithm": "KDTree",

    "flann_trees": FLANN_TREES,
    "flann_checks": FLANN_CHECKS,

    "neighbors_per_descriptor":
        NEIGHBORS_PER_DESCRIPTOR,

    "vote_rule":
        "one_vote_per_query_descriptor_per_reference_image",

    "vote_weight":
        "inverse_one_plus_squared_L2_distance",

    "query_flip_search": True,

    "reference_images": len(file_ids),

    "total_descriptors": len(raw_bank),

    "images_without_descriptors":
        int(np.sum(counts == 0)),

    "descriptor_storage":
        "verified_lossless_uint8_raw_SIFT",

    "calibration_images": 60,

    "sensitivity_images": 60,

    "fresh_sensitivity_image_ids": True,

    "synthetic_positive_pairs": len(results),

    "tested_top_k_values": TOP_K_VALUES,

    "minimum_recall_per_transformation":
        MINIMUM_RECALL,

    "calibration_selected_top_k":
        selected_k,

    "sensitivity_gate_passed":
        sensitivity_gate_passed,

    "rank_policy":
        "conservative_worst_tied_rank",

    "tie_tolerance": TIE_TOLERANCE,

    "supplementary_candidate_search_completed":
        False,

    "new_confirmed_duplicate_links": 0,

    "target_images_accessed": 0,
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "descriptor_bank_size_mib": round(
        BANK_PATH.stat().st_size / 1024**2,
        3
    ),

    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_candidate_search_and_geometry"
        if sensitivity_gate_passed
        else "retrieval_limitations_require_resolution"
}

REPORT_PATH = (
    OUTPUT_DIR
    / "direct_descriptor_calibration_report.json"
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
print("FINAL DIRECT DESCRIPTOR CALIBRATION REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: DIRECT DESCRIPTOR CALIBRATION COMPLETE")
print("QUALITY GATE:", report["quality_gate"])
