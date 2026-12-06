
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Scientific Cell 20
# Local Feature-Based Retrieval Calibration
# RootSIFT + Visual Bag-of-Words + TF-IDF
# ============================================================

import json
import hashlib
import time
import cv2
import numpy as np
import pandas as pd
import sklearn

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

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

CELL19_DIR = (
    HASH_DIR
    / "supplementary_foreground_retrieval"
    / "20261129T150454_495715Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"

SEED = 42
MAX_SIDE = 768
SYNTHETIC_MAX_SIDE = 512

MAX_FEATURES = 350
VOCABULARY_SIZE = 512

DESCRIPTORS_PER_TRAIN_IMAGE = 12
MAX_VOCABULARY_DESCRIPTORS = 30000

TOP_K_VALUES = [1, 5, 10, 20, 50, 100]

MINIMUM_CALIBRATION_RECALL = 0.95
TIE_TOLERANCE = 1e-7

cv2.setNumThreads(2)
cv2.setRNGSeed(SEED)

rng = np.random.default_rng(SEED)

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
print("BI-EDE | LOCAL FEATURE RETRIEVAL CALIBRATION")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous scientific artifacts
# ------------------------------------------------------------

report18 = read_json(
    CELL18_DIR / "foreground_calibration_report.json"
)

report19 = read_json(
    CELL19_DIR / "foreground_retrieval_report.json"
)

assert report18["cell"] == "18"
assert report19["cell"] == "19"

assert report18["domain"] == "source_only"
assert report19["domain"] == "source_only"

expected_hashes = {}

for name, digest in report18["artifacts"].items():

    path = CELL18_DIR / name

    expected_hashes[path] = digest

    assert sha256_file(path) == digest

for name, metadata in report19["artifacts"].items():

    path = CELL19_DIR / name

    expected_hashes[path] = metadata["sha256"]

    assert sha256_file(path) == metadata["sha256"]

    assert len(pd.read_csv(path)) == metadata["rows"]

expected_hashes[INVENTORY_PATH] = (
    "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce"
)

for path, digest in expected_hashes.items():

    assert path.is_file()
    assert sha256_file(path) == digest

assert sha256_file(
    CELL18_DIR / "calibration_sample_manifest.csv"
) == (
    "c39775634750bc0c3710c0cc77b3abe495e5121b72a40d3053eeb92207a25c28"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load verified source representatives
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

samples = pd.read_csv(
    CELL18_DIR / "calibration_sample_manifest.csv"
)

assert len(inventory) == 3415
assert len(representatives) == 3281
assert len(samples) == 120

assert representatives["file_id"].is_unique
assert samples["file_id"].is_unique

assert set(samples["file_id"]).issubset(
    representatives["file_id"]
)

assert len(
    samples[samples["calibration_split"].eq("calibration")]
) == 60

assert len(
    samples[samples["calibration_split"].eq("sensitivity")]
) == 60

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

evaluation_ids = set(
    samples["file_id"]
)

print("Source representative verification: PASS")
print("Pixel representatives:", len(representatives))
print("Calibration images: 60")
print("Sensitivity images: 60")

# ------------------------------------------------------------
# 4. Verified source loader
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
# 5. SIFT and RootSIFT feature extraction
# ------------------------------------------------------------

sift = cv2.SIFT_create(
    nfeatures=MAX_FEATURES,
    contrastThreshold=0.02
)

def extract_rootsift(image):

    image = image.copy()

    image.thumbnail(
        (MAX_SIDE, MAX_SIDE),
        Image.Resampling.LANCZOS
    )

    gray = np.asarray(
        image.convert("L")
    )

    keypoints, descriptors = sift.detectAndCompute(
        gray,
        None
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

    descriptors = descriptors.astype(
        np.float32
    )

    # RootSIFT: L1 normalization + square root.

    descriptors /= (
        descriptors.sum(
            axis=1,
            keepdims=True
        ) + 1e-12
    )

    descriptors = np.sqrt(
        descriptors
    )

    return np.ascontiguousarray(
        descriptors,
        dtype=np.float32
    )

# ------------------------------------------------------------
# 6. Extract source feature descriptors
# ------------------------------------------------------------

descriptor_bank = []
training_chunks = []
feature_records = []

for index, row in enumerate(
    representatives.itertuples(index=False),
    start=1
):

    image = load_source(
        row.file_id,
        MAX_SIDE
    )

    descriptors = extract_rootsift(
        image
    )

    descriptor_bank.append(
        descriptors
    )

    # Exclude all calibration and sensitivity image IDs
    # from vocabulary fitting.

    training_count = 0

    if (
        row.file_id not in evaluation_ids
        and len(descriptors) > 0
    ):

        training_count = min(
            DESCRIPTORS_PER_TRAIN_IMAGE,
            len(descriptors)
        )

        selected = rng.choice(
            len(descriptors),
            size=training_count,
            replace=False
        )

        training_chunks.append(
            descriptors[selected].copy()
        )

    feature_records.append({
        "file_id": row.file_id,
        "original_label": row.original_label,
        "local_feature_count": len(descriptors),
        "vocabulary_sample_count_before_global_cap":
            training_count,
        "excluded_from_vocabulary_fit":
            row.file_id in evaluation_ids
    })

    if index % 250 == 0:

        print(
            f"Local features extracted: "
            f"{index}/{len(representatives)}"
        )

feature_manifest = pd.DataFrame(
    feature_records
)

assert len(feature_manifest) == 3281
assert len(descriptor_bank) == 3281

empty_feature_count = int(
    feature_manifest[
        "local_feature_count"
    ].eq(0).sum()
)

print("\nLocal feature extraction: PASS")

print(
    "Total local descriptors:",
    int(feature_manifest["local_feature_count"].sum())
)

print(
    "Images with no local features:",
    empty_feature_count
)

# ------------------------------------------------------------
# 7. Train visual vocabulary
# ------------------------------------------------------------

training_descriptors = np.concatenate(
    training_chunks,
    axis=0
)

del training_chunks

if len(training_descriptors) > MAX_VOCABULARY_DESCRIPTORS:

    selected = rng.choice(
        len(training_descriptors),
        size=MAX_VOCABULARY_DESCRIPTORS,
        replace=False
    )

    training_descriptors = training_descriptors[
        selected
    ]

training_descriptors = np.ascontiguousarray(
    training_descriptors,
    dtype=np.float32
)

assert len(training_descriptors) >= VOCABULARY_SIZE

training_descriptor_count = len(
    training_descriptors
)

training_digest = hashlib.sha256(
    training_descriptors.tobytes()
).hexdigest()

print("\nVISUAL VOCABULARY TRAINING")

print(
    "Training descriptors:",
    training_descriptor_count
)

print(
    "Vocabulary size:",
    VOCABULARY_SIZE
)

with threadpool_limits(limits=2):

    vocabulary = MiniBatchKMeans(
        n_clusters=VOCABULARY_SIZE,
        random_state=SEED,
        batch_size=1024,
        max_iter=100,
        n_init=3,
        compute_labels=False
    )

    vocabulary.fit(
        training_descriptors
    )

centers = np.ascontiguousarray(
    vocabulary.cluster_centers_,
    dtype=np.float32
)

assert centers.shape == (
    VOCABULARY_SIZE,
    128
)

del training_descriptors

print("Visual vocabulary training: PASS")

# ------------------------------------------------------------
# 8. Quantize descriptors into visual words
# ------------------------------------------------------------

matcher = cv2.BFMatcher(
    cv2.NORM_L2,
    crossCheck=False
)

def word_histogram(descriptors):

    if len(descriptors) == 0:

        return np.zeros(
            VOCABULARY_SIZE,
            dtype=np.float32
        )

    matches = matcher.match(
        descriptors,
        centers
    )

    words = np.array(
        [m.trainIdx for m in matches],
        dtype=np.int32
    )

    assert len(words) == len(descriptors)

    histogram = np.bincount(
        words,
        minlength=VOCABULARY_SIZE
    ).astype(np.float32)

    return histogram

raw_histograms = []

for index, descriptors in enumerate(
    descriptor_bank,
    start=1
):

    raw_histograms.append(
        word_histogram(descriptors)
    )

    if index % 500 == 0:

        print(
            f"Visual words indexed: "
            f"{index}/{len(descriptor_bank)}"
        )

raw_histograms = np.stack(
    raw_histograms
)

del descriptor_bank

assert raw_histograms.shape == (
    3281,
    VOCABULARY_SIZE
)

# ------------------------------------------------------------
# 9. TF-IDF weighting
# ------------------------------------------------------------

document_frequency = (
    raw_histograms > 0
).sum(axis=0)

idf = (
    np.log(
        (len(raw_histograms) + 1)
        / (document_frequency + 1)
    ) + 1
).astype(np.float32)

def normalize_histogram(histogram):

    weighted = (
        np.sqrt(histogram) * idf
    )

    norm = np.linalg.norm(
        weighted,
        axis=-1,
        keepdims=True
    )

    return (
        weighted / np.maximum(norm, 1e-12)
    ).astype(np.float32)

retrieval_bank = normalize_histogram(
    raw_histograms
)

assert retrieval_bank.shape == (
    3281,
    VOCABULARY_SIZE
)

assert np.isfinite(
    retrieval_bank
).all()

print("\nVisual retrieval index: PASS")

print(
    "Retrieval bank shape:",
    retrieval_bank.shape
)

# ------------------------------------------------------------
# 10. Reproduce previous synthetic transformations
# ------------------------------------------------------------

def foreground_crop(image):

    image = image.copy().convert("RGB")

    image.thumbnail(
        (SYNTHETIC_MAX_SIDE, SYNTHETIC_MAX_SIDE),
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
        x, y, x + nw, y + nh
    ))

def synthetic_views(image):

    w, h = image.size

    foreground = foreground_crop(
        image
    )

    fw, fh = foreground.size

    crop_w = max(
        1, round(fw * 0.80)
    )

    crop_h = max(
        1, round(fh * 0.80)
    )

    offcenter = foreground.crop((
        0, 0, crop_w, crop_h
    ))

    rotated = image.rotate(
        17,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(255, 255, 255)
    )

    padded = ImageOps.expand(
        image,
        border=(
            max(1, round(w * 0.15)),
            max(1, round(h * 0.10)),
            max(1, round(w * 0.25)),
            max(1, round(h * 0.20))
        ),
        fill="white"
    )

    return {
        "center_crop_80":
            center_crop(foreground, 0.80),

        "offcenter_crop_80":
            offcenter,

        "rotation_17":
            rotated,

        "asymmetric_white_padding":
            padded,

        "horizontal_flip":
            ImageOps.mirror(image)
    }

# ------------------------------------------------------------
# 11. Local feature query retrieval
# ------------------------------------------------------------

def query_scores(image):

    scores = np.full(
        len(retrieval_bank),
        -np.inf,
        dtype=np.float32
    )

    feature_counts = []

    # Search original and horizontally flipped query.

    variants = [
        image,
        ImageOps.mirror(image)
    ]

    for variant in variants:

        descriptors = extract_rootsift(
            variant
        )

        feature_counts.append(
            len(descriptors)
        )

        if len(descriptors) == 0:
            continue

        histogram = word_histogram(
            descriptors
        )

        query_vector = normalize_histogram(
            histogram
        )

        with threadpool_limits(limits=2):

            current_scores = (
                retrieval_bank @ query_vector
            )

        scores = np.maximum(
            scores,
            current_scores
        )

    if not any(feature_counts):

        scores = np.zeros(
            len(retrieval_bank),
            dtype=np.float32
        )

    return scores, feature_counts

bank_index = {
    file_id: i
    for i, file_id in enumerate(
        feature_manifest["file_id"]
    )
}

# ------------------------------------------------------------
# 12. Synthetic positive retrieval calibration
# ------------------------------------------------------------

results = []

for index, row in enumerate(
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

        scores, feature_counts = (
            query_scores(variant)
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
        assert worst_rank <= len(retrieval_bank)

        results.append({
            "file_id": row.file_id,
            "original_label": row.original_label,
            "calibration_split":
                row.calibration_split,
            "transformation": transformation,
            "true_match_similarity": true_score,
            "best_tied_rank": best_rank,
            "worst_tied_rank": worst_rank,
            "query_original_features":
                feature_counts[0],
            "query_flipped_features":
                feature_counts[1],
            "query_without_features":
                not any(feature_counts)
        })

    if index % 10 == 0:

        print(
            f"Synthetic retrieval images: "
            f"{index}/120"
        )

results = pd.DataFrame(
    results
)

assert len(results) == 600

# ------------------------------------------------------------
# 13. Retrieval performance summary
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

        "median_true_similarity": round(
            float(
                group["true_match_similarity"].median()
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

    summary_records.append(
        record
    )

summary = pd.DataFrame(
    summary_records
)

print("\n" + "=" * 70)
print("LOCAL FEATURE RETRIEVAL RESULTS")
print("=" * 70)

print(
    summary.to_string(index=False)
)

# ------------------------------------------------------------
# 14. Select rule from calibration split only
# ------------------------------------------------------------

calibration_summary = summary[
    summary["split"].eq("calibration")
]

sensitivity_summary = summary[
    summary["split"].eq("sensitivity")
]

selected_k = None

for k in TOP_K_VALUES:

    if calibration_summary[
        f"recall_at_{k}"
    ].ge(MINIMUM_CALIBRATION_RECALL).all():

        selected_k = k
        break

sensitivity_gate_passed = False

if selected_k is not None:

    sensitivity_gate_passed = bool(
        sensitivity_summary[
            f"recall_at_{selected_k}"
        ].ge(MINIMUM_CALIBRATION_RECALL).all()
    )

print("\nRETRIEVAL RULE SELECTION")

print(
    "Required recall per transformation:",
    MINIMUM_CALIBRATION_RECALL
)

print(
    "Calibration-selected Top-K:",
    selected_k
)

print(
    "Sensitivity gate passed:",
    sensitivity_gate_passed
)

if selected_k is None:

    print(
        "No tested Top-K satisfies the calibration criterion."
    )

elif not sensitivity_gate_passed:

    print(
        "Calibration-selected rule failed sensitivity criterion."
    )

else:

    print(
        "Synthetic retrieval criterion satisfied."
    )

# ------------------------------------------------------------
# 15. Save scientific artifacts
# ------------------------------------------------------------

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR
    / "local_feature_retrieval_calibration"
    / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

tables = {
    "local_feature_manifest.csv":
        feature_manifest,

    "calibration_sample_manifest.csv":
        samples,

    "synthetic_local_retrieval_results.csv":
        results,

    "local_retrieval_calibration_summary.csv":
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

BANK_PATH = (
    OUTPUT_DIR / "local_feature_bank.npz"
)

np.savez_compressed(
    BANK_PATH,

    file_ids=np.array(
        feature_manifest["file_id"].tolist(),
        dtype=str
    ),

    vocabulary_centers=centers,
    idf=idf,
    retrieval_bank=retrieval_bank
)

with np.load(
    BANK_PATH,
    allow_pickle=False
) as saved:

    assert np.array_equal(
        saved["retrieval_bank"],
        retrieval_bank
    )

    assert np.array_equal(
        saved["vocabulary_centers"],
        centers
    )

    assert np.array_equal(
        saved["idf"],
        idf
    )

    assert saved["file_ids"].tolist() == (
        feature_manifest["file_id"].tolist()
    )

artifact_checksums = {
    path.name: sha256_file(path)
    for path in sorted(OUTPUT_DIR.iterdir())
    if path.is_file()
}

# Verify earlier artifacts have not changed.

for path, digest in expected_hashes.items():

    assert sha256_file(path) == digest

print("\nSaved artifact verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 16. Final scientific execution report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "20",
    "run_id": RUN_ID,

    "domain": "source_only",

    "method":
        "RootSIFT_visual_BoW_TFIDF_cosine_retrieval",

    "seed": SEED,

    "opencv_version": cv2.__version__,
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,

    "max_image_side": MAX_SIDE,
    "synthetic_max_side": SYNTHETIC_MAX_SIDE,

    "sift_contrast_threshold": 0.02,

    "maximum_features_per_image": MAX_FEATURES,

    "vocabulary_size": VOCABULARY_SIZE,

    "vocabulary_training_descriptors":
        training_descriptor_count,

    "vocabulary_training_descriptor_sha256":
        training_digest,

    "evaluation_images_excluded_from_vocabulary_fit":
        120,

    "idf_reference_scope":
        "all_source_pixel_representatives",

    "query_flip_search": True,

    "pixel_representatives": len(representatives),

    "images_without_local_features":
        empty_feature_count,

    "total_local_descriptors":
        int(feature_manifest["local_feature_count"].sum()),

    "retrieval_bank_shape":
        list(retrieval_bank.shape),

    "calibration_images": 60,
    "sensitivity_images": 60,

    "synthetic_positive_pairs": len(results),

    "tested_top_k_values": TOP_K_VALUES,

    "minimum_recall_per_transformation":
        MINIMUM_CALIBRATION_RECALL,

    "calibration_selected_top_k": selected_k,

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

    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_candidate_retrieval_and_geometric_verification"
        if sensitivity_gate_passed
        else "retrieval_rule_requires_review"
}

REPORT_PATH = (
    OUTPUT_DIR
    / "local_feature_calibration_report.json"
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
print("FINAL LOCAL FEATURE CALIBRATION REPORT")
print("=" * 70)

print(
    json.dumps(
        report,
        indent=4
    )
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: LOCAL FEATURE CALIBRATION COMPLETE")
print("QUALITY GATE:", report["quality_gate"])
