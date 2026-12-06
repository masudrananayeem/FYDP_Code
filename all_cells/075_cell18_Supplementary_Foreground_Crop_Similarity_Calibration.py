
# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | S1.09 | Scientific Cell 18
# Supplementary Foreground/Crop Similarity Calibration
# ============================================================

import json
import hashlib
import numpy as np
import pandas as pd
import cv2

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

PREVIOUS_DIR = (
    HASH_DIR
    / "consolidated_evidence_audit"
    / "20261129T144104_688912Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"
HASH_PATH = HASH_DIR / "source_image_hashes.csv"

SEED = 42
MAX_SIDE = 512
WHITE_THRESHOLD = 235
CROP_FRACTION = 0.80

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
print("BI-EDE | FOREGROUND/CROP SIMILARITY CALIBRATION")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous artifacts
# ------------------------------------------------------------

previous_report = read_json(
    PREVIOUS_DIR / "consolidated_evidence_report.json"
)

assert previous_report["cell"] == "17"

assert sha256_file(INVENTORY_PATH) == (
    "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce"
)

assert sha256_file(HASH_PATH) == (
    "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da"
)

for name, metadata in previous_report["artifacts"].items():

    path = PREVIOUS_DIR / name

    assert path.is_file(), f"Missing artifact: {name}"

    assert sha256_file(path) == metadata["sha256"]

    assert len(pd.read_csv(path)) == metadata["rows"]

print("Previous artifact integrity: PASS")

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

SOURCE_DIR = Path(inventory_report["source_path"])

assert SOURCE_DIR.is_dir()

inventory = pd.read_csv(INVENTORY_PATH)
hashes = pd.read_csv(HASH_PATH)

manifest = pd.read_csv(
    PREVIOUS_DIR / "source_provisional_manifest.csv"
)

assert len(inventory) == 3415
assert len(hashes) == 3415
assert len(manifest) == 3415

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

# ------------------------------------------------------------
# 3. Select unique decoded-pixel representatives
# ------------------------------------------------------------

representatives = (
    hashes.sort_values("file_id")
    .drop_duplicates("pixel_hash")
    .reset_index(drop=True)
)

assert len(representatives) == 3281

representatives = representatives.merge(
    manifest[
        [
            "file_id",
            "provisional_duplicate_group",
            "group_size",
            "contains_unresolved_pair_member"
        ]
    ],
    on="file_id",
    validate="one_to_one"
)

print("Original source images:", len(inventory))
print("Unique pixel representatives:", len(representatives))

# ------------------------------------------------------------
# 4. Foreground bounding box
# ------------------------------------------------------------

def foreground_crop(image):

    image = image.convert("RGB")

    image.thumbnail(
        (MAX_SIDE, MAX_SIDE),
        Image.Resampling.LANCZOS
    )

    array = np.asarray(image)

    mask = (
        array.min(axis=2) < WHITE_THRESHOLD
    ).astype(np.uint8)

    count, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    if count <= 1:

        return image.copy(), True

    largest = (
        1 + int(np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        ))
    )

    x, y, w, h, area = stats[largest]

    if w < 8 or h < 8:

        return image.copy(), True

    # Crop only: foreground pixels are not erased.

    cropped = image.crop((
        int(x),
        int(y),
        int(x + w),
        int(y + h)
    ))

    return cropped, False

def center_crop(image, fraction=0.80):

    w, h = image.size

    new_w = max(1, round(w * fraction))
    new_h = max(1, round(h * fraction))

    x = (w - new_w) // 2
    y = (h - new_h) // 2

    return image.crop((
        x, y, x + new_w, y + new_h
    ))

# ------------------------------------------------------------
# 5. D4 perceptual hashes
# ------------------------------------------------------------

def phash_array(gray):

    dct = cv2.dct(
        gray.astype(np.float32)
    )

    coefficients = (
        dct[:8, :8].ravel()[1:]
    )

    bits = coefficients > np.median(
        coefficients
    )

    value = 0

    for bit in bits:
        value = (
            (value << 1) | int(bit)
        )

    return np.uint64(value)

def d4_hashes(image):

    gray = np.asarray(
        image.convert("L").resize(
            (32, 32),
            Image.Resampling.LANCZOS
        )
    )

    variants = [
        np.rot90(gray, k)
        for k in range(4)
    ]

    flipped = np.fliplr(gray)

    variants += [
        np.rot90(flipped, k)
        for k in range(4)
    ]

    return np.array(
        [phash_array(v) for v in variants],
        dtype=np.uint64
    )

def foreground_features(image):

    foreground, fallback = foreground_crop(image)

    central = center_crop(
        foreground,
        CROP_FRACTION
    )

    features = np.stack([
        d4_hashes(foreground),
        d4_hashes(central)
    ])

    return features, fallback

# ------------------------------------------------------------
# 6. Verified image loader
# ------------------------------------------------------------

def load_source(file_id):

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
            (MAX_SIDE, MAX_SIDE),
            Image.Resampling.LANCZOS
        )

        return image

# ------------------------------------------------------------
# 7. Build foreground hash bank
# ------------------------------------------------------------

feature_bank = []
feature_records = []

for index, row in enumerate(
    representatives.itertuples(index=False),
    start=1
):

    image = load_source(row.file_id)

    features, fallback = foreground_features(
        image
    )

    feature_bank.append(features)

    feature_records.append({
        "file_id": row.file_id,
        "original_label": row.original_label,
        "foreground_crop_fallback": fallback
    })

    if index % 250 == 0:

        print(
            f"Foreground features: "
            f"{index}/{len(representatives)}"
        )

feature_bank = np.stack(feature_bank)

assert feature_bank.shape == (
    3281, 2, 8
)

feature_manifest = pd.DataFrame(
    feature_records
)

assert feature_manifest["file_id"].is_unique

fallback_count = int(
    feature_manifest[
        "foreground_crop_fallback"
    ].sum()
)

print("\nForeground feature extraction: PASS")
print("Feature bank shape:", feature_bank.shape)
print("Foreground crop fallbacks:", fallback_count)

# ------------------------------------------------------------
# 8. Select source-only calibration samples
# ------------------------------------------------------------

eligible = representatives[
    representatives["group_size"].eq(1)
    & ~representatives[
        "contains_unresolved_pair_member"
    ]
    & ~representatives["file_id"].isin(
        feature_manifest.loc[
            feature_manifest[
                "foreground_crop_fallback"
            ],
            "file_id"
        ]
    )
].copy()

rng = np.random.default_rng(SEED)

samples = []

for label, group in eligible.groupby(
    "original_label"
):

    ids = sorted(group["file_id"].tolist())

    assert len(ids) >= 40

    selected = rng.choice(
        ids,
        size=40,
        replace=False
    )

    for i, file_id in enumerate(selected):

        samples.append({
            "file_id": str(file_id),
            "original_label": label,
            "calibration_split":
                "calibration" if i < 20
                else "sensitivity"
        })

sample_manifest = pd.DataFrame(samples)

assert len(sample_manifest) == 120

assert sample_manifest["file_id"].is_unique

print("\nCALIBRATION SAMPLE DISTRIBUTION")

print(
    sample_manifest.groupby([
        "calibration_split",
        "original_label"
    ]).size().to_string()
)

# ------------------------------------------------------------
# 9. Define synthetic transformations
# ------------------------------------------------------------

def synthetic_views(image):

    w, h = image.size

    foreground, _ = foreground_crop(
        image.copy()
    )

    fw, fh = foreground.size

    # Off-center crop retaining 80% of each dimension.
    crop_w = max(1, round(fw * 0.80))
    crop_h = max(1, round(fh * 0.80))

    offcenter = foreground.crop((
        0, 0, crop_w, crop_h
    ))

    # Rotation uses a white canvas.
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
            padded
    }

# ------------------------------------------------------------
# 10. Calculate minimum D4 Hamming distance
# ------------------------------------------------------------

POPCOUNT = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)

def hamming_count(values):

    values = np.ascontiguousarray(values)

    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)

    bytes_array = values.view(
        np.uint8
    ).reshape(values.shape + (8,))

    return POPCOUNT[
        bytes_array
    ].sum(axis=-1)

def bank_distances(query_features):

    query = query_features.reshape(-1)

    bank = feature_bank.reshape(
        len(feature_bank), -1
    )

    minimum = np.full(
        len(bank),
        63,
        dtype=np.int32
    )

    for value in query:

        distances = hamming_count(
            bank ^ value
        ).min(axis=1)

        minimum = np.minimum(
            minimum,
            distances.astype(np.int32)
        )

    return minimum

bank_index = {
    file_id: i
    for i, file_id in enumerate(
        feature_manifest["file_id"]
    )
}

# ------------------------------------------------------------
# 11. Calibrate retrieval using known synthetic positives
# ------------------------------------------------------------

results = []

for index, row in enumerate(
    sample_manifest.itertuples(index=False),
    start=1
):

    original = load_source(row.file_id)

    true_index = bank_index[row.file_id]

    for transformation, image in (
        synthetic_views(original).items()
    ):

        query_features, fallback = (
            foreground_features(image)
        )

        distances = bank_distances(
            query_features
        )

        true_distance = int(
            distances[true_index]
        )

        best_rank = (
            1 + int(
                np.sum(distances < true_distance)
            )
        )

        worst_rank = int(
            np.sum(distances <= true_distance)
        )

        results.append({
            "file_id": row.file_id,
            "original_label": row.original_label,
            "calibration_split":
                row.calibration_split,
            "transformation": transformation,
            "true_match_distance": true_distance,
            "best_tied_rank": best_rank,
            "worst_tied_rank": worst_rank,
            "foreground_crop_fallback": fallback
        })

    if index % 20 == 0:

        print(
            f"Synthetic calibration images: "
            f"{index}/120"
        )

results = pd.DataFrame(results)

assert len(results) == 480

# ------------------------------------------------------------
# 12. Summarize retrieval performance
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
        "min_distance": int(
            group["true_match_distance"].min()
        ),
        "median_distance": float(
            group["true_match_distance"].median()
        ),
        "max_distance": int(
            group["true_match_distance"].max()
        )
    }

    for k in [1, 5, 10, 20, 50]:

        record[f"recall_at_{k}"] = round(
            float(
                group["worst_tied_rank"].le(k).mean()
            ),
            4
        )

    summary_records.append(record)

summary = pd.DataFrame(summary_records)

print("\n" + "=" * 70)
print("FOREGROUND RETRIEVAL CALIBRATION RESULTS")
print("=" * 70)

print(summary.to_string(index=False))

# ------------------------------------------------------------
# 13. Save all scientific artifacts
# ------------------------------------------------------------

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR
    / "foreground_similarity_calibration"
    / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

tables = {
    "foreground_feature_manifest.csv":
        feature_manifest,

    "pixel_representatives.csv":
        representatives,

    "calibration_sample_manifest.csv":
        sample_manifest,

    "synthetic_retrieval_results.csv":
        results,

    "retrieval_calibration_summary.csv":
        summary
}

for filename, table in tables.items():

    table.to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

BANK_PATH = OUTPUT_DIR / "foreground_hash_bank.npy"

np.save(
    BANK_PATH,
    feature_bank,
    allow_pickle=False
)

assert np.array_equal(
    np.load(BANK_PATH, allow_pickle=False),
    feature_bank
)

artifact_checksums = {}

for path in sorted(OUTPUT_DIR.iterdir()):

    artifact_checksums[path.name] = (
        sha256_file(path)
    )

for name, table in tables.items():

    assert len(pd.read_csv(
        OUTPUT_DIR / name
    )) == len(table)

# Verify Cell 17 artifacts remain unchanged.

for name, metadata in (
    previous_report["artifacts"].items()
):

    assert sha256_file(
        PREVIOUS_DIR / name
    ) == metadata["sha256"]

# ------------------------------------------------------------
# 14. Final report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "18",
    "run_id": RUN_ID,

    "domain": "source_only",
    "seed": SEED,
    "max_image_side": MAX_SIDE,
    "foreground_white_threshold": WHITE_THRESHOLD,
    "central_crop_fraction": CROP_FRACTION,

    "pixel_representatives": len(representatives),
    "feature_bank_shape": list(feature_bank.shape),
    "foreground_crop_fallbacks": fallback_count,

    "calibration_images": 60,
    "sensitivity_images": 60,
    "synthetic_positive_pairs": len(results),

    "recall_rank_policy":
        "conservative_worst_tied_rank",

    "retrieval_threshold_finalized": False,
    "supplementary_candidate_search_completed": False,

    "target_images_accessed": 0,
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "previous_artifacts_unchanged": True,
    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_retrieval_rule_and_candidate_audit"
}

with open(
    OUTPUT_DIR / "foreground_calibration_report.json",
    "x",
    encoding="utf-8"
) as f:

    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("FINAL FOREGROUND CALIBRATION REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSaved artifact verification: PASS")
print("Previous artifacts unchanged: PASS")
print("STATUS: FOREGROUND CALIBRATION COMPLETE")
print("QUALITY GATE: Supplementary search pending.")
