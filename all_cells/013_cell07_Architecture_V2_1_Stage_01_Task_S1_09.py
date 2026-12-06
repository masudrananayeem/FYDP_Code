
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 07: Expanded Candidate Screening
# and Manual Review Preparation
# ============================================================

import hashlib
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone
from IPython.display import display

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"
CALIBRATION_DIR = HASH_DIR / "similarity_calibration"

REVIEW_DIR = HASH_DIR / "expanded_review"
SHEET_DIR = REVIEW_DIR / "comparison_sheets"

SHEET_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BLOCK_SIZE = 128

# Screening limits, NOT final duplicate thresholds.
EXPANDED_SCREEN_LIMIT = 6
PRIORITY_REVIEW_LIMIT = 4

SAMPLES_PER_DISTANCE = 24
SAMPLE_DISTANCES = list(range(6, 27, 2))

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

# ------------------------------------------------------------
# 2. Verify previous execution evidence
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
    MANIFEST_DIR / "inventory_summary.json"
) as file:
    inventory_summary = json.load(file)

with open(
    HASH_DIR / "hashing_summary.json"
) as file:
    hash_summary = json.load(file)

with open(
    CALIBRATION_DIR / "similarity_audit_report.json"
) as file:
    previous_report = json.load(file)

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

HASH_PATH = HASH_DIR / "source_image_hashes.csv"

assert SOURCE_DIR.is_dir()

assert sha256_file(HASH_PATH) == (
    hash_summary["hash_inventory_sha256"]
)

assert sha256_file(
    CALIBRATION_DIR / "near_duplicate_candidates.csv"
) == previous_report["candidate_file_sha256"]

assert previous_report[
    "source_content_verification"
] == "PASS"

assert previous_report[
    "actual_pair_comparisons"
] == 5380840

hash_df = pd.read_csv(
    HASH_PATH,
    dtype={
        **{c: str for c in HASH_COLUMNS},
        "pixel_hash": str,
        "file_sha256": str
    }
)

assert len(hash_df) == 3415
assert hash_df["hash_status"].eq("valid").all()
assert hash_df["file_id"].is_unique

for column in HASH_COLUMNS:
    assert hash_df[column].str.fullmatch(
        r"[0-9a-f]{16}"
    ).all()

print("=" * 70)
print("BI-EDE | EXPANDED NEAR-DUPLICATE SCREENING")
print("=" * 70)

print("Previous artifact verification: PASS")

# ------------------------------------------------------------
# 3. Unique pixel representatives
# ------------------------------------------------------------

representatives = (
    hash_df
    .sort_values("file_id")
    .drop_duplicates("pixel_hash")
    .reset_index(drop=True)
)

n = len(representatives)

assert n == 3281

hash_matrix = np.array([
    [int(row[c], 16) for c in HASH_COLUMNS]
    for _, row in representatives.iterrows()
], dtype=np.uint64)

file_ids = representatives["file_id"].tolist()
paths = representatives["relative_path"].tolist()

pixel_to_representative = dict(zip(
    representatives["pixel_hash"],
    representatives["file_id"]
))

membership = hash_df.copy()

membership["representative_id"] = (
    membership["pixel_hash"]
    .map(pixel_to_representative)
)

group_labels = (
    membership
    .groupby("representative_id")["original_label"]
    .agg(lambda x: " | ".join(sorted(set(x))))
    .to_dict()
)

lookup = hash_df.set_index(
    "file_id", verify_integrity=True
)

# ------------------------------------------------------------
# 4. Previous all-pairs distance distribution
# ------------------------------------------------------------

previous_distances = pd.read_csv(
    CALIBRATION_DIR / "pair_distance_distribution.csv"
)

previous_counts = dict(zip(
    previous_distances["hamming_distance"],
    previous_distances["pair_count"]
))

rng = np.random.default_rng(SEED)

# Random pair ranks within each distance stratum.
# Sampling is independent of disease label.

sample_ranks = {}

for distance in SAMPLE_DISTANCES:

    population = int(
        previous_counts.get(distance, 0)
    )

    sample_size = min(
        population,
        SAMPLES_PER_DISTANCE
    )

    sample_ranks[distance] = np.sort(
        rng.choice(
            population,
            size=sample_size,
            replace=False
        )
    )

seen_counts = {
    distance: 0
    for distance in SAMPLE_DISTANCES
}

# ------------------------------------------------------------
# 5. Pair record helper
# ------------------------------------------------------------

def pair_record(i, j, distance, reason):

    id_a = file_ids[i]
    id_b = file_ids[j]

    labels_a = group_labels[id_a]
    labels_b = group_labels[id_b]

    all_labels = (
        set(labels_a.split(" | "))
        |
        set(labels_b.split(" | "))
    )

    return {
        "pair_id": f"PAIR_{id_a}_{id_b}",
        "file_id_a": id_a,
        "file_id_b": id_b,
        "relative_path_a": paths[i],
        "relative_path_b": paths[j],
        "labels_a": labels_a,
        "labels_b": labels_b,
        "minimum_d4_distance": int(distance),
        "cross_class_candidate": len(all_labels) > 1,
        "review_reason": reason
    }

# ------------------------------------------------------------
# 6. Expanded all-pairs screening
# ------------------------------------------------------------

expanded_records = []
sampled_records = []

distance_histogram = np.zeros(
    64, dtype=np.int64
)

pairs_compared = 0

assert hasattr(np, "bitwise_count")

print("\nSTARTING EXPANDED SCREENING")

for start in range(0, n, BLOCK_SIZE):

    stop = min(start + BLOCK_SIZE, n)

    left = hash_matrix[start:stop]
    right = hash_matrix[start:]

    minimum_distances = np.full(
        (len(left), len(right)),
        63,
        dtype=np.uint8
    )

    for a in range(8):

        for b in range(8):

            xor_values = np.bitwise_xor(
                left[:, a, None],
                right[None, :, b]
            )

            distances = np.bitwise_count(
                xor_values
            )

            np.minimum(
                minimum_distances,
                distances,
                out=minimum_distances
            )

    upper_triangle = (
        np.arange(start, stop)[:, None]
        <
        np.arange(start, n)[None, :]
    )

    valid_distances = minimum_distances[
        upper_triangle
    ]

    pairs_compared += len(valid_distances)

    distance_histogram += np.bincount(
        valid_distances.astype(np.int64),
        minlength=64
    )

    # All pairs within expanded screening limit.

    rows, columns = np.where(
        upper_triangle
        &
        (
            minimum_distances
            <= EXPANDED_SCREEN_LIMIT
        )
    )

    for row, column in zip(rows, columns):

        i = start + int(row)
        j = start + int(column)

        distance = int(
            minimum_distances[row, column]
        )

        expanded_records.append(
            pair_record(
                i, j, distance,
                "expanded_distance_screen"
            )
        )

    # Reproducible sample from each distance stratum.

    for distance in SAMPLE_DISTANCES:

        rows, columns = np.where(
            upper_triangle
            &
            (minimum_distances == distance)
        )

        block_count = len(rows)
        previous_seen = seen_counts[distance]

        ranks = sample_ranks[distance]

        selected = ranks[
            (ranks >= previous_seen)
            &
            (
                ranks
                < previous_seen + block_count
            )
        ] - previous_seen

        for local_index in selected:

            i = start + int(rows[local_index])
            j = start + int(columns[local_index])

            sampled_records.append(
                pair_record(
                    i, j, distance,
                    "distance_stratified_sample"
                )
            )

        seen_counts[distance] += block_count

    print(
        f"Progress: {stop}/{n}"
        f" | Expanded pairs: {len(expanded_records)}"
        f" | Sampled pairs: {len(sampled_records)}"
    )

# ------------------------------------------------------------
# 7. Validate search reproducibility
# ------------------------------------------------------------

expected_pairs = n * (n - 1) // 2

assert pairs_compared == expected_pairs

for distance in range(64):

    assert int(
        distance_histogram[distance]
    ) == int(
        previous_counts.get(distance, 0)
    )

for distance in SAMPLE_DISTANCES:

    assert seen_counts[distance] == (
        previous_counts.get(distance, 0)
    )

assert len(sampled_records) == sum(
    len(ranks)
    for ranks in sample_ranks.values()
)

expanded_df = pd.DataFrame(expanded_records)

sampled_df = pd.DataFrame(sampled_records)

assert expanded_df["pair_id"].is_unique
assert sampled_df["pair_id"].is_unique

expected_expanded = int(
    distance_histogram[
        :EXPANDED_SCREEN_LIMIT + 1
    ].sum()
)

assert len(expanded_df) == expected_expanded

print("\nAll-pairs comparison count: PASS")
print("Cell 6 distance histogram reproduction: PASS")
print("Stratified sampling verification: PASS")

# ------------------------------------------------------------
# 8. Mandatory augmentation parent-child review
# ------------------------------------------------------------

forced = pd.read_csv(
    HASH_DIR / "augmentation_parent_phash.csv"
)

forced_records = []

for row in forced.itertuples(index=False):

    child = lookup.loc[row.child_id]
    parent = lookup.loc[row.parent_id]

    forced_records.append({
        "pair_id": (
            f"AUG_{row.child_id}_{row.parent_id}"
        ),
        "file_id_a": row.child_id,
        "file_id_b": row.parent_id,
        "relative_path_a": child["relative_path"],
        "relative_path_b": parent["relative_path"],
        "labels_a": child["original_label"],
        "labels_b": parent["original_label"],
        "minimum_d4_distance": int(
            row.minimum_d4_hamming_distance
        ),
        "cross_class_candidate": (
            child["original_label"]
            != parent["original_label"]
        ),
        "review_reason": (
            "mandatory_augmentation_parent"
        )
    })

forced_df = pd.DataFrame(forced_records)

assert len(forced_df) == 20

# ------------------------------------------------------------
# 9. Prioritized manual review queue
# ------------------------------------------------------------

priority_df = expanded_df[
    expanded_df["minimum_d4_distance"]
    <= PRIORITY_REVIEW_LIMIT
].copy()

zero_df = priority_df[
    priority_df["minimum_d4_distance"] == 0
].copy()

first_batch = pd.concat(
    [zero_df, forced_df],
    ignore_index=True
)

remaining_priority = priority_df[
    priority_df["minimum_d4_distance"] > 0
].sort_values(
    ["minimum_d4_distance", "pair_id"]
)

review_queue = pd.concat(
    [
        first_batch,
        remaining_priority,
        sampled_df.sort_values([
            "minimum_d4_distance", "pair_id"
        ])
    ],
    ignore_index=True
)

# Flag potential repeat pairs irrespective of order.

review_queue["unordered_pair_key"] = [
    "|".join(sorted([a, b]))
    for a, b in zip(
        review_queue["file_id_a"],
        review_queue["file_id_b"]
    )
]

review_queue = (
    review_queue
    .drop_duplicates("unordered_pair_key")
    .reset_index(drop=True)
)

review_queue.insert(
    0,
    "review_id",
    [
        f"REV_{i:05d}"
        for i in range(1, len(review_queue) + 1)
    ]
)

review_queue["visual_relationship"] = "pending"
review_queue["reviewer_id"] = ""
review_queue["review_notes"] = ""
review_queue["final_group_decision"] = "pending"

# Preserve existing human review if this cell is rerun.

queue_path = REVIEW_DIR / "manual_review_template.csv"

if queue_path.exists():

    old_queue = pd.read_csv(queue_path)

    assert old_queue[
        "visual_relationship"
    ].eq("pending").all(), (
        "Existing review decisions found. "
        "Do not overwrite."
    )

review_queue.to_csv(
    queue_path,
    index=False
)

expanded_df.to_csv(
    REVIEW_DIR / "expanded_candidates_distance_0_to_6.csv",
    index=False
)

sampled_df.to_csv(
    REVIEW_DIR / "distance_stratified_review_sample.csv",
    index=False
)

# ------------------------------------------------------------
# 10. Create first visual review batch
# ------------------------------------------------------------

# Only targeted duplicate-review comparisons.
# No target dataset images are used.
# Class labels are hidden from the visual sheets.

first_batch_size = len(first_batch)

first_review = review_queue.iloc[
    :first_batch_size
].copy()

first_review.to_csv(
    REVIEW_DIR / "first_review_batch.csv",
    index=False
)

def load_preview(relative_path):

    path = SOURCE_DIR / relative_path

    with Image.open(path) as img:

        preview = ImageOps.exif_transpose(
            img
        ).convert("RGB")

        preview.thumbnail(
            (450, 450),
            Image.Resampling.LANCZOS
        )

        return preview

PAIRS_PER_SHEET = 6

sheet_paths = []

for sheet_number, start in enumerate(
    range(
        0,
        len(first_review),
        PAIRS_PER_SHEET
    ),
    start=1
):

    batch = first_review.iloc[
        start:start + PAIRS_PER_SHEET
    ]

    fig, axes = plt.subplots(
        len(batch),
        2,
        figsize=(9, 3.4 * len(batch)),
        squeeze=False
    )

    for row_number, row in enumerate(
        batch.itertuples(index=False)
    ):

        image_a = load_preview(
            row.relative_path_a
        )

        image_b = load_preview(
            row.relative_path_b
        )

        axes[row_number, 0].imshow(image_a)
        axes[row_number, 1].imshow(image_b)

        axes[row_number, 0].set_title(
            f"{row.review_id} | Image A\n"
            f"{row.file_id_a}",
            fontsize=10
        )

        axes[row_number, 1].set_title(
            f"{row.review_id} | Image B\n"
            f"{row.file_id_b}",
            fontsize=10
        )

        axes[row_number, 0].axis("off")
        axes[row_number, 1].axis("off")

    fig.suptitle(
        f"BI-EDE Duplicate Review | Sheet {sheet_number}",
        fontsize=14
    )

    fig.tight_layout()

    sheet_path = (
        SHEET_DIR
        / f"review_sheet_{sheet_number:02d}.png"
    )

    fig.savefig(
        sheet_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    sheet_paths.append(sheet_path)

print("\nCOMPARISON SHEETS GENERATED")

for path in sheet_paths:
    print(" -", path.name)

# Display the first sheet inside Kaggle.

if sheet_paths:

    with Image.open(sheet_paths[0]) as preview:
        display(preview.copy())

# ------------------------------------------------------------
# 11. Review summary
# ------------------------------------------------------------

print("\nEXPANDED CANDIDATE DISTRIBUTION")

print(
    expanded_df["minimum_d4_distance"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nSTRATIFIED REVIEW SAMPLE DISTRIBUTION")

print(
    sampled_df["minimum_d4_distance"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nFIRST REVIEW BATCH")

print(
    first_review[[
        "review_id",
        "file_id_a",
        "file_id_b",
        "minimum_d4_distance",
        "review_reason"
    ]].to_string(index=False)
)

# ------------------------------------------------------------
# 12. Save execution report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "07",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "previous_artifact_verification": "PASS",
    "distance_histogram_reproduction": "PASS",
    "unique_representatives": n,
    "actual_pair_comparisons": pairs_compared,
    "expanded_screen_limit": EXPANDED_SCREEN_LIMIT,
    "expanded_candidate_pairs": len(expanded_df),
    "priority_review_limit": PRIORITY_REVIEW_LIMIT,
    "priority_candidate_pairs": len(priority_df),
    "zero_distance_candidates": len(zero_df),
    "stratified_review_samples": len(sampled_df),
    "sampling_seed": SEED,
    "mandatory_augmentation_pairs": len(forced_df),
    "total_manual_review_queue": len(review_queue),
    "first_review_batch": len(first_review),
    "comparison_sheets_generated": len(sheet_paths),
    "confirmed_near_duplicates": "pending",
    "real_pair_precision": "not_estimated",
    "final_similarity_threshold": "not_frozen",
    "original_images_deleted": 0,
    "original_images_modified": 0,
    "labels_changed": 0,
    "review_queue_sha256": sha256_file(queue_path),
    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),
    "quality_gate": "pending_manual_review"
}

with open(
    REVIEW_DIR / "expanded_screening_report.json",
    "w"
) as file:

    json.dump(report, file, indent=4)

print("\n" + "=" * 70)
print("FINAL EXPANDED SCREENING REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nSTATUS: REVIEW MATERIALS GENERATED")
print("QUALITY GATE: Manual review pending.")
