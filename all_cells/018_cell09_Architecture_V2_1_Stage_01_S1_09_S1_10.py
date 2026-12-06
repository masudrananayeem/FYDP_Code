
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | S1.09 / S1.10
# Cell 09: Geometric Alignment & Human Review Preparation
# ============================================================

import ast
import json
import hashlib
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image, ImageOps
from IPython.display import display
from datetime import datetime, timezone

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

REVIEW_DIR = HASH_DIR / "expanded_review"

MATCH_RUN = (
    HASH_DIR
    / "geometric_matching"
    / "20261129T052050_244825Z"
)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = HASH_DIR / "alignment_review" / RUN_ID

SHEET_DIR = OUTPUT_DIR / "alignment_sheets"

SHEET_DIR.mkdir(parents=True, exist_ok=False)

MAX_REVIEW_SIDE = 1600
NORMALIZED_SCALE = 1000.0

EXPECTED_RESULTS_HASH = (
    "dc64c2270628b2137767bb916aa6c62960"
    "fe23befc3a7b91c37f8a55cf838c62"
)

PRIORITY_INSPECTION_IDS = [
    "REV_00003",
    "REV_00007",
    "REV_00012"
]

# ------------------------------------------------------------
# 2. Verify previous artifacts
# ------------------------------------------------------------

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

RESULT_PATH = (
    MATCH_RUN / "geometric_matching_results.csv"
)

QUEUE_PATH = (
    REVIEW_DIR / "manual_review_template.csv"
)

INVENTORY_PATH = (
    MANIFEST_DIR / "archive_inventory.csv"
)

with open(
    MATCH_RUN / "geometric_matching_report.json"
) as f:
    geometric_report = json.load(f)

with open(
    REVIEW_DIR / "expanded_screening_report.json"
) as f:
    screening_report = json.load(f)

with open(
    MANIFEST_DIR / "inventory_summary.json"
) as f:
    inventory_summary = json.load(f)

assert sha256_file(RESULT_PATH) == (
    EXPECTED_RESULTS_HASH
)

assert sha256_file(RESULT_PATH) == (
    geometric_report["results_sha256"]
)

assert sha256_file(QUEUE_PATH) == (
    screening_report["review_queue_sha256"]
)

assert sha256_file(INVENTORY_PATH) == (
    inventory_summary["inventory_sha256"]
)

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

assert SOURCE_DIR.is_dir()

results = pd.read_csv(RESULT_PATH)

queue = pd.read_csv(QUEUE_PATH)

inventory = pd.read_csv(
    INVENTORY_PATH,
    dtype={"sha256": str}
)

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

assert len(results) == 22
assert len(queue) == 450
assert results["review_id"].is_unique
assert queue["review_id"].is_unique

key_columns = [
    "review_id", "file_id_a", "file_id_b"
]

assert results[key_columns].equals(
    queue.iloc[:22][key_columns]
    .reset_index(drop=True)
)

print("=" * 70)
print("BI-EDE | GEOMETRIC ALIGNMENT REVIEW")
print("=" * 70)

print("Previous artifact verification: PASS")
print("Pair identity verification: PASS")

# ------------------------------------------------------------
# 3. Load verified source images
# ------------------------------------------------------------

def load_verified_image(file_id):

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == record["sha256"]

    with Image.open(path) as img:

        rgb = ImageOps.exif_transpose(
            img
        ).convert("RGB")

        native_size = rgb.size

        rgb.thumbnail(
            (MAX_REVIEW_SIDE, MAX_REVIEW_SIDE),
            Image.Resampling.LANCZOS
        )

        array = np.array(rgb)

    return array, native_size

# ------------------------------------------------------------
# 4. Convert normalized affine matrix to pixel coordinates
# ------------------------------------------------------------

def pixel_affine_matrix(matrix, image_a, image_b):

    scale_a = (
        NORMALIZED_SCALE / max(image_a.shape[:2])
    )

    scale_b = (
        NORMALIZED_SCALE / max(image_b.shape[:2])
    )

    pixel_matrix = matrix.copy()

    pixel_matrix[:, :2] *= scale_a / scale_b
    pixel_matrix[:, 2] /= scale_b

    return pixel_matrix

# ------------------------------------------------------------
# 5. Generate alignment evidence for the first 22 pairs
# ------------------------------------------------------------

records = []

print("\nGENERATING ALIGNMENT SHEETS")

for row in results.itertuples(index=False):

    image_a, native_a = load_verified_image(
        row.file_id_a
    )

    image_b, native_b = load_verified_image(
        row.file_id_b
    )

    if row.orientation == "horizontal_flip":
        oriented_a = cv2.flip(image_a, 1)
    else:
        oriented_a = image_a.copy()

    alignment_available = False
    overlap_fraction = None

    aligned_a = None
    overlay = None

    if row.geometric_fit_available:

        matrix = np.asarray(
            ast.literal_eval(row.affine_matrix),
            dtype=np.float64
        )

        assert matrix.shape == (2, 3)
        assert np.isfinite(matrix).all()

        matrix_px = pixel_affine_matrix(
            matrix,
            oriented_a,
            image_b
        )

        height, width = image_b.shape[:2]

        aligned_a = cv2.warpAffine(
            oriented_a,
            matrix_px,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )

        # Identify valid mapped pixels.
        # This is a geometric support mask,
        # NOT a leaf or lesion segmentation mask.

        support = cv2.warpAffine(
            np.ones(
                oriented_a.shape[:2],
                dtype=np.uint8
            ),
            matrix_px,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderValue=0
        ).astype(bool)

        overlay = image_b.copy()

        blended = cv2.addWeighted(
            image_b, 0.5,
            aligned_a, 0.5,
            0
        )

        overlay[support] = blended[support]

        overlap_fraction = float(
            support.mean()
        )

        alignment_available = bool(
            support.any()
        )

    # --------------------------------------------------------
    # Four-panel evidence visualization
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 10)
    )

    axes[0, 0].imshow(image_a)
    axes[0, 0].set_title(
        f"Original A | {row.file_id_a}"
    )

    axes[0, 1].imshow(image_b)
    axes[0, 1].set_title(
        f"Original B | {row.file_id_b}"
    )

    if alignment_available:

        axes[1, 0].imshow(aligned_a)
        axes[1, 0].set_title(
            "A aligned to B"
        )

        axes[1, 1].imshow(overlay)
        axes[1, 1].set_title(
            "50:50 alignment overlay"
        )

    else:

        axes[1, 0].text(
            0.5, 0.5,
            "Alignment unavailable",
            ha="center"
        )

        axes[1, 1].text(
            0.5, 0.5,
            "Manual review required",
            ha="center"
        )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"{row.review_id} | "
        f"Inliers: {row.ransac_inliers} | "
        f"Ratio: {row.inlier_ratio:.3f}",
        fontsize=14
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    sheet_path = (
        SHEET_DIR
        / f"{row.review_id}_alignment.jpg"
    )

    fig.savefig(
        sheet_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    records.append({
        "review_id": row.review_id,
        "file_id_a": row.file_id_a,
        "file_id_b": row.file_id_b,
        "native_width_a": native_a[0],
        "native_height_a": native_a[1],
        "native_width_b": native_b[0],
        "native_height_b": native_b[1],
        "ransac_inliers": row.ransac_inliers,
        "inlier_ratio": row.inlier_ratio,
        "coverage_a": row.coverage_a,
        "coverage_b": row.coverage_b,
        "alignment_available": alignment_available,
        "mapped_canvas_fraction": overlap_fraction,
        "alignment_sheet": str(
            sheet_path.relative_to(PROJECT_DIR)
        ),
        "priority_inspection": (
            row.review_id
            in PRIORITY_INSPECTION_IDS
        ),
        "final_decision": "pending"
    })

    print(
        row.review_id,
        "| Alignment:",
        "Generated"
        if alignment_available
        else "Unavailable"
    )

alignment_df = pd.DataFrame(records)

assert len(alignment_df) == 22

alignment_path = (
    OUTPUT_DIR / "alignment_evidence.csv"
)

alignment_df.to_csv(
    alignment_path,
    index=False
)

# ------------------------------------------------------------
# 6. Prepare a separate human review worksheet
# ------------------------------------------------------------

# Do not prefill human decisions from AI assessments
# or geometric matching scores.

human_review = queue[[
    "review_id",
    "file_id_a",
    "file_id_b",
    "relative_path_a",
    "relative_path_b"
]].copy()

human_review["human_relationship"] = "pending"
human_review["human_reviewer_id"] = ""
human_review["human_review_date"] = ""
human_review["human_review_notes"] = ""
human_review["original_resolution_checked"] = False

human_path = (
    OUTPUT_DIR / "human_review_worksheet.csv"
)

human_review.to_csv(
    human_path,
    index=False
)

assert len(human_review) == 450
assert human_review["review_id"].is_unique

# ------------------------------------------------------------
# 7. Save reviewer instructions
# ------------------------------------------------------------

instructions = {
    "allowed_relationships": [
        "same_image_or_derivative",
        "same_leaf_different_photo",
        "unrelated",
        "uncertain"
    ],
    "review_features": [
        "leaf boundary",
        "vein branching",
        "distinctive damage",
        "local symptom pattern",
        "petiole and folds"
    ],
    "rules": [
        "Do not infer relationship from disease label",
        "Inspect original images when evidence is weak",
        "Do not treat RANSAC fit as proof of duplication",
        "Record uncertainty rather than forcing a decision",
        "Do not change disease labels during duplicate review",
        "No automatic image deletion"
    ]
}

with open(
    OUTPUT_DIR / "review_instructions.json", "w"
) as f:
    json.dump(instructions, f, indent=4)

# ------------------------------------------------------------
# 8. Save final execution report
# ------------------------------------------------------------

assert sha256_file(QUEUE_PATH) == (
    screening_report["review_queue_sha256"]
)

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09 / S1.10",
    "cell": "09",
    "run_id": RUN_ID,
    "timestamp_utc": (
        datetime.now(timezone.utc).isoformat()
    ),
    "previous_artifact_verification": "PASS",
    "first_batch_pairs_processed": len(alignment_df),
    "alignment_sheets_generated": len(
        list(SHEET_DIR.glob("*_alignment.jpg"))
    ),
    "pairs_with_alignment": int(
        alignment_df["alignment_available"].sum()
    ),
    "priority_inspection_ids": PRIORITY_INSPECTION_IDS,
    "human_review_queue": len(human_review),
    "human_decisions_completed": 0,
    "maximum_review_image_side": MAX_REVIEW_SIDE,
    "full_resolution_human_review": "pending",
    "original_review_queue_unchanged": True,
    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,
    "final_duplicate_decisions": 0,
    "alignment_evidence_sha256": (
        sha256_file(alignment_path)
    ),
    "human_worksheet_sha256": (
        sha256_file(human_path)
    ),
    "runtime_minutes": round(
        (time.perf_counter() - START_TIME) / 60,
        3
    ),
    "quality_gate": "pending_human_adjudication"
}

with open(
    OUTPUT_DIR / "alignment_review_report.json", "w"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("FINAL ALIGNMENT REVIEW REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: ALIGNMENT REVIEW MATERIALS GENERATED")
print("QUALITY GATE: Human adjudication pending.")

# ------------------------------------------------------------
# 9. Display the three weak-evidence pairs
# ------------------------------------------------------------

for review_id in PRIORITY_INSPECTION_IDS:

    print("\nPRIORITY INSPECTION:", review_id)

    with Image.open(
        SHEET_DIR / f"{review_id}_alignment.jpg"
    ) as img:

        preview = img.copy()
        preview.thumbnail((1100, 1100))
        display(preview)
