
# BI-EDE | Stage 02 | Scientific Cell 46
# Full Development Mask Generation and Automated QA

import cv2
import json
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone

DATA = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-development"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

PILOT = ROOT / (
    "mask_pilot/20261129T222909_909467Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "development_masks" / RUN

SEED = 42
WHITE_MIN = 240
MAX_CHROMA = 15

cv2.setNumThreads(1)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify source development isolation

manifest_path = DATA / "manifest.csv"

manifest = pd.read_csv(manifest_path)

release = json.loads(
    (DATA / "release_info.json").read_text()
)

assert sha(manifest_path) == release[
    "manifest_sha256"
]

assert len(manifest) == 2504
assert manifest["file_id"].is_unique

assert manifest[
    "proposed_split"
].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

expected = {
    DATA / p for p in manifest["relative_path"]
} | {
    manifest_path,
    DATA / "release_info.json"
}

mounted = {
    p for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
}

assert mounted == expected

print("Manifest integrity: PASS")
print("Development-only input isolation: PASS")

# 2. Verify pilot evidence

pilot_config = json.loads(
    (PILOT / "mask_pilot_config.json").read_text()
)

pilot_path = PILOT / "mask_pilot_results.csv"

assert sha(pilot_path) == pilot_config[
    "results_sha256"
]

assert pilot_config[
    "development_manifest_sha256"
] == sha(manifest_path)

pilot = pd.read_csv(pilot_path)

assert len(pilot) == 18

assert pilot_config["white_min_rgb"] == WHITE_MIN
assert pilot_config["maximum_chroma"] == MAX_CHROMA

print("Pilot artifact integrity: PASS")

OUT.mkdir(parents=True, exist_ok=False)

MASKS = OUT / "foreground_masks"
MASKS.mkdir()

# Record screenshot-based pilot observations

pilot["visual_review"] = (
    "no_obvious_major_leaf_or_lesion_loss"
)

pilot["review_method"] = (
    "AI_assisted_contact_sheet_visual_review"
)

focused_notes = {
    "SRC_002596":
        "Detached pale background remnant",

    "SRC_000115":
        "Residual pale region near lower boundary"
}

pilot["focused_review_note"] = (
    pilot["file_id"]
    .map(focused_notes)
    .fillna("")
)

pilot.to_csv(
    OUT / "pilot_visual_review.csv",
    index=False
)

# 3. Foreground masking algorithm

def foreground_mask(rgb):

    lo = rgb.min(axis=2).astype(np.int16)
    hi = rgb.max(axis=2).astype(np.int16)

    near_white = (
        (lo >= WHITE_MIN)
        & ((hi - lo) <= MAX_CHROMA)
    ).astype(np.uint8)

    padded = np.pad(
        near_white,
        1,
        constant_values=1
    )

    _, components = cv2.connectedComponents(
        padded,
        connectivity=4
    )

    background = (
        components[1:-1, 1:-1]
        == components[0, 0]
    )

    return (~background).astype(np.uint8)

# 4. Mask quality measurements

def measure_mask(mask):

    fraction = float(mask.mean())

    border_contact = bool(
        mask[0, :].any()
        or mask[-1, :].any()
        or mask[:, 0].any()
        or mask[:, -1].any()
    )

    _, _, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    areas = stats[1:, cv2.CC_STAT_AREA]

    large_components = int(
        np.sum(areas >= 0.005 * mask.size)
    )

    small_components = int(
        np.sum(
            (areas >= 0.0005 * mask.size)
            & (areas < 0.005 * mask.size)
        )
    )

    contours, hierarchy = cv2.findContours(
        mask.copy(),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    solidity = 0.0
    hole_count = 0

    if contours and hierarchy is not None:

        h = hierarchy[0]

        outer = [
            c for i, c in enumerate(contours)
            if h[i, 3] == -1
        ]

        holes = [
            c for i, c in enumerate(contours)
            if h[i, 3] != -1
        ]

        hole_count = len(holes)

        if outer:

            hull = cv2.convexHull(
                np.vstack(outer)
            )

            hull_area = cv2.contourArea(hull)

            net_area = (
                sum(cv2.contourArea(c) for c in outer)
                - sum(cv2.contourArea(c) for c in holes)
            )

            if hull_area > 0:

                solidity = float(
                    np.clip(
                        net_area / hull_area,
                        0,
                        1
                    )
                )

    return {
        "foreground_fraction": fraction,
        "border_contact": border_contact,
        "nontrivial_components": large_components,
        "small_components": small_components,
        "solidity": solidity,
        "internal_hole_count": hole_count
    }

# 5. Generate all development masks

records = []

ordered = manifest.sort_values(
    "file_id"
).reset_index(drop=True)

print("\nMASK GENERATION STARTED")

for i, r in enumerate(
    ordered.itertuples(index=False),
    start=1
):

    path = DATA / r.relative_path

    assert sha(path) == r.sha256

    with Image.open(path) as im:

        im = ImageOps.exif_transpose(
            im
        ).convert("RGB")

    rgb = np.asarray(im)

    mask = foreground_mask(rgb)

    assert mask.shape == rgb.shape[:2]

    metrics = measure_mask(mask)

    mask_path = MASKS / f"{r.file_id}.png"

    Image.fromarray(
        mask * 255
    ).save(
        mask_path,
        compress_level=3
    )

    records.append({

        "file_id": r.file_id,
        "relative_path": r.relative_path,

        "class_id": int(r.class_id),
        "canonical_label": r.canonical_label,

        "partition": r.proposed_split,

        "conservative_split_group":
            r.conservative_split_group,

        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),

        **metrics,

        "mask_path": str(
            mask_path.relative_to(OUT)
        ),

        "mask_sha256": sha(mask_path),

        "visual_review": "not_reviewed"
    })

    del rgb, mask, im

    if i % 100 == 0 or i == len(ordered):

        print(
            f"Processed: {i}/{len(ordered)}",
            flush=True
        )

results = pd.DataFrame(records)

assert len(results) == 2504
assert results["file_id"].is_unique
assert len(list(MASKS.glob("*.png"))) == 2504

# 6. Training-only outlier thresholds

train = results.loc[
    results["partition"].eq("train")
].copy()

assert len(train) == 1823

features = [
    "foreground_fraction",
    "solidity",
    "internal_hole_count"
]

thresholds = {}

for feature in features:

    values = train[feature]

    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))

    iqr = q3 - q1

    thresholds[feature] = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "median": float(values.median()),
        "lower": q1 - 1.5 * iqr,
        "upper": q3 + 1.5 * iqr,
        "zero_iqr": bool(iqr == 0)
    }

print("\nTRAINING-BASED QA THRESHOLDS")

for key, value in thresholds.items():

    print(
        key,
        json.dumps(value)
    )

# 7. Automated mask flags

def assign_flags(r):

    flags = []

    if r.foreground_fraction <= 0:
        flags.append("empty_mask")

    if r.foreground_fraction >= 1:
        flags.append("full_mask")

    if r.border_contact:
        flags.append("border_contact")

    if r.nontrivial_components > 1:
        flags.append("multiple_components")

    if r.small_components > 0:
        flags.append("possible_small_remnants")

    for feature, t in thresholds.items():

        value = getattr(r, feature)

        if t["zero_iqr"]:

            outlier = value != t["median"]

        else:

            outlier = (
                value < t["lower"]
                or value > t["upper"]
            )

        if outlier:
            flags.append(
                f"{feature}_outlier"
            )

    if r.file_id in focused_notes:
        flags.append("pilot_boundary_concern")

    return "|".join(flags)

results["flags"] = [
    assign_flags(r)
    for r in results.itertuples(index=False)
]

results["flagged"] = results["flags"].ne("")

# 8. Random stratified visual QA sample

rng = np.random.default_rng(SEED)

random_ids = []

for class_id in [0, 1, 2]:

    candidates = results.loc[
        results["partition"].eq("train")
        & results["class_id"].eq(class_id)
    ].sort_values("file_id")

    ids = rng.choice(
        candidates["file_id"].to_numpy(),
        size=30,
        replace=False
    )

    random_ids.extend(ids.tolist())

assert len(set(random_ids)) == 90

results["random_qa_sample"] = (
    results["file_id"].isin(random_ids)
)

# Include every flagged mask plus 90 random masks

results["requires_visual_review"] = (
    results["flagged"]
    | results["random_qa_sample"]
)

queue = results.loc[
    results["requires_visual_review"]
].copy()

queue = queue.sort_values(
    ["class_id", "partition", "file_id"]
).reset_index(drop=True)

queue.insert(
    0,
    "review_id",
    [
        f"MASKQA_{i:04d}"
        for i in range(1, len(queue) + 1)
    ]
)

queue["manual_decision"] = "pending"
queue["review_notes"] = ""

# 9. Save reports

quality_path = OUT / "mask_quality_report.csv"
queue_path = OUT / "mask_visual_review_queue.csv"

results.to_csv(
    quality_path,
    index=False
)

queue.to_csv(
    queue_path,
    index=False
)

assert len(pd.read_csv(quality_path)) == 2504
assert len(pd.read_csv(queue_path)) == len(queue)

assert set(
    results.loc[
        results["flagged"],
        "file_id"
    ]
).issubset(set(queue["file_id"]))

summary = results.groupby(
    ["canonical_label", "partition"]
).agg(

    images=("file_id", "count"),

    mean_foreground=(
        "foreground_fraction", "mean"
    ),

    border_contacts=(
        "border_contact", "sum"
    ),

    flagged=("flagged", "sum"),

    review_required=(
        "requires_visual_review", "sum"
    )

).reset_index()

summary.to_csv(
    OUT / "mask_quality_summary.csv",
    index=False
)

flag_counts = (
    results.loc[
        results["flagged"], "flags"
    ]
    .str.split("|")
    .explode()
    .value_counts()
)

print("\nFULL MASK QUALITY SUMMARY")

print(
    summary.round(4).to_string(index=False)
)

print("\nFLAG REASON COUNTS")
print(flag_counts.to_string())

# 10. Save reproducible configuration

report = {

    "cell": 46,
    "run_id": RUN,

    "development_manifest_sha256":
        sha(manifest_path),

    "algorithm":
        "border_connected_near_white_background",

    "white_min_rgb": WHITE_MIN,
    "maximum_chroma": MAX_CHROMA,

    "background_connectivity": 4,

    "foreground_component_connectivity": 8,

    "native_resolution_masks": True,

    "morphology_applied": False,
    "automatic_component_removal": False,

    "images_processed": len(results),

    "training_images": 1823,
    "selection_images": 445,
    "fusion_images": 236,

    "training_only_thresholds": thresholds,

    "solidity_definition":
        "net_contour_area_divided_by_combined_convex_hull_area",

    "nontrivial_component_min_fraction": 0.005,

    "small_component_flag_min_fraction": 0.0005,

    "random_qa_seed": SEED,
    "random_qa_images": 90,

    "flagged_images": int(
        results["flagged"].sum()
    ),

    "visual_review_queue_size": len(queue),

    "flag_counts": {
        k: int(v)
        for k, v in flag_counts.items()
    },

    "mask_quality_report_sha256":
        sha(quality_path),

    "visual_review_queue_sha256":
        sha(queue_path),

    "visual_qa_completed": False,

    "final_mask_algorithm_frozen": False,

    "internal_test_images_opened": 0,
    "target_images_opened": 0,

    "stage02_quality_gate_passed": False
}

report_path = OUT / "mask_generation_report.json"

report_path.write_text(
    json.dumps(report, indent=4)
)

mask_storage = sum(
    p.stat().st_size
    for p in MASKS.glob("*.png")
)

print("\nFINAL GENERATION SUMMARY")
print("Masks generated:", len(results))
print("Flagged images:", report["flagged_images"])
print("Random QA samples:", 90)
print("Unique visual review queue:", len(queue))
print("Mask storage MiB:", round(mask_storage / 2**20, 2))

print("\nOutput directory:", OUT)

print("STATUS: CELL 46 COMPLETE")
print("MASK GENERATION: PASS")
print("AUTOMATED QA: RECORDED")
print("MANUAL VISUAL QA: PENDING")
print("TEST DATA: LOCKED")
