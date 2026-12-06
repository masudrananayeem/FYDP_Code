
# BI-EDE | Stage 02 | Scientific Cell 48
# Combined Mask Regeneration, QA and Immediate Backup

import cv2
import json
import shutil
import hashlib
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from datetime import datetime, timezone

DATA = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-development"
)

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Stage02"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "development_masks" / RUN
MASKS = OUT / "foreground_masks"
PILOT = ROOT / "mask_pilot" / RUN

SEED = 42
WHITE_MIN = 240
MAX_CHROMA = 15

cv2.setNumThreads(1)

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# =================================================
# 1. VERIFY DEVELOPMENT DATASET
# =================================================

manifest_path = DATA / "manifest.csv"

assert manifest_path.is_file(), (
    "Attach source development dataset"
)

manifest = pd.read_csv(manifest_path)

release = json.loads(
    (DATA / "release_info.json").read_text()
)

assert sha(manifest_path) == release["manifest_sha256"]

assert len(manifest) == 2504
assert manifest["file_id"].is_unique

assert manifest[
    "proposed_split"
].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert manifest.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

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

assert mounted == expected, "Unexpected mounted input"

MASKS.mkdir(parents=True, exist_ok=False)
PILOT.mkdir(parents=True, exist_ok=False)

print("Development manifest: PASS")
print("Development isolation: PASS")
print("Test datasets mounted: NO")

# =================================================
# 2. ORIGINAL MASK ALGORITHM
# =================================================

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
        padded, connectivity=4
    )

    background = (
        components[1:-1, 1:-1]
        == components[0, 0]
    )

    return (~background).astype(np.uint8)

# =================================================
# 3. ORIGINAL MASK QUALITY MEASUREMENTS
# =================================================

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
            mask, connectivity=8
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
                    np.clip(net_area / hull_area, 0, 1)
                )

    return {
        "foreground_fraction": fraction,
        "border_contact": border_contact,
        "nontrivial_components": large_components,
        "small_components": small_components,
        "solidity": solidity,
        "internal_hole_count": hole_count
    }

# =================================================
# 4. REGENERATE ALL MASKS
# =================================================

records = []

ordered = manifest.sort_values(
    "file_id"
).reset_index(drop=True)

print("\nMASK REGENERATION STARTED")

for i, r in enumerate(
    ordered.itertuples(index=False),
    start=1
):

    path = DATA / r.relative_path

    assert sha(path) == r.sha256

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")

    rgb = np.asarray(im)
    mask = foreground_mask(rgb)

    assert mask.shape == rgb.shape[:2]

    mask_path = MASKS / f"{r.file_id}.png"

    Image.fromarray(mask * 255).save(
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

        **measure_mask(mask),

        "mask_path": str(
            mask_path.relative_to(OUT)
        ),

        "mask_sha256": sha(mask_path),

        "visual_review": "not_reviewed"
    })

    del rgb, mask, im

    if i % 250 == 0 or i == len(ordered):

        print(
            f"Processed: {i}/{len(ordered)}",
            flush=True
        )

results = pd.DataFrame(records)

assert len(results) == 2504
assert results["file_id"].is_unique

# =================================================
# 5. ORIGINAL TRAINING-BASED THRESHOLDS
# =================================================

train = results.loc[
    results["partition"].eq("train")
].copy()

thresholds = {}

for feature in [
    "foreground_fraction",
    "solidity",
    "internal_hole_count"
]:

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

focused_notes = {
    "SRC_002596":
        "Detached pale background remnant",

    "SRC_000115":
        "Residual pale region near lower boundary"
}

# =================================================
# 6. ORIGINAL AUTOMATED FLAG RULES
# =================================================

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
            flags.append(f"{feature}_outlier")

    if r.file_id in focused_notes:
        flags.append("pilot_boundary_concern")

    return "|".join(flags)

results["flags"] = [
    assign_flags(r)
    for r in results.itertuples(index=False)
]

results["flagged"] = results["flags"].ne("")

# =================================================
# 7. RECREATE ORIGINAL RANDOM REVIEW SAMPLE
# =================================================

rng = np.random.default_rng(SEED)

random_ids = []

for class_id in [0, 1, 2]:

    candidates = results.loc[
        results["partition"].eq("train")
        & results["class_id"].eq(class_id)
    ].sort_values("file_id")

    random_ids.extend(
        rng.choice(
            candidates["file_id"].to_numpy(),
            size=30,
            replace=False
        ).tolist()
    )

assert len(set(random_ids)) == 90

results["random_qa_sample"] = (
    results["file_id"].isin(random_ids)
)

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

# =================================================
# 8. PRIORITIZED REVIEW QUEUE
# =================================================

def priority(flags):

    if flags == "border_contact":
        return "P2_border_contact_review"

    if flags == "":
        return "P3_random_sample_review"

    return "P1_focused_quality_review"

prioritized = queue.copy()

prioritized["review_priority"] = (
    prioritized["flags"].apply(priority)
)

prioritized = prioritized.sort_values(
    ["review_priority", "class_id", "file_id"]
).reset_index(drop=True)

prioritized["review_order"] = range(
    1, len(prioritized) + 1
)

# =================================================
# 9. REGENERATE ORIGINAL PILOT SAMPLE
# =================================================

rng = np.random.default_rng(SEED)

pilot_ids = []

for class_id in [0, 1, 2]:

    candidates = manifest.loc[
        manifest["proposed_split"].eq("train")
        & manifest["class_id"].eq(class_id)
    ].sort_values("file_id")

    candidates = candidates.drop_duplicates(
        "conservative_split_group"
    )

    indices = rng.choice(
        len(candidates),
        size=6,
        replace=False
    )

    pilot_ids.extend(
        candidates.iloc[indices]["file_id"].tolist()
    )

pilot = results.set_index("file_id").loc[
    pilot_ids
].reset_index()

assert len(pilot) == 18

pilot["focused_review_note"] = (
    pilot["file_id"]
    .map(focused_notes)
    .fillna("")
)

pilot["artifact_status"] = "regenerated"

pilot["visual_review"] = (
    "previous_screenshot_review_no_obvious_major_loss"
)

pilot["review_method"] = (
    "AI_assisted_prior_contact_sheet_review"
)

pilot["regenerated_visual_review"] = "pending"

# Recreate contact sheets without displaying them

for class_id, frame in pilot.groupby("class_id"):

    sheet = Image.new(
        "RGB", (960, 690), "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

        with Image.open(DATA / r.relative_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")

        with Image.open(OUT / r.mask_path) as m:
            mask = np.asarray(m) > 0

        rgb = np.asarray(im)
        overlay = rgb.copy()

        overlay[~mask] = (
            0.35 * overlay[~mask]
            + 0.65 * np.array([215, 125, 215])
        ).astype(np.uint8)

        original = im.copy()
        overlay_im = Image.fromarray(overlay)

        original.thumbnail((230, 190))
        overlay_im.thumbnail((230, 190))

        x = (i % 2) * 480
        y = (i // 2) * 230

        draw.text(
            (x + 8, y + 5),
            f"{r.file_id} | FG={r.foreground_fraction:.3f}",
            fill="black"
        )

        sheet.paste(original, (x + 5, y + 25))
        sheet.paste(overlay_im, (x + 240, y + 25))

    sheet.save(
        PILOT / f"mask_pilot_class_{class_id}.png"
    )

pilot.to_csv(
    PILOT / "regenerated_pilot_results.csv",
    index=False
)

pilot.to_csv(
    OUT / "pilot_visual_review.csv",
    index=False
)

# =================================================
# 10. SAVE QA ARTIFACTS
# =================================================

quality_path = OUT / "mask_quality_report.csv"

queue_path = OUT / "mask_visual_review_queue.csv"

priority_path = OUT / "prioritized_review_queue.csv"

results.to_csv(quality_path, index=False)
queue.to_csv(queue_path, index=False)
prioritized.to_csv(priority_path, index=False)

summary = results.groupby(
    ["canonical_label", "partition"]
).agg(
    images=("file_id", "count"),
    mean_foreground=("foreground_fraction", "mean"),
    border_contacts=("border_contact", "sum"),
    flagged=("flagged", "sum"),
    review_required=("requires_visual_review", "sum")
).reset_index()

summary.to_csv(
    OUT / "mask_quality_summary.csv",
    index=False
)

flag_counts = {
    k: int(v)
    for k, v in (
        results.loc[results["flagged"], "flags"]
        .str.split("|")
        .explode()
        .value_counts()
    ).items()
}

priority_counts = {
    k: int(v)
    for k, v in prioritized[
        "review_priority"
    ].value_counts().items()
}

# =================================================
# 11. COMPARE WITH PREVIOUS CELL 46 OUTPUT
# =================================================

previous = {
    "masks_generated": 2504,
    "flagged_images": 1274,
    "random_qa_samples": 90,
    "visual_review_queue_size": 1327,
    "border_contact": 1217,
    "possible_small_remnants": 79,
    "solidity_outlier": 71,
    "multiple_components": 17,
    "foreground_fraction_outlier": 6,
    "pilot_boundary_concern": 2
}

current = {
    "masks_generated": len(results),
    "flagged_images": int(results["flagged"].sum()),
    "random_qa_samples": int(
        results["random_qa_sample"].sum()
    ),
    "visual_review_queue_size": len(queue),

    **flag_counts
}

comparison = {
    key: current.get(key) == value
    for key, value in previous.items()
}

threshold_comparison = {
    "foreground_lower": bool(np.isclose(
        thresholds["foreground_fraction"]["lower"],
        0.023012433171764962,
        rtol=0,
        atol=1e-10
    )),

    "foreground_upper": bool(np.isclose(
        thresholds["foreground_fraction"]["upper"],
        0.635978045121711,
        rtol=0,
        atol=1e-10
    )),

    "solidity_lower": bool(np.isclose(
        thresholds["solidity"]["lower"],
        0.7721716760475991,
        rtol=0,
        atol=1e-10
    )),

    "solidity_upper": bool(np.isclose(
        thresholds["solidity"]["upper"],
        1.0108794138844028,
        rtol=0,
        atol=1e-10
    )),

    "hole_count_zero_iqr": (
        thresholds["internal_hole_count"]["zero_iqr"]
        and thresholds["internal_hole_count"]["median"] == 0
    )
}

reproduction_match = (
    all(comparison.values())
    and all(threshold_comparison.values())
    and flag_counts == {
        k: v for k, v in previous.items()
        if k not in {
            "masks_generated",
            "flagged_images",
            "random_qa_samples",
            "visual_review_queue_size"
        }
    }
)

print("\nREPRODUCTION COMPARISON")

for key, value in previous.items():

    print(
        key,
        "| Previous:", value,
        "| Current:", current.get(key),
        "|", "MATCH" if comparison[key] else "MISMATCH"
    )

print("\nThreshold comparison:", threshold_comparison)

print(
    "Numerical reproduction:",
    "PASS" if reproduction_match else "REVIEW REQUIRED"
)

# =================================================
# 12. VERIFY MASK FILES
# =================================================

for r in results.itertuples(index=False):

    path = OUT / r.mask_path

    assert path.is_file()
    assert sha(path) == r.mask_sha256

assert len(list(MASKS.glob("*.png"))) == 2504

print("\nMask checksums: 2504/2504 PASS")

# =================================================
# 13. SAVE RECOVERY CONFIGURATION
# =================================================

report = {
    "cell": 48,
    "run_id": RUN,

    "recovery_reason":
        "Prior Kaggle working directory unavailable",

    "previous_mask_artifacts_recovered": False,
    "masks_regenerated": True,

    "previous_cell46_reported_results": previous,
    "numerical_reproduction_pass": reproduction_match,
    "original_mask_byte_identity_verified": False,

    "algorithm":
        "border_connected_near_white_background",

    "white_min_rgb": WHITE_MIN,
    "maximum_chroma": MAX_CHROMA,
    "background_connectivity": 4,
    "foreground_component_connectivity": 8,

    "native_resolution_masks": True,
    "morphology_applied": False,
    "automatic_component_removal": False,

    "nontrivial_component_min_fraction": 0.005,
    "small_component_flag_min_fraction": 0.0005,

    "seed": SEED,

    "development_manifest_sha256":
        sha(manifest_path),

    "images_processed": len(results),

    "training_images": 1823,
    "selection_images": 445,
    "fusion_images": 236,

    "training_only_thresholds": thresholds,

    "flagged_images": int(results["flagged"].sum()),
    "random_qa_images": 90,
    "visual_review_queue_size": len(queue),

    "flag_counts": flag_counts,
    "review_priorities": priority_counts,

    "mask_quality_report_sha256":
        sha(quality_path),

    "visual_review_queue_sha256":
        sha(queue_path),

    "prioritized_review_queue_sha256":
        sha(priority_path),

    "visual_qa_completed": False,
    "final_mask_algorithm_frozen": False,

    "internal_test_images_opened": 0,
    "target_images_opened": 0,

    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False
}

report_path = OUT / "mask_generation_report.json"

report_path.write_text(
    json.dumps(report, indent=4)
)

checkpoint = {
    "cell": 48,
    "stage": "02",
    "run_id": RUN,
    "mask_run": str(OUT.relative_to(ROOT)),
    "pilot_run": str(PILOT.relative_to(ROOT)),
    "mask_generation_report_sha256": sha(report_path),
    "numerical_reproduction_pass": reproduction_match,
    "next_task": "Focused visual mask QA",
    "pending_visual_reviews": len(queue),
    "test_data_locked": True
}

(ROOT / "stage02_recovery_checkpoint.json").write_text(
    json.dumps(checkpoint, indent=4)
)

# =================================================
# 14. IMMEDIATE BACKUP
# =================================================

BACKUP = WORK / (
    f"BI-EDE_Stage02_Recovery_Cell48_{RUN}.zip"
)

source_files = sorted(
    p for p in ROOT.rglob("*")
    if p.is_file()
)

print("\nCREATING IMMEDIATE BACKUP")

with zipfile.ZipFile(
    BACKUP,
    "x",
    compression=zipfile.ZIP_STORED,
    allowZip64=True
) as z:

    for i, path in enumerate(
        source_files, start=1
    ):

        z.write(
            path,
            path.relative_to(ROOT)
        )

        if i % 500 == 0:
            print(
                f"Archived: {i}/{len(source_files)}",
                flush=True
            )

# =================================================
# 15. VERIFY BACKUP
# =================================================

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    names = z.namelist()

    assert len(names) == len(source_files)

    archived_masks = [
        n for n in names
        if "/foreground_masks/" in n
        and n.endswith(".png")
    ]

    assert len(archived_masks) == 2504

    for r in results.itertuples(index=False):

        member = str(
            (OUT / r.mask_path).relative_to(ROOT)
        )

        assert hashlib.sha256(
            z.read(member)
        ).hexdigest() == r.mask_sha256

checksum = sha(BACKUP)

checksum_path = Path(
    str(BACKUP) + ".sha256"
)

checksum_path.write_text(
    f"{checksum}  {BACKUP.name}\n"
)

# =================================================
# 16. FINAL OUTPUT
# =================================================

print("\nMASK QUALITY SUMMARY")
print(summary.round(4).to_string(index=False))

print("\nREVIEW PRIORITIES")

for key in sorted(priority_counts):
    print(key, ":", priority_counts[key])

print("\nRECOVERY BACKUP")

print("Backup:", BACKUP)
print("Archived files:", len(names))
print("Archived masks:", len(archived_masks))

print(
    "Backup size MiB:",
    round(BACKUP.stat().st_size / 2**20, 2)
)

print("SHA256:", checksum)
print("Checksum file:", checksum_path)

print("ZIP integrity: PASS")
print("Archived mask checksums: PASS")

print("\nOutput directory:", OUT)

print("\nSTATUS: CELL 48 COMPLETE")

print(
    "NUMERICAL REPRODUCTION:",
    "PASS" if reproduction_match else "REVIEW REQUIRED"
)

print("BACKUP: VERIFIED")
print("VISUAL QA: PENDING")
print("TEST DATA: LOCKED")
