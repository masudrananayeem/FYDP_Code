
# BI-EDE | Stage 02 | Scientific Cell 56
# Conservative Detached Component Repair Pilot

import cv2
import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from datetime import datetime, timezone

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"

REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

QA = ROOT / "visual_mask_qa"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "mask_repair_pilot" / RUN

SEED = 42

cv2.setNumThreads(1)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# ================================================
# 1. Verify source-only input isolation
# ================================================

assert all(
    p.is_relative_to(DATA)
    or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

report = json.loads(
    (MASK_RUN / "mask_generation_report.json")
    .read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == (
    report["prioritized_review_queue_sha256"]
)

assert sha(DATA / "manifest.csv") == (
    report["development_manifest_sha256"]
)

manifest = pd.read_csv(DATA / "manifest.csv")

source_hashes = manifest.set_index(
    "file_id"
)["sha256"].to_dict()

queue = pd.read_csv(
    queue_path,
    keep_default_na=False
)

assert len(queue) == 1327

print("Recovery metadata: PASS")
print("Development-only isolation: PASS")

# ================================================
# 2. Load previous review decisions
# ================================================

decision_path = QA / "mask_review_decisions.csv"

assert decision_path.exists(), (
    "Restore Cell55 decision backup first"
)

decisions = pd.read_csv(
    decision_path,
    keep_default_na=False
)

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1255,
    "D": 50,
    "B": 14,
    "A": 8
}

decision_lookup = decisions.set_index(
    "review_id"
)["decision"].to_dict()

queue["previous_decision"] = (
    queue["review_id"].map(decision_lookup)
)

print("Previous review decisions: PASS")

# ================================================
# 3. Training-only repair pilot sampling
# ================================================

rng = np.random.default_rng(SEED)

samples = []

for class_id in [0, 1, 2]:

    eligible = queue.loc[
        queue["partition"].eq("train")
        & queue["class_id"].eq(class_id)
        & queue["flags"].str.contains(
            "possible_small_remnants|multiple_components",
            regex=True
        )
    ].sort_values("file_id")

    assert len(eligible) >= 6

    chosen = []

    # Include previously reviewed repair cases
    # where available, but only from training.

    for status, limit in [("B", 2), ("D", 1)]:

        candidates = eligible.loc[
            eligible["previous_decision"].eq(status)
        ]

        count = min(limit, len(candidates))

        if count:

            ids = rng.choice(
                candidates["file_id"].to_numpy(),
                size=count,
                replace=False
            )

            chosen.extend(ids.tolist())

    remaining = eligible.loc[
        ~eligible["file_id"].isin(chosen)
    ]

    ids = rng.choice(
        remaining["file_id"].to_numpy(),
        size=6-len(chosen),
        replace=False
    )

    chosen.extend(ids.tolist())

    samples.append(
        eligible.set_index("file_id")
        .loc[chosen]
        .reset_index()
    )

sample = pd.concat(
    samples,
    ignore_index=True
)

assert len(sample) == 18
assert sample["file_id"].is_unique
assert sample["partition"].eq("train").all()

OUT.mkdir(parents=True, exist_ok=False)

CANDIDATES = OUT / "candidate_masks"

CANDIDATES.mkdir()

print("\nTraining-only repair samples: 18")

# ================================================
# 4. Prespecified conservative repair rules
# ================================================

RULES = {
    "maximum_component_image_fraction": 0.01,
    "maximum_component_foreground_fraction": 0.05,
    "minimum_neutral_pixel_fraction": 0.90,
    "neutral_minimum_rgb": 210,
    "neutral_maximum_chroma": 20,
    "minimum_allowed_rgb": 180,
    "maximum_allowed_chroma": 30
}

def repair_candidate(rgb, original_mask):

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            original_mask.astype(np.uint8),
            connectivity=8
        )
    )

    repaired = original_mask.copy()

    if n <= 1:
        return repaired, []

    main_component = int(
        np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        ) + 1
    )

    fg_pixels = int(original_mask.sum())

    component_records = []

    for component in range(1, n):

        if component == main_component:
            continue

        region = labels == component

        area = int(region.sum())

        pixels = rgb[region].astype(np.int16)

        lo = pixels.min(axis=1)
        chroma = pixels.max(axis=1) - lo

        neutral_fraction = float(
            (
                (lo >= RULES["neutral_minimum_rgb"])
                & (
                    chroma <=
                    RULES["neutral_maximum_chroma"]
                )
            ).mean()
        )

        small_enough = (
            area / original_mask.size
            <= RULES["maximum_component_image_fraction"]
            and area / fg_pixels
            <= RULES["maximum_component_foreground_fraction"]
        )

        neutral_enough = (
            neutral_fraction
            >= RULES["minimum_neutral_pixel_fraction"]

            and lo.min()
            >= RULES["minimum_allowed_rgb"]

            and chroma.max()
            <= RULES["maximum_allowed_chroma"]
        )

        remove = bool(
            small_enough and neutral_enough
        )

        if remove:
            repaired[region] = False

        component_records.append({
            "component": component,
            "area_pixels": area,
            "image_fraction": area / original_mask.size,
            "neutral_fraction": neutral_fraction,
            "candidate_removed": remove
        })

    # Safety invariants

    assert repaired[labels == main_component].all()

    assert not np.any(
        repaired & ~original_mask
    )

    return repaired, component_records

# ================================================
# 5. Run repair pilot
# ================================================

records = []
component_records = []

def make_overlay(rgb, mask):

    overlay = rgb.copy()

    overlay[~mask] = (
        0.25 * overlay[~mask]
        + 0.75 * np.array([210, 100, 210])
    ).astype(np.uint8)

    return Image.fromarray(overlay)

for class_id, frame in sample.groupby("class_id"):

    sheet = Image.new(
        "RGB", (1050, 1440), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

        image_path = DATA / r.relative_path

        mask_path = MASK_RUN / r.mask_path

        assert sha(image_path) == source_hashes[r.file_id]
        assert sha(mask_path) == r.mask_sha256

        with Image.open(image_path) as im:

            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        with Image.open(mask_path) as m:

            old_mask = np.asarray(
                m.convert("L")
            ) > 0

        rgb = np.asarray(original)

        assert old_mask.shape == rgb.shape[:2]
        assert old_mask.any()

        repaired, details = repair_candidate(
            rgb, old_mask
        )

        removed = old_mask & ~repaired

        removed_pixels = int(removed.sum())

        removed_fraction = (
            removed_pixels / old_mask.sum()
        )

        candidate_path = CANDIDATES / (
            f"{r.file_id}.png"
        )

        Image.fromarray(
            repaired.astype(np.uint8) * 255
        ).save(candidate_path)

        for item in details:

            component_records.append({
                "file_id": r.file_id,
                **item
            })

        records.append({
            "review_id": r.review_id,
            "file_id": r.file_id,
            "class_id": int(class_id),
            "canonical_label": r.canonical_label,
            "partition": r.partition,
            "previous_decision": r.previous_decision,
            "original_mask_sha256": r.mask_sha256,
            "candidate_mask_sha256": sha(candidate_path),
            "removed_pixels": removed_pixels,
            "removed_foreground_fraction": float(
                removed_fraction
            ),
            "removed_components": sum(
                x["candidate_removed"]
                for x in details
            ),
            "mask_changed": bool(removed_pixels > 0),
            "largest_component_preserved": True,
            "visual_approval": "pending"
        })

        # Three-column comparison
        # No notebook display

        views = [
            original.copy(),
            make_overlay(rgb, old_mask),
            make_overlay(rgb, repaired)
        ]

        y = i * 240

        draw.text(
            (8, y+5),
            f"{r.review_id} | {r.file_id} | "
            f"Removed FG={removed_fraction:.4%}",
            fill="black"
        )

        for j, (view, label) in enumerate(
            zip(views, [
                "Original",
                "Existing mask",
                "Repair candidate"
            ])
        ):

            view.thumbnail((330, 190))

            x = j * 350

            draw.text(
                (x+8, y+22),
                label,
                fill="black"
            )

            sheet.paste(
                view,
                (x+8, y+40)
            )

    sheet.save(
        OUT / f"repair_pilot_class_{class_id}.png"
    )

# ================================================
# 6. Save results
# ================================================

results = pd.DataFrame(records)

assert len(results) == 18

results.to_csv(
    OUT / "repair_pilot_results.csv",
    index=False
)

pd.DataFrame(component_records).to_csv(
    OUT / "component_repair_details.csv",
    index=False
)

summary = results.groupby(
    "canonical_label"
).agg(
    images=("file_id", "count"),
    changed_masks=("mask_changed", "sum"),
    removed_pixels=("removed_pixels", "sum"),
    removed_components=("removed_components", "sum"),
    maximum_removed_fraction=(
        "removed_foreground_fraction", "max"
    )
)

summary.to_csv(
    OUT / "repair_pilot_summary.csv"
)

config = {
    "cell": 56,
    "run_id": RUN,
    "seed": SEED,
    "sampling_partition": "train",
    "sampling_type": "targeted_flagged_pilot",
    "pilot_images": 18,
    "rules": RULES,
    "changed_masks": int(
        results["mask_changed"].sum()
    ),
    "original_masks_modified": False,
    "largest_component_preserved": True,
    "visual_validation_completed": False,
    "repair_algorithm_frozen": False,
    "stage02_quality_gate_passed": False,
    "internal_test_images_opened": 0,
    "target_images_opened": 0
}

(OUT / "repair_pilot_config.json").write_text(
    json.dumps(config, indent=4)
)

print("\nREPAIR PILOT SUMMARY")
print(summary.round(6).to_string())

print("\nPER-IMAGE RESULTS")

print(
    results[[
        "review_id",
        "file_id",
        "mask_changed",
        "removed_components",
        "removed_foreground_fraction"
    ]].to_string(index=False)
)

# ================================================
# 7. Immediate backup
# ================================================

backup = Path(
    f"/kaggle/working/"
    f"BI-EDE_Repair_Pilot_Cell56_{RUN}.zip"
)

with zipfile.ZipFile(
    backup,
    "x",
    zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():
            z.write(p, p.relative_to(OUT))

    z.write(
        decision_path,
        "previous_qa/mask_review_decisions.csv"
    )

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("ZIP integrity: PASS")

print("\nSTATUS: CELL 56 COMPLETE")
print("REPAIR CANDIDATES: GENERATED")
print("ORIGINAL MASKS: UNCHANGED")
print("VISUAL VALIDATION: PENDING")
print("TEST DATA: LOCKED")
