
# BI-EDE | Stage 02 | Scientific Cell 66
# Source-only Disease-Preserving Compositing Pilot

import cv2
import json
import hashlib
import zipfile
import pandas as pd
import numpy as np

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

BG = ROOT / (
    "background_banks/"
    "20261130T065405_677016Z/development"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "compositing_pilot" / RUN

SEED = 42

cv2.setNumThreads(1)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# =============================================
# 1. Verify existing evidence
# =============================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

checkpoint = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

decision_path = QA / "mask_review_decisions.csv"

assert sha(decision_path) == (
    checkpoint["decision_sha256"]
)

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

assert sha(DATA / "manifest.csv") == report[
    "development_manifest_sha256"
]

manifest = pd.read_csv(
    DATA / "manifest.csv"
).set_index("file_id")

queue = pd.read_csv(
    queue_path, keep_default_na=False
)

decisions = pd.read_csv(
    decision_path, keep_default_na=False
)

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1078,
    "D": 117,
    "A": 111,
    "B": 21
}

bg_archive = Path(
    "/kaggle/working/"
    "BI-EDE_Development_BG_20261130T065405_677016Z.zip"
)

assert bg_archive.exists(), "Restore Cell65 development backup"

assert sha(bg_archive) == (
    "2ee26dac7ff09f9bdb88e3c2370a5ee3b"
    "3bccc4f11e1129fe0513a6a268e5dcd"
)

bg_manifest_path = BG / "background_bank_manifest.csv"

banks = pd.read_csv(bg_manifest_path)

assert len(banks) == 384

assert banks["bank"].value_counts().to_dict() == {
    "train": 192,
    "selection_challenge": 96,
    "fusion_challenge": 96
}

assert banks["sha256"].is_unique
assert banks["pixel_sha256"].is_unique

assert banks["class_assignment"].eq("none").all()

# Verify every development background file

for r in banks.itertuples(index=False):
    assert sha(BG / r.relative_path) == r.sha256

print("Development backgrounds: 384/384 verified")
print("Previous QA evidence: PASS")
print("Development-only isolation: PASS")

# =============================================
# 2. Select accepted training masks
# =============================================

merged = queue.drop(
    columns=["decision", "review_notes"],
    errors="ignore"
).merge(
    decisions[["review_id", "file_id", "decision"]],
    on=["review_id", "file_id"],
    validate="one_to_one"
)

assert len(merged) == 1327

rng = np.random.default_rng(SEED)

samples = []

for cid in [0, 1, 2]:

    eligible = merged.loc[
        merged["class_id"].eq(cid)
        & merged["partition"].eq("train")
        & merged["decision"].eq("A")
        & merged["random_qa_sample"].eq(True)
    ].sort_values("file_id")

    assert len(eligible) >= 3

    chosen = rng.choice(
        len(eligible),
        size=3,
        replace=False
    )

    samples.append(
        eligible.iloc[chosen]
    )

sample = pd.concat(
    samples, ignore_index=True
)

assert len(sample) == 9
assert sample["file_id"].is_unique
assert sample["decision"].eq("A").all()
assert sample["partition"].eq("train").all()

assert manifest.loc[
    sample["file_id"], "proposed_split"
].eq("train").all()

print("Accepted training masks selected: 9")

# =============================================
# 3. Select shared background assets
# =============================================

families = ["neutral", "soil", "vegetation"]

backgrounds = {}

for family in families:

    pool = banks.loc[
        banks["bank"].eq("train")
        & banks["family"].eq(family)
    ].sort_values("asset_id")

    row = pool.iloc[rng.integers(len(pool))]

    with Image.open(BG / row["relative_path"]) as im:

        backgrounds[family] = (
            row["asset_id"],
            im.convert("RGB")
        )

OUT.mkdir(parents=True, exist_ok=False)

# =============================================
# 4. Generate and verify composites
# =============================================

records = []

for cid, frame in sample.groupby("class_id"):

    sheet = Image.new(
        "RGB", (1280, 900), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(frame.itertuples(index=False)):

        src = DATA / r.relative_path
        mask_path = MASK_RUN / r.mask_path

        assert sha(src) == manifest.loc[r.file_id, "sha256"]
        assert sha(mask_path) == r.mask_sha256

        with Image.open(src) as im:
            original = ImageOps.exif_transpose(im).convert("RGB")

        with Image.open(mask_path) as im:
            mask = np.asarray(im.convert("L")) > 0

        rgb = np.asarray(original)

        assert rgb.shape[:2] == mask.shape
        assert mask.any() and not mask.all()

        # Boundary measurement only.
        # Eroded mask is NOT used for compositing.

        radius = max(
            1, round(min(mask.shape) * 0.003)
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2*radius+1, 2*radius+1)
        )

        interior = cv2.erode(
            mask.astype(np.uint8),
            kernel,
            borderType=cv2.BORDER_REPLICATE
        ).astype(bool)

        boundary = mask & ~interior

        assert interior.any()
        assert boundary.any()

        y = i * 300

        draw.text(
            (8, y+5),
            f"{r.file_id} | {r.canonical_label}",
            fill="black"
        )

        view = original.copy()
        view.thumbnail((305, 240))

        draw.text(
            (8, y+25), "Original", fill="black"
        )

        sheet.paste(view, (8, y+45))

        for j, family in enumerate(families):

            asset_id, bg = backgrounds[family]

            # Aspect-preserving background fitting.
            fitted_bg = ImageOps.fit(
                bg,
                original.size,
                method=Image.Resampling.BILINEAR
            )

            composite = np.array(fitted_bg)

            # Hard-mask pilot:
            # preserve ALL retained foreground pixels.
            composite[mask] = rgb[mask]

            interior_equal = np.array_equal(
                composite[interior],
                rgb[interior]
            )

            boundary_equal = np.array_equal(
                composite[boundary],
                rgb[boundary]
            )

            foreground_equal = np.array_equal(
                composite[mask],
                rgb[mask]
            )

            assert interior_equal
            assert boundary_equal
            assert foreground_equal

            changed_background = int(
                np.any(
                    composite[~mask] != rgb[~mask],
                    axis=1
                ).sum()
            )

            assert changed_background > 0

            # Measure retained near-white boundary pixels.
            # This is a halo indicator, NOT proof of error.

            boundary_pixels = composite[boundary]

            near_white_fraction = float(
                (boundary_pixels.min(axis=1) >= 235).mean()
            )

            records.append({
                "file_id": r.file_id,
                "review_id": r.review_id,
                "canonical_label": r.canonical_label,
                "partition": "train",
                "background_family": family,
                "background_asset_id": asset_id,
                "mask_sha256": r.mask_sha256,
                "foreground_pixels": int(mask.sum()),
                "interior_pixels": int(interior.sum()),
                "boundary_pixels": int(boundary.sum()),
                "boundary_radius_px": radius,
                "foreground_exact_match": foreground_equal,
                "interior_exact_match": interior_equal,
                "boundary_exact_match": boundary_equal,
                "foreground_mae": 0.0,
                "interior_mae": 0.0,
                "boundary_mae": 0.0,
                "changed_background_pixels": changed_background,
                "near_white_boundary_fraction": near_white_fraction,
                "visual_qa": "pending"
            })

            view = Image.fromarray(composite)
            view.thumbnail((305, 240))

            x = (j + 1) * 320 + 8

            draw.text(
                (x, y+25),
                family,
                fill="black"
            )

            sheet.paste(view, (x, y+45))

            del composite, fitted_bg, boundary_pixels

        del rgb, mask, interior, boundary, original

    path = OUT / f"compositing_pilot_class_{cid}.png"
    sheet.save(path)

    print("Saved:", path.name, flush=True)

# =============================================
# 5. Numerical verification
# =============================================

results = pd.DataFrame(records)

assert len(results) == 27

assert results.groupby("file_id").size().eq(3).all()

assert results["foreground_exact_match"].all()
assert results["interior_exact_match"].all()
assert results["boundary_exact_match"].all()

summary = results.groupby(
    "canonical_label"
).agg(
    original_images=("file_id", "nunique"),
    composites=("file_id", "count"),
    foreground_mae=("foreground_mae", "max"),
    interior_mae=("interior_mae", "max"),
    boundary_mae=("boundary_mae", "max"),
    mean_near_white_boundary=(
        "near_white_boundary_fraction", "mean"
    ),
    maximum_near_white_boundary=(
        "near_white_boundary_fraction", "max"
    )
)

print("\nCOMPOSITING PILOT SUMMARY")
print(summary.round(6).to_string())

print("\nForeground preservation: 27/27 PASS")
print("Interior preservation: 27/27 PASS")
print("Boundary preservation: 27/27 PASS")

results_path = OUT / "compositing_pilot_results.csv"

results.to_csv(results_path, index=False)

summary.to_csv(
    OUT / "compositing_pilot_summary.csv"
)

config = {
    "cell": 66,
    "run_id": RUN,
    "seed": SEED,
    "sampling": "accepted_random_training_masks",
    "source_images": 9,
    "composites": 27,
    "method": "hard_mask_native_resolution",
    "background_selection": "shared_assets_across_classes",
    "alpha_feathering": False,
    "foreground_pixel_preservation_pass": True,
    "visual_qa_complete": False,
    "full_mask_qa_complete": False,
    "original_images_modified": False,
    "original_masks_modified": False,
    "diagnostic_backgrounds_opened": 0,
    "internal_test_images_opened": 0,
    "target_images_opened": 0,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "results_sha256": sha(results_path)
}

(OUT / "compositing_pilot_config.json").write_text(
    json.dumps(config, indent=4)
)

# =============================================
# 6. Immediate compact backup
# =============================================

backup = Path(
    f"/kaggle/working/BI-EDE_Cell66_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):

        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 66 COMPLETE")
print("COMPOSITES GENERATED: 27")
print("FOREGROUND PIXEL PRESERVATION: PASS")
print("COMPOSITING VISUAL QA: PENDING")
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")
