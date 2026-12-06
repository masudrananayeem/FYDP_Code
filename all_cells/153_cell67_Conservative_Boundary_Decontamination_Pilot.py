# BI-EDE | Stage 02 | Scientific Cell 67
# Conservative Boundary Decontamination Pilot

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

BG = ROOT / (
    "background_banks/"
    "20261130T065405_677016Z/development"
)

PILOT = ROOT / (
    "compositing_pilot/20261130T065914_068639Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "boundary_pilot" / RUN

cv2.setNumThreads(1)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify evidence and isolation

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

config = json.loads(
    (PILOT / "compositing_pilot_config.json").read_text()
)

results_path = PILOT / "compositing_pilot_results.csv"

assert sha(results_path) == config["results_sha256"]

pilot = pd.read_csv(results_path)

assert len(pilot) == 27
assert pilot["file_id"].nunique() == 9
assert pilot["partition"].eq("train").all()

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
    queue_path
).set_index("file_id")

banks = pd.read_csv(
    BG / "background_bank_manifest.csv"
).set_index("asset_id")

assert banks.index.is_unique

OUT.mkdir(parents=True, exist_ok=False)

print("Previous compositing evidence: PASS")
print("Development-only isolation: PASS")

# 2. Fixed candidate parameters

ALPHA = 0.75
MIN_RGB = 235
MAX_CHROMA = 20

records = []

# 3. Evaluate the same 27 composites

for cls, frame in pilot.groupby("canonical_label"):

    sheet = Image.new(
        "RGB", (1280, 1050), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (fid, views) in enumerate(
        frame.groupby("file_id", sort=True)
    ):

        q = queue.loc[fid]
        src = DATA / q["relative_path"]
        mp = MASK_RUN / q["mask_path"]

        assert manifest.loc[fid, "proposed_split"] == "train"
        assert sha(src) == manifest.loc[fid, "sha256"]
        assert sha(mp) == q["mask_sha256"]

        with Image.open(src) as im:
            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        with Image.open(mp) as im:
            mask = np.asarray(im.convert("L")) > 0

        rgb = np.asarray(original)

        assert rgb.shape[:2] == mask.shape

        radius = int(views["boundary_radius_px"].iloc[0])

        assert views["boundary_radius_px"].eq(radius).all()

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

        # Identify exterior-connected background.
        # Internal holes are not eligible for blending.

        exterior = np.pad(
            (~mask).astype(np.uint8),
            1,
            constant_values=1
        )

        cv2.floodFill(exterior, None, (0, 0), 2)

        exterior = exterior[1:-1, 1:-1] == 2

        exterior_near = cv2.dilate(
            exterior.astype(np.uint8),
            kernel
        ).astype(bool)

        lo = rgb.min(axis=2)
        chroma = rgb.max(axis=2) - lo

        eligible = (
            boundary
            & exterior_near
            & (lo >= MIN_RGB)
            & (chroma <= MAX_CHROMA)
        )

        assert not np.any(eligible & interior)

        for r in views.itertuples(index=False):

            assert q["mask_sha256"] == r.mask_sha256
            assert int(boundary.sum()) == r.boundary_pixels

            bg = banks.loc[r.background_asset_id]

            assert bg["bank"] == "train"
            assert bg["family"] == r.background_family

            bp = BG / bg["relative_path"]

            assert sha(bp) == bg["sha256"]

            with Image.open(bp) as im:
                fitted = np.array(
                    ImageOps.fit(
                        im.convert("RGB"),
                        original.size,
                        method=Image.Resampling.BILINEAR
                    )
                )

            hard = fitted.copy()
            hard[mask] = rgb[mask]

            candidate = hard.copy()

            candidate[eligible] = np.rint(
                ALPHA * rgb[eligible]
                + (1-ALPHA) * fitted[eligible]
            ).astype(np.uint8)

            changed = np.any(
                candidate != hard,
                axis=2
            )

            # Safety invariants

            assert not np.any(changed & ~eligible)

            assert np.array_equal(
                candidate[interior],
                rgb[interior]
            )

            assert np.array_equal(
                candidate[mask & ~eligible],
                rgb[mask & ~eligible]
            )

            assert np.array_equal(
                candidate[~mask],
                hard[~mask]
            )

            before = (
                hard[boundary].min(axis=1) >= 235
            ).mean()

            after = (
                candidate[boundary].min(axis=1) >= 235
            ).mean()

            boundary_mae = np.abs(
                candidate[boundary].astype(np.float32)
                - rgb[boundary].astype(np.float32)
            ).mean()

            records.append({
                "file_id": fid,
                "canonical_label": cls,
                "background_family": r.background_family,
                "background_asset_id": r.background_asset_id,
                "eligible_boundary_pixels": int(
                    eligible.sum()
                ),
                "changed_pixels": int(changed.sum()),
                "changed_foreground_fraction": float(
                    changed.sum() / mask.sum()
                ),
                "interior_mae": 0.0,
                "boundary_mae": float(boundary_mae),
                "near_white_before": float(before),
                "near_white_after": float(after),
                "interior_preserved": True,
                "visual_qa": "pending"
            })

            # Soil comparison sheet only.
            # Numerical verification covers all families.

            if r.background_family == "soil":

                marked = hard.copy()
                marked[changed] = [255, 0, 180]

                y = i * 350

                draw.text(
                    (8, y+5),
                    f"{fid} | {cls} | "
                    f"Changed pixels: {changed.sum()}",
                    fill="black"
                )

                for j, (arr, title) in enumerate(zip(
                    [hard, candidate, marked],
                    [
                        "Hard mask",
                        "Boundary candidate",
                        "Modified pixels"
                    ]
                )):

                    view = Image.fromarray(arr)
                    view.thumbnail((410, 300))

                    x = j * 425 + 8

                    draw.text(
                        (x, y+25),
                        title,
                        fill="black"
                    )

                    sheet.paste(view, (x, y+45))

            del fitted, hard, candidate, changed

        del rgb, mask, interior, boundary

    name = cls.replace(" ", "_")

    path = OUT / f"boundary_pilot_{name}.png"

    sheet.save(path)

    print("Saved:", path.name, flush=True)

# 4. Numerical summary

results = pd.DataFrame(records)

assert len(results) == 27
assert results["interior_preserved"].all()

summary = results.groupby(
    "canonical_label"
).agg(
    composites=("file_id", "count"),
    interior_mae=("interior_mae", "max"),
    mean_boundary_mae=("boundary_mae", "mean"),
    near_white_before=("near_white_before", "mean"),
    near_white_after=("near_white_after", "mean"),
    max_foreground_change=(
        "changed_foreground_fraction", "max"
    )
)

results.to_csv(
    OUT / "boundary_pilot_results.csv",
    index=False
)

summary.to_csv(
    OUT / "boundary_pilot_summary.csv"
)

print("\nBOUNDARY PILOT SUMMARY")
print(summary.round(6).to_string())

print("\nInterior preservation: 27/27 PASS")
print("Changes restricted to eligible boundary: PASS")

# 5. Save configuration and limitations

checkpoint = {
    "cell": 67,
    "run_id": RUN,
    "composites": 27,
    "source_images": 9,
    "foreground_alpha": ALPHA,
    "minimum_rgb": MIN_RGB,
    "maximum_chroma": MAX_CHROMA,
    "exterior_connected_only": True,
    "interior_preservation_pass": True,
    "hard_mask_visual_fringes_observed": True,
    "candidate_visual_qa_complete": False,
    "boundary_method_frozen": False,
    "original_masks_modified": False,
    "full_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "results_sha256": sha(
        OUT / "boundary_pilot_results.csv"
    )
}

(OUT / "boundary_pilot_config.json").write_text(
    json.dumps(checkpoint, indent=4)
)

# 6. Immediate backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell67_{RUN}.zip"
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

print("\nSTATUS: CELL 67 COMPLETE")
print("BOUNDARY CANDIDATES: EVALUATED")
print("INTERIOR PRESERVATION: PASS")
print("VISUAL VALIDATION: PENDING")
print("TEST DATA: LOCKED")
