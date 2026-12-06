# BI-EDE | Scientific Cell 57
# Removed Component Safety Review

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

MASK_RUN = BASE / (
    "bi-ede-stage02-mask-recovery/"
    "development_masks/20261130T044749_526056Z"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

PILOT = ROOT / (
    "mask_repair_pilot/20261130T061242_489765Z"
)

OUT = ROOT / "repair_component_qa"
OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert (PILOT / "repair_pilot_results.csv").exists(), (
    "Restore Cell56 backup first"
)

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

quality_path = MASK_RUN / "mask_quality_report.csv"

assert sha(quality_path) == report[
    "mask_quality_report_sha256"
]

assert sha(DATA / "manifest.csv") == report[
    "development_manifest_sha256"
]

assert all(
    p.is_relative_to(DATA)
    or p.is_relative_to(MASK_RUN.parents[1])
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

quality = pd.read_csv(quality_path).set_index("file_id")

manifest = pd.read_csv(
    DATA / "manifest.csv"
).set_index("file_id")

pilot = pd.read_csv(
    PILOT / "repair_pilot_results.csv"
)

assert len(pilot) == 18

changed = pilot.loc[pilot["mask_changed"]].copy()

assert len(changed) == 13
assert changed["removed_components"].sum() == 67
assert changed["partition"].eq("train").all()

print("Pilot metadata: PASS")
print("Changed masks: 13")
print("Expected removed components: 67")

cv2.setNumThreads(1)

tiles = []
records = []

# Inspect only removed components

for r in changed.itertuples(index=False):

    q = quality.loc[r.file_id]
    src = manifest.loc[r.file_id]

    source_path = DATA / q["relative_path"]
    old_path = MASK_RUN / q["mask_path"]

    new_path = (
        PILOT / "candidate_masks" / f"{r.file_id}.png"
    )

    assert sha(source_path) == src["sha256"]
    assert sha(old_path) == r.original_mask_sha256
    assert sha(new_path) == r.candidate_mask_sha256

    with Image.open(source_path) as im:
        rgb = np.asarray(
            ImageOps.exif_transpose(im).convert("RGB")
        )

    with Image.open(old_path) as im:
        old = np.asarray(im.convert("L")) > 0

    with Image.open(new_path) as im:
        new = np.asarray(im.convert("L")) > 0

    assert old.shape == new.shape == rgb.shape[:2]
    assert not np.any(new & ~old)

    removed = old & ~new

    assert int(removed.sum()) == r.removed_pixels

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        removed.astype(np.uint8),
        connectivity=8
    )

    assert n - 1 == r.removed_components

    H, W = old.shape

    for component in range(1, n):

        x, y, w, h, area = map(
            int, stats[component]
        )

        pad = max(32, int(max(w, h) * 0.6))

        x0 = max(0, x-pad)
        y0 = max(0, y-pad)
        x1 = min(W, x+w+pad)
        y1 = min(H, y+h+pad)

        crop = rgb[y0:y1, x0:x1].copy()

        region = (
            labels[y0:y1, x0:x1] == component
        )

        marked = crop.copy()

        marked[region] = (
            0.3 * marked[region]
            + 0.7 * np.array([255, 0, 180])
        ).astype(np.uint8)

        component_id = f"RC_{len(records)+1:03d}"

        tile = Image.new(
            "RGB", (440, 210), "#eeeeee"
        )

        draw = ImageDraw.Draw(tile)

        draw.text(
            (5, 5),
            f"{component_id} | {r.file_id} | {area}px",
            fill="black"
        )

        for j, arr in enumerate([crop, marked]):

            view = Image.fromarray(arr)
            original_w, original_h = view.size

            view.thumbnail((210, 165))

            ox = j * 220 + 5
            oy = 38

            tile.paste(view, (ox, oy))

            sx = view.width / original_w
            sy = view.height / original_h

            draw.rectangle(
                (
                    ox + (x-x0)*sx - 2,
                    oy + (y-y0)*sy - 2,
                    ox + (x+w-x0)*sx + 2,
                    oy + (y+h-y0)*sy + 2
                ),
                outline="red",
                width=1
            )

            draw.text(
                (ox, 22),
                ["Original", "Removed pixels"][j],
                fill="black"
            )

        tiles.append(tile)

        records.append({
            "component_id": component_id,
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "removed_pixels": area,
            "bbox_x": x,
            "bbox_y": y,
            "bbox_width": w,
            "bbox_height": h,
            "safety_decision": "pending"
        })

assert len(records) == 67

# Save review sheets, 12 components per sheet

sheets = []

for start in range(0, len(tiles), 12):

    batch = tiles[start:start+12]

    rows = (len(batch)+1)//2

    sheet = Image.new(
        "RGB", (880, rows*210), "white"
    )

    for i, tile in enumerate(batch):

        sheet.paste(
            tile,
            ((i % 2)*440, (i // 2)*210)
        )

    path = OUT / (
        f"removed_components_{start//12+1:02d}.png"
    )

    sheet.save(path)
    sheets.append(path)

    print("Saved:", path.name)

# Save review queue

review_path = OUT / "component_safety_review.csv"

pd.DataFrame(records).to_csv(
    review_path, index=False
)

checkpoint = {
    "cell": 57,
    "pilot_images": 18,
    "changed_masks": 13,
    "removed_components": 67,
    "component_safety_reviews_pending": 67,
    "candidate_masks_approved": 0,
    "automatic_repair_authorized": False,
    "original_masks_modified": False,
    "stage02_quality_gate_passed": False,
    "component_review_sha256": sha(review_path)
}

checkpoint_path = OUT / "checkpoint.json"

checkpoint_path.write_text(
    json.dumps(checkpoint, indent=4)
)

# Immediate backup

run = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

backup = Path(
    f"/kaggle/working/BI-EDE_Cell57_{run}.zip"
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
print("Components prepared:", len(records))
print("Contact sheets:", len(sheets))
print("STATUS: CELL 57 COMPLETE")
print("ORIGINAL MASKS: UNCHANGED")
print("TEST DATA: LOCKED")
