# BI-EDE | Stage 02 | Scientific Cell 63
# Focused Random Mask Reinspection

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

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "random_focused_qa" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify previous evidence

decision_path = QA / "mask_review_decisions.csv"

checkpoint = json.loads(
    (QA / "cell62_checkpoint.json").read_text()
)

assert sha(decision_path) == checkpoint["decision_sha256"]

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

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

queue = pd.read_csv(queue_path, keep_default_na=False)

decisions = pd.read_csv(
    decision_path, keep_default_na=False
)

manifest = pd.read_csv(
    DATA / "manifest.csv"
).set_index("file_id")

assert len(queue) == len(decisions) == 1327

merged = queue.merge(
    decisions[[
        "review_id", "file_id",
        "decision", "review_notes"
    ]],
    on=["review_id", "file_id"],
    validate="one_to_one"
)

assert len(merged) == 1327

print("Previous QA evidence: PASS")
print("Development input isolation: PASS")

# 2. Select unresolved random cases

sample = merged.loc[
    merged["random_qa_sample"].eq(True)
    & merged["decision"].isin(["B", "D"])
].sort_values(
    ["class_id", "file_id"]
).reset_index(drop=True)

assert len(sample) == 30
assert sample["partition"].eq("train").all()

assert sample["decision"].value_counts().to_dict() == {
    "D": 27,
    "B": 3
}

print("\nUNRESOLVED RANDOM CASES")

print(pd.crosstab(
    sample["canonical_label"],
    sample["decision"]
).to_string())

OUT.mkdir(parents=True, exist_ok=False)

# 3. Generate zoomed comparisons

records = []
BATCH_SIZE = 5

for start in range(0, len(sample), BATCH_SIZE):

    frame = sample.iloc[start:start+BATCH_SIZE]

    sheet_id = start // BATCH_SIZE + 1

    sheet = Image.new(
        "RGB", (1280, len(frame)*400), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(frame.itertuples(index=False)):

        source_path = DATA / r.relative_path
        mask_path = MASK_RUN / r.mask_path

        assert sha(source_path) == (
            manifest.loc[r.file_id, "sha256"]
        )

        assert sha(mask_path) == r.mask_sha256

        with Image.open(source_path) as im:
            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        with Image.open(mask_path) as im:
            mask_img = im.convert("L")

        assert original.size == mask_img.size

        # Zoom around retained foreground.
        # Include context around the mask boundary.

        bbox = mask_img.getbbox()

        assert bbox is not None

        x0, y0, x1, y1 = bbox
        W, H = original.size

        pad = max(
            32,
            int(max(x1-x0, y1-y0)*0.15)
        )

        crop_box = (
            max(0, x0-pad),
            max(0, y0-pad),
            min(W, x1+pad),
            min(H, y1+pad)
        )

        zoom = original.crop(crop_box)

        mask = np.asarray(
            mask_img.crop(crop_box)
        ) > 0

        rgb = np.asarray(zoom)

        overlay = rgb.copy()

        overlay[~mask] = (
            0.25 * overlay[~mask]
            + 0.75 * np.array([210, 100, 210])
        ).astype(np.uint8)

        overlay_img = Image.fromarray(overlay)

        zoom.thumbnail((615, 325))
        overlay_img.thumbnail((615, 325))

        y = i * 400

        draw.text(
            (8, y+5),
            f"{r.review_id} | {r.file_id} | "
            f"{r.canonical_label} | Previous: {r.decision}",
            fill="black"
        )

        draw.text(
            (8, y+24),
            str(r.review_notes)[:150],
            fill="black"
        )

        draw.text(
            (8, y+43), "Original zoom", fill="black"
        )

        draw.text(
            (648, y+43), "Mask overlay zoom", fill="black"
        )

        sheet.paste(zoom, (8, y+65))
        sheet.paste(overlay_img, (648, y+65))

        records.append({
            "sheet": sheet_id,
            "position": i+1,
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "previous_decision": r.decision,
            "previous_notes": r.review_notes,
            "crop_box": str(crop_box),
            "mask_sha256": r.mask_sha256,
            "reinspection_decision": "pending"
        })

    path = OUT / f"Random_Focused_{sheet_id:02d}.png"
    sheet.save(path)

    print("Saved:", path.name, flush=True)

# 4. Save worksheet and mapping

worksheet = pd.DataFrame(records)

assert len(worksheet) == 30
assert worksheet["review_id"].is_unique

worksheet_path = OUT / "reinspection_worksheet.csv"

worksheet.to_csv(worksheet_path, index=False)

print("\nEXACT REVIEW MAPPING")

for sid, frame in worksheet.groupby("sheet"):
    print(
        f"Sheet {sid:02d}:",
        ", ".join(frame["review_id"])
    )

summary = {
    "cell": 63,
    "run_id": RUN,
    "prepared_reinspections": 30,
    "previous_repair_cases": 3,
    "previous_uncertain_cases": 27,
    "previous_decisions_sha256": sha(decision_path),
    "worksheet_sha256": sha(worksheet_path),
    "masks_modified": 0,
    "reinspection_complete": False,
    "stage02_quality_gate_passed": False,
    "internal_test_images_opened": 0,
    "target_images_opened": 0
}

(OUT / "checkpoint.json").write_text(
    json.dumps(summary, indent=4)
)

# 5. Immediate backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell63_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):
        if p.is_file():
            z.write(p, p.name)

    z.write(
        decision_path,
        "previous_qa/mask_review_decisions.csv"
    )

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 63 COMPLETE")
print("FOCUSED REINSPECTIONS PREPARED: 30")
print("CONTACT SHEETS: 6")
print("ORIGINAL MASKS: UNCHANGED")
print("TEST DATA: LOCKED")
