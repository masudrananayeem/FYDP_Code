
# BI-EDE | Stage 02 | Scientific Cell 61
# Accelerated P2 and P3 Visual QA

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

OUT = ROOT / "bulk_visual_qa" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify existing artifacts

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == (
    report["prioritized_review_queue_sha256"]
)

assert sha(DATA / "manifest.csv") == (
    report["development_manifest_sha256"]
)

queue = pd.read_csv(
    queue_path, keep_default_na=False
)

manifest = pd.read_csv(
    DATA / "manifest.csv"
).set_index("file_id")

decision_path = QA / "mask_review_decisions.csv"

assert decision_path.exists(), (
    "Restore Cell60 backup first"
)

checkpoint = json.loads(
    (QA / "cell60_checkpoint.json").read_text()
)

assert sha(decision_path) == checkpoint["decision_sha256"]

decisions = pd.read_csv(
    decision_path, keep_default_na=False
)

assert len(queue) == len(decisions) == 1327

assert queue["review_id"].is_unique
assert decisions["review_id"].is_unique

assert (
    queue.set_index("review_id")["file_id"].sort_index()
    .equals(
        decisions.set_index("review_id")["file_id"].sort_index()
    )
)

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1174,
    "D": 105,
    "A": 28,
    "B": 20
}

print("Existing QA evidence: PASS")
print("Development input isolation: PASS")

# 2. Select next 96 pending reviews

pending_ids = set(
    decisions.loc[
        decisions["decision"].eq("pending"),
        "review_id"
    ]
)

pending = queue.loc[
    queue["review_id"].isin(pending_ids)
].copy()

p3 = pending.loc[
    pending["review_priority"].str.startswith("P3_")
].sort_values("review_order")

p2 = pending.loc[
    pending["review_priority"].str.startswith("P2_")
].sort_values(
    ["random_qa_sample", "review_order"],
    ascending=[False, True]
).head(43)

assert len(p3) == 53
assert len(p2) == 43

sample = pd.concat(
    [p3, p2],
    ignore_index=True
)

assert len(sample) == 96
assert sample["review_id"].is_unique

OUT.mkdir(parents=True, exist_ok=False)

print("\nSELECTED REVIEWS")
print("P3 random sample:", len(p3))
print("P2 border contact:", len(p2))

# 3. Generate sheets without notebook display

BATCH_SIZE = 12
records = []

for start in range(0, len(sample), BATCH_SIZE):

    frame = sample.iloc[start:start+BATCH_SIZE]

    sheet_id = start // BATCH_SIZE + 1

    sheet = Image.new(
        "RGB", (1280, 1710), "#eeeeee"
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

        assert mask.shape == rgb.shape[:2]

        overlay = rgb.copy()

        overlay[~mask] = (
            0.25 * overlay[~mask]
            + 0.75 * np.array([210, 100, 210])
        ).astype(np.uint8)

        overlay_img = Image.fromarray(overlay)

        original.thumbnail((305, 220))
        overlay_img.thumbnail((305, 220))

        x = (i % 2) * 640
        y = (i // 2) * 285

        draw.rectangle(
            (x+2, y+2, x+637, y+282),
            outline="#999999"
        )

        draw.text(
            (x+8, y+6),
            f"{r.review_id} | {r.file_id} | {r.canonical_label}",
            fill="black"
        )

        draw.text(
            (x+8, y+22),
            "Original | Mask overlay",
            fill="black"
        )

        sheet.paste(original, (x+8, y+42))
        sheet.paste(overlay_img, (x+325, y+42))

        draw.text(
            (x+8, y+266),
            str(r.flags) or "Random QA sample",
            fill="black"
        )

        records.append({
            "sheet": sheet_id,
            "position": i+1,
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "priority": r.review_priority,
            "mask_sha256": r.mask_sha256,
            "decision": "pending"
        })

        del rgb, mask, overlay, original, overlay_img

    path = OUT / f"Bulk_QA_61_{sheet_id:02d}.png"

    sheet.save(path)

    del sheet

    print("Saved:", path.name, flush=True)

# 4. Save exact review ID mapping

worksheet = pd.DataFrame(records)

assert len(worksheet) == 96
assert worksheet["review_id"].is_unique

assert set(worksheet["review_id"]) == set(sample["review_id"])

worksheet_path = OUT / "bulk_qa_worksheet.csv"

worksheet.to_csv(worksheet_path, index=False)

# Print IDs to avoid transcription errors

print("\nEXACT REVIEW ID MAPPING")

for sheet_id, frame in worksheet.groupby("sheet"):

    print(f"Sheet {sheet_id:02d}:")

    print(", ".join(frame["review_id"]))

# 5. Save checkpoint

config = {
    "cell": 61,
    "run_id": RUN,
    "prepared_reviews": 96,
    "p3_reviews": 53,
    "p2_reviews": 43,
    "contact_sheets": 8,
    "completed_new_reviews": 0,
    "previous_decisions_sha256": sha(decision_path),
    "worksheet_sha256": sha(worksheet_path),
    "masks_modified": 0,
    "stage02_quality_gate_passed": False,
    "internal_test_images_opened": 0,
    "target_images_opened": 0
}

(OUT / "checkpoint.json").write_text(
    json.dumps(config, indent=4)
)

# 6. Immediate backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell61_{RUN}.zip"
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

    z.write(
        QA / "cell60_checkpoint.json",
        "previous_qa/cell60_checkpoint.json"
    )

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 61 COMPLETE")
print("PREPARED REVIEWS: 96")
print("CONTACT SHEETS: 8")
print("TEST DATA: LOCKED")
