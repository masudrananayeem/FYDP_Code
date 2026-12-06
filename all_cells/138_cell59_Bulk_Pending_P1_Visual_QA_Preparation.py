
# BI-EDE | Stage 02 | Scientific Cell 59
# Bulk Pending P1 Visual QA Preparation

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

OUT = ROOT / "bulk_p1_review" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify input and recovery metadata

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

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

assert sha(DATA / "manifest.csv") == report[
    "development_manifest_sha256"
]

queue = pd.read_csv(
    queue_path, keep_default_na=False
)

manifest = pd.read_csv(
    DATA / "manifest.csv"
).set_index("file_id")

decision_path = QA / "mask_review_decisions.csv"

assert decision_path.exists(), (
    "Restore Cell55 QA backup first"
)

decisions = pd.read_csv(
    decision_path, keep_default_na=False
)

assert len(queue) == 1327
assert len(decisions) == 1327

assert queue["review_id"].is_unique
assert decisions["review_id"].is_unique

assert (
    queue.set_index("review_id")["file_id"].sort_index()
    .equals(
        decisions.set_index("review_id")["file_id"].sort_index()
    )
)

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1255,
    "D": 50,
    "B": 14,
    "A": 8
}

print("Recovery metadata: PASS")
print("Previous review records: PASS")
print("Development-only isolation: PASS")

# 2. Select all remaining P1 masks

pending_ids = set(
    decisions.loc[
        decisions["decision"].eq("pending"),
        "review_id"
    ]
)

pending = queue.loc[
    queue["review_priority"].str.startswith("P1_")
    & queue["review_id"].isin(pending_ids)
].sort_values("review_order").reset_index(drop=True)

assert len(pending) == 81

OUT.mkdir(parents=True, exist_ok=False)

print("\nRemaining P1 reviews:", len(pending))

# 3. Generate larger review batches

BATCH_SIZE = 12

CELL_W = 640
CELL_H = 285

sheets = []
records = []

for start in range(0, len(pending), BATCH_SIZE):

    frame = pending.iloc[start:start+BATCH_SIZE]

    batch_id = start // BATCH_SIZE + 1

    rows = (len(frame) + 1) // 2

    sheet = Image.new(
        "RGB",
        (CELL_W * 2, rows * CELL_H),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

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

        with Image.open(mask_path) as m:

            mask = np.asarray(
                m.convert("L")
            ) > 0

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

        x = (i % 2) * CELL_W
        y = (i // 2) * CELL_H

        draw.rectangle(
            (
                x+2, y+2,
                x+CELL_W-3,
                y+CELL_H-3
            ),
            outline="#999999"
        )

        draw.text(
            (x+8, y+6),
            f"{r.review_id} | {r.file_id} | "
            f"{r.canonical_label}",
            fill="black"
        )

        draw.text(
            (x+8, y+22),
            "Original | Mask overlay",
            fill="black"
        )

        sheet.paste(
            original, (x+8, y+42)
        )

        sheet.paste(
            overlay_img, (x+325, y+42)
        )

        draw.text(
            (x+8, y+266),
            str(r.flags)[:105],
            fill="black"
        )

        records.append({
            "sheet": batch_id,
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "partition": r.partition,
            "flags": r.flags,
            "mask_sha256": r.mask_sha256,
            "mask_version": "original",
            "decision": "pending"
        })

    path = OUT / (
        f"P1_remaining_{batch_id:02d}.png"
    )

    sheet.save(path)

    sheets.append(path)

    print(
        "Saved:", path.name,
        "| Images:", len(frame),
        flush=True
    )

# 4. Save review worksheet

worksheet = pd.DataFrame(records)

assert len(worksheet) == 81
assert worksheet["review_id"].is_unique

assert set(worksheet["review_id"]) == set(
    pending["review_id"]
)

worksheet_path = OUT / "p1_remaining_worksheet.csv"

worksheet.to_csv(
    worksheet_path, index=False
)

checkpoint = {
    "cell": 59,
    "run_id": RUN,
    "previous_initial_reviews": 72,
    "pending_p1_reviews": 81,
    "contact_sheets": len(sheets),
    "masks_modified": 0,
    "worksheet_sha256": sha(worksheet_path),
    "previous_decisions_sha256": sha(decision_path),
    "full_visual_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "internal_test_images_opened": 0,
    "target_images_opened": 0
}

checkpoint_path = OUT / "checkpoint.json"

checkpoint_path.write_text(
    json.dumps(checkpoint, indent=4)
)

# 5. Immediate backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell59_{RUN}.zip"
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
print("Prepared reviews:", len(worksheet))
print("Contact sheets:", len(sheets))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 59 COMPLETE")
print("REMAINING P1 SHEETS: READY")
print("TEST DATA: LOCKED")
