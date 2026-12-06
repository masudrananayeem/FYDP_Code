# BI-EDE | Stage 02 | Scientific Cell 74
# Targeted Repair Verification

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

PREV = ROOT / (
    "bulk_qa_completion/20261130T073436_226258Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "targeted_repair_qa" / RUN

cv2.setNumThreads(1)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify previous evidence

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

config = json.loads(
    (PREV / "bulk_qa_config.json").read_text()
)

for name, checksum in config["artifacts"].items():
    assert sha(PREV / name) == checksum, name

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

assert sha(DATA / "manifest.csv") == (
    report["development_manifest_sha256"]
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == (
    report["prioritized_review_queue_sha256"]
)

manifest = pd.read_csv(
    DATA / "manifest.csv"
).set_index("file_id")

queue = pd.read_csv(queue_path).set_index("file_id")

repairs = pd.read_csv(
    PREV / "repair_candidates.csv"
)

assert len(repairs) == 21
assert repairs["file_id"].is_unique

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

OUT.mkdir(parents=True, exist_ok=False)

# 2. Record visual findings

findings = {
    "0001": "Small upper remnant remains",
    "0050": "Visible detached remnant removed",
    "0155": "Small pale lower region remains",
    "0187": "Upper remnant removed; internal regions retained",
    "0199": "Unchanged upper pale fragment",
    "0201": "Visible detached specks removed",
    "0211": "Unchanged detached stem-like fragment",
    "0384": "Large pale lateral remnant remains",
    "0408": "Small detached speck reduced",
    "0411": "Visible lower remnant removed",
    "0117": "Large upper remnant remains",
    "0453": "Large lower remnant remains",
    "0455": "Detached speck reduced; focused verification required",
    "0460": "Visible lower remnant removed",
    "0541": "Visible detached remnant removed",
    "0629": "Large detached gray region remains",
    "0909": "Large upper-right remnant remains",
    "1032": "Lower gray remnant remains",
    "1037": "Large connected blue background remains",
    "1041": "Visible small lower remnant removed",
    "1104": "Visible detached remnant removed"
}

assert {
    "MASKQA_" + k for k in findings
} == set(repairs["review_id"])

components = []
records = []

def preview(im, size=(320, 260)):
    im = im.copy()
    im.thumbnail(size)
    return im

def overlay(rgb, mask):
    arr = rgb.copy()
    arr[~mask] = [220, 140, 220]
    return arr

# 3. Focused repair sheets

for start in range(0, len(repairs), 3):

    batch = repairs.iloc[start:start+3]

    sheet_number = start // 3 + 1

    sheet = Image.new(
        "RGB", (1350, len(batch)*330), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for pos, r in enumerate(
        batch.itertuples(index=False)
    ):

        q = queue.loc[r.file_id]
        s = manifest.loc[r.file_id]

        source_path = DATA / s["relative_path"]
        old_path = MASK_RUN / q["mask_path"]
        candidate_path = PREV / r.candidate_path

        assert sha(source_path) == s["sha256"]

        assert sha(old_path) == (
            r.original_mask_sha256
        )

        assert sha(candidate_path) == (
            r.candidate_sha256
        )

        with Image.open(source_path) as im:
            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        rgb = np.array(original)

        with Image.open(old_path) as im:
            old = np.asarray(im.convert("L")) > 0

        with Image.open(candidate_path) as im:
            new = np.asarray(im.convert("L")) > 0

        assert old.shape == new.shape == rgb.shape[:2]
        assert not np.any(new & ~old)

        removed = old & ~new

        assert int(removed.sum()) == r.removed_pixels

        # Highlight changed pixels in red.

        difference = rgb.copy()
        difference[removed] = [255, 0, 0]

        # Number remaining detached components.

        n, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                new.astype(np.uint8),
                connectivity=8
            )
        )

        assert n >= 2

        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        numbered = Image.fromarray(
            overlay(rgb, new)
        )

        numbered.thumbnail((320, 260))

        sx = numbered.width / rgb.shape[1]
        sy = numbered.height / rgb.shape[0]

        nd = ImageDraw.Draw(numbered)

        remaining_count = 0
        labelled_count = 0

        for cid in range(1, n):

            if cid == largest:
                continue

            x, y, w, h, area = (
                stats[cid].tolist()
            )

            remaining_count += 1

            # Smaller components are retained and recorded,
            # but not labelled in the reduced preview.

            visible_label = area >= 100

            if visible_label:

                labelled_count += 1

                box = (
                    int(x*sx),
                    int(y*sy),
                    int((x+w)*sx),
                    int((y+h)*sy)
                )

                nd.rectangle(
                    box, outline="red", width=2
                )

                nd.text(
                    (box[0], max(0, box[1]-12)),
                    str(cid),
                    fill="red",
                    stroke_width=1,
                    stroke_fill="white"
                )

            components.append({
                "review_id": r.review_id,
                "file_id": r.file_id,
                "candidate_sha256": r.candidate_sha256,
                "component_id": cid,
                "area": area,
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "labelled_in_preview": visible_label,
                "decision": "pending"
            })

        key = r.review_id.replace("MASKQA_", "")

        y = pos * 330

        draw.text(
            (8, y+5),
            f"{r.review_id} | {r.file_id} | "
            f"Removed: {r.removed_pixels}",
            fill="black"
        )

        draw.text(
            (8, y+20),
            findings[key],
            fill="black"
        )

        views = [
            preview(original),
            preview(Image.fromarray(overlay(rgb, old))),
            preview(Image.fromarray(difference)),
            numbered
        ]

        titles = [
            "Original",
            "Existing mask",
            "Removed pixels: RED",
            "Candidate + remaining components"
        ]

        for j, (im, title) in enumerate(
            zip(views, titles)
        ):

            x = j * 335 + 5

            draw.text(
                (x, y+40),
                title,
                fill="black"
            )

            sheet.paste(im, (x, y+60))

        records.append({
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "sheet": sheet_number,
            "position": pos+1,
            "removed_pixels": int(removed.sum()),
            "remaining_detached_components":
                remaining_count,
            "labelled_components": labelled_count,
            "preview_observation": findings[key],
            "reviewer": "AI_assisted_contact_sheet_review",
            "final_decision": "pending"
        })

        del rgb, original, old, new
        del labels, removed, difference, views

    name = f"Focused_Repair_{sheet_number:02d}.png"

    sheet.save(OUT / name)

    print("Saved:", name, flush=True)

# 4. Save repair verification metadata

records = pd.DataFrame(records)

assert len(records) == 21

records.to_csv(
    OUT / "repair_verification.csv",
    index=False
)

pd.DataFrame(components).to_csv(
    OUT / "remaining_components.csv",
    index=False
)

checkpoint = {
    "cell": 74,
    "cases_reviewed_at_preview_level": 21,
    "changed_candidates": 17,
    "unchanged_candidates": 4,
    "final_candidate_acceptance": False,
    "original_masks_modified": False,
    "connected_blue_region_unresolved": True,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "test_data_access": "locked",
    "artifacts": {
        p.name: sha(p)
        for p in OUT.iterdir()
        if p.is_file()
    }
}

(OUT / "checkpoint.json").write_text(
    json.dumps(checkpoint, indent=4)
)

# 5. Immediate verified backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell74_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in OUT.iterdir():
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

    for p in OUT.iterdir():
        assert hashlib.sha256(
            z.read(p.name)
        ).hexdigest() == sha(p)

print("\nREPAIR VERIFICATION SUMMARY")

print(
    records[
        [
            "review_id",
            "file_id",
            "removed_pixels",
            "remaining_detached_components"
        ]
    ].to_string(index=False)
)

print("\nOutput:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 74 COMPLETE")
print("TARGETED REPAIR EVIDENCE: READY")
print("ORIGINAL MASKS: UNCHANGED")
print("FINAL ACCEPTANCE: PENDING")
print("TEST DATA: LOCKED")
