# BI-EDE | Scientific Cell 53B
# Lightweight, stateless visual QA recovery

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

QA = Path("/kaggle/working/BI-EDE_Stage02/visual_mask_qa")
QA.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# 1. Verify inputs

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == report["prioritized_review_queue_sha256"]

assert sha(DATA / "manifest.csv") == (
    report["development_manifest_sha256"]
)

assert report["numerical_reproduction_pass"]

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

queue = pd.read_csv(queue_path, keep_default_na=False)

assert len(queue) == 1327
assert queue["review_id"].is_unique

print("Recovery metadata: PASS")
print("Development-only isolation: PASS")

# 2. Restore previous 24 decisions

previous = {
    "0001": ("B", "Detached background remnants"),
    "0044": ("D", "Pale fragments near left stem"),
    "0137": ("D", "Uncertain lower stem boundary"),
    "0140": ("D", "Residual region near stem base"),
    "0147": ("D", "Stem versus background ambiguity"),
    "0050": ("B", "Detached remnant above leaf"),
    "0151": ("A", "Leaf shape and pale regions preserved"),
    "0154": ("D", "Pale detached region above stem"),
    "0155": ("B", "Residual background below leaf"),
    "0179": ("D", "Stem and detached fragment ambiguity"),
    "0184": ("D", "Detached fragment may be plant tissue"),
    "0187": ("B", "Detached remnant above leaf"),
    "0199": ("B", "Detached pale fragment above leaf"),
    "0200": ("D", "Uncertain stem boundary"),
    "0201": ("B", "Small detached remnants beside stem"),
    "0210": ("D", "Uncertain pale upper boundary"),
    "0211": ("B", "Detached remnant above leaf"),
    "0064": ("D", "Detached fragments near stem"),
    "0214": ("A", "Leaf shape and pale regions preserved"),
    "0216": ("A", "Leaf structure and thin stem preserved"),
    "0220": ("D", "Uncertain upper stem boundary"),
    "0222": ("D", "Left stem and background ambiguity"),
    "0224": ("D", "Uncertain lower stem fragments"),
    "0008": ("D", "Detached pale fragment near right stem")
}

decision_path = QA / "mask_review_decisions.csv"

if decision_path.exists():
    decisions = pd.read_csv(
        decision_path, keep_default_na=False
    )
else:
    decisions = queue[[
        "review_id", "file_id", "canonical_label",
        "partition", "review_priority", "flags"
    ]].copy()

    decisions["decision"] = "pending"
    decisions["review_notes"] = ""
    decisions["reviewer"] = ""

assert len(decisions) == 1327
assert decisions["review_id"].is_unique
assert set(decisions["review_id"]) == set(queue["review_id"])

for key, (decision, note) in previous.items():

    idx = decisions["review_id"].eq("MASKQA_" + key)

    assert idx.sum() == 1

    old = decisions.loc[idx, "decision"].iloc[0]

    assert old in ["pending", decision]

    if old == "pending":
        decisions.loc[idx, "decision"] = decision
        decisions.loc[idx, "review_notes"] = note
        decisions.loc[idx, "reviewer"] = "AI_assisted_contact_sheet_review"
        decisions.loc[idx, "record_origin"] = "conversation_reconstruction"

temp = decision_path.with_suffix(".tmp")
decisions.to_csv(temp, index=False)
temp.replace(decision_path)

print("\nREVIEW STATUS")
print(decisions["decision"].value_counts().to_string())

# 3. Generate contact sheets without display

p1 = queue.loc[
    queue["review_priority"].str.startswith("P1_")
].sort_values("review_order")

sheets = []

for batch in [4, 5, 6]:

    frame = p1.iloc[(batch-1)*8:batch*8]

    sheet = Image.new("RGB", (1280, 1140), "#eeeeee")
    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(frame.itertuples(index=False)):

        mask_path = MASK_RUN / r.mask_path

        assert sha(mask_path) == r.mask_sha256

        with Image.open(DATA / r.relative_path) as im:
            original = ImageOps.exif_transpose(im).convert("RGB")

        with Image.open(mask_path) as m:
            mask = np.asarray(m.convert("L")) > 0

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

        draw.text(
            (x+8, y+6),
            f"{r.review_id} | {r.file_id} | {r.canonical_label}",
            fill="black"
        )

        sheet.paste(original, (x+8, y+42))
        sheet.paste(overlay_img, (x+325, y+42))

        draw.text(
            (x+8, y+266),
            str(r.flags)[:105],
            fill="black"
        )

    path = QA / f"P1_batch_{batch:03d}.png"

    sheet.save(path)
    sheets.append(path)

    print("Saved:", path.name)

# 4. Immediate compact backup

run = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

backup = Path(
    f"/kaggle/working/BI-EDE_QA_Cell53B_{run}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in [decision_path] + sheets:
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("STATUS: CELL 53B COMPLETE")
