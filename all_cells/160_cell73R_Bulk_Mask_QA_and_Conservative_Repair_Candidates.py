
# BI-EDE | Stage 02 | Scientific Cell 73R
# Bulk Mask QA and Conservative Repair Candidates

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

OUT = ROOT / "bulk_qa_completion" / RUN

cv2.setNumThreads(1)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Verify existing evidence
# ==========================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

checkpoint = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

manifest_path = DATA / "manifest.csv"
queue_path = MASK_RUN / "prioritized_review_queue.csv"
decision_path = QA / "mask_review_decisions.csv"

assert sha(manifest_path) == report[
    "development_manifest_sha256"
]

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

assert sha(decision_path) == checkpoint[
    "decision_sha256"
]

manifest = pd.read_csv(manifest_path).set_index("file_id")

queue = pd.read_csv(queue_path)

decisions = pd.read_csv(
    decision_path, keep_default_na=False
)

assert len(queue) == len(decisions) == 1327

assert queue["review_id"].is_unique
assert decisions["review_id"].is_unique

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1078,
    "D": 117,
    "A": 111,
    "B": 21
}

audit = queue.drop(
    columns=["decision", "review_notes"],
    errors="ignore"
).merge(
    decisions[
        ["review_id", "file_id", "decision"]
    ],
    on=["review_id", "file_id"],
    validate="one_to_one"
)

assert len(audit) == 1327

print("Previous QA evidence: PASS")
print("Development-only isolation: PASS")

OUT.mkdir(parents=True, exist_ok=False)

SHEETS = OUT / "contact_sheets"
CANDIDATES = OUT / "repair_candidates"

SHEETS.mkdir()
CANDIDATES.mkdir()

# Preserve existing review evidence.

(OUT / "previous_review_decisions.csv").write_bytes(
    decision_path.read_bytes()
)

# ==========================================
# 2. Image loading
# ==========================================

def load_case(r):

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

        mask = np.asarray(
            im.convert("L")
        ) > 0

    assert mask.shape == (
        original.height, original.width
    )

    return original, mask

def overlay(original, mask):

    rgb = np.array(original)

    rgb[~mask] = [220, 140, 220]

    return Image.fromarray(rgb)

# ==========================================
# 3. Conservative repair candidate
# ==========================================

def propose_repair(original, mask):

    # Candidate generation only.
    # No automatic mask acceptance.

    rgb = np.asarray(original)

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8
        )
    )

    candidate = mask.copy()

    removed = []

    if n <= 2:
        return candidate, removed

    largest = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    fg_pixels = int(mask.sum())

    # Largest foreground component is protected.
    # Only detached, bright, low-chroma
    # components are considered.

    for component in range(1, n):

        if component == largest:
            continue

        x, y, w, h, area = (
            stats[component].tolist()
        )

        if area > 0.02 * fg_pixels:
            continue

        region = (
            labels[y:y+h, x:x+w] == component
        )

        pixels = rgb[y:y+h, x:x+w][region]

        lo = pixels.min(axis=1)
        chroma = pixels.max(axis=1) - lo

        # Intentionally restrictive proposed rule.
        # Pale tissue can still be ambiguous.
        # Every changed candidate must be reviewed.

        if not np.all(lo >= 200):
            continue

        if not np.all(chroma <= 20):
            continue

        candidate[y:y+h, x:x+w][region] = False

        removed.append({
            "component_id": component,
            "area": area,
            "bbox": [x, y, w, h]
        })

    assert not np.any(candidate & ~mask)

    assert np.array_equal(
        candidate[labels == largest],
        mask[labels == largest]
    )

    assert candidate.any()

    return candidate, removed

# ==========================================
# 4. Prepare B repair candidates
# ==========================================

repair_cases = audit.loc[
    audit["decision"].eq("B")
].sort_values("file_id").reset_index(drop=True)

assert len(repair_cases) == 21

repair_records = []
worksheet = []

print("\nPREPARING REPAIR CANDIDATES")

# Seven cases per sheet.
# Original, existing mask, candidate mask.

for start in range(0, len(repair_cases), 7):

    batch = repair_cases.iloc[start:start+7]

    sheet_number = start // 7 + 1

    name = f"Repair_B_{sheet_number:02d}.png"

    sheet = Image.new(
        "RGB", (1050, len(batch)*245), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for pos, r in enumerate(
        batch.itertuples(index=False)
    ):

        original, mask = load_case(r)

        repaired, removed = propose_repair(
            original, mask
        )

        changed = int(
            (mask & ~repaired).sum()
        )

        candidate_path = (
            CANDIDATES / f"{r.file_id}.png"
        )

        Image.fromarray(
            repaired.astype(np.uint8)*255
        ).save(
            candidate_path,
            compress_level=1
        )

        repair_records.append({
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "original_mask_sha256": r.mask_sha256,
            "candidate_sha256": sha(candidate_path),
            "candidate_path": str(
                candidate_path.relative_to(OUT)
            ),
            "removed_components": len(removed),
            "removed_pixels": changed,
            "removed_foreground_fraction":
                changed / int(mask.sum()),
            "component_details": json.dumps(removed),
            "repair_decision": "pending_visual_review"
        })

        y = pos * 245

        draw.text(
            (8, y+5),
            f"{r.review_id} | {r.file_id} | "
            f"{r.canonical_label} | Removed: {changed}",
            fill="black"
        )

        views = [
            original.copy(),
            overlay(original, mask),
            overlay(original, repaired)
        ]

        titles = [
            "Original",
            "Existing mask",
            "Repair candidate"
        ]

        for j, (im, title) in enumerate(
            zip(views, titles)
        ):

            x = j * 350 + 8

            im.thumbnail((330, 200))

            draw.text(
                (x, y+22), title, fill="black"
            )

            sheet.paste(im, (x, y+40))

        worksheet.append({
            "sheet": name,
            "position": pos+1,
            "review_id": r.review_id,
            "file_id": r.file_id,
            "previous_decision": "B",
            "new_decision": "pending"
        })

        del original, mask, repaired, views

    sheet.save(SHEETS / name)

    print("Saved:", name, flush=True)

repair_table = pd.DataFrame(repair_records)

repair_table.to_csv(
    OUT / "repair_candidates.csv",
    index=False
)

# ==========================================
# 5. Bulk review sheets
# ==========================================

# 24 cases per sheet.
# Screening resolution only.
# Ambiguous cases require focused inspection.

PER_SHEET = 24

for status, prefix in [
    ("D", "Uncertain_D"),
    ("pending", "Pending_QA")
]:

    frame = audit.loc[
        audit["decision"].eq(status)
    ].sort_values(
        ["class_id", "file_id"]
    ).reset_index(drop=True)

    print(
        f"\nPreparing {status}: {len(frame)} images",
        flush=True
    )

    for start in range(0, len(frame), PER_SHEET):

        batch = frame.iloc[start:start+PER_SHEET]

        number = start // PER_SHEET + 1

        name = f"{prefix}_{number:03d}.png"

        rows = int(np.ceil(len(batch)/3))

        sheet = Image.new(
            "RGB",
            (1440, rows*220),
            "#eeeeee"
        )

        draw = ImageDraw.Draw(sheet)

        for pos, r in enumerate(
            batch.itertuples(index=False)
        ):

            original, mask = load_case(r)

            # Resize before overlay to reduce RAM.
            preview = original.copy()
            preview.thumbnail((225, 180))

            small_mask = np.asarray(
                Image.fromarray(
                    mask.astype(np.uint8)*255
                ).resize(
                    preview.size,
                    Image.Resampling.NEAREST
                )
            ) > 0

            marked = overlay(
                preview, small_mask
            )

            x = (pos % 3)*480
            y = (pos // 3)*220

            draw.rectangle(
                (x, y, x+479, y+219),
                outline="#aaaaaa"
            )

            draw.text(
                (x+5, y+3),
                f"{pos+1:02d} | {r.review_id} | "
                f"{r.file_id}",
                fill="black"
            )

            draw.text(
                (x+5, y+18),
                f"{r.canonical_label} | {r.flags}"[:78],
                fill="black"
            )

            sheet.paste(
                preview, (x+5, y+35)
            )

            sheet.paste(
                marked, (x+245, y+35)
            )

            worksheet.append({
                "sheet": name,
                "position": pos+1,
                "review_id": r.review_id,
                "file_id": r.file_id,
                "previous_decision": status,
                "new_decision": "pending"
            })

            del original, mask, preview, marked

        sheet.save(SHEETS / name)

        print("Saved:", name, flush=True)

        # Save worksheet after every completed sheet.

        pd.DataFrame(worksheet).to_csv(
            OUT / "bulk_review_worksheet.csv",
            index=False
        )

# ==========================================
# 6. Verify exact coverage
# ==========================================

review = pd.DataFrame(worksheet)

assert len(review) == 1216

assert review["review_id"].is_unique

expected = set(
    audit.loc[
        ~audit["decision"].eq("A"),
        "review_id"
    ]
)

assert set(review["review_id"]) == expected

assert review["previous_decision"].value_counts().to_dict() == {
    "pending": 1078,
    "D": 117,
    "B": 21
}

assert sha(decision_path) == (
    checkpoint["decision_sha256"]
)

assert len(repair_table) == 21

print("\nREPAIR CANDIDATE SUMMARY")

print(
    repair_table.groupby(
        "canonical_label"
    ).agg(
        images=("file_id", "count"),
        removed_pixels=("removed_pixels", "sum"),
        removed_components=("removed_components", "sum")
    ).to_string()
)

print("\nCandidates with changes:",
      int(repair_table["removed_pixels"].gt(0).sum()))

print("Candidates unchanged:",
      int(repair_table["removed_pixels"].eq(0).sum()))

print("\nREVIEW SHEET SUMMARY")

print(
    review.groupby("previous_decision").agg(
        images=("review_id", "count"),
        sheets=("sheet", "nunique")
    ).to_string()
)

# ==========================================
# 7. Save evidence and backup
# ==========================================

config = {
    "cell": "73R",
    "run_id": RUN,
    "repair_candidates": 21,
    "remaining_review_cases": 1216,
    "previous_accepted_masks": 111,
    "candidate_minimum_rgb": 200,
    "candidate_maximum_chroma": 20,
    "maximum_component_foreground_fraction": 0.02,
    "largest_component_protected": True,
    "original_masks_modified": False,
    "automatic_acceptance": False,
    "full_mask_qa_complete": False,
    "amendment_10_implemented": False,
    "definitive_training_authorized": False,
    "test_data_access": "locked",
    "artifacts": {
        str(p.relative_to(OUT)): sha(p)
        for p in OUT.rglob("*")
        if p.is_file()
    }
}

(OUT / "bulk_qa_config.json").write_text(
    json.dumps(config, indent=4)
)

backup = Path(
    f"/kaggle/working/BI-EDE_Cell73R_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED,
    compresslevel=1
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():

            z.write(
                p, p.relative_to(OUT)
            )

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in OUT.rglob("*"):

        if p.is_file():

            assert hashlib.sha256(
                z.read(str(p.relative_to(OUT)))
            ).hexdigest() == sha(p)

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("Backup SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 73R COMPLETE")
print("REPAIR CANDIDATES: PREPARED")
print("REMAINING QA SHEETS: PREPARED")
print("ORIGINAL MASKS: UNCHANGED")
print("VISUAL ACCEPTANCE: PENDING")
print("TEST DATA: LOCKED")
