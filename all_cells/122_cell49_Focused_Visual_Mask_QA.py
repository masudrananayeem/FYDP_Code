
# BI-EDE | Stage 02 | Scientific Cell 49
# Focused Visual Mask QA

import json
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from IPython.display import display

DATA = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-development"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

MASK_RUN = ROOT / (
    "development_masks/"
    "20261130T044749_526056Z"
)

report_path = MASK_RUN / "mask_generation_report.json"

assert report_path.is_file(), (
    "Stage02 artifacts unavailable. "
    "Restore Cell48 backup. Do not regenerate again."
)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify recovered artifacts

report = json.loads(
    report_path.read_text()
)

queue_path = MASK_RUN / (
    "prioritized_review_queue.csv"
)

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

assert report["numerical_reproduction_pass"]

queue = pd.read_csv(queue_path)

assert len(queue) == 1327
assert queue["review_id"].is_unique

assert queue[
    "review_priority"
].value_counts().to_dict() == {
    "P1_focused_quality_review": 153,
    "P2_border_contact_review": 1121,
    "P3_random_sample_review": 53
}

manifest_path = DATA / "manifest.csv"

assert sha(manifest_path) == report[
    "development_manifest_sha256"
]

manifest = pd.read_csv(manifest_path)

expected = {
    DATA / p for p in manifest["relative_path"]
} | {
    manifest_path,
    DATA / "release_info.json"
}

mounted = {
    p for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
}

assert mounted == expected

print("Recovery artifact integrity: PASS")
print("Development input isolation: PASS")

# 2. Review workspace

QA = ROOT / "visual_mask_qa"

SHEETS = QA / "contact_sheets"

SHEETS.mkdir(
    parents=True,
    exist_ok=True
)

decision_path = QA / "mask_review_decisions.csv"

if not decision_path.exists():

    decisions = queue[[
        "review_id",
        "file_id",
        "canonical_label",
        "partition",
        "review_priority",
        "flags"
    ]].copy()

    decisions["decision"] = "pending"
    decisions["review_notes"] = ""
    decisions["reviewer"] = ""

    decisions.to_csv(
        decision_path,
        index=False
    )

# 3. Prespecified acceptance rules

rules = {

    "A": {
        "decision": "accept",
        "criteria": (
            "No visible disease-damaging errors; "
            "acceptable foreground boundary"
        )
    },

    "B": {
        "decision": "repair",
        "criteria": (
            "Visible background remnant, halo "
            "or correctable boundary error"
        )
    },

    "C": {
        "decision": "critical",
        "criteria": (
            "Leaf tissue, lesion or mosaic "
            "region incorrectly removed"
        )
    },

    "D": {
        "decision": "uncertain",
        "criteria": (
            "Higher-resolution inspection required"
        )
    }
}

(QA / "mask_acceptance_rules.json").write_text(
    json.dumps(rules, indent=4)
)

# 4. Reusable contact-sheet function

def show_mask_batch(
    priority="P1",
    batch=1,
    batch_size=8
):

    subset = queue.loc[
        queue["review_priority"]
        .str.startswith(priority + "_")
    ].copy()

    subset = subset.sort_values(
        "review_order"
    ).reset_index(drop=True)

    total_batches = int(
        np.ceil(len(subset) / batch_size)
    )

    assert 1 <= batch <= total_batches

    start = (batch - 1) * batch_size

    frame = subset.iloc[
        start:start + batch_size
    ]

    columns = 2
    rows = int(np.ceil(len(frame) / columns))

    cell_w = 640
    cell_h = 285

    sheet = Image.new(
        "RGB",
        (columns * cell_w, rows * cell_h),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

        source_path = DATA / r.relative_path
        mask_path = MASK_RUN / r.mask_path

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

        # Purple indicates removed background.

        overlay = rgb.copy()

        overlay[~mask] = (
            0.25 * overlay[~mask]
            + 0.75 * np.array([210, 100, 210])
        ).astype(np.uint8)

        original.thumbnail((305, 220))

        overlay_img = Image.fromarray(overlay)
        overlay_img.thumbnail((305, 220))

        x = (i % columns) * cell_w
        y = (i // columns) * cell_h

        draw.rectangle(
            (x + 2, y + 2,
             x + cell_w - 3,
             y + cell_h - 3),
            outline="#999999",
            width=1
        )

        draw.text(
            (x + 8, y + 6),
            f"{r.review_id} | {r.file_id} | "
            f"{r.canonical_label}",
            fill="black"
        )

        draw.text(
            (x + 8, y + 22),
            f"Original | Overlay | "
            f"FG={r.foreground_fraction:.3f}",
            fill="black"
        )

        sheet.paste(
            original,
            (x + 8, y + 42)
        )

        sheet.paste(
            overlay_img,
            (x + 325, y + 42)
        )

        flag_text = (
            str(r.flags)
            if pd.notna(r.flags)
            else "Random sample"
        )

        draw.text(
            (x + 8, y + 266),
            flag_text[:105],
            fill="black"
        )

    path = SHEETS / (
        f"{priority}_batch_{batch:03d}.png"
    )

    sheet.save(path)

    print(
        f"\n{priority} | "
        f"Batch {batch}/{total_batches}"
    )

    print("Images in batch:", len(frame))

    print("Left: Original")
    print("Right: Purple background overlay")

    display(sheet)

    print("\nREVIEW ITEMS")

    print(
        frame[[
            "review_id",
            "file_id",
            "flags"
        ]].to_string(index=False)
    )

    print("\nSheet saved:", path)

# 5. Display only the first focused batch

show_mask_batch(
    priority="P1",
    batch=1,
    batch_size=8
)

print("\nSTATUS: CELL 49 COMPLETE")
print("VISUAL REVIEW DECISIONS: PENDING")
print("TEST DATA: LOCKED")
