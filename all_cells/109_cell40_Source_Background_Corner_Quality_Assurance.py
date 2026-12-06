
# BI-EDE | Stage 01 | Scientific Cell 40
# Source Background Corner Quality Assurance

import json
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from IPython.display import display
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Research")

DATA = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-development"
)

FREEZE = ROOT / (
    "protocol/protocol_freeze/"
    "20261129T215843_422143Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "background_corner_qa" / RUN

SEED = 42
rng = np.random.default_rng(SEED)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify protocol artifacts

report = json.loads(
    (FREEZE / "protocol_freeze_report.json")
    .read_text()
)

for name, digest in report["artifacts"].items():
    assert sha(FREEZE / name) == digest

protocol = json.loads(
    (FREEZE / "research_protocol_v2_2_freeze.json")
    .read_text()
)

manifest_path = DATA / "manifest.csv"

assert sha(manifest_path) == (
    protocol["dataset"]["development_manifest_sha256"]
)

manifest = pd.read_csv(manifest_path)

assert len(manifest) == 2504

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

print("Protocol integrity: PASS")
print("Development input isolation: PASS")

# 2. Sample 36 development images

samples = []

for class_id in [0, 1, 2]:

    for split, count in [
        ("train", 8),
        ("selection", 4)
    ]:

        candidates = manifest.loc[
            manifest["class_id"].eq(class_id)
            & manifest["proposed_split"].eq(split)
        ].sort_values("file_id")

        indices = rng.choice(
            len(candidates),
            size=count,
            replace=False
        )

        samples.append(
            candidates.iloc[indices]
        )

sample = pd.concat(
    samples,
    ignore_index=True
)

assert len(sample) == 36
assert sample["file_id"].is_unique

assert set(sample["proposed_split"]) == {
    "train", "selection"
}

OUT.mkdir(parents=True, exist_ok=False)

records = []
review_number = 0

# 3. Reproduce Cell 32 corner selection

for class_id, frame in sample.groupby("class_id"):

    sheet = Image.new(
        "RGB",
        (1280, 1080),
        "white"
    )

    sheet_draw = ImageDraw.Draw(sheet)

    class_name = frame[
        "canonical_label"
    ].iloc[0]

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

        review_number += 1

        review_id = f"BGQA_{review_number:03d}"

        path = DATA / r.relative_path

        assert sha(path) == r.sha256

        with Image.open(path) as im:

            im = ImageOps.exif_transpose(
                im
            ).convert("RGB")

            im.thumbnail(
                (512, 512),
                Image.Resampling.LANCZOS
            )

        rgb = np.asarray(im)

        h, w = rgb.shape[:2]

        ph = max(1, round(h * 0.05))
        pw = max(1, round(w * 0.05))

        corners = {

            "TL": (0, 0, pw, ph),

            "TR": (
                w-pw, 0, w, ph
            ),

            "BL": (
                0, h-ph, pw, h
            ),

            "BR": (
                w-pw, h-ph, w, h
            )
        }

        annotated = im.copy()
        draw = ImageDraw.Draw(annotated)

        accepted = []

        for name, bounds in corners.items():

            x1, y1, x2, y2 = bounds

            patch = rgb[y1:y2, x1:x2]

            valid = bool(patch.min() >= 235)

            if valid:
                accepted.append(name)

            draw.rectangle(
                (x1, y1, x2-1, y2-1),
                outline=(
                    "#00AA00" if valid
                    else "#FF0000"
                ),
                width=3
            )

        annotated.thumbnail((300, 245))

        x = (i % 4) * 320
        y = (i // 4) * 360

        sheet.paste(
            annotated,
            (
                x + (320-annotated.width)//2,
                y + 30
            )
        )

        sheet_draw.text(
            (x+8, y+8),
            f"{review_id} | {r.proposed_split}",
            fill="black"
        )

        # Magnify each accepted/rejected corner

        for j, (name, bounds) in enumerate(
            corners.items()
        ):

            patch = im.crop(bounds).resize(
                (65, 48),
                Image.Resampling.NEAREST
            )

            px = x + 10 + j * 77
            py = y + 280

            sheet.paste(patch, (px, py))

            sheet_draw.rectangle(
                (px, py, px+65, py+48),
                outline=(
                    "green" if name in accepted
                    else "red"
                ),
                width=2
            )

            sheet_draw.text(
                (px, py+51),
                name,
                fill="black"
            )

        records.append({

            "review_id": review_id,
            "file_id": r.file_id,
            "class_id": int(class_id),
            "canonical_label": class_name,
            "partition": r.proposed_split,

            "accepted_corners": ",".join(accepted),

            "accepted_corner_count": len(accepted),

            "manual_decision": "pending"
        })

    sheet_path = OUT / (
        f"background_qa_class_{class_id}.png"
    )

    sheet.save(sheet_path)

    print("\nCLASS:", class_name)
    print("Images:", len(frame))

    display(sheet)

# 4. Save QA worksheet

qa = pd.DataFrame(records)

assert len(qa) == 36

worksheet = OUT / "background_qa_worksheet.csv"

qa.to_csv(
    worksheet,
    index=False
)

print("\nQA SAMPLE SUMMARY")

print(
    qa.groupby("canonical_label").agg(
        images=("file_id", "count"),
        accepted_corners=(
            "accepted_corner_count", "sum"
        )
    ).to_string()
)

config = {

    "cell": 40,
    "run_id": RUN,

    "sample_images": 36,
    "sampling_seed": SEED,

    "corner_fraction": 0.05,
    "minimum_rgb_threshold": 235,

    "maximum_image_side": 512,

    "worksheet_sha256": sha(worksheet),

    "manual_review_completed": False,

    "internal_test_images_opened": 0,
    "target_images_opened": 0,

    "stage01_quality_gate_passed": False
}

(OUT / "background_qa_report.json").write_text(
    json.dumps(config, indent=4)
)

print("\nOutput directory:", OUT)
print("STATUS: CELL 40 COMPLETE")
print("STATUS: BACKGROUND QA SHEETS READY")
print("MANUAL REVIEW: PENDING")
