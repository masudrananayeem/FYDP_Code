
# BI-EDE | Stage 02 | Scientific Cell 45
# Foreground Mask Pilot

import cv2
import json
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from IPython.display import display
from datetime import datetime, timezone

DATA = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-development"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "mask_pilot" / RUN

SEED = 42
rng = np.random.default_rng(SEED)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# 1. Verify input isolation

manifest_path = DATA / "manifest.csv"

manifest = pd.read_csv(manifest_path)

release = json.loads(
    (DATA / "release_info.json").read_text()
)

assert sha(manifest_path) == release["manifest_sha256"]

assert len(manifest) == 2504

assert manifest["file_id"].is_unique

assert manifest["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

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

assert mounted == expected, "Unexpected mounted inputs"

print("Manifest integrity: PASS")
print("Development input isolation: PASS")
print("Internal test mounted: NO")
print("External target mounted: NO")

# 2. Select training-only pilot images

train = manifest.loc[
    manifest["proposed_split"].eq("train")
].copy()

samples = []

for class_id in [0, 1, 2]:

    candidates = train.loc[
        train["class_id"].eq(class_id)
    ].sort_values("file_id")

    candidates = candidates.drop_duplicates(
        "conservative_split_group"
    )

    indices = rng.choice(
        len(candidates),
        size=6,
        replace=False
    )

    samples.append(candidates.iloc[indices])

sample = pd.concat(
    samples, ignore_index=True
)

assert len(sample) == 18
assert sample["file_id"].is_unique

OUT.mkdir(parents=True, exist_ok=False)

MASK_DIR = OUT / "masks"
MASK_DIR.mkdir()

# 3. Conservative border-connected masking

WHITE_MIN = 240
MAX_CHROMA = 15

def foreground_mask(rgb):

    lo = rgb.min(axis=2).astype(np.int16)
    hi = rgb.max(axis=2).astype(np.int16)

    near_white = (
        (lo >= WHITE_MIN)
        & ((hi - lo) <= MAX_CHROMA)
    ).astype(np.uint8)

    # Connect all image borders through a
    # one-pixel artificial background frame.

    padded = np.pad(
        near_white,
        1,
        constant_values=1
    )

    _, components = cv2.connectedComponents(
        padded,
        connectivity=4
    )

    background_component = components[0, 0]

    background = (
        components[1:-1, 1:-1]
        == background_component
    )

    # Enclosed pale lesions are preserved.
    # No aggressive erosion or component removal.

    mask = (~background).astype(np.uint8)

    return mask

# 4. Mask generation and quality measurements

records = []

for class_id, frame in sample.groupby("class_id"):

    class_name = frame["canonical_label"].iloc[0]

    sheet = Image.new(
        "RGB", (960, 690), "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

        path = DATA / r.relative_path

        assert sha(path) == r.sha256

        with Image.open(path) as im:

            im = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        rgb = np.asarray(im)
        mask = foreground_mask(rgb)

        assert mask.shape == rgb.shape[:2]

        fraction = float(mask.mean())

        n, _, stats, _ = (
            cv2.connectedComponentsWithStats(
                mask,
                connectivity=8
            )
        )

        large_components = int(
            np.sum(
                stats[1:, cv2.CC_STAT_AREA]
                >= 0.005 * mask.size
            )
        )

        border_contact = bool(
            mask[0, :].any()
            or mask[-1, :].any()
            or mask[:, 0].any()
            or mask[:, -1].any()
        )

        mask_path = MASK_DIR / f"{r.file_id}.png"

        Image.fromarray(
            mask * 255
        ).save(mask_path)

        # Visualization only.
        # Original foreground pixels remain unchanged.

        overlay = rgb.copy()

        overlay[mask == 0] = (
            0.35 * overlay[mask == 0]
            + 0.65 * np.array([215, 125, 215])
        ).astype(np.uint8)

        original = im.copy()

        overlay_im = Image.fromarray(overlay)

        original.thumbnail((230, 190))
        overlay_im.thumbnail((230, 190))

        x = (i % 2) * 480
        y = (i // 2) * 230

        draw.text(
            (x + 8, y + 5),
            f"{r.file_id} | FG={fraction:.3f}",
            fill="black"
        )

        sheet.paste(
            original,
            (x + 5, y + 25)
        )

        sheet.paste(
            overlay_im,
            (x + 240, y + 25)
        )

        flags = []

        if fraction <= 0 or fraction >= 1:
            flags.append("empty_or_full")

        if border_contact:
            flags.append("border_contact")

        if large_components > 1:
            flags.append("multiple_components")

        records.append({
            "file_id": r.file_id,
            "class_id": int(class_id),
            "canonical_label": class_name,
            "foreground_fraction": fraction,
            "border_contact": border_contact,
            "nontrivial_components": large_components,
            "flags": "|".join(flags),
            "mask_path": str(mask_path.relative_to(OUT)),
            "mask_sha256": sha(mask_path),
            "visual_review": "pending"
        })

    sheet.save(
        OUT / f"mask_pilot_class_{class_id}.png"
    )

    print("\nCLASS:", class_name)
    print("Left: Original | Right: Mask overlay")

    display(sheet)

# 5. Save pilot results

results = pd.DataFrame(records)

assert len(results) == 18

results_path = OUT / "mask_pilot_results.csv"

results.to_csv(results_path, index=False)

print("\nMASK PILOT SUMMARY")

print(
    results.groupby("canonical_label").agg(
        images=("file_id", "count"),
        mean_foreground=("foreground_fraction", "mean"),
        border_contacts=("border_contact", "sum")
    ).round(4).to_string()
)

print("\nFlagged images:",
      results["flags"].ne("").sum())

config = {
    "cell": 45,
    "run_id": RUN,
    "seed": SEED,
    "sample_images": 18,
    "sampling_partition": "train",
    "white_min_rgb": WHITE_MIN,
    "maximum_chroma": MAX_CHROMA,
    "background_connectivity": 4,
    "native_resolution_masks": True,
    "aggressive_morphology": False,
    "development_manifest_sha256": sha(manifest_path),
    "results_sha256": sha(results_path),
    "visual_review_completed": False,
    "final_mask_algorithm_frozen": False,
    "target_images_opened": 0,
    "internal_test_images_opened": 0
}

(OUT / "mask_pilot_config.json").write_text(
    json.dumps(config, indent=4)
)

print("\nOutput directory:", OUT)
print("STATUS: CELL 45 COMPLETE")
print("STATUS: MASK PILOT READY")
print("VISUAL QA: PENDING")
