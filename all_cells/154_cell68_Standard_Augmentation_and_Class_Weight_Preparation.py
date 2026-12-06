
# BI-EDE | Stage 02 | Scientific Cell 68
# Standard Augmentation and Class Weight Preparation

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

BG = ROOT / (
    "background_banks/"
    "20261130T065405_677016Z/development"
)

PILOT = ROOT / (
    "compositing_pilot/20261130T065914_068639Z"
)

BOUNDARY = ROOT / (
    "boundary_pilot/20261130T070436_363038Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "augmentation_pilot" / RUN

SIZE = 320
SEED = 42

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Verify evidence and input isolation
# ==========================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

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

qa_checkpoint = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

assert sha(QA / "mask_review_decisions.csv") == (
    qa_checkpoint["decision_sha256"]
)

pilot_config = json.loads(
    (PILOT / "compositing_pilot_config.json").read_text()
)

pilot_path = PILOT / "compositing_pilot_results.csv"

assert sha(pilot_path) == pilot_config["results_sha256"]

boundary_config = json.loads(
    (BOUNDARY / "boundary_pilot_config.json").read_text()
)

assert sha(BOUNDARY / "boundary_pilot_results.csv") == (
    boundary_config["results_sha256"]
)

assert boundary_config["interior_preservation_pass"]

manifest = pd.read_csv(DATA / "manifest.csv")

queue = pd.read_csv(queue_path).set_index("file_id")

pilot = pd.read_csv(pilot_path)

decisions = pd.read_csv(
    QA / "mask_review_decisions.csv"
).set_index("file_id")

assert manifest["file_id"].is_unique
assert queue.index.is_unique
assert decisions.index.is_unique

assert len(manifest) == 2504

print("Existing evidence: PASS")
print("Development-only isolation: PASS")

OUT.mkdir(parents=True, exist_ok=False)

# ==========================================
# 2. Training-only class weights
# ==========================================

train = manifest.loc[
    manifest["proposed_split"].eq("train")
].copy()

assert len(train) == 1823

counts = train["class_id"].value_counts().sort_index()

assert counts.to_dict() == {
    0: 802,
    1: 258,
    2: 763
}

labels = {
    0: "Healthy",
    1: "Fungal",
    2: "Mosaic Virus"
}

weights = len(train) / (3 * counts)

weight_table = pd.DataFrame({
    "class_id": counts.index,
    "canonical_label": [
        labels[i] for i in counts.index
    ],
    "training_images": counts.values,
    "ce_class_weight": weights.values
})

assert np.isclose(
    np.sum(counts.values * weights.values),
    len(train)
)

weight_path = OUT / "class_weights.csv"

weight_table.to_csv(weight_path, index=False)

print("\nTRAINING-ONLY CLASS WEIGHTS")
print(weight_table.round(6).to_string(index=False))

# ==========================================
# 3. Save reusable augmentation implementation
# ==========================================

augmentation_code = '''
import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

def shared_geometry(image, mask, rng, size=320):

    assert image.size == mask.size

    flipped = bool(rng.random() < 0.5)
    angle = float(rng.uniform(-10, 10))
    scale = float(rng.uniform(0.90, 0.98))

    if flipped:
        image = ImageOps.mirror(image)
        mask = ImageOps.mirror(mask)

    # Initial aspect-preserving resize
    # Limits native-resolution memory consumption.

    ratio = size / max(image.size)

    shape = tuple(
        max(1, round(v * ratio))
        for v in image.size
    )

    image = image.resize(
        shape, Image.Resampling.BILINEAR
    )

    mask = mask.resize(
        shape, Image.Resampling.NEAREST
    )

    # Expanded rotation avoids geometric clipping.

    image = image.rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        expand=True,
        fillcolor=(255, 255, 255)
    )

    mask = mask.rotate(
        angle,
        resample=Image.Resampling.NEAREST,
        expand=True,
        fillcolor=0
    )

    assert image.size == mask.size

    ratio = size * scale / max(image.size)

    shape = tuple(
        min(size, max(1, round(v * ratio)))
        for v in image.size
    )

    image = image.resize(
        shape, Image.Resampling.BILINEAR
    )

    mask = mask.resize(
        shape, Image.Resampling.NEAREST
    )

    x = int(rng.integers(0, size-shape[0]+1))
    y = int(rng.integers(0, size-shape[1]+1))

    image_canvas = Image.new(
        "RGB", (size, size), "white"
    )

    mask_canvas = Image.new(
        "L", (size, size), 0
    )

    image_canvas.paste(image, (x, y))
    mask_canvas.paste(mask, (x, y))

    params = {
        "flipped": flipped,
        "rotation_degrees": angle,
        "scale": scale,
        "position_x": x,
        "position_y": y
    }

    return (
        np.asarray(image_canvas).copy(),
        np.asarray(mask_canvas) > 0,
        params
    )

def shared_photometric(rgb, brightness, contrast):

    # Fixed pivot rather than image-dependent mean.
    # Equal pixels receive identical transformations
    # regardless of background content.

    x = rgb.astype(np.float32)

    x = (x - 127.5) * contrast + 127.5
    x = x * brightness

    return np.clip(
        np.rint(x), 0, 255
    ).astype(np.uint8)

def normalize_imagenet(rgb):

    x = rgb.astype(np.float32) / 255.0

    x = (x - IMAGENET_MEAN) / IMAGENET_STD

    return np.ascontiguousarray(
        x.transpose(2, 0, 1)
    )
'''

module_path = OUT / "augmentation_candidate.py"
module_path.write_text(augmentation_code)

exec(compile(
    augmentation_code,
    str(module_path),
    "exec"
))

# ==========================================
# 4. Verify background manifest and sample
# ==========================================

banks = pd.read_csv(
    BG / "background_bank_manifest.csv"
)

assert len(banks) == 384

assert banks["class_assignment"].eq("none").all()

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values("asset_id").reset_index(drop=True)

assert len(train_bg) == 192

for r in train_bg.itertuples(index=False):
    assert sha(BG / r.relative_path) == r.sha256

sample = pilot[
    ["file_id", "canonical_label"]
].drop_duplicates().sort_values("file_id")

assert len(sample) == 9

source = manifest.set_index("file_id")

assert source.loc[
    sample["file_id"], "proposed_split"
].eq("train").all()

assert decisions.loc[
    sample["file_id"], "decision"
].eq("A").all()

# Same background schedule across all classes.

rng = np.random.default_rng(SEED)

families = ["neutral", "soil", "vegetation"]

bg_schedule = []

for family in families:

    pool = train_bg.loc[
        train_bg["family"].eq(family)
    ].reset_index(drop=True)

    assert len(pool) == 64

    row = pool.iloc[int(rng.integers(len(pool)))]

    bg_schedule.append(row)

print("\nTraining backgrounds: 192/192 verified")
print("Accepted training pilot images: 9")

# ==========================================
# 5. Shared augmentation pilot
# ==========================================

records = []

for cls, frame in sample.groupby("canonical_label"):

    sheet = Image.new(
        "RGB", (1080, 1110), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

        fid = r.file_id
        q = queue.loc[fid]
        s = source.loc[fid]

        source_path = DATA / q["relative_path"]
        mask_path = MASK_RUN / q["mask_path"]

        assert sha(source_path) == s["sha256"]
        assert sha(mask_path) == q["mask_sha256"]

        with Image.open(source_path) as im:
            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        with Image.open(mask_path) as im:
            original_mask = im.convert("L")

        assert original.size == original_mask.size

        # Reproducible per-image seed independent
        # of class or disease label.

        image_seed = int.from_bytes(
            hashlib.sha256(
                f"{SEED}|{fid}".encode()
            ).digest()[:8],
            "little"
        )

        image_rng = np.random.default_rng(image_seed)

        view_a, mask, params = shared_geometry(
            original,
            original_mask,
            image_rng,
            SIZE
        )

        assert mask.any() and not mask.all()

        bg = bg_schedule[i]

        with Image.open(BG / bg["relative_path"]) as im:

            view_b = np.array(
                ImageOps.fit(
                    im.convert("RGB"),
                    (SIZE, SIZE),
                    method=Image.Resampling.BILINEAR
                )
            )

        # Provisional hard-mask compositing.
        # No boundary blending in this pilot.

        view_b[mask] = view_a[mask]

        before_equal = np.array_equal(
            view_a[mask],
            view_b[mask]
        )

        assert before_equal

        brightness = float(
            image_rng.uniform(0.90, 1.10)
        )

        contrast = float(
            image_rng.uniform(0.90, 1.10)
        )

        view_a = shared_photometric(
            view_a, brightness, contrast
        )

        view_b = shared_photometric(
            view_b, brightness, contrast
        )

        after_equal = np.array_equal(
            view_a[mask],
            view_b[mask]
        )

        assert after_equal

        changed_background = int(
            np.any(
                view_a[~mask] != view_b[~mask],
                axis=1
            ).sum()
        )

        assert changed_background > 0

        tensor_a = normalize_imagenet(view_a)
        tensor_b = normalize_imagenet(view_b)

        assert tensor_a.shape == (3, SIZE, SIZE)
        assert tensor_b.shape == (3, SIZE, SIZE)

        assert tensor_a.dtype == np.float32
        assert tensor_b.dtype == np.float32

        assert np.isfinite(tensor_a).all()
        assert np.isfinite(tensor_b).all()

        assert np.array_equal(
            tensor_a[:, mask],
            tensor_b[:, mask]
        )

        records.append({
            "file_id": fid,
            "canonical_label": cls,
            "partition": "train",
            "image_seed": image_seed,
            "background_asset_id": bg["asset_id"],
            "background_family": bg["family"],
            "brightness": brightness,
            "contrast": contrast,
            **params,
            "foreground_equal_before_photometric":
                before_equal,
            "foreground_equal_after_photometric":
                after_equal,
            "normalized_foreground_equal": True,
            "changed_background_pixels":
                changed_background,
            "normalized_shape": str(tensor_a.shape),
            "finite_normalization": True,
            "visual_qa": "pending"
        })

        y = i * 370

        draw.text(
            (8, y+5),
            f"{fid} | {cls} | {bg['family']}",
            fill="black"
        )

        views = [
            original.copy(),
            Image.fromarray(view_a),
            Image.fromarray(view_b)
        ]

        titles = [
            "Original",
            "Standard view A",
            "Randomized view B"
        ]

        for j, (view, title) in enumerate(
            zip(views, titles)
        ):

            view.thumbnail((340, 320))

            x = j * 360 + 8

            draw.text(
                (x, y+24),
                title,
                fill="black"
            )

            sheet.paste(view, (x, y+42))

    path = OUT / (
        f"augmentation_{cls.replace(' ', '_')}.png"
    )

    sheet.save(path)

    print("Saved:", path.name, flush=True)

# ==========================================
# 6. Save numerical QA results
# ==========================================

results = pd.DataFrame(records)

assert len(results) == 9

assert results[
    "foreground_equal_before_photometric"
].all()

assert results[
    "foreground_equal_after_photometric"
].all()

assert results["normalized_foreground_equal"].all()
assert results["finite_normalization"].all()

results_path = OUT / "augmentation_pilot_results.csv"

results.to_csv(results_path, index=False)

print("\nAUGMENTATION NUMERICAL QA")

print("Paired geometry: 9/9 PASS")
print("Foreground equality before photometric: 9/9 PASS")
print("Foreground equality after photometric: 9/9 PASS")
print("Normalized foreground equality: 9/9 PASS")
print("Tensor shape and finite values: 18/18 PASS")

# ==========================================
# 7. Record pilot configuration
# ==========================================

config = {
    "cell": 68,
    "run_id": RUN,
    "seed": SEED,
    "pilot_resolution": SIZE,
    "final_input_resolution_frozen": False,
    "horizontal_flip_probability": 0.5,
    "vertical_flip": False,
    "rotation_degrees": [-10, 10],
    "canvas_scale": [0.90, 0.98],
    "brightness_range": [0.90, 1.10],
    "contrast_range": [0.90, 1.10],
    "contrast_pivot": 127.5,
    "shared_pair_transforms": True,
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "class_order": ["Healthy", "Fungal", "Mosaic Virus"],
    "ce_class_weights": weights.tolist(),
    "class_weight_formula": "N_train/(3*n_class)",
    "training_images": 1823,
    "compositing_method": "provisional_hard_mask",
    "boundary_blending_candidate_retained": True,
    "boundary_method_frozen": False,
    "boundary_visual_qa": {
        "soil_comparisons_reviewed": 9,
        "visible_major_lesion_removal": "none_detected",
        "residual_fringe": True,
        "reviewer": "AI_assisted_contact_sheet_review"
    },
    "background_preview_qa": {
        "development_assets_reviewed": 9,
        "reviewer": "AI_assisted_contact_sheet_review",
        "full_bank_visual_review": False
    },
    "augmentation_visual_qa_complete": False,
    "full_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "target_images_opened": 0,
    "internal_test_images_opened": 0,
    "diagnostic_backgrounds_opened": 0,
    "module_sha256": sha(module_path),
    "class_weights_sha256": sha(weight_path),
    "results_sha256": sha(results_path)
}

(OUT / "augmentation_candidate_config.json").write_text(
    json.dumps(config, indent=4)
)

# ==========================================
# 8. Immediate backup
# ==========================================

backup = Path(
    f"/kaggle/working/BI-EDE_Cell68_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):
        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in OUT.iterdir():

        if p.is_file():

            assert hashlib.sha256(
                z.read(p.name)
            ).hexdigest() == sha(p)

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 68 COMPLETE")
print("STANDARD AUGMENTATION: PILOT READY")
print("CLASS WEIGHTS: COMPUTED")
print("NORMALIZATION: VERIFIED ON PILOT")
print("VISUAL QA: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
