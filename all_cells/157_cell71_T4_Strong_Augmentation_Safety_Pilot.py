
# BI-EDE | Stage 02 | Scientific Cell 71
# T4 Strong Augmentation Safety Pilot

import json
import hashlib
import zipfile
import importlib.util
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from datetime import datetime, timezone
from collections import Counter

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

CHALLENGE = ROOT / (
    "challenge_validation/20261130T072000_484563Z"
)

PIPE = ROOT / (
    "dataset_pipeline/20261130T071428_954383Z"
)

AUG = ROOT / (
    "augmentation_pilot/20261130T070954_016438Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "t4_strong_augmentation" / RUN

SIZE = 320
SEED = 2026

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Verify existing evidence and isolation
# ==========================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

assert sha(DATA / "manifest.csv") == (
    report["development_manifest_sha256"]
)

challenge_config = json.loads(
    (CHALLENGE / "challenge_config.json").read_text()
)

assert sha(
    CHALLENGE / "challenge_variant_manifest.csv"
) == challenge_config["schedule_sha256"]

assert challenge_config["smoke_test_pass"]

pipeline_config = json.loads(
    (PIPE / "pipeline_tests.json").read_text()
)

assert sha(PIPE / "dataset_pipeline.py") == (
    pipeline_config["pipeline_sha256"]
)

aug_config = json.loads(
    (AUG / "augmentation_candidate_config.json").read_text()
)

previous_pilot_path = AUG / "augmentation_pilot_results.csv"

assert sha(previous_pilot_path) == (
    aug_config["results_sha256"]
)

manifest = pd.read_csv(DATA / "manifest.csv")

assert len(manifest) == 2504
assert manifest["file_id"].is_unique

train = manifest.loc[
    manifest["proposed_split"].eq("train")
].copy()

assert len(train) == 1823

assert train["class_id"].value_counts().to_dict() == {
    0: 802,
    1: 258,
    2: 763
}

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

OUT.mkdir(parents=True, exist_ok=False)

# ==========================================
# 2. Reusable T4 augmentation candidate
# ==========================================

module_code = r'''
import hashlib
import numpy as np

from PIL import Image, ImageOps

OPERATIONS = [
    "rotation",
    "scale",
    "brightness",
    "contrast"
]

MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

def stable_seed(seed, epoch, file_id, view):

    raw = (
        f"{seed}|{epoch}|{file_id}|T4|{view}"
    ).encode()

    return int.from_bytes(
        hashlib.sha256(raw).digest()[:8],
        "little"
    )

def strong_view(image, rng, size=320):

    selected = rng.choice(
        OPERATIONS,
        size=2,
        replace=False
    ).tolist()

    flipped = bool(rng.random() < 0.5)

    angle = (
        float(rng.uniform(-20, 20))
        if "rotation" in selected else 0.0
    )

    scale = (
        float(rng.uniform(0.78, 0.90))
        if "scale" in selected else 0.94
    )

    brightness = (
        float(rng.uniform(0.80, 1.20))
        if "brightness" in selected else 1.0
    )

    contrast = (
        float(rng.uniform(0.80, 1.20))
        if "contrast" in selected else 1.0
    )

    image = image.convert("RGB")

    if flipped:
        image = ImageOps.mirror(image)

    # Initial aspect-preserving resize.

    ratio = size / max(image.size)

    image = image.resize(
        tuple(
            max(1, round(v * ratio))
            for v in image.size
        ),
        Image.Resampling.BILINEAR
    )

    # Expanded rotation prevents cropping.

    if angle != 0:

        image = image.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=True,
            fillcolor=(255, 255, 255)
        )

    ratio = size * scale / max(image.size)

    shape = tuple(
        max(1, min(size, round(v * ratio)))
        for v in image.size
    )

    image = image.resize(
        shape,
        Image.Resampling.BILINEAR
    )

    x = int(rng.integers(0, size-shape[0]+1))
    y = int(rng.integers(0, size-shape[1]+1))

    canvas = Image.new(
        "RGB", (size, size), "white"
    )

    canvas.paste(image, (x, y))

    # Fixed-pivot photometric operations.

    rgb = np.asarray(canvas).astype(np.float32)

    rgb = (rgb - 127.5) * contrast + 127.5
    rgb = rgb * brightness

    clipped_fraction = float(
        np.mean((rgb < 0) | (rgb > 255))
    )

    rgb = np.clip(
        np.rint(rgb), 0, 255
    ).astype(np.uint8)

    params = {
        "selected_operations": "|".join(selected),
        "flipped": flipped,
        "rotation_degrees": angle,
        "canvas_scale": scale,
        "brightness": brightness,
        "contrast": contrast,
        "position_x": x,
        "position_y": y,
        "clipped_channel_fraction": clipped_fraction
    }

    return rgb, params

def normalize(rgb):

    x = rgb.astype(np.float32) / 255.0

    return np.ascontiguousarray(
        ((x - MEAN) / STD).transpose(2, 0, 1)
    )
'''

module_path = OUT / "t4_augmentation_candidate.py"
module_path.write_text(module_code)

spec = importlib.util.spec_from_file_location(
    "t4_candidate", module_path
)

t4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t4)

# ==========================================
# 3. Select new source-training samples
# ==========================================

previous = pd.read_csv(previous_pilot_path)

pool = train.loc[
    ~train["file_id"].isin(previous["file_id"])
].copy()

rng = np.random.default_rng(SEED)

samples = []

for cid in [0, 1, 2]:

    eligible = pool.loc[
        pool["class_id"].eq(cid)
    ].sort_values("file_id")

    chosen = rng.choice(
        len(eligible),
        size=4,
        replace=False
    )

    samples.append(eligible.iloc[chosen])

sample = pd.concat(
    samples, ignore_index=True
)

assert len(sample) == 12
assert sample["file_id"].is_unique
assert sample["proposed_split"].eq("train").all()

assert not set(sample["file_id"]) & set(
    previous["file_id"]
)

print("\nNEW TRAINING PILOT SAMPLES")

print(
    sample["canonical_label"]
    .value_counts()
    .to_string()
)

# ==========================================
# 4. Generate two independent T4 views
# ==========================================

records = []
operation_counts = Counter()

for cls, frame in sample.groupby("canonical_label"):

    sheet = Image.new(
        "RGB", (1080, 1480), "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(frame.itertuples(index=False)):

        source_path = DATA / r.relative_path

        assert sha(source_path) == r.sha256

        with Image.open(source_path) as im:

            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        views = []

        for view_id in ["A", "B"]:

            seed = t4.stable_seed(
                SEED, 0, r.file_id, view_id
            )

            rgb, params = t4.strong_view(
                original,
                np.random.default_rng(seed),
                SIZE
            )

            # Same-seed deterministic replay.

            repeated, repeated_params = t4.strong_view(
                original,
                np.random.default_rng(seed),
                SIZE
            )

            assert np.array_equal(rgb, repeated)
            assert params == repeated_params

            tensor = t4.normalize(rgb)

            assert tensor.shape == (3, SIZE, SIZE)
            assert tensor.dtype == np.float32
            assert np.isfinite(tensor).all()

            ops = params[
                "selected_operations"
            ].split("|")

            assert len(ops) == len(set(ops)) == 2

            assert set(ops).issubset(t4.OPERATIONS)

            operation_counts.update(ops)

            records.append({
                "file_id": r.file_id,
                "class_id": int(r.class_id),
                "canonical_label": cls,
                "partition": "train",
                "view_id": view_id,
                "seed": seed,
                **params,
                "normalized_shape": str(tensor.shape),
                "finite_tensor": True,
                "deterministic_replay": True,
                "mask_used": False,
                "background_replaced": False,
                "visual_qa": "pending"
            })

            views.append((rgb, params))

        assert not np.array_equal(
            views[0][0], views[1][0]
        ), f"Identical views: {r.file_id}"

        y = i * 370

        draw.text(
            (8, y+5),
            f"{r.file_id} | {cls}",
            fill="black"
        )

        preview = original.copy()
        preview.thumbnail((340, 320))

        draw.text(
            (8, y+25), "Original", fill="black"
        )

        sheet.paste(preview, (8, y+45))

        for j, (rgb, params) in enumerate(views):

            x = (j+1)*360 + 8

            title = (
                f"T4 {'AB'[j]} | "
                f"{params['selected_operations']}"
            )

            draw.text(
                (x, y+25), title, fill="black"
            )

            sheet.paste(
                Image.fromarray(rgb),
                (x, y+45)
            )

    path = OUT / f"T4_{cls.replace(' ', '_')}.png"

    sheet.save(path)

    print("Saved:", path.name, flush=True)

# ==========================================
# 5. Numerical verification
# ==========================================

results = pd.DataFrame(records)

assert len(results) == 24
assert results["seed"].is_unique

assert results.groupby(
    "file_id"
).size().eq(2).all()

assert results["finite_tensor"].all()
assert results["deterministic_replay"].all()

assert not results["mask_used"].any()
assert not results["background_replaced"].any()

assert sum(operation_counts.values()) == 48

print("\nT4 OPERATION COVERAGE")

for operation in t4.OPERATIONS:

    print(
        operation,
        ":", operation_counts[operation]
    )

print("\nT4 NUMERICAL QA")
print("Two views per source image: PASS")
print("Deterministic replay: 24/24 PASS")
print("Finite normalized tensors: 24/24 PASS")
print("Different paired views: 12/12 PASS")
print("Foreground masks used: NONE")
print("Background replacement: NONE")

print("\nPHOTOMETRIC CLIPPING INDICATOR")

print(
    results.groupby("canonical_label")[
        "clipped_channel_fraction"
    ].agg(["mean", "max"]).round(6).to_string()
)

# ==========================================
# 6. Save configuration and evidence
# ==========================================

results_path = OUT / "t4_pilot_results.csv"

results.to_csv(results_path, index=False)

config = {
    "cell": 71,
    "run_id": RUN,
    "regime": "T4",
    "definitive_backbone": "EfficientNet-B0",
    "definitive_seeds": [42, 123, 2026],
    "views_per_image": 2,
    "classification_loss": "mean_weighted_CE",
    "consistency_loss": False,
    "pilot_resolution": SIZE,
    "pilot_seed": SEED,
    "pilot_training_images": 12,
    "pilot_augmented_views": 24,
    "policy": "restricted_RandAugment_style",
    "exact_published_RandAugment": False,
    "operations_per_view": 2,
    "allowed_operations": t4.OPERATIONS,
    "operation_counts": dict(operation_counts),
    "horizontal_flip_probability": 0.5,
    "rotation_range": [-20, 20],
    "scale_range": [0.78, 0.90],
    "brightness_range": [0.80, 1.20],
    "contrast_range": [0.80, 1.20],
    "background_randomization": False,
    "aggressive_crop": False,
    "strong_hue": False,
    "random_erasing": False,
    "mixup": False,
    "cutmix": False,
    "numerical_smoke_test_pass": True,
    "visual_safety_review_complete": False,
    "t4_policy_frozen": False,
    "full_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "models_trained": 0,
    "target_images_opened": 0,
    "internal_test_images_opened": 0,
    "diagnostic_backgrounds_opened": 0,
    "module_sha256": sha(module_path),
    "results_sha256": sha(results_path)
}

(OUT / "t4_candidate_config.json").write_text(
    json.dumps(config, indent=4)
)

# ==========================================
# 7. Immediate verified backup
# ==========================================

backup = Path(
    f"/kaggle/working/BI-EDE_Cell71_{RUN}.zip"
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

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 71 COMPLETE")
print("T4 NUMERICAL SMOKE TEST: PASS")
print("T4 VISUAL SAFETY REVIEW: PENDING")
print("STAGE 02 QUALITY GATE: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
