
# BI-EDE | Stage 02 | Scientific Cell 65
# Independent Synthetic Background Banks

import cv2
import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")
DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "background_banks" / RUN
DEV = OUT / "development"
LOCK = OUT / "locked_diagnostic"

SIZE = 512
MASTER_SEED = 2026

cv2.setNumThreads(1)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# 1. Verify previous checkpoint and isolation

checkpoint = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

assert sha(QA / "mask_review_decisions.csv") == (
    checkpoint["decision_sha256"]
)

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

DEV.mkdir(parents=True, exist_ok=False)
LOCK.mkdir(parents=True, exist_ok=False)

print("Previous QA checkpoint: PASS")
print("Development-only isolation: PASS")
print("Mask QA remains pending")

# 2. Define independent background mechanisms

generator_code = '''
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PALETTES = {
    "neutral": [
        [175, 175, 175],
        [212, 207, 196],
        [135, 145, 150]
    ],
    "soil": [
        [95, 66, 44],
        [158, 117, 77],
        [190, 155, 112]
    ],
    "vegetation": [
        [48, 77, 36],
        [88, 124, 55],
        [141, 161, 83]
    ]
}

def lowres_field(rng, size, grid):
    a = rng.random((grid, grid)).astype(np.float32)
    return cv2.resize(
        a, (size, size),
        interpolation=cv2.INTER_CUBIC
    )

def to_image(arr):
    return Image.fromarray(
        np.clip(arr, 0, 255).astype(np.uint8)
    )

def training_texture(rng, family, size):

    # Mechanism A: continuous multiscale noise

    palette = np.asarray(
        PALETTES[family], dtype=np.float32
    )

    base = palette[rng.integers(0, len(palette))]

    coarse = lowres_field(rng, size, 4)
    medium = lowres_field(rng, size, 18)
    fine = lowres_field(rng, size, 85)

    amplitudes = {
        "neutral": (30, 8, 2),
        "soil": (45, 30, 20),
        "vegetation": (65, 35, 7)
    }

    a, b, c = amplitudes[family]

    field = (
        a * (coarse - 0.5)
        + b * (medium - 0.5)
        + c * (fine - 0.5)
    )

    arr = base[None, None, :] + field[:, :, None]

    arr += rng.normal(
        0, 2, size=(size, size, 3)
    )

    return to_image(arr)

def challenge_scene(rng, family, size):

    # Mechanism B: layered geometric scene rendering
    # No multiscale noise textures from training

    palette = np.asarray(PALETTES[family])

    base = tuple(
        map(int, palette[rng.integers(0, 3)])
    )

    canvas = Image.new("RGB", (size, size), base)
    draw = ImageDraw.Draw(canvas)

    count = {
        "neutral": 8,
        "soil": 220,
        "vegetation": 75
    }[family]

    for _ in range(count):

        x, y = rng.integers(-40, size + 40, size=2)

        color = palette[rng.integers(0, 3)]
        color = tuple(
            np.clip(
                color + rng.integers(-20, 21),
                0, 255
            ).astype(int)
        )

        if family == "neutral":

            rx = int(rng.integers(70, 250))
            ry = int(rng.integers(50, 200))

            draw.ellipse(
                (x-rx, y-ry, x+rx, y+ry),
                fill=color
            )

        elif family == "soil":

            rx = int(rng.integers(3, 22))
            ry = int(rng.integers(2, 13))

            draw.ellipse(
                (x-rx, y-ry, x+rx, y+ry),
                fill=color
            )

        else:

            # Abstract vegetation-like silhouettes
            length = float(rng.integers(20, 150))
            angle = rng.uniform(0, 2*np.pi)

            dx = np.cos(angle) * length
            dy = np.sin(angle) * length

            points = [
                (x, y),
                (x+dx*0.45-dy*0.22,
                 y+dy*0.45+dx*0.22),
                (x+dx, y+dy),
                (x+dx*0.45+dy*0.22,
                 y+dy*0.45-dx*0.22)
            ]

            draw.polygon(points, fill=color)

    blur = {
        "neutral": 40,
        "soil": 1.5,
        "vegetation": 9
    }[family]

    return canvas.filter(
        ImageFilter.GaussianBlur(
            blur * rng.uniform(0.8, 1.3)
        )
    )

def diagnostic_texture(rng, family, size):

    # Mechanism C: independent radial illumination fields

    palette = np.asarray(
        PALETTES[family], dtype=np.float32
    )

    y, x = np.mgrid[0:size, 0:size].astype(np.float32)

    field = np.zeros((size, size), dtype=np.float32)

    for _ in range(12):

        cx, cy = rng.uniform(0, size, 2)
        radius = rng.uniform(size/12, size/2)

        field += rng.uniform(-1, 1) * np.exp(
            -((x-cx)**2 + (y-cy)**2)
            / (2*radius**2)
        )

    field = np.clip(field, -1, 1)

    base = palette[rng.integers(0, 3)]

    amplitude = {
        "neutral": 35,
        "soil": 45,
        "vegetation": 55
    }[family]

    arr = (
        base[None, None, :]
        + amplitude * field[:, :, None]
    )

    return to_image(arr)
'''

generator_path = DEV / "background_generator.py"
generator_path.write_text(generator_code)

exec(compile(
    generator_code,
    str(generator_path),
    "exec"
))

# 3. Prespecified bank allocation

BANKS = {
    "train": {
        "id": 1,
        "per_family": 64,
        "mechanism": "multiscale_noise"
    },
    "selection_challenge": {
        "id": 2,
        "per_family": 32,
        "mechanism": "layered_scene_rendering"
    },
    "fusion_challenge": {
        "id": 3,
        "per_family": 32,
        "mechanism": "layered_scene_rendering"
    },
    "locked_diagnostic": {
        "id": 4,
        "per_family": 32,
        "mechanism": "radial_illumination_fields"
    }
}

FAMILIES = ["neutral", "soil", "vegetation"]

records = []

# 4. Generate all synthetic assets

for bank, config in BANKS.items():

    destination = (
        LOCK if bank == "locked_diagnostic"
        else DEV
    )

    folder = destination / bank
    folder.mkdir()

    for family_id, family in enumerate(FAMILIES):

        for i in range(config["per_family"]):

            seed = int(
                np.random.SeedSequence([
                    MASTER_SEED,
                    config["id"],
                    family_id,
                    i
                ]).generate_state(1)[0]
            )

            rng = np.random.default_rng(seed)

            if bank == "train":
                im = training_texture(
                    rng, family, SIZE
                )

            elif bank == "locked_diagnostic":
                im = diagnostic_texture(
                    rng, family, SIZE
                )

            else:
                im = challenge_scene(
                    rng, family, SIZE
                )

            assert im.mode == "RGB"
            assert im.size == (SIZE, SIZE)

            asset_id = f"BG_{bank}_{family}_{i+1:03d}"

            path = folder / f"{asset_id}.png"

            im.save(path, compress_level=3)

            with Image.open(path) as check:
                pixels = np.asarray(check.convert("RGB"))

            records.append({
                "asset_id": asset_id,
                "bank": bank,
                "family": family,
                "generation_mechanism": config["mechanism"],
                "seed": seed,
                "width": SIZE,
                "height": SIZE,
                "relative_path": str(
                    path.relative_to(destination)
                ),
                "sha256": sha(path),
                "pixel_sha256": hashlib.sha256(
                    pixels.tobytes()
                ).hexdigest(),
                "origin": "project_generated_synthetic",
                "license": "project_generated_no_third_party_assets",
                "class_assignment": "none",
                "target_pixels_used": False
            })

    print("Generated:", bank, flush=True)

# 5. Verify disjointness

manifest = pd.DataFrame(records)

assert len(manifest) == 480

for column in [
    "asset_id", "seed", "sha256", "pixel_sha256"
]:
    assert manifest[column].is_unique, (
        f"Duplicate detected: {column}"
    )

assert manifest["bank"].value_counts().to_dict() == {
    "train": 192,
    "selection_challenge": 96,
    "fusion_challenge": 96,
    "locked_diagnostic": 96
}

assert manifest["class_assignment"].eq("none").all()
assert not manifest["target_pixels_used"].any()

dev_manifest = manifest.loc[
    manifest["bank"].ne("locked_diagnostic")
].copy()

locked_manifest = manifest.loc[
    manifest["bank"].eq("locked_diagnostic")
].copy()

dev_manifest.to_csv(
    DEV / "background_bank_manifest.csv",
    index=False
)

locked_manifest.to_csv(
    LOCK / "diagnostic_background_manifest.csv",
    index=False
)

print("\nBACKGROUND DISTRIBUTION")

print(pd.crosstab(
    manifest["bank"],
    manifest["family"]
).to_string())

print("\nAsset IDs: UNIQUE")
print("Generation seeds: UNIQUE")
print("File hashes: UNIQUE")
print("Pixel hashes: UNIQUE")
print("Class assignments: NONE")

# 6. Development preview only
# Diagnostic images are not displayed or previewed.

preview = Image.new(
    "RGB", (900, 660), "white"
)

draw = ImageDraw.Draw(preview)

for row, bank in enumerate([
    "train",
    "selection_challenge",
    "fusion_challenge"
]):

    for col, family in enumerate(FAMILIES):

        item = dev_manifest.loc[
            dev_manifest["bank"].eq(bank)
            & dev_manifest["family"].eq(family)
        ].iloc[0]

        with Image.open(
            DEV / item["relative_path"]
        ) as im:

            im = im.resize(
                (280, 180),
                Image.Resampling.LANCZOS
            )

        x = col * 300
        y = row * 220

        draw.text(
            (x+8, y+5),
            f"{bank} | {family}",
            fill="black"
        )

        preview.paste(im, (x+8, y+25))

preview.save(DEV / "background_bank_preview.png")

# 7. Save generation configuration

config = {
    "cell": 65,
    "run_id": RUN,
    "master_seed": MASTER_SEED,
    "image_size": SIZE,
    "bank_configuration": BANKS,
    "families": FAMILIES,
    "total_assets": 480,
    "source_images_opened": 0,
    "target_images_opened": 0,
    "internal_test_images_opened": 0,
    "external_assets_used": False,
    "class_independent_generation": True,
    "unique_file_hashes": True,
    "unique_pixel_hashes": True,
    "numpy_version": np.__version__,
    "opencv_version": cv2.__version__,
    "generator_sha256": sha(generator_path),
    "visual_background_qa_complete": False,
    "background_banks_frozen": False,
    "final_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False
}

(DEV / "background_bank_config.json").write_text(
    json.dumps(config, indent=4)
)

(LOCK / "background_generator.py").write_text(
    generator_code
)

# 8. Create separate persistent backups

def make_archive(folder, name):

    archive = Path("/kaggle/working") / name

    with zipfile.ZipFile(
        archive, "x", zipfile.ZIP_STORED
    ) as z:

        for p in sorted(folder.rglob("*")):

            if p.is_file():
                z.write(p, p.relative_to(folder))

    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None

        for p in folder.rglob("*"):

            if p.is_file():

                assert hashlib.sha256(
                    z.read(str(p.relative_to(folder)))
                ).hexdigest() == sha(p)

    return archive

# Diagnostic backup stays separate from development.

diagnostic_zip = make_archive(
    LOCK,
    f"BI-EDE_Locked_Diagnostic_BG_{RUN}.zip"
)

lock_record = {
    "archive": diagnostic_zip.name,
    "archive_sha256": sha(diagnostic_zip),
    "manifest_sha256": sha(
        LOCK / "diagnostic_background_manifest.csv"
    ),
    "assets": 96,
    "allowed_use": "Stage05_after_pipeline_freeze",
    "allowed_for_training": False,
    "diagnostic_preview_generated": False
}

(DEV / "diagnostic_bank_lock.json").write_text(
    json.dumps(lock_record, indent=4)
)

development_zip = make_archive(
    DEV,
    f"BI-EDE_Development_BG_{RUN}.zip"
)

print("\nVERIFIED BACKUPS")

for path in [development_zip, diagnostic_zip]:

    print("\nArchive:", path)
    print("SHA256:", sha(path))
    print("Size MiB:", round(
        path.stat().st_size / 2**20, 2
    ))

print("\nPreview:", DEV / "background_bank_preview.png")

print("\nSTATUS: CELL 65 COMPLETE")
print("BACKGROUND ASSETS GENERATED: 480")
print("DEVELOPMENT ASSETS: 384")
print("DIAGNOSTIC ASSETS: 96")
print("BACKGROUND VISUAL QA: PENDING")
print("FINAL MASK QA: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
