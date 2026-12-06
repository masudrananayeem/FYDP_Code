
# BI-EDE | Stage 02 | Scientific Cell 70
# Fixed Challenge Validation Schedule & Smoke Test

import json
import hashlib
import zipfile
import importlib.util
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
    "background_banks/20261130T065405_677016Z/development"
)

PIPE = ROOT / (
    "dataset_pipeline/20261130T071428_954383Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "challenge_validation" / RUN

SIZE = 320
SEED = 2026

FAMILIES = ["neutral", "soil", "vegetation"]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Verify previous evidence
# ==========================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

pipeline_report = json.loads(
    (PIPE / "pipeline_tests.json").read_text()
)

assert sha(PIPE / "dataset_pipeline.py") == (
    pipeline_report["pipeline_sha256"]
)

assert pipeline_report["paired_loader_tests_pass"]
assert pipeline_report["clean_loader_tests_pass"]

qa_report = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

decision_path = QA / "mask_review_decisions.csv"

assert sha(decision_path) == qa_report["decision_sha256"]

mask_report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == mask_report[
    "prioritized_review_queue_sha256"
]

assert sha(DATA / "manifest.csv") == mask_report[
    "development_manifest_sha256"
]

manifest = pd.read_csv(DATA / "manifest.csv")
queue = pd.read_csv(queue_path)
decisions = pd.read_csv(decision_path)

assert manifest["file_id"].is_unique
assert queue["file_id"].is_unique
assert decisions["file_id"].is_unique

assert manifest.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

print("Previous evidence: PASS")
print("Development-only isolation: PASS")
print("Source group isolation: PASS")

OUT.mkdir(parents=True, exist_ok=False)

# ==========================================
# 2. Verify independent challenge banks
# ==========================================

banks = pd.read_csv(
    BG / "background_bank_manifest.csv"
)

assert len(banks) == 384
assert banks["asset_id"].is_unique
assert banks["sha256"].is_unique
assert banks["pixel_sha256"].is_unique
assert banks["class_assignment"].eq("none").all()

challenge = banks.loc[
    banks["bank"].isin([
        "selection_challenge",
        "fusion_challenge"
    ])
].copy()

assert len(challenge) == 192

for r in challenge.itertuples(index=False):

    assert sha(BG / r.relative_path) == r.sha256

    assert r.generation_mechanism == (
        "layered_scene_rendering"
    )

assert banks.loc[
    banks["bank"].eq("train"),
    "generation_mechanism"
].eq("multiscale_noise").all()

print("Independent challenge assets: 192/192 PASS")
print("Training/challenge asset disjointness: PASS")

# ==========================================
# 3. Generate fixed variant schedule
# ==========================================

validation = manifest.loc[
    manifest["proposed_split"].isin([
        "selection", "fusion"
    ])
].sort_values("file_id")

assert len(validation) == 681

assert validation["proposed_split"].value_counts().to_dict() == {
    "selection": 445,
    "fusion": 236
}

records = []

for r in validation.itertuples(index=False):

    bank = r.proposed_split + "_challenge"

    for family in FAMILIES:

        pool = challenge.loc[
            challenge["bank"].eq(bank)
            & challenge["family"].eq(family)
        ].sort_values("asset_id").reset_index(drop=True)

        assert len(pool) == 32

        # Fixed assignment independent of class label,
        # model backbone, training regime and training seed.

        assignment_seed = int.from_bytes(
            hashlib.sha256(
                f"{SEED}|{r.file_id}|{family}".encode()
            ).digest()[:8],
            "little"
        )

        rng = np.random.default_rng(assignment_seed)

        bg = pool.iloc[int(rng.integers(len(pool)))]

        records.append({
            "variant_id": f"{r.file_id}_{family}",
            "file_id": r.file_id,
            "class_id": int(r.class_id),
            "canonical_label": r.canonical_label,
            "partition": r.proposed_split,
            "background_family": family,
            "background_asset_id": bg["asset_id"],
            "background_relative_path": bg["relative_path"],
            "background_sha256": bg["sha256"],
            "assignment_seed": assignment_seed,
            "within_image_weight": 1.0 / 3.0
        })

schedule = pd.DataFrame(records)

assert len(schedule) == 2043
assert schedule["variant_id"].is_unique

assert schedule.groupby(
    "file_id"
).size().eq(3).all()

assert schedule.groupby(
    "file_id"
)["background_family"].nunique().eq(3).all()

assert np.allclose(
    schedule.groupby(
        "file_id"
    )["within_image_weight"].sum(),
    1.0
)

assert schedule.groupby(
    "partition"
).size().to_dict() == {
    "selection": 1335,
    "fusion": 708
}

schedule_path = OUT / "challenge_variant_manifest.csv"

schedule.to_csv(schedule_path, index=False)

print("\nFIXED CHALLENGE SCHEDULE")

print(pd.crosstab(
    schedule["partition"],
    schedule["background_family"]
).to_string())

print("\nEqual per-image weighting: PASS")
print("Identical schedule across regimes: PASS")

# ==========================================
# 4. Reusable deterministic challenge module
# ==========================================

module_code = r'''
import numpy as np

from PIL import Image, ImageOps

MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

def normalize(rgb):

    x = rgb.astype(np.float32) / 255.0
    x = (x - MEAN) / STD

    return np.ascontiguousarray(
        x.transpose(2, 0, 1)
    )

def challenge_views(image, mask, background, size=320):

    assert image.size == mask.size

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

    position = (
        (size - shape[0]) // 2,
        (size - shape[1]) // 2
    )

    clean = Image.new("RGB", (size, size), "white")
    clean.paste(image, position)

    mask_canvas = Image.new("L", (size, size), 0)
    mask_canvas.paste(mask, position)

    a = np.array(clean)
    m = np.asarray(mask_canvas) > 0

    assert m.any() and not m.all()

    b = np.array(
        ImageOps.fit(
            background,
            (size, size),
            method=Image.Resampling.BILINEAR
        )
    )

    # Provisional hard-mask compositing.
    b[m] = a[m]

    assert np.array_equal(a[m], b[m])

    return a, b, m

def equal_image_nll(file_ids, variant_nll):

    # Average NLL across variants within each image,
    # then give each image equal weight.

    grouped = {}

    for fid, nll in zip(file_ids, variant_nll):
        grouped.setdefault(fid, []).append(float(nll))

    assert grouped
    assert all(len(v) == 3 for v in grouped.values())

    values = [
        np.mean(v) for v in grouped.values()
    ]

    assert np.isfinite(values).all()

    return float(np.mean(values))
'''

module_path = OUT / "challenge_pipeline.py"
module_path.write_text(module_code)

spec = importlib.util.spec_from_file_location(
    "challenge_pipeline", module_path
)

cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

# Synthetic arithmetic test, not model performance.

assert np.isclose(
    cp.equal_image_nll(
        ["a", "a", "a", "b", "b", "b"],
        [1, 2, 3, 4, 5, 6]
    ),
    3.5
)

print("Equal-image NLL arithmetic test: PASS")

# ==========================================
# 5. Accepted validation-mask smoke test
# ==========================================

accepted = decisions.loc[
    decisions["decision"].eq("A"),
    ["file_id", "decision"]
]

eligible = validation.merge(
    accepted,
    on="file_id",
    validate="one_to_one"
).merge(
    queue[["file_id", "mask_path", "mask_sha256"]],
    on="file_id",
    validate="one_to_one"
)

# At most one accepted image per partition/class.
# Do not assume accepted masks exist in every stratum.

sample = (
    eligible.sort_values("file_id")
    .groupby(
        ["proposed_split", "class_id"],
        group_keys=False
    )
    .head(1)
    .reset_index(drop=True)
)

print("\nAVAILABLE ACCEPTED VALIDATION MASKS")

print(pd.crosstab(
    eligible["proposed_split"],
    eligible["canonical_label"]
).to_string())

tests = []

if len(sample):

    sheet = Image.new(
        "RGB",
        (1280, len(sample) * 285),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(sample.itertuples(index=False)):

        src = DATA / r.relative_path
        mp = MASK_RUN / r.mask_path

        assert sha(src) == r.sha256
        assert sha(mp) == r.mask_sha256

        with Image.open(src) as im:
            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        with Image.open(mp) as im:
            mask = im.convert("L")

        variants = schedule.loc[
            schedule["file_id"].eq(r.file_id)
        ]

        assert len(variants) == 3

        y = i * 285

        draw.text(
            (8, y+5),
            f"{r.file_id} | {r.canonical_label} | "
            f"{r.proposed_split}",
            fill="black"
        )

        for j, v in enumerate(
            variants.itertuples(index=False)
        ):

            bp = BG / v.background_relative_path

            assert sha(bp) == v.background_sha256

            with Image.open(bp) as im:
                background = im.convert("RGB")

            a, b, m = cp.challenge_views(
                original, mask, background, SIZE
            )

            a2, b2, m2 = cp.challenge_views(
                original, mask, background, SIZE
            )

            assert np.array_equal(a, a2)
            assert np.array_equal(b, b2)
            assert np.array_equal(m, m2)

            assert np.array_equal(a[m], b[m])

            assert np.any(a[~m] != b[~m])

            tensor = cp.normalize(b)

            assert tensor.shape == (3, SIZE, SIZE)
            assert tensor.dtype == np.float32
            assert np.isfinite(tensor).all()

            tests.append({
                "variant_id": v.variant_id,
                "file_id": r.file_id,
                "partition": r.proposed_split,
                "canonical_label": r.canonical_label,
                "deterministic": True,
                "foreground_equal": True,
                "finite": True
            })

            if j == 0:

                view = Image.fromarray(a)
                view.thumbnail((300, 240))

                draw.text(
                    (8, y+25), "Clean", fill="black"
                )

                sheet.paste(view, (8, y+43))

            x = (j+1)*320+8

            view = Image.fromarray(b)
            view.thumbnail((300, 240))

            draw.text(
                (x, y+25),
                v.background_family,
                fill="black"
            )

            sheet.paste(view, (x, y+43))

    sheet.save(OUT / "challenge_preview.png")

assert len(tests) == 3 * len(sample)

test_path = OUT / "challenge_smoke_tests.csv"

pd.DataFrame(
    tests,
    columns=[
        "variant_id", "file_id", "partition",
        "canonical_label", "deterministic",
        "foreground_equal", "finite"
    ]
).to_csv(test_path, index=False)

print("\nCHALLENGE SMOKE TEST")
print("Accepted validation images tested:", len(sample))
print("Challenge variants tested:", len(tests))

print(
    "Smoke test:",
    "PASS" if tests else "NOT RUN - no accepted masks"
)

# ==========================================
# 6. Record configuration and limitations
# ==========================================

config = {
    "cell": 70,
    "run_id": RUN,
    "assignment_seed": SEED,
    "resolution": SIZE,
    "planned_source_images": 681,
    "planned_challenge_variants": 2043,
    "selection_variants": 1335,
    "fusion_variants": 708,
    "variants_per_image": 3,
    "equal_per_image_weighting": True,
    "challenge_assignment_class_independent": True,
    "challenge_assignment_model_independent": True,
    "challenge_assignment_seed_independent": True,
    "training_challenge_assets_disjoint": True,
    "smoke_test_images": len(sample),
    "smoke_test_variants": len(tests),
    "smoke_test_pass": bool(tests),
    "compositing_method": "provisional_hard_mask",
    "full_challenge_generation_validated": False,
    "challenge_schedule_frozen": False,
    "final_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "target_images_opened": 0,
    "internal_test_images_opened": 0,
    "diagnostic_backgrounds_opened": 0,
    "schedule_sha256": sha(schedule_path),
    "module_sha256": sha(module_path),
    "smoke_tests_sha256": sha(test_path)
}

(OUT / "challenge_config.json").write_text(
    json.dumps(config, indent=4)
)

# ==========================================
# 7. Immediate verified backup
# ==========================================

backup = Path(
    f"/kaggle/working/BI-EDE_Cell70_{RUN}.zip"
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

print("\nSTATUS: CELL 70 COMPLETE")
print("CHALLENGE SCHEDULE: PREPARED")
print("PLANNED VARIANTS: 2043")
print("FINAL CHALLENGE FREEZE: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
