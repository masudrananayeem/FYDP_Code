# ============================================================
# BI-EDE | Stage 02 | Scientific Cell 83
# Full Challenge Cohort Validation
# ============================================================

import io
import json
import hashlib
import zipfile
import importlib.util
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Stage02"

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")
DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

POLICY = ROOT / (
    "fallback_policy/20261130T090116_556878Z"
)

PIPE = ROOT / (
    "fallback_dataset_pipeline/20261130T090746_884525Z"
)

BG = ROOT / (
    "background_banks/20261130T065405_677016Z/development"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "full_challenge_validation" / RUN

SIZE = 320
FAMILIES = ["neutral", "soil", "vegetation"]

def sha(p):
    h = hashlib.sha256()

    with open(p, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Verify previous evidence
# ============================================================

expected_backups = {
    "BI-EDE_Cell81_20261130T090116_556878Z.zip":
    "1c7d409e669ace820f853e2db7927ff67bd120a65deddd680a4f3179c88ec364",

    "BI-EDE_Cell82_20261130T090746_884525Z.zip":
    "41de9e8bb66ab4f258411c191f64ff4a0d2dcb5c00556a076c11c61284042c2d",

    "BI-EDE_Cell70_20261130T072000_484563Z.zip":
    "85be6f3252ba5dd6d62fa3a672986996e80cf2b66d97ea2763ae5444a5de4b6b",

    "BI-EDE_Development_BG_20261130T065405_677016Z.zip":
    "2ee26dac7ff09f9bdb88e3c2370a5ee3b3bccc4f11e1129fe0513a6a268e5dcd"
}

for name, expected in expected_backups.items():

    assert sha(WORK / name) == expected, name

for folder in [POLICY, PIPE]:

    checkpoint = json.loads(
        (folder / "checkpoint.json").read_text()
    )

    for name, expected in checkpoint["artifacts"].items():

        assert sha(folder / name) == expected, name

assert all(
    p.is_relative_to(DATA)
    or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted input"

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

# ============================================================
# 2. Load verified preprocessing implementation
# ============================================================

module_path = PIPE / "fallback_dataset_pipeline.py"

spec = importlib.util.spec_from_file_location(
    "bi_ede_pipeline82",
    module_path
)

pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)

policy = pd.read_csv(
    POLICY / "mask_fallback_manifest.csv",
    keep_default_na=False
)

assert len(policy) == 2504
assert policy["file_id"].is_unique

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

source = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns],
    source
)

validation = policy.loc[
    policy["proposed_split"].isin(
        ["selection", "fusion"]
    )
].copy()

eligible = validation.loc[
    validation[
        "background_randomization_eligible"
    ].eq(True)
].copy()

assert len(validation) == 681
assert len(eligible) == 623

assert eligible[
    "proposed_split"
].value_counts().to_dict() == {
    "selection": 405,
    "fusion": 218
}

print("Source manifest integrity: PASS")
print("Source group isolation: PASS")

# ============================================================
# 3. Recover original fixed challenge schedule
# ============================================================

backup70 = WORK / (
    "BI-EDE_Cell70_20261130T072000_484563Z.zip"
)

with zipfile.ZipFile(backup70) as z:

    matches = [
        n for n in z.namelist()
        if Path(n).name ==
        "challenge_variant_manifest.csv"
    ]

    assert len(matches) == 1

    original_schedule = pd.read_csv(
        io.BytesIO(z.read(matches[0])),
        keep_default_na=False
    )

assert len(original_schedule) == 2043

bg_manifest = BG / "background_bank_manifest.csv"

bg_zip = WORK / (
    "BI-EDE_Development_BG_20261130T065405_677016Z.zip"
)

with zipfile.ZipFile(bg_zip) as z:

    matches = [
        n for n in z.namelist()
        if Path(n).name == bg_manifest.name
    ]

    assert len(matches) == 1

    assert hashlib.sha256(
        z.read(matches[0])
    ).hexdigest() == sha(bg_manifest)

banks = pd.read_csv(
    bg_manifest,
    keep_default_na=False
)

assert len(banks) == 384
assert banks["asset_id"].is_unique
assert banks["sha256"].is_unique

challenge_bg = banks.loc[
    banks["bank"].isin([
        "selection_challenge",
        "fusion_challenge"
    ])
].copy()

assert len(challenge_bg) == 192

assert challenge_bg[
    "class_assignment"
].eq("none").all()

training_bg = banks.loc[
    banks["bank"].eq("train")
]

assert set(training_bg["sha256"]).isdisjoint(
    challenge_bg["sha256"]
)

asset_ids = set(
    challenge_bg["asset_id"].astype(str)
)

# Detect the verified asset-ID column without
# silently guessing the previous CSV schema.

def asset_column(frame):

    matches = [
        c for c in frame.columns
        if len(frame) > 0
        and frame[c].astype(str).isin(
            asset_ids
        ).all()
    ]

    assert len(matches) == 1, (
        "Asset column mapping ambiguous",
        matches,
        frame.columns.tolist()
    )

    return matches[0]

asset_col = asset_column(original_schedule)

schedule = original_schedule.loc[
    original_schedule["file_id"].isin(
        eligible["file_id"]
    )
].copy()

assert len(schedule) == 1869

assert set(schedule["file_id"]) == set(
    eligible["file_id"]
)

assert schedule.groupby(
    "file_id"
).size().eq(3).all()

assert not schedule.duplicated(
    ["file_id", asset_col]
).any()

# Verify filtered schedule against Cell 81 artifact.

policy_schedules = []

for path in POLICY.rglob("*.csv"):

    frame = pd.read_csv(
        path, keep_default_na=False
    )

    if len(frame) != 1869:
        continue

    if "file_id" not in frame.columns:
        continue

    policy_schedules.append((path, frame))

assert len(policy_schedules) >= 1, (
    "Cell 81 challenge schedule not found"
)

expected_pairs = set(zip(
    schedule["file_id"],
    schedule[asset_col].astype(str)
))

matched_policy = []

for path, frame in policy_schedules:

    try:
        col = asset_column(frame)
    except AssertionError:
        continue

    pairs = set(zip(
        frame["file_id"],
        frame[col].astype(str)
    ))

    if (
        pairs == expected_pairs
        and len(pairs) == 1869
    ):
        matched_policy.append(path)

assert matched_policy, (
    "Cell 81 schedule differs from Cell 70 filtered schedule"
)

print("Original challenge schedule: PASS")
print("Cell 81 filtered schedule: PASS")
print("Challenge asset disjointness: PASS")

bg_index = challenge_bg.set_index("asset_id")

schedule["validated_asset_id"] = (
    schedule[asset_col].astype(str)
)

schedule["validated_family"] = (
    schedule["validated_asset_id"].map(
        bg_index["family"]
    )
)

schedule["validated_bank"] = (
    schedule["validated_asset_id"].map(
        bg_index["bank"]
    )
)

partition_map = eligible.set_index(
    "file_id"
)["proposed_split"]

schedule["validated_partition"] = (
    schedule["file_id"].map(partition_map)
)

assert (
    schedule["validated_bank"]
    == schedule["validated_partition"]
    + "_challenge"
).all()

assert schedule.groupby(
    "file_id"
)["validated_family"].apply(
    lambda x: set(x) == set(FAMILIES)
).all()

print("\nFIXED CHALLENGE COVERAGE")

print(pd.crosstab(
    schedule["validated_partition"],
    schedule["validated_family"]
).to_string())

# ============================================================
# 4. Verify and cache independent background assets
# ============================================================

background_cache = {}

for r in challenge_bg.itertuples(index=False):

    path = BG / r.relative_path

    assert sha(path) == r.sha256

    with Image.open(path) as im:

        arr = np.array(
            ImageOps.fit(
                im.convert("RGB"),
                (SIZE, SIZE),
                method=Image.Resampling.BILINEAR
            )
        )

    assert arr.shape == (SIZE, SIZE, 3)
    assert arr.dtype == np.uint8

    background_cache[r.asset_id] = arr

assert len(background_cache) == 192

print("\nChallenge backgrounds: 192/192 PASS")

OUT.mkdir(parents=True, exist_ok=False)

# ============================================================
# 5. Reusable deterministic challenge implementation
# ============================================================

challenge_code = r'''

import numpy as np
import torch

from PIL import Image

def aligned_letterbox(image, mask, size):

    assert image.size == mask.size

    ratio = size / max(image.size)

    shape = tuple(
        max(1, round(v * ratio))
        for v in image.size
    )

    offset = (
        (size - shape[0]) // 2,
        (size - shape[1]) // 2
    )

    rgb = image.resize(
        shape,
        Image.Resampling.BILINEAR
    )

    mask = mask.resize(
        shape,
        Image.Resampling.NEAREST
    )

    canvas = Image.new(
        "RGB", (size, size), "white"
    )

    canvas.paste(rgb, offset)

    mask_canvas = Image.new(
        "L", (size, size), 0
    )

    mask_canvas.paste(mask, offset)

    clean = np.array(canvas)

    foreground = (
        np.array(mask_canvas) > 0
    )

    assert foreground.any()
    assert not foreground.all()

    return clean, foreground

def compose_challenge(clean, foreground, bg):

    assert clean.shape == bg.shape

    assert foreground.shape == clean.shape[:2]

    composite = bg.copy()
    composite[foreground] = clean[foreground]

    return composite

def interior_boundary(mask):

    padded = np.pad(
        mask, 1,
        constant_values=False
    )

    h, w = mask.shape

    interior = np.ones_like(
        mask, dtype=bool
    )

    for dy in range(3):
        for dx in range(3):

            interior &= padded[
                dy:dy+h,
                dx:dx+w
            ]

    boundary = mask & ~interior

    return interior, boundary

def equal_image_nll(
    logits, labels, image_ids
):

    assert logits.shape[0] == len(labels)
    assert len(image_ids) == len(labels)

    losses = torch.nn.functional.cross_entropy(
        logits.float(),
        labels.long(),
        reduction="none"
    )

    groups = {}

    for i, fid in enumerate(image_ids):

        groups.setdefault(fid, []).append(i)

    return torch.stack([
        losses[idx].mean()
        for idx in groups.values()
    ]).mean()

'''

challenge_module = OUT / "challenge_pipeline.py"

challenge_module.write_text(challenge_code)

spec = importlib.util.spec_from_file_location(
    "bi_ede_challenge83",
    challenge_module
)

challenge = importlib.util.module_from_spec(spec)

spec.loader.exec_module(challenge)

# ============================================================
# 6. Validate every eligible validation image and variant
# ============================================================

records = []
image_records = []

schedule_groups = {
    fid: frame
    for fid, frame in schedule.groupby(
        "file_id", sort=False
    )
}

for n, r in enumerate(
    eligible.itertuples(index=False),
    start=1
):

    src = DATA / r.relative_path

    assert sha(src) == r.sha256, r.file_id

    image = pipeline.load_rgb(src)

    if r.mask_storage == "cell81_bundle":

        mask_path = (
            POLICY / r.selected_mask_relative_path
        )

    elif (
        r.mask_storage == "original_mask_recovery"
    ):

        mask_path = (
            MASK_RUN / r.selected_mask_relative_path
        )

    else:

        raise RuntimeError(
            f"Unknown mask storage: {r.mask_storage}"
        )

    assert sha(mask_path) == (
        r.selected_mask_sha256
    ), r.file_id

    with Image.open(mask_path) as im:

        mask = im.convert("L")

    assert image.size == mask.size

    values = np.unique(np.asarray(mask))

    assert set(values.tolist()).issubset(
        {0, 1, 255}
    ), r.file_id

    clean, foreground = challenge.aligned_letterbox(
        image, mask, SIZE
    )

    clean_tensor = pipeline.normalize_imagenet(
        clean
    )

    reference = pipeline.clean_view(
        image, SIZE
    )

    assert np.array_equal(
        clean_tensor, reference
    ), r.file_id

    interior, boundary = (
        challenge.interior_boundary(foreground)
    )

    assert boundary.any()

    near_white = (
        clean.min(axis=2) >= 235
    )

    halo_fraction = float(
        near_white[boundary].mean()
    )

    variants = schedule_groups[r.file_id]

    assert len(variants) == 3

    image_records.append({
        "file_id": r.file_id,
        "class_id": r.class_id,
        "canonical_label": r.canonical_label,
        "partition": r.proposed_split,
        "mask_status": r.mask_qa_status,
        "mask_sha256": r.selected_mask_sha256,
        "foreground_fraction": float(
            foreground.mean()
        ),
        "interior_pixels": int(
            interior.sum()
        ),
        "boundary_pixels": int(
            boundary.sum()
        ),
        "near_white_boundary_fraction": (
            halo_fraction
        )
    })

    for v in variants.itertuples(index=False):

        asset = v.validated_asset_id

        bg = background_cache[asset]

        composite = challenge.compose_challenge(
            clean, foreground, bg
        )

        assert np.array_equal(
            composite[foreground],
            clean[foreground]
        )

        assert np.array_equal(
            composite[~foreground],
            bg[~foreground]
        )

        tensor = pipeline.normalize_imagenet(
            composite
        )

        assert tensor.shape == (
            3, SIZE, SIZE
        )

        assert tensor.dtype == np.float32

        assert np.isfinite(tensor).all()

        assert np.array_equal(
            tensor[:, foreground],
            clean_tensor[:, foreground]
        )

        repeated = challenge.compose_challenge(
            clean, foreground, bg
        )

        assert np.array_equal(
            composite, repeated
        )

        assert np.any(
            composite[~foreground]
            != clean[~foreground]
        )

        records.append({
            "file_id": r.file_id,
            "class_id": r.class_id,
            "canonical_label": r.canonical_label,
            "partition": r.proposed_split,
            "background_asset_id": asset,
            "background_family": (
                v.validated_family
            ),
            "foreground_mae": 0.0,
            "background_match": True,
            "finite_tensor": True,
            "deterministic_replay": True,
            "composite_pixel_sha256": (
                hashlib.sha256(
                    composite.tobytes()
                ).hexdigest()
            )
        })

    if n % 100 == 0 or n == 623:

        print(
            f"Validated images: {n}/623 | "
            f"Variants: {len(records)}/1869"
        )

results = pd.DataFrame(records)
image_results = pd.DataFrame(image_records)

assert len(results) == 1869
assert len(image_results) == 623

assert results.groupby(
    "file_id"
).size().eq(3).all()

assert results["foreground_mae"].eq(0).all()

assert results[
    "background_match"
].all()

assert results[
    "finite_tensor"
].all()

assert results[
    "deterministic_replay"
].all()

print("\nFULL CHALLENGE VALIDATION")
print("Image and mask integrity: 623/623 PASS")
print("Foreground preservation: 1869/1869 PASS")
print("Correct background assignment: 1869/1869 PASS")
print("Finite normalized tensors: 1869/1869 PASS")
print("Deterministic compositing: 1869/1869 PASS")
print("Clean preprocessing consistency: 623/623 PASS")

# ============================================================
# 7. Residual boundary halo audit
# ============================================================

halo_summary = image_results.groupby(
    ["partition", "canonical_label"]
).agg(
    images=("file_id", "size"),

    mean_near_white_boundary=(
        "near_white_boundary_fraction", "mean"
    ),

    median_near_white_boundary=(
        "near_white_boundary_fraction", "median"
    ),

    maximum_near_white_boundary=(
        "near_white_boundary_fraction", "max"
    ),

    mean_foreground_fraction=(
        "foreground_fraction", "mean"
    )
)

print("\nBOUNDARY AUDIT AT 320 PIXELS")

print(
    halo_summary.round(5).to_string()
)

# This measures near-white inner-boundary pixels.
# It is NOT proof that those pixels are artifacts.
# Legitimate pale lesions may also be counted.

# ============================================================
# 8. Equal-image NLL numerical unit test
# ============================================================

# Synthetic mathematical inputs, not model predictions.

logits = torch.tensor([
    [2., 0., -1.],
    [1., 0., -1.],
    [0., 2., -1.],
    [0., 1., -1.]
])

labels = torch.tensor([0, 0, 0, 1])

ids = ["image_A", "image_A", "image_A", "image_B"]

raw_losses = F.cross_entropy(
    logits,
    labels,
    reduction="none"
)

expected_nll = (
    raw_losses[:3].mean()
    + raw_losses[3]
) / 2

observed_nll = challenge.equal_image_nll(
    logits, labels, ids
)

assert torch.allclose(
    expected_nll,
    observed_nll
)

# Order invariance

order = torch.tensor([3, 1, 0, 2])

reordered = challenge.equal_image_nll(
    logits[order],
    labels[order],
    [ids[i] for i in order.tolist()]
)

assert torch.allclose(
    observed_nll, reordered
)

print("\nNLL UNIT TESTS")
print("Equal original-image weighting: PASS")
print("Unweighted cross entropy: PASS")
print("Variant order invariance: PASS")

# ============================================================
# 9. Save evidence and checkpoint
# ============================================================

results.to_csv(
    OUT / "full_challenge_variant_qa.csv",
    index=False
)

image_results.to_csv(
    OUT / "challenge_image_boundary_qa.csv",
    index=False
)

halo_summary.to_csv(
    OUT / "challenge_boundary_summary.csv"
)

schedule.to_csv(
    OUT / "verified_challenge_schedule.csv",
    index=False
)

coverage = pd.crosstab(
    results["partition"],
    results["canonical_label"]
) // 3

print("\nFINAL CHALLENGE IMAGE COVERAGE")
print(coverage.to_string())

report = {
    "cell": 83,
    "run_id": RUN,

    "resolution_tested": SIZE,
    "final_resolution_frozen": False,

    "clean_validation_population": 681,
    "challenge_eligible_images": 623,
    "selection_challenge_images": 405,
    "fusion_challenge_images": 218,

    "challenge_variants_validated": 1869,
    "independent_background_assets": 192,

    "fixed_assignment_verified": True,
    "foreground_preservation_passed": True,
    "background_assignment_passed": True,
    "clean_preprocessing_match_passed": True,
    "deterministic_compositing_passed": True,
    "equal_image_nll_unit_test_passed": True,

    "compositing_policy": (
        "hard_mask_output_resolution_composite"
    ),

    "boundary_white_threshold": 235,

    "boundary_metric_is_artifact_ground_truth": False,
    "residual_halo_limitation_retained": True,

    "selection_fungal_challenge_images": 57,
    "selection_fungal_previous_minimum": 60,

    "full_training_iteration_completed": False,
    "original_scientific_quality_gate_passed": False,
    "definitive_training_authorized": False,

    "model_training_performed": False,
    "test_images_opened": 0,

    "challenge_module_sha256": sha(
        challenge_module
    ),

    "parent_policy_sha256": sha(
        POLICY / "mask_fallback_manifest.csv"
    ),

    "parent_pipeline_sha256": sha(
        module_path
    )
}

(OUT / "challenge_validation_report.json").write_text(
    json.dumps(report, indent=4)
)

artifacts = {
    p.name: sha(p)
    for p in OUT.iterdir()
    if p.is_file()
}

(OUT / "checkpoint.json").write_text(
    json.dumps(
        {"artifacts": artifacts},
        indent=4
    )
)

# ============================================================
# 10. Immediate compact backup
# ============================================================

backup = WORK / f"BI-EDE_Cell83_{RUN}.zip"

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):

        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for name, expected in artifacts.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 83 COMPLETE")
print("FULL CHALLENGE VALIDATION: PASS")
print("CHALLENGE IMAGES: 623/623")
print("CHALLENGE VARIANTS: 1869/1869")
print("BOUNDARY AUDIT: RECORDED")
print("FINAL RESOLUTION: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
