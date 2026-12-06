# ============================================================
# BI-EDE | Cell 122C-R
# Common Source Fusion Evaluation Cache
# Corrected Background Bank Verification
# CPU only | No training | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import shutil
import zipfile
import importlib.util
import kagglehub
import numpy as np
import pandas as pd
import torch
import PIL

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
PROTO = ROOT / "definitive_protocol_v1"

assert ROOT.is_dir()

assert not torch.cuda.is_available(), (
    "Run in the separate CPU Colab notebook."
)

assert np.__version__ == "2.4.6"
assert PIL.__version__ == "11.3.0"
assert torch.__version__ == "2.14.1+cpu"

def sha122(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load122(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

# ------------------------------------------------------------
# 1. Frozen protocol verification
# ------------------------------------------------------------

protocol_path122 = (
    PROTO / "frozen_training_protocol.json"
)

assert sha122(protocol_path122) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol122 = json.loads(
    protocol_path122.read_text()
)

print("Frozen protocol: PASS")

# ------------------------------------------------------------
# 2. Recover development-only datasets
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

owner122 = "mdmahamudulhanhv"

DATA122 = Path(kagglehub.dataset_download(
    f"{owner122}/bi-ede-source-development"
))

MASK122 = Path(kagglehub.dataset_download(
    f"{owner122}/bi-ede-stage02-mask-recovery"
)) / "development_masks/20261130T044749_526056Z"

BUNDLE122 = Path(kagglehub.dataset_download(
    f"{owner122}/bi-ede-stage02-development-release"
))

assert DATA122.name == "1"
assert MASK122.parents[1].name == "1"
assert BUNDLE122.name == "1"

POLICY122 = BUNDLE122 / "policy"
BG122 = BUNDLE122 / "backgrounds"

inputs122 = {}

for name, item in protocol122[
    "input_artifacts"
].items():

    path = Path(item["path"])

    assert path.is_file(), name

    assert sha122(path) == item["sha256"], name

    inputs122[name] = path

print("Frozen input artifacts: PASS")

# ------------------------------------------------------------
# 3. Load verified preprocessing modules
# ------------------------------------------------------------

paired122 = load122(
    "paired122",
    inputs122["paired_pipeline"]
)

compositor122 = load122(
    "compositor122",
    inputs122["challenge_pipeline"]
)

adapter122 = load122(
    "adapter122",
    inputs122["challenge_dataset"]
)

print("Preprocessing modules: PASS")

# ------------------------------------------------------------
# 4. Verify independent source fusion population
# ------------------------------------------------------------

manifest122 = pd.read_csv(
    inputs122["revised_mask_manifest"]
)

fusion122 = manifest122[
    manifest122.proposed_split == "fusion"
].copy()

eligible122 = fusion122[
    fusion122.background_randomization_eligible
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
].copy()

selection122 = manifest122[
    manifest122.proposed_split == "selection"
].copy()

train122 = manifest122[
    manifest122.proposed_split == "train"
].copy()

assert len(fusion122) == 236
assert len(eligible122) == 212

assert fusion122.file_id.is_unique

assert not (
    set(fusion122.file_id)
    & set(selection122.file_id)
)

assert not (
    set(fusion122.file_id)
    & set(train122.file_id)
)

# Verify conservative split-group separation.

assert not (
    set(fusion122.conservative_split_group)
    & set(train122.conservative_split_group)
)

assert not (
    set(fusion122.conservative_split_group)
    & set(selection122.conservative_split_group)
)

banks122 = pd.read_csv(
    inputs122["background_bank_manifest"]
)

schedule122 = pd.read_csv(
    inputs122["revised_challenge_schedule"]
)

schedule122 = schedule122[
    schedule122.file_id.isin(
        eligible122.file_id
    )
].copy()

assert len(schedule122) == 636

assert schedule122.variant_id.is_unique

assert (
    schedule122.groupby("file_id").size() == 3
).all()

assert set(schedule122.file_id) == set(
    eligible122.file_id
)

# ------------------------------------------------------------
# 5. CORRECTED BACKGROUND BANK VERIFICATION
# ------------------------------------------------------------

# Actual bank name: fusion_challenge
# Actual partition name: fusion

assert (
    schedule122.validated_bank == "fusion_challenge"
).all()

assert (
    schedule122.validated_partition == "fusion"
).all()

assert (
    schedule122.partition == "fusion"
).all()

assert banks122.asset_id.is_unique

audit122 = schedule122.merge(
    banks122[[
        "asset_id",
        "bank",
        "family"
    ]],
    left_on="validated_asset_id",
    right_on="asset_id",
    how="left",
    validate="many_to_one"
)

assert len(audit122) == 636

assert audit122.asset_id.notna().all()

assert audit122.asset_id.nunique() == 96

assert (
    audit122["bank"] == "fusion_challenge"
).all()

assert (
    audit122["family"] == audit122["validated_family"]
).all()

assert (
    audit122["validated_asset_id"]
    == audit122["background_asset_id"]
).all()

assert np.allclose(
    schedule122.groupby("file_id")[
        "within_image_weight"
    ].sum().to_numpy(),
    1.0
)

# All eligible images must have the three
# predefined background families.

expected_families122 = {
    "neutral",
    "soil",
    "vegetation"
}

for file_id, group in schedule122.groupby("file_id"):

    assert set(
        group.validated_family
    ) == expected_families122

# Confirm that fusion backgrounds are independent
# from training and selection backgrounds.

fusion_assets122 = set(
    banks122.loc[
        banks122.bank == "fusion_challenge",
        "asset_id"
    ]
)

train_assets122 = set(
    banks122.loc[
        banks122.bank == "train",
        "asset_id"
    ]
)

selection_assets122 = set(
    banks122.loc[
        banks122.bank == "selection_challenge",
        "asset_id"
    ]
)

assert len(fusion_assets122) == 96

assert not (
    fusion_assets122 & train_assets122
)

assert not (
    fusion_assets122 & selection_assets122
)

# Verify actual background image file hashes.

fusion_bg122 = banks122[
    banks122.bank == "fusion_challenge"
]

for row in fusion_bg122.itertuples(index=False):

    path = BG122 / row.relative_path

    assert path.is_file(), path

    assert sha122(path) == row.sha256, (
        "Background hash mismatch",
        row.asset_id
    )

print("\n" + "=" * 65)
print("FUSION POPULATION VERIFICATION")
print("=" * 65)

print("Clean images:", len(fusion122))

print(
    "Challenge eligible images:",
    len(eligible122)
)

print(
    "Challenge variants:",
    len(schedule122)
)

print("Train/selection image overlap: 0")
print("Conservative split-group overlap: 0")
print("Fusion background assignments: 636/636 PASS")
print("Unique fusion background assets: 96")
print("Missing background assets: 0")
print("Background family verification: PASS")
print("Background file SHA256: 96/96 PASS")
print("Independent fusion background bank: PASS")

# ------------------------------------------------------------
# 6. Construct fixed evaluation datasets
# ------------------------------------------------------------

clean122 = paired122.CleanDevelopmentDataset(
    fusion122,
    DATA122,
    size=384
)

challenge122 = adapter122.FixedChallengeDataset(
    eligible122,
    schedule122,
    banks122,
    DATA122,
    MASK122,
    POLICY122,
    BG122,
    paired122,
    compositor122,
    size=384,
    verify_files=True
)

assert len(clean122) == 236
assert len(challenge122) == 636

print("\nFusion dataset construction: PASS")

# ------------------------------------------------------------
# 7. Common cache generation
# ------------------------------------------------------------

CACHE122 = Path(
    "/content/BI-EDE_Common_Fusion_Cache"
)

CACHE122.mkdir(exist_ok=True)

assert shutil.disk_usage("/content").free > (
    4 * 1024**3
), "Insufficient local storage."

label_map122 = dict(
    zip(
        fusion122.file_id.astype(str),
        fusion122.class_id.astype(int)
    )
)

variant_map122 = dict(
    zip(
        schedule122.variant_id.astype(str),
        schedule122.file_id.astype(str)
    )
)

asset_map122 = dict(
    zip(
        schedule122.variant_id.astype(str),
        schedule122.validated_asset_id.astype(str)
    )
)

records122 = {}

for name, dataset in [

    ("fusion_clean", clean122),

    ("fusion_challenge", challenge122)

]:

    print("\n" + "=" * 65)
    print("BUILDING:", name)
    print("=" * 65)

    folder = CACHE122 / name

    folder.mkdir(exist_ok=True)

    temporary = folder / "images_building.npy"

    array = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(len(dataset), 3, 384, 384)
    )

    rows = []

    for i in range(len(dataset)):

        item = dataset[i]

        file_id = str(item["file_id"])
        label = int(item["label"])

        assert file_id in label_map122

        assert label == label_map122[file_id]

        image = item["image"]

        if isinstance(image, torch.Tensor):

            image = image.detach().cpu().numpy()

        image = np.asarray(
            image,
            dtype=np.float32
        )

        assert image.shape == (3, 384, 384)

        assert np.isfinite(image).all()

        array[i] = image

        record = {
            "file_id": file_id,
            "label": label
        }

        if name == "fusion_challenge":

            variant_id = str(
                item["variant_id"]
            )

            asset_id = str(
                item["background_asset_id"]
            )

            assert variant_map122[
                variant_id
            ] == file_id

            assert asset_map122[
                variant_id
            ] == asset_id

            record["variant_id"] = variant_id

            record["background_asset_id"] = (
                asset_id
            )

        rows.append(record)

        if (
            (i + 1) % 100 == 0
            or (i + 1) == len(dataset)
        ):

            print(
                i + 1,
                "/",
                len(dataset),
                flush=True
            )

    array.flush()

    del array

    # Check all identifiers and exact population.

    if name == "fusion_clean":

        assert len({
            r["file_id"] for r in rows
        }) == 236

        assert {
            r["file_id"] for r in rows
        } == set(
            fusion122.file_id.astype(str)
        )

    else:

        assert len({
            r["variant_id"] for r in rows
        }) == 636

        assert {
            r["variant_id"] for r in rows
        } == set(
            schedule122.variant_id.astype(str)
        )

        assert len({
            r["file_id"] for r in rows
        }) == 212

    target = folder / "images.npy"

    temporary.replace(target)

    metadata = folder / "metadata.json"

    metadata.write_text(
        json.dumps(rows, indent=2)
    )

    # Verify reconstructed array.

    verification = np.load(
        target,
        mmap_mode="r",
        allow_pickle=False
    )

    assert verification.shape == (
        len(dataset), 3, 384, 384
    )

    assert verification.dtype == np.float32

    del verification

    records122[name] = {
        "samples": len(rows),
        "shape": [
            len(rows), 3, 384, 384
        ],
        "dtype": "float32",
        "images_sha256": sha122(target),
        "metadata_sha256": sha122(metadata)
    }

    print(name, "| CACHE BUILT")

    print(
        "Images SHA256:",
        records122[name]["images_sha256"]
    )

    print(
        "Metadata SHA256:",
        records122[name]["metadata_sha256"]
    )

assert len(records122) == 2

print("\nBoth fusion caches generated: PASS")

# ------------------------------------------------------------
# 8. Save reproducibility manifest
# ------------------------------------------------------------

manifest_cache122 = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": sha122(
        protocol_path122
    ),

    "input_resolution": 384,

    "class_order": [
        "Healthy",
        "Fungal",
        "Mosaic Virus"
    ],

    "numpy": np.__version__,

    "pillow": PIL.__version__,

    "torch": torch.__version__,

    "revised_mask_manifest_sha256": sha122(
        inputs122["revised_mask_manifest"]
    ),

    "revised_challenge_schedule_sha256": sha122(
        inputs122["revised_challenge_schedule"]
    ),

    "background_bank_manifest_sha256": sha122(
        inputs122["background_bank_manifest"]
    ),

    "fusion_population": {
        "clean_images": 236,
        "challenge_original_images": 212,
        "challenge_variants": 636,
        "excluded_from_challenge": 24,
        "background_bank": "fusion_challenge",
        "partition": "fusion",
        "unique_background_assets": 96,
        "missing_background_assets": 0,
        "background_assignment_mismatches": 0
    },

    "datasets": records122,

    "source_fusion_only": True,

    "training_performed": False,

    "fusion_weights_fitted": False,

    "test_data_accessed": False
}

manifest_path122 = (
    CACHE122 / "fusion_cache_manifest.json"
)

manifest_path122.write_text(
    json.dumps(manifest_cache122, indent=2)
)

print("Fusion reproducibility manifest: SAVED")

# ------------------------------------------------------------
# 9. Permanent Google Drive archive
# ------------------------------------------------------------

stamp122 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

archive122 = ROOT / (
    f"BI-EDE_Common_Fusion_Cache_{stamp122}.zip"
)

print("\nCreating permanent Drive archive...")

with zipfile.ZipFile(
    archive122,
    "x",
    zipfile.ZIP_DEFLATED,
    compresslevel=1
) as z:

    z.write(
        manifest_path122,
        manifest_path122.name
    )

    for name in records122:

        for filename in [
            "images.npy",
            "metadata.json"
        ]:

            path = CACHE122 / name / filename

            z.write(
                path,
                f"{name}/{filename}"
            )

            print(
                "Archived:",
                f"{name}/{filename}"
            )

# ------------------------------------------------------------
# 10. Verify every archived artifact
# ------------------------------------------------------------

with zipfile.ZipFile(archive122) as z:

    assert z.testzip() is None

    assert json.loads(
        z.read("fusion_cache_manifest.json")
    ) == manifest_cache122

    for name, record in records122.items():

        for filename, expected in [

            (
                "images.npy",
                record["images_sha256"]
            ),

            (
                "metadata.json",
                record["metadata_sha256"]
            )

        ]:

            h = hashlib.sha256()

            with z.open(
                f"{name}/{filename}"
            ) as f:

                for chunk in iter(
                    lambda: f.read(1024 * 1024),
                    b""
                ):

                    h.update(chunk)

            assert h.hexdigest() == expected

            print(
                "Archive hash verification:",
                f"{name}/{filename}",
                "| PASS"
            )

# ------------------------------------------------------------
# 11. Permanent recovery receipt
# ------------------------------------------------------------

OUT122 = ROOT / "fusion_cache_release_v1"

OUT122.mkdir(exist_ok=True)

archive_sha122 = sha122(archive122)

receipt122 = {
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "archive_path": str(archive122),

    "archive_sha256": archive_sha122,

    "archive_bytes": archive122.stat().st_size,

    "manifest_sha256": sha122(
        manifest_path122
    ),

    "protocol_sha256": sha122(
        protocol_path122
    ),

    "clean_images": 236,

    "challenge_original_images": 212,

    "challenge_variants": 636,

    "background_bank": "fusion_challenge",

    "archive_integrity_verified": True,

    "permanent_drive_backup_verified": True,

    "kaggle_cache_import_verified": False,

    "fusion_predictions_complete": False,

    "fusion_weights_fitted": False,

    "test_data_accessed": False
}

receipt_path122 = OUT122 / (
    f"fusion_cache_receipt_{stamp122}.json"
)

receipt_path122.write_text(
    json.dumps(receipt122, indent=2)
)

manifest_copy122 = OUT122 / (
    f"fusion_cache_manifest_{stamp122}.json"
)

shutil.copy2(
    manifest_path122,
    manifest_copy122
)

assert sha122(manifest_copy122) == (
    sha122(manifest_path122)
)

# ------------------------------------------------------------
# 12. Final status
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("PERMANENT FUSION CACHE RELEASE")
print("=" * 65)

print("Archive:", archive122)

print(
    "Archive size MiB:",
    round(
        archive122.stat().st_size / 1024**2,
        2
    )
)

print("Archive SHA256:", archive_sha122)

print("Recovery receipt:", receipt_path122)

print(
    "Receipt SHA256:",
    sha122(receipt_path122)
)

print("\nSTATUS: CELL 122C-R COMPLETE")
print("FROZEN PROTOCOL: PASS")
print("FUSION BACKGROUND ASSIGNMENTS: 636/636 PASS")
print("BACKGROUND ASSET INTEGRITY: 96/96 PASS")
print("CLEAN FUSION CACHE: 236 IMAGES")
print("CHALLENGE FUSION CACHE: 636 VARIANTS")
print("CHALLENGE ORIGINAL IMAGES: 212")
print("ARCHIVE INTEGRITY: PASS")
print("PERMANENT GOOGLE DRIVE BACKUP: PASS")
print("KAGGLE CACHE IMPORT: PENDING")
print("FUSION PREDICTIONS: PENDING")
print("FUSION WEIGHTS: NOT FITTED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
