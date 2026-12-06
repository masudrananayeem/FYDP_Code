# ============================================================
# BI-EDE | Stage 03 | Scientific Cell 87C
# Kaggle to Google Colab Migration
# ============================================================

import os
import sys
import json
import hashlib
import zipfile
import subprocess
import platform

import pandas as pd
import torch
import torchvision

from pathlib import Path
from datetime import datetime, timezone
from google.colab import drive, userdata

# 1. GPU numerical verification

assert torch.cuda.is_available()

x = torch.ones((128, 128), device="cuda")
assert (x @ x).eq(128).all().item()

del x
torch.cuda.empty_cache()

print("GPU numerical test: PASS")
print("GPU:", torch.cuda.get_device_name(0))

# 2. Mount permanent storage

drive.mount("/content/drive")

ROOT = Path("/content/BI-EDE")

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

ROOT.mkdir(parents=True, exist_ok=True)
PERMANENT.mkdir(parents=True, exist_ok=True)

# 3. Install KaggleHub

subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "-q", "kagglehub>=1.0.2"
])

import kagglehub

# 4. Download only development datasets

OWNER = "mdmahamudulhanhv"

datasets = {
    "source": "bi-ede-source-development",
    "masks": "bi-ede-stage02-mask-recovery",
    "release": "bi-ede-stage02-development-release"
}

downloaded = {}

os.environ["KAGGLE_API_TOKEN"] = (
    userdata.get("KAGGLE_API_TOKEN")
)

try:

    for key, slug in datasets.items():

        print("\nDownloading:", slug)

        downloaded[key] = Path(
            kagglehub.dataset_download(
                f"{OWNER}/{slug}"
            )
        )

        print("Downloaded:", downloaded[key])

finally:

    os.environ.pop("KAGGLE_API_TOKEN", None)

# 5. SHA256 helper

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# 6. Recover Stage 02 release

EXPECTED_RELEASE_SHA = (
    "c3725fea7c7bf8033cdc15ab72dda948a"
    "4946acdc1e23e4286e0be76b7c7c143"
)

release_root = downloaded["release"]

archives = list(release_root.rglob(
    "BI-EDE_Stage02_Development_Release_"
    "20261130T094857_158846Z.zip"
))

outer_archive_verified = False

if archives:

    assert len(archives) == 1

    assert sha(archives[0]) == EXPECTED_RELEASE_SHA

    BUNDLE = ROOT / "stage02_restored"
    BUNDLE.mkdir(exist_ok=True)

    with zipfile.ZipFile(archives[0]) as z:

        assert z.testzip() is None

        for name in z.namelist():

            assert (
                BUNDLE / name
            ).resolve().is_relative_to(
                BUNDLE.resolve()
            )

        z.extractall(BUNDLE)

    outer_archive_verified = True

else:

    matches = list(release_root.rglob(
        "bundle_integrity.json"
    ))

    assert len(matches) == 1

    BUNDLE = matches[0].parent.parent

integrity = json.loads(
    (
        BUNDLE / "release/bundle_integrity.json"
    ).read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():

    path = BUNDLE / name

    assert path.resolve().is_relative_to(
        BUNDLE.resolve()
    )

    assert sha(path) == expected, name

print("\nStage 02 artifacts: 465/465 PASS")

config = json.loads(
    (
        BUNDLE / "release/recovery_config.json"
    ).read_text()
)

# 7. Locate frozen source manifest

matches = [
    p for p in downloaded["source"].rglob(
        "manifest.csv"
    )
    if sha(p) == config["source_manifest_sha256"]
]

assert len(matches) == 1

DATA = matches[0].parent

source = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

policy_path = (
    BUNDLE / "policy/mask_fallback_manifest.csv"
)

assert sha(policy_path) == (
    config["policy_manifest_sha256"]
)

policy = pd.read_csv(
    policy_path,
    keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns], source
)

assert len(source) == 2504

assert source["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert source.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

print("Source manifest integrity: PASS")
print("Dataset split integrity: PASS")
print("Source group isolation: PASS")

# 8. Verify all source image files

for i, r in enumerate(
    source.itertuples(index=False), 1
):

    path = DATA / r.relative_path

    assert path.resolve().is_relative_to(
        DATA.resolve()
    )

    assert sha(path) == r.sha256

    if i % 500 == 0 or i == 2504:

        print(
            f"Source images verified: {i}/2504"
        )

# 9. Locate original mask recovery

matches = list(downloaded["masks"].rglob(
    "mask_generation_report.json"
))

matches = [
    p for p in matches
    if json.loads(p.read_text()).get(
        "development_manifest_sha256"
    ) == config["source_manifest_sha256"]
    and p.parent.name == "20261130T044749_526056Z"
]

assert len(matches) == 1

MASK_RUN = matches[0].parent

eligible = policy.loc[
    policy["background_randomization_eligible"].eq(True)
]

assert len(eligible) == 2264

for i, r in enumerate(
    eligible.itertuples(index=False), 1
):

    if r.mask_storage == "cell81_bundle":

        root = BUNDLE / "policy"

    elif r.mask_storage == "original_mask_recovery":

        root = MASK_RUN

    else:

        raise RuntimeError("Invalid mask storage")

    path = root / r.selected_mask_relative_path

    assert path.resolve().is_relative_to(
        root.resolve()
    )

    assert sha(path) == r.selected_mask_sha256

    if i % 500 == 0 or i == 2264:

        print(
            f"Masks verified: {i}/2264"
        )

# 10. Record reusable Colab paths

BG = BUNDLE / "backgrounds"

assert (
    BG / "background_bank_manifest.csv"
).exists()

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

report = {
    "cell": "87C",
    "run_id": RUN,

    "previous_platform": "Kaggle",
    "current_platform": "Google Colab",

    "migration_reason": (
        "Kaggle GPU allocation queue"
    ),

    "source_root": str(DATA),
    "original_mask_root": str(MASK_RUN),
    "stage02_bundle": str(BUNDLE),
    "background_root": str(BG),

    "permanent_output_root": str(PERMANENT),

    "source_images_verified": 2504,
    "selected_masks_verified": 2264,
    "release_artifacts_verified": 465,

    "outer_archive_checksum_verified":
        outer_archive_verified,

    "source_manifest_sha256": sha(
        DATA / "manifest.csv"
    ),

    "policy_manifest_sha256": sha(
        policy_path
    ),

    "gpu": torch.cuda.get_device_name(0),

    "vram_gib": (
        torch.cuda.get_device_properties(0)
        .total_memory / 1024**3
    ),

    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "torchvision": str(torchvision.__version__),
    "cuda": torch.version.cuda,

    "dataset_split_changed": False,
    "mask_policy_changed": False,
    "seeds_changed": False,

    "model_training_performed": False,
    "definitive_training_authorized": False,
    "test_data_access": "locked"
}

report_path = PERMANENT / (
    f"Cell87C_Migration_{RUN}.json"
)

report_path.write_text(
    json.dumps(report, indent=4)
)

assert json.loads(
    report_path.read_text()
) == report

print("\nMIGRATION PATHS")

print("Source:", DATA)
print("Masks:", MASK_RUN)
print("Release:", BUNDLE)
print("Backgrounds:", BG)
print("Permanent storage:", PERMANENT)

print("\nMigration report:", report_path)
print("Report SHA256:", sha(report_path))

print("\nSTATUS: CELL 87C COMPLETE")
print("COLAB MIGRATION: PASS")
print("GPU NUMERICAL TEST: PASS")
print("SOURCE IMAGES: 2504/2504 PASS")
print("SELECTED MASKS: 2264/2264 PASS")
print("STAGE 02 ARTIFACTS: 465/465 PASS")
print("DATASET SPLITS: UNCHANGED")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
