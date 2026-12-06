# ============================================================
# BI-EDE | Stage 03 | Scientific Cell 86
# GPU Preflight, Recovery and Pretrained Weight Verification
# ============================================================

import json
import hashlib
import zipfile
import shutil
import re
import platform
import pandas as pd
import torch
import torchvision

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse

WORK = Path("/kaggle/working")
BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"
REL = BASE / "bi-ede-stage02-development-release"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

ROOT = WORK / "BI-EDE_Stage03"
RESTORED = ROOT / "stage02_restored"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "preflight" / RUN

ARCHIVE_NAME = (
    "BI-EDE_Stage02_Development_Release_"
    "20261130T094857_158846Z.zip"
)

EXPECTED_SHA = (
    "c3725fea7c7bf8033cdc15ab72dda948a"
    "4946acdc1e23e4286e0be76b7c7c143"
)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()

# 1. Verify required inputs

for path in [DATA, REC, REL]:
    assert path.is_dir(), f"Missing input: {path}"

assert all(
    any(
        p.is_relative_to(root)
        for root in [DATA, REC, REL]
    )
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted input"

print("Required private inputs: PASS")
print("Development-only isolation: PASS")

ROOT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=False)

# 2. Restore portable Stage 02 bundle

archives = list(REL.rglob(ARCHIVE_NAME))
outer_archive_verified = False

if archives:

    assert len(archives) == 1
    archive = archives[0]

    assert sha(archive) == EXPECTED_SHA

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None
        assert len(z.namelist()) == 466
        assert len(set(z.namelist())) == 466

        RESTORED.mkdir(
            parents=True,
            exist_ok=True
        )

        for member in z.infolist():

            destination = RESTORED / member.filename

            assert destination.resolve().is_relative_to(
                RESTORED.resolve()
            )

            if member.is_dir():

                destination.mkdir(
                    parents=True,
                    exist_ok=True
                )

            else:

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                with z.open(member) as src:
                    with open(destination, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    BUNDLE = RESTORED
    outer_archive_verified = True

    print("Original release ZIP checksum: PASS")

else:

    # Kaggle may automatically extract uploaded ZIPs.

    matches = list(
        REL.rglob("bundle_integrity.json")
    )

    assert len(matches) == 1, (
        "Release integrity manifest missing"
    )

    BUNDLE = matches[0].parent.parent

    print("Kaggle-extracted bundle detected")
    print("Original ZIP checksum: unavailable")

# 3. Verify every packaged artifact

integrity_path = (
    BUNDLE / "release/bundle_integrity.json"
)

integrity = json.loads(
    integrity_path.read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():

    path = BUNDLE / name

    assert path.resolve().is_relative_to(
        BUNDLE.resolve()
    )

    assert path.is_file(), name
    assert sha(path) == expected, name

print("Packaged artifact integrity: 465/465 PASS")
print("Integrity manifest present: PASS")

config = json.loads(
    (
        BUNDLE / "release/recovery_config.json"
    ).read_text()
)

release = json.loads(
    (
        BUNDLE / "release/stage02_release_record.json"
    ).read_text()
)

assert release[
    "technical_preparation_complete_at_320"
]

assert not release[
    "definitive_training_authorized"
]

assert not release[
    "stage03_resolution_pilot_authorized"
]

# 4. Verify source and mask manifests

source_path = DATA / "manifest.csv"

policy_path = (
    BUNDLE / "policy/mask_fallback_manifest.csv"
)

assert sha(source_path) == config[
    "source_manifest_sha256"
]

assert sha(policy_path) == config[
    "policy_manifest_sha256"
]

source = pd.read_csv(
    source_path, keep_default_na=False
)

policy = pd.read_csv(
    policy_path, keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns],
    source
)

assert len(policy) == 2504
assert policy["file_id"].is_unique

assert policy["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

assert policy[
    "background_randomization_eligible"
].isin([True, False]).all()

eligible = policy.loc[
    policy["background_randomization_eligible"]
]

assert len(eligible) == 2264

for i, r in enumerate(
    eligible.itertuples(index=False), 1
):

    if r.mask_storage == "cell81_bundle":

        mask_path = (
            BUNDLE / "policy"
            / r.selected_mask_relative_path
        )

    elif r.mask_storage == "original_mask_recovery":

        mask_path = (
            MASK_RUN
            / r.selected_mask_relative_path
        )

    else:

        raise RuntimeError(
            f"Unknown mask storage: {r.mask_storage}"
        )

    assert sha(mask_path) == r.selected_mask_sha256

    if i % 500 == 0 or i == 2264:

        print(
            f"Restored mask integrity: {i}/2264",
            flush=True
        )

print("Frozen source manifest: PASS")
print("Source group isolation: PASS")
print("Selected mask integrity: PASS")
print("Stage 02 recovery: PASS")

# 5. GPU and storage preflight

cuda_available = torch.cuda.is_available()

gpu_info = []
gpu_test_pass = False

print("\nGPU PREFLIGHT")
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", cuda_available)
print("GPU count:", torch.cuda.device_count())

if cuda_available:

    for i in range(torch.cuda.device_count()):

        props = torch.cuda.get_device_properties(i)

        free, total = torch.cuda.mem_get_info(i)

        row = {
            "device": i,
            "name": props.name,
            "total_vram_gib": round(
                props.total_memory / 1024**3, 2
            ),
            "free_vram_gib": round(
                free / 1024**3, 2
            )
        }

        gpu_info.append(row)
        print(row)

    # Small numerical GPU test, not model training.

    x = torch.ones((128, 128), device="cuda:0")
    y = x @ x

    assert y.eq(128).all().item()

    torch.cuda.synchronize()

    del x, y
    torch.cuda.empty_cache()

    gpu_test_pass = True

    print("GPU numerical operation: PASS")

else:

    print("GPU numerical operation: BLOCKED")

disk = shutil.disk_usage(WORK)

free_disk = round(
    disk.free / 1024**3, 2
)

print("Free working disk GiB:", free_disk)

# 6. Verify official pretrained weights

from torchvision.models import (
    MobileNet_V3_Small_Weights,
    EfficientNet_B0_Weights,
    ConvNeXt_Tiny_Weights
)

weight_specs = {
    "mobilenet_v3_small":
        MobileNet_V3_Small_Weights.DEFAULT,

    "efficientnet_b0":
        EfficientNet_B0_Weights.DEFAULT,

    "convnext_tiny":
        ConvNeXt_Tiny_Weights.DEFAULT
}

WEIGHT_ROOT = WORK / "BI-EDE_Pretrained"

torch.hub.set_dir(str(WEIGHT_ROOT))

weight_records = []

print("\nPRETRAINED WEIGHT VERIFICATION")

for name, weights in weight_specs.items():

    row = {
        "backbone": name,
        "weight_enum": str(weights),
        "official_url": weights.url,
        "status": "pending"
    }

    try:

        state = weights.get_state_dict(
            progress=True,
            check_hash=True
        )

        filename = Path(
            urlparse(weights.url).path
        ).name

        path = (
            WEIGHT_ROOT / "checkpoints" / filename
        )

        assert path.is_file()

        digest = sha(path)

        # Verify filename hash prefix even when cached.

        match = re.search(
            r"-([a-f0-9]{8,64})\.pth$",
            filename
        )

        assert match is not None
        assert digest.startswith(match.group(1))

        row.update({
            "status": "verified",
            "filename": filename,
            "sha256": digest,
            "size_mib": round(
                path.stat().st_size / 1024**2, 2
            ),
            "state_dict_keys": len(state)
        })

        del state

        print(name, ": PASS")

    except Exception as error:

        row["status"] = "blocked"
        row["error"] = str(error)

        print(name, ": BLOCKED")
        print(error)

    weight_records.append(row)

weight_table = pd.DataFrame(weight_records)

weight_table.to_csv(
    OUT / "pretrained_weight_manifest.csv",
    index=False
)

weights_pass = all(
    r["status"] == "verified"
    for r in weight_records
)

# 7. Save preflight report

report = {
    "cell": 86,
    "task": "S3.01",
    "run_id": RUN,

    "stage02_bundle_path": str(BUNDLE),

    "outer_archive_checksum_verified":
        outer_archive_verified,

    "bundle_artifacts_verified": 465,

    "source_manifest_sha256": sha(source_path),
    "policy_manifest_sha256": sha(policy_path),

    "source_group_isolation_passed": True,
    "selected_masks_verified": 2264,

    "development_images": 2504,
    "training_images": 1823,
    "selection_images": 445,
    "fusion_images": 236,

    "cuda_available": cuda_available,
    "gpu_numerical_test_passed": gpu_test_pass,
    "gpu_devices": gpu_info,

    "free_disk_gib": free_disk,

    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "torchvision": str(torchvision.__version__),

    "pretrained_weights": weight_records,
    "pretrained_weights_verified": weights_pass,

    "actual_remaining_gpu_quota": "requires_user_ui_check",

    "final_resolution_frozen": False,

    "supervisor_approval_amendment10_verified": False,

    "resolution_pilot_authorized": False,
    "definitive_training_authorized": False,

    "model_training_performed": False,
    "test_data_access": "locked"
}

(OUT / "gpu_preflight_report.json").write_text(
    json.dumps(report, indent=4)
)

# 8. Compact verified backup

backup = WORK / f"BI-EDE_Cell86_{RUN}.zip"

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for path in OUT.iterdir():

        if path.is_file():
            z.write(path, path.name)

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for path in OUT.iterdir():

        assert hashlib.sha256(
            z.read(path.name)
        ).hexdigest() == sha(path)

print("\nOutput directory:", OUT)
print("Recovered bundle:", BUNDLE)
print("Pretrained weights:", WEIGHT_ROOT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 86 COMPLETE")
print("STAGE 02 RECOVERY: PASS")

print(
    "GPU PREFLIGHT:",
    "PASS" if gpu_test_pass else "BLOCKED"
)

print(
    "PRETRAINED WEIGHTS:",
    "PASS" if weights_pass else "BLOCKED"
)

print("RESOLUTION PILOT: APPROVAL PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
