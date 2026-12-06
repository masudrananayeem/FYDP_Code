# ============================================================
# BI-EDE | Cell 109K
# Kaggle Definitive Transfer Recovery
# No training / No test access
# ============================================================

import json
import hashlib
import zipfile
import shutil
import torch
import torchvision
import platform

from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")

def sha109(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# 1. Locate transferred research artifacts

matches = list(
    INPUT.rglob("definitive_transfer_manifest.json")
)

if len(matches) == 1:

    ROOT = matches[0].parent

elif len(matches) == 0:

    archives = list(INPUT.rglob(
        "BI-EDE_Kaggle_Definitive_Transfer_"
        "20261130T204305_854112Z.zip"
    ))

    assert len(archives) == 1, (
        "Attach definitive training transfer dataset."
    )

    archive = archives[0]

    assert sha109(archive) == (
        "de0e6626470a0b0e16e9498a3768494"
        "cbebe57ad57e67346469a7248aa422ff3"
    )

    ROOT = WORK / "BI-EDE_Transferred_Research"

    ROOT.mkdir(exist_ok=True)

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        for name in z.namelist():

            destination = (ROOT / name).resolve()

            assert destination.is_relative_to(
                ROOT.resolve()
            )

        z.extractall(ROOT)

else:

    raise RuntimeError(
        "Multiple transfer manifests found."
    )

# 2. Verify all transferred artifacts

transfer109 = json.loads(
    (ROOT / "definitive_transfer_manifest.json")
    .read_text()
)

assert len(transfer109["files"]) == 82

for name, expected in transfer109["files"].items():

    p = ROOT / name

    assert p.is_file(), name
    assert sha109(p) == expected, name

print("Transfer integrity: 82/82 PASS")

# 3. Verify frozen definitive protocol

PROTO = ROOT / "definitive_protocol_v1"

assert sha109(
    PROTO / "frozen_training_protocol.json"
) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

integrity109 = json.loads(
    (PROTO / "protocol_integrity.json").read_text()
)

for name, expected in integrity109.items():

    assert sha109(PROTO / name) == expected

print("Frozen protocol integrity: PASS")

# 4. Locate development datasets

def unique109(paths, name):

    paths = list(set(paths))

    assert len(paths) == 1, (
        name,
        [str(p) for p in paths]
    )

    return paths[0]

DATA = unique109(
    [
        p.parent
        for p in INPUT.rglob("release_info.json")
        if (p.parent / "manifest.csv").is_file()
        and "bi-ede-source-development" in p.parts
    ],
    "Source development"
)

MASK_RUN = unique109(
    [
        p.parent
        for p in INPUT.rglob(
            "mask_generation_report.json"
        )
        if p.parent.name ==
        "20261130T044749_526056Z"
    ],
    "Original masks"
)

BUNDLE = unique109(
    [
        p.parent.parent
        for p in INPUT.rglob(
            "bundle_integrity.json"
        )
        if p.parent.name == "release"
        and (
            p.parent.parent
            / "pipeline"
            / "fallback_dataset_pipeline.py"
        ).is_file()
    ],
    "Stage 02 release"
)

BG = BUNDLE / "backgrounds"
POLICY = BUNDLE / "policy"

assert BG.is_dir()
assert POLICY.is_dir()

# 5. Runtime information

print("\nRECOVERED PATHS")

print("Research root:", ROOT)
print("Source development:", DATA)
print("Original masks:", MASK_RUN)
print("Stage 02 bundle:", BUNDLE)
print("Backgrounds:", BG)
print("Policy:", POLICY)

print("\nRUNTIME")

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)

assert torch.cuda.is_available()

print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):

    print("GPU", i, ":", torch.cuda.get_device_name(i))

print(
    "Working storage free GiB:",
    round(
        shutil.disk_usage(WORK).free / 1024**3,
        2
    )
)

print("\nSTATUS: CELL 109K COMPLETE")
print("TRANSFER INTEGRITY: PASS")
print("FROZEN PROTOCOL: PASS")
print("DEVELOPMENT PATHS: RECOVERED")
print("KAGGLE TRAINING: NOT STARTED")
print("RUNTIME INTEGRATION: PENDING")
print("TEST DATA: LOCKED")
