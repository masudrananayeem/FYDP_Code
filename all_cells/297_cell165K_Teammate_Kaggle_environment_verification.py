# ============================================================
# BI-EDE | Cell 165K
# Teammate Kaggle environment verification
# No training | No checkpoint modification | No test access
# ============================================================

from pathlib import Path

import sys
import shutil
import hashlib
import json

import torch
import torchvision
import numpy as np
import PIL

print("=" * 65)
print("KAGGLE ENVIRONMENT VERIFICATION")
print("=" * 65)

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)
print("Pillow:", PIL.__version__)
print("CUDA:", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):

    gpu = torch.cuda.get_device_properties(i)

    print(
        "GPU:", i,
        "|", gpu.name,
        "| VRAM GiB:",
        round(gpu.total_memory / 1024**3, 3)
    )

print(
    "Free storage GiB:",
    round(
        shutil.disk_usage("/kaggle/working").free / 1024**3,
        2
    )
)

# ------------------------------------------------------------
# 1. Verify shared dataset mounts
# ------------------------------------------------------------

INPUT = Path("/kaggle/input")

required = {

    "source_development":
        "bi-ede-source-development",

    "mask_recovery":
        "bi-ede-stage02-mask-recovery",

    "stage02_release":
        "bi-ede-stage02-development-release",

    "definitive_transfer":
        "bi-ede-definitive-training-transfer",

    "exact_validation_cache":
        "bi-ede-exact-validation-cache",

    "master_v3":
        "bi-ede-stage04-master-transfer-v3",

    "stage03_release":
        "bi-ede-stage03-release-v3"
}

resolved = {}
missing = []

print("\n" + "=" * 65)
print("PRIVATE DATASET ACCESS")
print("=" * 65)

for key, slug in required.items():

    candidates = [

        INPUT / "datasets/mdmahamudulhanhv" / slug,

        INPUT / slug
    ]

    matches = [
        p for p in candidates
        if p.is_dir()
    ]

    if not matches:

        matches = [
            p for p in INPUT.rglob(slug)
            if p.is_dir()
        ]

    if len(matches) == 1:

        path = matches[0]

        resolved[key] = str(path)

        print(key, "| PASS")
        print("PATH:", path)

    else:

        missing.append(key)

        print(key, "| MISSING OR AMBIGUOUS")

# ------------------------------------------------------------
# 2. Frozen protocol verification
# ------------------------------------------------------------

EXPECTED_PROTOCOL_SHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol_verified = False

if "definitive_transfer" in resolved:

    protocol_path = (

        Path(resolved["definitive_transfer"])

        / "definitive_protocol_v1"

        / "frozen_training_protocol.json"
    )

    if protocol_path.is_file():

        actual_sha = hashlib.sha256(
            protocol_path.read_bytes()
        ).hexdigest()

        protocol_verified = (
            actual_sha == EXPECTED_PROTOCOL_SHA
        )

        print("\nFrozen protocol SHA256:", actual_sha)

print(
    "Frozen protocol:",
    "PASS" if protocol_verified else "REVIEW REQUIRED"
)

# ------------------------------------------------------------
# 3. Final verification report
# ------------------------------------------------------------

report = {

    "platform": "Kaggle",

    "python": sys.version.split()[0],

    "torch": torch.__version__,

    "torchvision": torchvision.__version__,

    "numpy": np.__version__,

    "pillow": PIL.__version__,

    "cuda": torch.version.cuda,

    "gpu_available": torch.cuda.is_available(),

    "gpu_count": torch.cuda.device_count(),

    "dataset_paths": resolved,

    "datasets_verified": len(resolved),

    "missing_datasets": missing,

    "frozen_protocol_verified": protocol_verified,

    "additional_training": False,

    "checkpoint_modified": False,

    "test_data_accessed": False
}

OUT = Path(
    "/kaggle/working/BI-EDE_V6_Preflight"
)

OUT.mkdir(parents=True, exist_ok=True)

REPORT = OUT / "cell165k_preflight.json"

REPORT.write_text(
    json.dumps(report, indent=2)
)

passed = (

    len(resolved) == 7

    and not missing

    and protocol_verified

    and torch.cuda.is_available()

    and torch.cuda.device_count() == 2
)

print("\n" + "=" * 65)

print(
    "STATUS:",
    "CELL 165K COMPLETE"
    if passed
    else "CELL 165K REVIEW REQUIRED"
)

print("SHARED DATASETS:", len(resolved), "/ 7")
print("GPU COUNT:", torch.cuda.device_count())
print("ADDITIONAL TRAINING: NONE")
print("CHECKPOINT MODIFICATION: NONE")
print("TEST DATA: NOT ACCESSED")
print("REPORT:", REPORT)
print("=" * 65)
