# ============================================================
# BI-EDE | Cell 165K-R
# Automatic private dataset attachment
# V6 Teammate Kaggle migration
# No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import shutil
import time
import torch
import kagglehub

OWNER = "mdmahamudulhanhv"

OUT = Path("/kaggle/working/BI-EDE_V6_Preflight")
OUT.mkdir(parents=True, exist_ok=True)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

MASTER_SHA = (
    "b7adaaff8966ba05b306ccff1bcee0d73"
    "a001901e591031ab0eec999b7c0d66c"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. GPU verification
# ------------------------------------------------------------

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

print("GPU 0:", torch.cuda.get_device_name(0))
print("GPU 1:", torch.cuda.get_device_name(1))

print("GPU environment: PASS")

# ------------------------------------------------------------
# 2. Authorized development datasets only
# ------------------------------------------------------------

required = {

    "source_development":
        "bi-ede-source-development/versions/1",

    "mask_recovery":
        "bi-ede-stage02-mask-recovery/versions/1",

    "stage02_release":
        "bi-ede-stage02-development-release/versions/1",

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
failures = []

print("\n" + "=" * 65)
print("AUTOMATIC PRIVATE DATASET ATTACHMENT")
print("=" * 65)

for key, slug in required.items():

    handle = f"{OWNER}/{slug}"

    print("\n" + "-" * 65)
    print("CONNECTING:", key)
    print("HANDLE:", handle)

    last_error = None

    for attempt in range(1, 4):

        try:

            path = Path(
                kagglehub.dataset_download(handle)
            )

            assert path.is_dir()

            assert any(path.iterdir()), (
                "Dataset directory is empty"
            )

            resolved[key] = str(path)

            print("ATTACHMENT: PASS")
            print("PATH:", path)

            break

        except Exception as exc:

            last_error = str(exc)

            print("Attempt:", attempt)
            print("ERROR:", last_error)

            if attempt < 3:
                time.sleep(5)

    if key not in resolved:

        failures.append({

            "dataset": key,
            "handle": handle,
            "error": last_error
        })

        print("ATTACHMENT: FAILED")

# ------------------------------------------------------------
# 3. Verify frozen training protocol
# ------------------------------------------------------------

protocol_verified = False
master_verified = False

if "definitive_transfer" in resolved:

    PROTO = (

        Path(resolved["definitive_transfer"])

        / "definitive_protocol_v1"

        / "frozen_training_protocol.json"
    )

    if PROTO.is_file():

        actual_sha = sha(PROTO)

        protocol_verified = (
            actual_sha == PSHA
        )

        print("\nFrozen protocol SHA256:", actual_sha)

print(
    "Frozen protocol:",
    "PASS" if protocol_verified else "FAIL"
)

# ------------------------------------------------------------
# 4. Verify Master V3 archive
# ------------------------------------------------------------

if "master_v3" in resolved:

    master_root = Path(
        resolved["master_v3"]
    )

    candidates = list(
        master_root.rglob("master_bundle.bin")
    )

    if len(candidates) == 1:

        master_archive = candidates[0]

        actual_master_sha = sha(master_archive)

        master_verified = (
            actual_master_sha == MASTER_SHA
        )

        print(
            "Master V3 archive SHA256:",
            actual_master_sha
        )

print(
    "Master V3 archive:",
    "PASS" if master_verified else "FAIL"
)

# ------------------------------------------------------------
# 5. Verify Stage 03 release gate
# ------------------------------------------------------------

gate_verified = False
gate_sha = None

if "stage03_release" in resolved:

    candidates = list(

        Path(resolved["stage03_release"])

        .rglob("stage03_release_gate.json")
    )

    if len(candidates) == 1:

        gate_path = candidates[0]

        gate = json.loads(
            gate_path.read_text()
        )

        gate_verified = (

            gate["protocol_sha256"] == PSHA

            and gate["stage03_full_gate_passed"]
                is True

            and len(gate["completed_t1_run_ids"])
                == 9

            and gate["test_data_accessed"]
                is False
        )

        gate_sha = sha(gate_path)

        print("Stage 03 gate SHA256:", gate_sha)

print(
    "Stage 03 release gate:",
    "PASS" if gate_verified else "FAIL"
)

# ------------------------------------------------------------
# 6. Save resolved paths for V6 preparation
# ------------------------------------------------------------

passed = (

    len(resolved) == 7

    and not failures

    and protocol_verified

    and master_verified

    and gate_verified
)

report = {

    "timestamp": datetime.now(
        timezone.utc
    ).isoformat(),

    "platform": "Kaggle",

    "dataset_owner": OWNER,

    "gpu_count": torch.cuda.device_count(),

    "gpu_names": [

        torch.cuda.get_device_name(i)

        for i in range(torch.cuda.device_count())
    ],

    "dataset_handles": required,

    "dataset_paths": resolved,

    "datasets_attached": len(resolved),

    "failures": failures,

    "frozen_protocol_verified": protocol_verified,

    "master_v3_verified": master_verified,

    "stage03_gate_verified": gate_verified,

    "stage03_gate_sha256": gate_sha,

    "attachment_preflight_passed": passed,

    "full_input_integrity_audit_completed": False,

    "additional_training": False,

    "checkpoint_modified": False,

    "test_data_accessed": False
}

REPORT = OUT / "cell165k_auto_attachment.json"

REPORT.write_text(
    json.dumps(report, indent=2)
)

assert json.loads(
    REPORT.read_text()
) == report

print("\n" + "=" * 65)
print("FINAL DATASET CONNECTION REPORT")
print("=" * 65)

for key in required:

    print(

        key,

        "| CONNECTED"
        if key in resolved
        else "| FAILED"
    )

print("\nSTATUS:",

    "CELL 165K-R COMPLETE"

    if passed

    else "CELL 165K-R REVIEW REQUIRED"
)

print("DATASETS CONNECTED:", len(resolved), "/ 7")

print("GPU COUNT:", torch.cuda.device_count())

print(
    "Free storage GiB:",
    round(
        shutil.disk_usage("/kaggle/working").free
        / 1024**3,
        2
    )
)

print("ADDITIONAL TRAINING: NONE")
print("CHECKPOINT MODIFICATION: NONE")
print("TEST DATA: LOCKED")

print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))

print("=" * 65)
