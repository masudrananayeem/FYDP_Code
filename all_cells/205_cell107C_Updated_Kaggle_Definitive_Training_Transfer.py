# ============================================================
# BI-EDE | Cell 107C
# Updated Kaggle Definitive Training Transfer
# CPU only | No training | No test data
# ============================================================

from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import zipfile

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()

def sha107(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# 1. Verify frozen research evidence

expected107 = {
    "BI-EDE_Cell101_Protocol_20261130T201049_790780Z.zip":
        "5b3378129a8b3215020eeb783590147d77ab45aff0e0fad7a4428449947c4902",

    "BI-EDE_Cell102_Retention_20261130T201306_072936Z.zip":
        "775930d172db2156599449d2c35c744643cb198b29c5b02a1d7e5407326aa77b",

    "BI-EDE_Cell103_Preflight_20261130T201630_728959Z.zip":
        "44c117f1199d551bbb2ea7c3988d36f62e5591086a5bf630410735758bb38d74",

    "BI-EDE_Cell104_Runner_20261130T202124_679129Z.zip":
        "07fd4162cad18d1f9918f181d0b62b5fa988050e5500bf34cf549aedaf7834af"
}

for name, expected in expected107.items():

    assert sha107(ROOT / name) == expected, name

    print(name, "| PASS")

# 2. Collect immutable training artifacts

folders107 = [
    "trainer_preparation",
    "gpu_integration",
    "revised_mask_policy",
    "resolution_freeze",
    "pretrained_weights",
    "definitive_protocol_v1",
    "checkpoint_retention_v1",
    "definitive_preflight_v1",
    "definitive_runner_v1"
]

files107 = []

for name in folders107:

    folder = ROOT / name

    assert folder.is_dir(), folder

    for p in sorted(folder.rglob("*")):

        if (
            p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix != ".pyc"
        ):
            files107.append(p)

for name in expected107:
    files107.append(ROOT / name)

files107.append(
    ROOT /
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

files107 = sorted(set(files107))

assert all(p.is_file() for p in files107)

assert not any(
    "definitive_runs" in p.parts
    for p in files107
)

print("\nTransfer files:", len(files107))

print(
    "Uncompressed size MiB:",
    round(
        sum(p.stat().st_size for p in files107)
        / 1024**2, 2
    )
)

# 3. Create transfer integrity manifest

manifest107 = {
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "purpose": "Kaggle definitive training",

    "proposed_backbone": "convnext_tiny",

    "planned_runs": 9,

    "runtime_compatibility_verified": False,

    "cross_platform_checkpoint_resume": False,

    "test_data_included": False,

    "active_training_checkpoints_included": False,

    "protocol_sha256": sha107(
        ROOT / "definitive_protocol_v1"
        / "frozen_training_protocol.json"
    ),

    "files": {
        str(p.relative_to(ROOT)): sha107(p)
        for p in files107
    }
}

assert manifest107["protocol_sha256"] == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

# 4. Build permanent transfer ZIP

stamp107 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

ZIP107 = ROOT / (
    f"BI-EDE_Kaggle_Definitive_Transfer_{stamp107}.zip"
)

with zipfile.ZipFile(
    ZIP107,
    "x",
    zipfile.ZIP_DEFLATED
) as z:

    for p in files107:

        z.write(
            p,
            str(p.relative_to(ROOT))
        )

    z.writestr(
        "definitive_transfer_manifest.json",
        json.dumps(manifest107, indent=2)
    )

# 5. Verify archive contents

with zipfile.ZipFile(ZIP107) as z:

    assert z.testzip() is None

    for name, expected in manifest107["files"].items():

        h = hashlib.sha256()

        with z.open(name) as f:

            for chunk in iter(
                lambda: f.read(1024 * 1024), b""
            ):
                h.update(chunk)

        assert h.hexdigest() == expected, name

print("\nTransfer package:", ZIP107)

print(
    "ZIP size MiB:",
    round(ZIP107.stat().st_size / 1024**2, 2)
)

print("SHA256:", sha107(ZIP107))
print("Archive integrity: PASS")

print("\nSTATUS: CELL 107C COMPLETE")
print("KAGGLE TRANSFER PACKAGE: READY")
print("FROZEN PROTOCOL: PRESERVED")
print("ACTIVE COLAB CHECKPOINTS: UNCHANGED")
print("TEST DATA: LOCKED")
