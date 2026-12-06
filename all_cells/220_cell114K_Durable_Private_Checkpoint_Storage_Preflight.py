# ============================================================
# BI-EDE | Cell 114K
# Durable Private Checkpoint Storage Preflight
# No model training / No test access
# ============================================================

import os
import json
import time
import hashlib
import shutil
import subprocess
import uuid

from pathlib import Path
from datetime import datetime, timezone
from kaggle_secrets import UserSecretsClient

WORK = Path("/kaggle/working")

# 1. Authenticate securely

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
)

assert os.environ["KAGGLE_API_TOKEN"]

CLI = shutil.which("kaggle")

assert CLI is not None, "Kaggle CLI unavailable."

print("Kaggle API credential loaded")
print("Kaggle CLI: AVAILABLE")

# 2. Prepare isolated backup test

stamp114 = datetime.now(timezone.utc).strftime(
    "%Y%m%d-%H%M%S"
)

slug114 = (
    f"bi-ede-checkpoint-probe-{stamp114}"
    f"-{uuid.uuid4().hex[:6]}"
)

HANDLE114 = f"mdmahamudulhanhv/{slug114}"

BASE114 = WORK / "BI-EDE_Backup_Preflight" / slug114
UPLOAD114 = BASE114 / "upload"

UPLOAD114.mkdir(parents=True)

def sha114(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def command114(*args):

    return subprocess.run(
        [CLI, *args],
        check=True,
        timeout=300
    )

metadata114 = {
    "title": f"BI-EDE Checkpoint Probe {stamp114}",
    "id": HANDLE114,
    "licenses": [{"name": "CC0-1.0"}]
}

(UPLOAD114 / "dataset-metadata.json").write_text(
    json.dumps(metadata114, indent=2)
)

# Synthetic binary only.
# No research image or model checkpoint.

probe114 = UPLOAD114 / "checkpoint_probe.bin"

probe114.write_bytes(os.urandom(1024 * 1024))

sha_v1 = sha114(probe114)

print("\nDataset:", HANDLE114)
print("Probe size: 1 MiB")
print("Version 1 SHA256:", sha_v1)

# 3. Create private dataset
# Kaggle CLI defaults to private.
# Never supply the --public flag.

command114(
    "datasets", "create",
    "-p", str(UPLOAD114),
    "-t"
)

# 4. Download from remote storage and verify

def verify_remote114(expected_sha, version_label):

    for attempt in range(1, 13):

        download = (
            BASE114
            / f"download_{version_label}_{attempt}"
        )

        download.mkdir()

        try:

            command114(
                "datasets", "download",
                HANDLE114,
                "-p", str(download),
                "--unzip",
                "-o",
                "-q"
            )

            matches = list(
                download.rglob("checkpoint_probe.bin")
            )

            if (
                len(matches) == 1
                and sha114(matches[0]) == expected_sha
            ):

                print(
                    version_label,
                    "Remote SHA256 verification: PASS"
                )

                return True

        except subprocess.CalledProcessError:

            print("Remote download not ready")

        print("Verification attempt:", attempt)

        time.sleep(10)

    raise RuntimeError(
        "Remote backup could not be verified."
    )

assert verify_remote114(sha_v1, "version_1")

# 5. Test updated checkpoint version

probe114.write_bytes(os.urandom(1024 * 1024))

sha_v2 = sha114(probe114)

assert sha_v2 != sha_v1

print("\nVersion 2 SHA256:", sha_v2)

command114(
    "datasets", "version",
    "-p", str(UPLOAD114),
    "-m", "BI-EDE checkpoint version update test",
    "-t"
)

assert verify_remote114(sha_v2, "version_2")

# 6. Save verification evidence

report114 = {
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "dataset_handle": HANDLE114,

    "private_creation_requested": True,

    "version_1_sha256": sha_v1,
    "version_2_sha256": sha_v2,

    "remote_version_1_verified": True,
    "remote_version_2_verified": True,

    "synthetic_probe_only": True,

    "actual_checkpoint_upload_verified": False,

    "old_dataset_versions_deleted": False,

    "definitive_training_started": False,

    "test_data_accessed": False
}

report_path114 = BASE114 / "backup_preflight_report.json"

report_path114.write_text(
    json.dumps(report114, indent=2)
)

print("\nBackup dataset:")
print("https://www.kaggle.com/datasets/" + HANDLE114)

print("Report:", report_path114)
print("Report SHA256:", sha114(report_path114))

print("\nSTATUS: CELL 114K COMPLETE")
print("REMOTE BACKUP CREATION: PASS")
print("REMOTE VERSION UPDATE: PASS")
print("REMOTE SHA256 VERIFICATION: PASS")
print("EXISTING RESEARCH DATA: UNCHANGED")
print("ACTUAL CHECKPOINT UPLOAD: PENDING")
print("KAGGLE DEFINITIVE TRAINING: NOT STARTED")
print("TEST DATA: LOCKED")
