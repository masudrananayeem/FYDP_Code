# ============================================================
# BI-EDE | Cell 124K
# Permanent ConvNeXt T1 Fusion Prediction Backup
# Private Kaggle Dataset | Remote SHA256 Verification
# No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
from kaggle_secrets import UserSecretsClient

import os
import json
import time
import hashlib
import shutil
import zipfile
import subprocess
import tempfile

# ------------------------------------------------------------
# 1. Verify Cell 123K original archive
# ------------------------------------------------------------

SOURCE124 = Path(
    "/kaggle/working/"
    "BI-EDE_ConvNeXt_T1_Fusion_"
    "20261201T002751_059201Z.zip"
)

EXPECTED_SHA124 = (
    "b104a18f24769e746c11a8cac61cddb91"
    "344c75e99e8d6b7c35bcc2911ccd7ed"
)

PROTOCOL_SHA124 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

def sha124(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

assert SOURCE124.is_file()

assert sha124(SOURCE124) == EXPECTED_SHA124

print("Original fusion archive SHA256: PASS")

# ------------------------------------------------------------
# 2. Verify archived prediction artifacts
# ------------------------------------------------------------

with zipfile.ZipFile(SOURCE124) as z:

    assert z.testzip() is None

    integrity124 = json.loads(
        z.read("integrity.json")
    )

    for filename, expected in integrity124.items():

        assert hashlib.sha256(
            z.read(filename)
        ).hexdigest() == expected

    report124 = json.loads(
        z.read("fusion_inference_report.json")
    )

    assert report124["protocol_sha256"] == (
        PROTOCOL_SHA124
    )

    assert report124["checkpoint_evaluations"] == 6

    assert report124["clean_prediction_rows"] == 1416

    assert report124["challenge_prediction_rows"] == 3816

    assert report124["total_prediction_rows"] == 5232

    assert report124[
        "all_prediction_files_verified"
    ] is True

    assert report124[
        "fusion_weights_fitted"
    ] is False

    assert report124[
        "test_data_accessed"
    ] is False

print(
    "Archived artifact integrity:",
    len(integrity124),
    "| PASS"
)

print("Fusion prediction population: PASS")

# ------------------------------------------------------------
# 3. Prepare private remote backup
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret(
        "KAGGLE_API_TOKEN"
    )
)

SLUG124 = (
    "bi-ede-convnext-t1-fusion-predictions"
)

HANDLE124 = (
    f"mdmahamudulhanhv/{SLUG124}"
)

UPLOAD124 = Path(
    "/kaggle/working/"
    "BI-EDE_ConvNeXt_Fusion_Remote_Backup"
)

UPLOAD124.mkdir(exist_ok=True)

# Preserve original ZIP bytes using a .bin extension.

BUNDLE124 = UPLOAD124 / "fusion_bundle.bin"

shutil.copy2(
    SOURCE124,
    BUNDLE124
)

assert sha124(BUNDLE124) == EXPECTED_SHA124

metadata124 = {

    "title": (
        "BI-EDE ConvNeXt T1 Fusion Predictions"
    ),

    "id": HANDLE124,

    "licenses": [
        {"name": "other"}
    ]
}

(
    UPLOAD124 / "dataset-metadata.json"
).write_text(
    json.dumps(metadata124, indent=2)
)

print("Remote backup package: PASS")
print("Target dataset:", HANDLE124)

# ------------------------------------------------------------
# 4. Create private dataset
# ------------------------------------------------------------

# Kaggle creates datasets privately by default.
# Do not add the public dataset flag.

upload_result124 = subprocess.run(

    [
        "kaggle",
        "datasets",
        "create",
        "-p",
        str(UPLOAD124)
    ],

    capture_output=True,
    text=True,
    timeout=180

)

print(upload_result124.stdout)

print(upload_result124.stderr)

print(
    "Upload exit code:",
    upload_result124.returncode
)

if upload_result124.returncode != 0:

    print(
        "Creation did not report success. "
        "Checking whether the exact archive "
        "already exists remotely."
    )

# A successful upload alone is not enough.
# The remote bytes must be verified below.

# ------------------------------------------------------------
# 5. Independently download and verify remote bytes
# ------------------------------------------------------------

verified124 = False

remote_sha124 = None

attempts124 = 24

for attempt in range(1, attempts124 + 1):

    print(
        f"\nRemote verification attempt: "
        f"{attempt}/{attempts124}",
        flush=True
    )

    with tempfile.TemporaryDirectory(

        prefix="fusion_remote_verify_",

        dir="/kaggle/working"

    ) as directory:

        directory = Path(directory)

        result = subprocess.run(

            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                HANDLE124,
                "-f",
                "fusion_bundle.bin",
                "-p",
                str(directory),
                "--force"
            ],

            capture_output=True,
            text=True,
            timeout=120

        )

        if result.returncode == 0:

            downloaded = (
                directory / "fusion_bundle.bin"
            )

            # Handle either direct download or
            # a Kaggle-generated ZIP wrapper.

            if downloaded.is_file():

                remote_sha124 = sha124(
                    downloaded
                )

            else:

                for candidate in directory.rglob("*"):

                    if not candidate.is_file():

                        continue

                    if not zipfile.is_zipfile(candidate):

                        continue

                    with zipfile.ZipFile(candidate) as z:

                        names = [

                            name

                            for name in z.namelist()

                            if Path(name).name
                            == "fusion_bundle.bin"
                        ]

                        if len(names) == 1:

                            h = hashlib.sha256()

                            with z.open(names[0]) as f:

                                for chunk in iter(

                                    lambda: f.read(
                                        1024 * 1024
                                    ),

                                    b""

                                ):

                                    h.update(chunk)

                            remote_sha124 = h.hexdigest()

                            break

            if remote_sha124 == EXPECTED_SHA124:

                verified124 = True

                print("REMOTE SHA256: EXACT MATCH")

                break

            if remote_sha124 is not None:

                raise RuntimeError(
                    "Remote archive hash mismatch. "
                    "Existing remote data was not overwritten. "
                    "Original local archive preserved."
                )

        else:

            print(result.stdout)

            print(result.stderr)

    if attempt < attempts124:

        time.sleep(15)

assert verified124, (

    "Remote verification failed. "
    "Original local archive is preserved. "
    "Do not delete the original or restart runtime."

)

# ------------------------------------------------------------
# 6. Save permanent backup receipt
# ------------------------------------------------------------

receipt124 = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "remote_dataset": HANDLE124,

    "remote_dataset_url": (
        "https://www.kaggle.com/datasets/"
        + HANDLE124
    ),

    "remote_filename": "fusion_bundle.bin",

    "original_archive": str(SOURCE124),

    "original_archive_sha256": (
        EXPECTED_SHA124
    ),

    "remote_archive_sha256": remote_sha124,

    "archive_bytes": SOURCE124.stat().st_size,

    "protocol_sha256": PROTOCOL_SHA124,

    "checkpoint_evaluations": 6,

    "clean_prediction_rows": 1416,

    "challenge_prediction_rows": 3816,

    "total_prediction_rows": 5232,

    "remote_backup_verified": True,

    "private_creation_requested": True,

    "google_drive_fusion_backup_verified": False,

    "fusion_weights_fitted": False,

    "fresh_gpu_resume_test_passed": False,

    "stage03_full_gate_passed": False,

    "training_performed": False,

    "test_data_accessed": False

}

RECEIPT124 = Path(

    "/kaggle/working/"
    "Cell124K_ConvNeXt_Fusion_Backup_Receipt.json"

)

RECEIPT124.write_text(
    json.dumps(receipt124, indent=2)
)

assert sha124(SOURCE124) == EXPECTED_SHA124

# ------------------------------------------------------------
# 7. Final status
# ------------------------------------------------------------

print("\n" + "=" * 65)

print("PERMANENT FUSION BACKUP")

print("=" * 65)

print("Remote dataset:", HANDLE124)

print(
    "Dataset URL:",
    receipt124["remote_dataset_url"]
)

print("Remote archive SHA256:", remote_sha124)

print("Local receipt:", RECEIPT124)

print("Receipt SHA256:", sha124(RECEIPT124))

print("\nSTATUS: CELL 124K COMPLETE")
print("ORIGINAL FUSION ARCHIVE: PASS")
print("REMOTE FUSION BACKUP: VERIFIED")
print("CHECKPOINT EVALUATIONS: 6/6")
print("TOTAL FUSION PREDICTIONS: 5232")
print("ORIGINAL LOCAL ARCHIVE: PRESERVED")
print("GOOGLE DRIVE FUSION BACKUP: PENDING")
print("FRESH GPU RESUME TEST: PENDING")
print("FUSION WEIGHTS: NOT FITTED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
