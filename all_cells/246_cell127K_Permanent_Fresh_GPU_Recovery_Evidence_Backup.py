# ============================================================
# BI-EDE | Cell 127K
# Permanent Fresh GPU Recovery Evidence Backup
# No training | No checkpoint modification | No test access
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
import kagglehub

ROOT127 = Path(
    "/kaggle/working/BI-EDE_Fresh_GPU_Recovery"
)

STAMP127 = "20261201T003721_596581Z"

REPORT127 = ROOT127 / "recovery_report.json"

RECEIPT127 = ROOT127 / (
    f"subprocess_recovery_receipt_{STAMP127}.json"
)

SCRIPT127 = ROOT127 / (
    f"fresh_gpu_recovery_{STAMP127}.py"
)

LOG127 = ROOT127 / (
    f"recovery_execution_{STAMP127}.log"
)

SUMMARY127 = ROOT127 / "recovery_summary.csv"

def sha127(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify original recovery evidence
# ------------------------------------------------------------

assert sha127(REPORT127) == (
    "e2452b5d652c9d913b710d4c0e4b6566b"
    "f8a00372ac1991e3c66f20142618e52"
)

assert sha127(RECEIPT127) == (
    "149bd2a7e92912c9c14834ac517f4b64d"
    "0f07fdb59dbca9fbe59ad0642232665"
)

assert sha127(SCRIPT127) == (
    "3a80c621abb222d76142339669b50f576"
    "dfac83bcb5a435b3749598669fe126b"
)

report127 = json.loads(
    REPORT127.read_text()
)

receipt127 = json.loads(
    RECEIPT127.read_text()
)

assert sha127(LOG127) == (
    receipt127["execution_log_sha256"]
)

assert report127["verified_runs"] == 3
assert report127["verified_epochs"] == 28

assert report127[
    "fresh_gpu_checkpoint_recovery"
] is True

assert report127[
    "full_resume_state_verified"
] is True

assert report127[
    "fusion_archive_recovery_verified"
] is True

assert report127[
    "fusion_prediction_rows"
] == 5232

assert report127[
    "additional_training_epochs"
] == 0

assert report127[
    "test_data_accessed"
] is False

assert receipt127["subprocess_exit_code"] == 0

assert (
    "STATUS: CELL 126K COMPLETE"
    in LOG127.read_text()
)

print("Original recovery report: PASS")
print("Original executable source: PASS")
print("Execution log integrity: PASS")
print("Subprocess receipt: PASS")

# ------------------------------------------------------------
# 2. Collect all recovery artifacts
# ------------------------------------------------------------

files127 = [
    REPORT127,
    RECEIPT127,
    SCRIPT127,
    LOG127,
    SUMMARY127
]

for seed in [42, 123, 2026]:

    path = ROOT127 / (
        f"T1__convnext_tiny__seed{seed}"
        "_recovery.json"
    )

    assert path.is_file()

    result = json.loads(path.read_text())

    assert result["seed"] == seed

    for key in [

        "model_state_verified",
        "optimizer_state_verified",
        "scheduler_state_verified",
        "scaler_state_verified",
        "resume_function_passed",
        "early_stopping_verified",
        "selection_predictions_recovered"

    ]:

        assert result[key] is True, (seed, key)

    assert result["new_training_epochs"] == 0

    assert result["test_data_accessed"] is False

    original = [
        r for r in report127["runs"]
        if r["seed"] == seed
    ]

    assert len(original) == 1
    assert original[0] == result

    files127.append(path)

    print(f"Seed {seed} recovery evidence: PASS")

assert len(files127) == 8

integrity127 = {

    path.name: sha127(path)

    for path in files127

}

print("Recovery evidence files: 8/8 PASS")

# ------------------------------------------------------------
# 3. Create verified transfer archive
# ------------------------------------------------------------

ARCHIVE127 = Path(
    "/kaggle/working/"
    "BI-EDE_ConvNeXt_T1_Fresh_GPU_Recovery.zip"
)

if not ARCHIVE127.exists():

    with zipfile.ZipFile(

        ARCHIVE127,
        "x",
        zipfile.ZIP_DEFLATED

    ) as z:

        for path in files127:

            z.write(path, path.name)

        z.writestr(

            "integrity.json",

            json.dumps(
                integrity127,
                indent=2,
                sort_keys=True
            )

        )

with zipfile.ZipFile(ARCHIVE127) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == (
        set(integrity127) | {"integrity.json"}
    )

    assert json.loads(
        z.read("integrity.json")
    ) == integrity127

    for name, expected in integrity127.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

ARCHIVE_SHA127 = sha127(ARCHIVE127)

print("Recovery evidence archive: PASS")
print("Archive SHA256:", ARCHIVE_SHA127)

# ------------------------------------------------------------
# 4. Prepare private Kaggle dataset
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret(
        "KAGGLE_API_TOKEN"
    )
)

HANDLE127 = (
    "mdmahamudulhanhv/"
    "bi-ede-convnext-t1-fresh-gpu-recovery"
)

UPLOAD127 = Path(
    "/kaggle/working/"
    "BI-EDE_GPU_Recovery_Upload"
)

UPLOAD127.mkdir(exist_ok=True)

BUNDLE127 = UPLOAD127 / "recovery_bundle.bin"

shutil.copy2(ARCHIVE127, BUNDLE127)

assert sha127(BUNDLE127) == ARCHIVE_SHA127

metadata127 = {

    "title": (
        "BI-EDE ConvNeXt T1 Fresh GPU Recovery"
    ),

    "id": HANDLE127,

    "licenses": [
        {"name": "other"}
    ]

}

(
    UPLOAD127 / "dataset-metadata.json"
).write_text(
    json.dumps(metadata127, indent=2)
)

# ------------------------------------------------------------
# 5. Permanent private dataset creation
# ------------------------------------------------------------

upload127 = subprocess.run(

    [
        "kaggle",
        "datasets",
        "create",
        "-p",
        str(UPLOAD127)
    ],

    capture_output=True,
    text=True,
    timeout=180

)

print(upload127.stdout)
print(upload127.stderr)

print("Upload exit code:", upload127.returncode)

# Existing dataset is not overwritten.
# Exact remote verification is mandatory.

# ------------------------------------------------------------
# 6. Independent remote archive verification
# ------------------------------------------------------------

verified127 = False

for attempt in range(1, 25):

    print(
        f"Remote verification attempt: {attempt}/24",
        flush=True
    )

    try:

        remote = Path(

            kagglehub.dataset_download(
                HANDLE127 + "/versions/1",
                force_download=True
            )

        )

        matches = list(
            remote.rglob("recovery_bundle.bin")
        )

        if len(matches) != 1:

            print("Remote file not yet available.")

        else:

            remote_sha127 = sha127(matches[0])

            if remote_sha127 != ARCHIVE_SHA127:

                raise AssertionError(
                    "Remote archive SHA256 mismatch. "
                    "Original local archive preserved."
                )

            verified127 = True

            print("REMOTE SHA256: EXACT MATCH")

            break

    except AssertionError:

        raise

    except Exception as error:

        print(
            "Remote verification pending:",
            type(error).__name__
        )

    if attempt < 24:

        time.sleep(15)

assert verified127, (
    "Remote backup verification failed. "
    "Original archive remains preserved."
)

# ------------------------------------------------------------
# 7. Final permanent backup receipt
# ------------------------------------------------------------

final127 = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "remote_dataset": HANDLE127,

    "remote_version": 1,

    "archive_sha256": ARCHIVE_SHA127,

    "remote_archive_sha256": remote_sha127,

    "recovery_report_sha256": sha127(REPORT127),

    "verified_artifacts": 8,

    "verified_runs": 3,

    "verified_epochs": 28,

    "fusion_predictions_recovered": 5232,

    "fresh_gpu_recovery_verified": True,

    "remote_backup_verified": True,

    "google_drive_recovery_backup_verified": False,

    "additional_training_epochs": 0,

    "next_epoch_numerical_replay_tested": False,

    "formal_completion_pending": True,

    "stage03_full_gate_passed": False,

    "test_data_accessed": False

}

FINAL_RECEIPT127 = ROOT127 / (
    "permanent_recovery_backup_receipt.json"
)

FINAL_RECEIPT127.write_text(
    json.dumps(final127, indent=2)
)

print("\nPERMANENT RECOVERY EVIDENCE BACKUP")

print(
    "Dataset URL:",
    "https://www.kaggle.com/datasets/" + HANDLE127
)

print("Archive:", ARCHIVE127)
print("Archive SHA256:", ARCHIVE_SHA127)

print("Receipt:", FINAL_RECEIPT127)

print(
    "Receipt SHA256:",
    sha127(FINAL_RECEIPT127)
)

print("\nSTATUS: CELL 127K COMPLETE")
print("RECOVERY EVIDENCE: 8/8 PASS")
print("PERMANENT REMOTE BACKUP: VERIFIED")
print("FRESH GPU RECOVERY: 3/3 PASS")
print("VERIFIED EPOCHS: 28")
print("FUSION PREDICTIONS RECOVERED: 5232")
print("GOOGLE DRIVE REPORT BACKUP: PENDING")
print("FORMAL COMPLETION REVIEW: PENDING")
print("ADDITIONAL TRAINING EPOCHS: 0")
print("TEST DATA: LOCKED")
