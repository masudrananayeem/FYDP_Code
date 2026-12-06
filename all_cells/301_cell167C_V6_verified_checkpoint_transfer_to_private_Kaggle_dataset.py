# ============================================================
# BI-EDE | Cell 167C
# V6 verified checkpoint transfer to private Kaggle dataset
# CPU only | No training | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import time
import shutil
import hashlib
import zipfile
import tempfile
import subprocess

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

V4 = ROOT / "stage04_colab_training_v4"
V5 = ROOT / "stage04_colab_parallel_v5"
V6 = ROOT / "stage04_kaggle_migration_v6"

V6.mkdir(parents=True, exist_ok=True)

INVENTORY = V6 / (
    "checkpoint_inventory_20261201T202156_182541Z.json"
)

INVENTORY_SHA = (
    "ed7e39ffa4515861e795ae5618be1323ea"
    "b2a8df912c5a4e06ba17bc6aaa72ee"
)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

V5_SHA = (
    "8457583a67d5d69c95184323946a47afd"
    "f98ee67bfae11d1b6fc13fb03a5c321"
)

V4_SHA = (
    "5f2d114ac807b24cdcaf6f9c99874c6fab"
    "7b949fea16e3362d2475050b525e61"
)

GATE_SHA = (
    "06f1846e0f6fa1d78a3e84b56c2fc2d4"
    "b22ec70a081c39fb851164a211da7e79"
)

RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

RELEASE_SHA = (
    "a77f9bc63cbc20744ec1dbde4949cd255"
    "60ca2413e3557df7c7eabece88f2628"
)

OWNER = "mdmahamudulhanhv"

SLUG = "bi-ede-v6-colab-handoff-ed7e39ff"

HANDLE = f"{OWNER}/{SLUG}"

# ------------------------------------------------------------
# 1. Integrity utilities
# ------------------------------------------------------------

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

def member_sha(z, name):

    h = hashlib.sha256()

    with z.open(name) as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

def freeze_json(path, obj):

    raw = json.dumps(obj, indent=2)

    if path.exists():

        assert path.read_text() == raw

    else:

        tmp = path.with_suffix(".partial")

        tmp.write_text(raw)

        assert tmp.read_text() == raw

        os.replace(tmp, path)

    assert path.read_text() == raw

# ------------------------------------------------------------
# 2. Verify all frozen migration evidence
# ------------------------------------------------------------

assert sha(INVENTORY) == INVENTORY_SHA

inventory = json.loads(INVENTORY.read_text())

assert inventory["inventory_complete"] is True
assert inventory["failures"] == []
assert inventory["overall_completed"] == 26
assert inventory["protocol_sha256"] == PSHA
assert inventory["stage03_gate_sha256"] == GATE_SHA
assert inventory["test_data_accessed"] is False

V5_ALLOC = V5 / "exclusive_allocation_v5.json"

V4_ALLOC = V4 / "exclusive_allocation_v4.json"

V5_RELEASE = V5 / "parallel_worker_release.json"

assert sha(V5_ALLOC) == V5_SHA
assert sha(V4_ALLOC) == V4_SHA
assert sha(V5_RELEASE) == RELEASE_SHA

GATE = ROOT / (
    "stage04_fusion_completion_v3/"
    "stage03_release_gate.json"
)

RUNNER = ROOT / (
    "definitive_runner_stage04_v1/"
    "definitive_runner_stage04.py"
)

PROTO = ROOT / (
    "definitive_protocol_v1/"
    "frozen_training_protocol.json"
)

assert sha(GATE) == GATE_SHA
assert sha(RUNNER) == RUNNER_SHA
assert sha(PROTO) == PSHA

print("Corrected inventory: PASS")
print("Frozen protocol: PASS")
print("V4/V5 allocation evidence: PASS")
print("Original Stage 04 runner: PASS")
print("Stage 03 gate: PASS")

# ------------------------------------------------------------
# 3. Freeze the four remaining assignments
# ------------------------------------------------------------

QUEUES = {

    "0": [

        "T3__convnext_tiny__seed123",

        "T3__convnext_tiny__seed2026"
    ],

    "1": [

        "T4__efficientnet_b0__seed123",

        "T4__efficientnet_b0__seed2026"
    ]
}

records = {

    r["run_id"]: r

    for r in inventory["remaining_runs"]
}

assert len(records) == 4

assert set(records) == (
    set(QUEUES["0"]) | set(QUEUES["1"])
)

assert set(QUEUES["0"]).isdisjoint(QUEUES["1"])

assert len(set(inventory["completed_run_ids"])) == 26

assert set(records).isdisjoint(
    inventory["completed_run_ids"]
)

expected_epochs = {

    "T3__convnext_tiny__seed123": 10,

    "T3__convnext_tiny__seed2026": 0,

    "T4__efficientnet_b0__seed123": 5,

    "T4__efficientnet_b0__seed2026": 0
}

for run_id, expected in expected_epochs.items():

    assert records[run_id]["completed_epochs"] == expected

    assert records[run_id]["training_finished"] is False

    assert records[run_id]["next_epoch"] == expected + 1

print("\nRemaining run allocation: PASS")

# ------------------------------------------------------------
# 4. Confirm old workers stopped
# ------------------------------------------------------------

print("\nIMPORTANT:")
print("Both old Colab GPU runtimes must be terminated.")
print("Do not terminate this CPU Colab runtime.")
print("Existing writer locks will remain unchanged.")

confirmation = input(
    "Type BOTH COLAB GPU WORKERS STOPPED: "
).strip()

assert confirmation == "BOTH COLAB GPU WORKERS STOPPED"

# ------------------------------------------------------------
# 5. Check for newer checkpoints before transfer
# ------------------------------------------------------------

def verify_snapshot():

    for record in inventory["checkpoint_inventory"]:

        run_id = record["run_id"]

        worker = record["worker"]

        run_out = (
            V5 / "workers" / worker / "runs" / run_id
        )

        pointer = run_out / "latest_verified.json"

        if record["checkpoint_source"] == "V5":

            assert pointer.is_file(), run_id

            receipt = json.loads(pointer.read_text())

            assert receipt["run_id"] == run_id

            assert receipt["backup_verified"] is True

            assert receipt["allocation_sha256"] == V5_SHA

            assert receipt["completed_epochs"] == (
                record["completed_epochs"]
            ), "New checkpoint detected. Repeat Cell 166C-R."

            assert receipt["archive_sha256"] == (
                record["archive_sha256"]
            ), "Checkpoint changed. Repeat inventory."

            assert receipt["training_finished"] == (
                record["training_finished"]
            )

            assert receipt["archive"] == record["archive"]

            assert sha(Path(record["archive"])) == (
                record["archive_sha256"]
            )

        elif record["checkpoint_source"] == "NOT_STARTED":

            assert not pointer.exists(), (
                "New checkpoint detected. Repeat inventory."
            )

            assert record["completed_epochs"] == 0

            if run_out.exists():

                assert not list(run_out.rglob("*.zip"))

                assert not list(run_out.rglob("*.partial"))

                assert not list(
                    run_out.rglob("receipt_epoch_*.json")
                )

        else:

            raise RuntimeError(
                "Unexpected checkpoint source: " + run_id
            )

    print("Latest checkpoint snapshot: PASS")

verify_snapshot()

# ------------------------------------------------------------
# 6. Collect transfer files
# ------------------------------------------------------------

files = {

    "evidence/checkpoint_inventory.json":
        INVENTORY,

    "evidence/exclusive_allocation_v4.json":
        V4_ALLOC,

    "evidence/exclusive_allocation_v5.json":
        V5_ALLOC,

    "evidence/parallel_worker_release.json":
        V5_RELEASE,

    "evidence/stage03_release_gate.json":
        GATE,

    "code/definitive_runner_stage04.py":
        RUNNER,

    "protocol/frozen_training_protocol.json":
        PROTO
}

checkpoint_records = []

for gpu, queue in QUEUES.items():

    for run_id in queue:

        record = records[run_id]

        entry = {

            "run_id": run_id,

            "gpu_assignment": int(gpu),

            "completed_epochs":
                record["completed_epochs"],

            "next_epoch":
                record["next_epoch"],

            "archive_sha256":
                record["archive_sha256"],

            "bundle_member": None
        }

        if record["archive"] is not None:

            archive = Path(record["archive"])

            assert sha(archive) == record["archive_sha256"]

            with zipfile.ZipFile(archive) as z:

                m = json.loads(
                    z.read("backup_manifest.json")
                )

                assert m["run_id"] == run_id

                assert m["protocol_sha256"] == PSHA

                assert m["allocation_sha256"] == V5_SHA

                assert m["stage03_gate_sha256"] == GATE_SHA

                assert m["training_finished"] is False

                assert m["completed_epochs"] == (
                    record["completed_epochs"]
                )

                assert m["test_data_accessed"] is False

                for name, expected in (
                    m["artifact_hashes"].items()
                ):

                    assert member_sha(
                        z, f"run/{name}"
                    ) == expected

            member = f"checkpoints/{run_id}.zip"

            files[member] = archive

            entry["bundle_member"] = member

            entry["protected_checkpoints"] = (
                record["protected_checkpoints"]
            )

            print(
                "Checkpoint verified:",
                run_id
            )

        checkpoint_records.append(entry)

assert sum(
    r["bundle_member"] is not None
    for r in checkpoint_records
) == 2

artifact_hashes = {

    name: sha(path)

    for name, path in files.items()
}

plan = {

    "version": "V6",

    "protocol_sha256": PSHA,

    "supersedes_allocation_sha256": V5_SHA,

    "source_inventory_sha256": INVENTORY_SHA,

    "stage03_gate_sha256": GATE_SHA,

    "stage04_runner_sha256": RUNNER_SHA,

    "completed_run_ids":
        inventory["completed_run_ids"],

    "completed_runs": 26,

    "remaining_runs": 4,

    "gpu_queues": QUEUES,

    "checkpoints": checkpoint_records,

    "old_workers_stopped_user_confirmed": True,

    "previous_writer_locks":
        inventory["worker_locks"],

    "destination_platform": "Kaggle",

    "destination_operator":
        "Research teammate",

    "training_configuration_changed": False,

    "cross_platform_compatibility_verified": False,

    "v6_training_authorized": False,

    "artifact_hashes": artifact_hashes,

    "test_data_accessed": False
}

PLAN = V6 / "v6_transfer_manifest.json"

freeze_json(PLAN, plan)

print("\nTransfer manifest: FROZEN")

# ------------------------------------------------------------
# 7. Create immutable transfer bundle
# ------------------------------------------------------------

BUNDLE = V6 / "BI-EDE_V6_Transfer_ed7e39ff.zip"

if not BUNDLE.exists():

    local_required = sum(
        p.stat().st_size for p in files.values()
    )

    assert shutil.disk_usage("/content").free > (
        local_required * 3 + 1024**3
    ), "Insufficient local storage"

    with tempfile.TemporaryDirectory(
        dir="/content"
    ) as tmp:

        local = Path(tmp) / "transfer.zip"

        with zipfile.ZipFile(
            local,
            "x",
            zipfile.ZIP_STORED
        ) as z:

            z.write(
                PLAN,
                "v6_transfer_manifest.json"
            )

            for name, path in files.items():

                z.write(path, name)

        local_sha = sha(local)

        partial = BUNDLE.with_suffix(".partial")

        shutil.copyfile(
            local,
            partial
        )

        assert sha(partial) == local_sha

        os.replace(partial, BUNDLE)

# Verify every bundled artifact.

with zipfile.ZipFile(BUNDLE) as z:

    assert z.testzip() is None

    assert len(z.namelist()) == len(
        set(z.namelist())
    )

    assert set(z.namelist()) == (
        set(artifact_hashes)
        | {"v6_transfer_manifest.json"}
    )

    assert json.loads(
        z.read("v6_transfer_manifest.json")
    ) == plan

    for name, expected in artifact_hashes.items():

        assert member_sha(z, name) == expected

BUNDLE_SHA = sha(BUNDLE)

print("\nV6 transfer bundle: VERIFIED")

print(
    "Bundle size MiB:",
    round(BUNDLE.stat().st_size / 1024**2, 2)
)

print("Bundle SHA256:", BUNDLE_SHA)

print("Google Drive permanent backup: PASS")

# Ensure nothing changed during bundle creation.

verify_snapshot()

# ------------------------------------------------------------
# 8. Original Kaggle account authentication
# ------------------------------------------------------------

ENV = os.environ.copy()

ENV["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

assert ENV["KAGGLE_API_TOKEN"], (
    "Original Kaggle token unavailable"
)

if shutil.which("kaggle") is None:

    subprocess.run(
        [
            sys.executable, "-m", "pip",
            "install", "-q", "kaggle"
        ],
        check=True
    )

def kaggle(args, timeout=1800):

    return subprocess.run(

        ["kaggle"] + args,

        env=ENV,

        capture_output=True,

        text=True,

        timeout=timeout
    )

# ------------------------------------------------------------
# 9. Upload private dataset and verify remote bytes
# ------------------------------------------------------------

def remote_matches():

    with tempfile.TemporaryDirectory(
        dir="/content"
    ) as tmp:

        try:

            response = kaggle(
                [
                    "datasets", "download",
                    HANDLE,
                    "-p", tmp,
                    "--unzip", "-o", "-q"
                ]
            )

        except subprocess.TimeoutExpired:

            return False

        if response.returncode != 0:

            return False

        matches = list(
            Path(tmp).rglob("v6_transfer_bundle.bin")
        )

        assert len(matches) == 1, (
            "Unexpected remote dataset structure"
        )

        assert sha(matches[0]) == BUNDLE_SHA, (
            "Remote dataset hash conflict. "
            "Do not overwrite."
        )

        return True

print("\nKaggle destination:", HANDLE)

already_uploaded = remote_matches()

if already_uploaded:

    print("Existing matching remote bundle: PASS")

else:

    with tempfile.TemporaryDirectory(
        dir="/content"
    ) as tmp:

        upload = Path(tmp)

        payload = upload / "v6_transfer_bundle.bin"

        shutil.copyfile(BUNDLE, payload)

        assert sha(payload) == BUNDLE_SHA

        metadata = {

            "title":
                "BI-EDE V6 Colab Checkpoint Handoff",

            "id": HANDLE,

            "licenses": [
                {"name": "other"}
            ],

            "description":
                "Private research collaboration transfer. "
                "Two resumable checkpoints and frozen "
                "migration evidence."
        }

        (upload / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

        print("Uploading private V6 dataset...")

        # No public flag.
        # Never overwrite an existing dataset.

        response = kaggle(
            [
                "datasets", "create",
                "-p", str(upload),
                "-t"
            ]
        )

        print(
            "Upload command exit code:",
            response.returncode
        )

        print(response.stdout[-2000:])

        if response.returncode != 0:

            print(response.stderr[-2000:])

            print(
                "Checking whether matching remote "
                "bundle already exists."
            )

verified = already_uploaded

if not verified:

    for attempt in range(1, 13):

        print(
            "Remote verification attempt:",
            attempt
        )

        if remote_matches():

            verified = True

            break

        if attempt < 12:

            time.sleep(15)

assert verified, (
    "Remote verification incomplete. "
    "Permanent Drive bundle is preserved. "
    "Do not recreate or overwrite the dataset."
)

print("\nREMOTE TRANSFER BUNDLE: VERIFIED")

# ------------------------------------------------------------
# 10. Save permanent transfer receipt
# ------------------------------------------------------------

receipt = {

    "protocol_sha256": PSHA,

    "source_inventory_sha256": INVENTORY_SHA,

    "transfer_manifest_sha256": sha(PLAN),

    "bundle_path": str(BUNDLE),

    "bundle_sha256": BUNDLE_SHA,

    "remote_dataset": HANDLE,

    "remote_archive_verified": True,

    "completed_runs_preserved": 26,

    "remaining_runs": 4,

    "resume_checkpoints": 2,

    "fresh_runs": 2,

    "teammate_access_verified": False,

    "cross_platform_restore_verified": False,

    "old_writer_locks_modified": False,

    "additional_training": False,

    "test_data_accessed": False
}

RECEIPT = V6 / "v6_transfer_receipt.json"

freeze_json(RECEIPT, receipt)

print("\n" + "=" * 65)

print("STATUS: CELL 167C COMPLETE")

print("COMPLETED RUNS PRESERVED: 26/30")

print("REMAINING RUNS: 4")

print("RESUME CHECKPOINTS: 2/2 VERIFIED")

print("FRESH RUNS: 2")

print("PRIVATE KAGGLE TRANSFER: VERIFIED")

print("REMOTE DATASET:", HANDLE)

print("BUNDLE SHA256:", BUNDLE_SHA)

print("ORIGINAL CHECKPOINTS: PRESERVED")

print("ADDITIONAL TRAINING: NONE")

print("TEST DATA: LOCKED")

print("PERMANENT RECEIPT:", RECEIPT)

print("RECEIPT SHA256:", sha(RECEIPT))

print("=" * 65)
