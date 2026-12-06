# ============================================================
# BI-EDE | Cell 164A-R
# Safe stale writer lock recovery
# Worker A only | Automatic training resume
# Worker B untouched | Test data locked
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import torch

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

V5 = ROOT / "stage04_colab_parallel_v5"
A = V5 / "workers/A"

LOCK = A / ".active_writer"

ALLOCATION = V5 / "exclusive_allocation_v5.json"
RELEASE = V5 / "parallel_worker_release.json"
WORKER = V5 / "worker_A_v5.py"

ALLOCATION_SHA = (
    "8457583a67d5d69c95184323946a47afd"
    "f98ee67bfae11d1b6fc13fb03a5c321"
)

RELEASE_SHA = (
    "a77f9bc63cbc20744ec1dbde4949cd255"
    "60ca2413e3557df7c7eabece88f2628"
)

WORKER_SHA = (
    "00040f6f87921d383fccc1453c456e5d0"
    "3718d39a89936c64adae8e1be5b7ebd"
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
# 1. Verify frozen allocation and worker
# ------------------------------------------------------------

assert sha(ALLOCATION) == ALLOCATION_SHA
assert sha(RELEASE) == RELEASE_SHA
assert sha(WORKER) == WORKER_SHA

allocation = json.loads(ALLOCATION.read_text())
release = json.loads(RELEASE.read_text())

assert release["worker_files"]["A"]["sha256"] == (
    WORKER_SHA
)

assert allocation["test_data_accessed"] is False

assert set(
    allocation["worker_queues"]["A"]
).isdisjoint(
    allocation["worker_queues"]["B"]
)

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

print("Frozen allocation: PASS")
print("Worker A integrity: PASS")
print("GPU:", torch.cuda.get_device_name(0))

# ------------------------------------------------------------
# 2. Verify original stale lock identity
# ------------------------------------------------------------

assert LOCK.is_file()

lock_raw = LOCK.read_text()
lock_info = json.loads(lock_raw)

assert lock_info["pid"] == 424

assert lock_info["started_utc"] == (
    "2026-12-01T17:49:44.060882+00:00"
)

assert lock_info["allocation_sha256"] == (
    ALLOCATION_SHA
)

assert os.getpid() != lock_info["pid"]

assert not Path(
    f"/proc/{lock_info['pid']}"
).exists()

print("Original lock identity: PASS")
print("Old PID in current runtime: NOT FOUND")

# ------------------------------------------------------------
# 3. Reverify the checkpoint inventory
# ------------------------------------------------------------

inventory = []

assert not (A / "queue_progress.json").exists(), (
    "New progress detected. Review required."
)

for run_id in allocation["worker_queues"]["A"]:

    run_out = A / "runs" / run_id

    assert not (
        run_out / "latest_verified.json"
    ).exists(), "New V5 checkpoint detected"

    if run_out.exists():

        assert not list(run_out.rglob("*.zip")), (
            "Unreviewed V5 archive detected"
        )

        assert not list(run_out.rglob("*.partial")), (
            "Incomplete V5 backup detected"
        )

    prior = allocation[
        "source_checkpoint_inventory"
    ][run_id]

    if prior["archive"] is not None:

        archive = Path(prior["archive"])

        assert archive.is_file()

        assert sha(archive) == (
            prior["archive_sha256"]
        )

        assert prior["completed_epochs"] == 5
        assert prior["next_epoch"] == 6

    else:

        assert prior["completed_epochs"] == 0
        assert prior["next_epoch"] == 1

    inventory.append(prior)

    print(
        run_id,
        "| Resume epoch:",
        prior["next_epoch"]
    )

print("Original checkpoint inventory: PASS")

# ------------------------------------------------------------
# 4. Require confirmation that the old runtime is stopped
# ------------------------------------------------------------

print("\nIMPORTANT:")
print("Verify the previous Worker A runtime is terminated.")
print("Keep the current Worker A and Worker B running.")

confirmation = input(
    "Type OLD WORKER A STOPPED to continue: "
).strip()

assert confirmation == "OLD WORKER A STOPPED", (
    "Recovery cancelled."
)

# Recheck the lock and progress before modification.

assert LOCK.read_text() == lock_raw

assert not (A / "queue_progress.json").exists()

for run_id in allocation["worker_queues"]["A"]:

    run_out = A / "runs" / run_id

    assert not (
        run_out / "latest_verified.json"
    ).exists()

    if run_out.exists():

        assert not list(run_out.rglob("*.zip"))
        assert not list(run_out.rglob("*.partial"))

# ------------------------------------------------------------
# 5. Preserve stale lock as permanent evidence
# ------------------------------------------------------------

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

AUDIT = A / "writer_lock_recovery"

AUDIT.mkdir(
    parents=True,
    exist_ok=True
)

ARCHIVED_LOCK = AUDIT / (
    f"stale_writer_lock_{STAMP}.json"
)

assert not ARCHIVED_LOCK.exists()

old_lock_sha = sha(LOCK)

# Archive instead of permanently deleting the lock.

os.rename(
    LOCK,
    ARCHIVED_LOCK
)

assert not LOCK.exists()

assert sha(ARCHIVED_LOCK) == old_lock_sha

report = {

    "timestamp": STAMP,

    "worker": "A",

    "allocation_sha256": ALLOCATION_SHA,

    "worker_sha256": WORKER_SHA,

    "previous_writer_lock": lock_info,

    "archived_lock": str(ARCHIVED_LOCK),

    "archived_lock_sha256": old_lock_sha,

    "old_runtime_stopped_user_confirmed": True,

    "checkpoint_inventory": inventory,

    "original_checkpoints_modified": False,

    "worker_b_modified": False,

    "test_data_accessed": False
}

REPORT = AUDIT / (
    f"lock_recovery_report_{STAMP}.json"
)

REPORT.write_text(
    json.dumps(report, indent=2)
)

assert json.loads(REPORT.read_text()) == report

print("\nSTALE WRITER LOCK: ARCHIVED")
print("Original checkpoint: PRESERVED")
print("Worker B: UNTOUCHED")
print("Recovery evidence:", REPORT)
print("Evidence SHA256:", sha(REPORT))

# ------------------------------------------------------------
# 6. Start original verified Worker A
# ------------------------------------------------------------

assert sha(WORKER) == WORKER_SHA
assert not LOCK.exists()

print("\n" + "=" * 65)
print("STARTING VERIFIED WORKER A")
print("CONVNEXT T3 SEED 42: RESUME EPOCH 6")
print("FROZEN PROTOCOL: UNCHANGED")
print("TEST DATA: LOCKED")
print("=" * 65)

exec(
    compile(
        WORKER.read_text(),
        str(WORKER),
        "exec"
    ),
    globals()
)
