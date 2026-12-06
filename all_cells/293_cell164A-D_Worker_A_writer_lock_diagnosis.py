# ============================================================
# BI-EDE | Cell 164A-D
# Worker A writer lock diagnosis
# Read-only | No deletion | No training
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import json
import os
import hashlib

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
V5 = ROOT / "stage04_colab_parallel_v5"
A = V5 / "workers/A"

LOCK = A / ".active_writer"

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

print("=" * 65)
print("WORKER A LOCK DIAGNOSIS")
print("=" * 65)

print("Current UTC:", datetime.now(timezone.utc).isoformat())
print("Current kernel PID:", os.getpid())
print("Writer lock exists:", LOCK.exists())

if LOCK.exists():

    print("\nLOCK CONTENT:")

    raw = LOCK.read_text()
    print(raw)

    try:
        info = json.loads(raw)
        pid = int(info["pid"])

        print("\nLock PID:", pid)
        print("Same kernel PID:", pid == os.getpid())
        print("PID visible locally:", Path(f"/proc/{pid}").exists())

        proc = Path(f"/proc/{pid}/cmdline")

        if proc.exists():
            print(
                "Local process:",
                proc.read_bytes()
                .replace(b"\x00", b" ")
                .decode(errors="replace")
            )

    except Exception as exc:
        print("Lock metadata review needed:", str(exc))

    print(
        "Lock modified UTC:",
        datetime.fromtimestamp(
            LOCK.stat().st_mtime,
            timezone.utc
        ).isoformat()
    )

print("\n" + "=" * 65)
print("LATEST WORKER A PROGRESS")
print("=" * 65)

progress = A / "queue_progress.json"

if progress.exists():
    print(progress.read_text())
else:
    print("No V5 progress report yet")

allocation = json.loads(
    (V5 / "exclusive_allocation_v5.json").read_text()
)

print("\nCHECKPOINT INVENTORY")

for run_id in allocation["worker_queues"]["A"]:

    print("\nRUN:", run_id)

    pointer = (
        A / "runs" / run_id /
        "latest_verified.json"
    )

    if pointer.exists():

        receipt = json.loads(pointer.read_text())

        archive = Path(receipt["archive"])

        verified = (
            archive.is_file()
            and sha(archive) == receipt["archive_sha256"]
            and receipt["run_id"] == run_id
            and receipt["backup_verified"] is True
            and receipt["allocation_sha256"] ==
                sha(V5 / "exclusive_allocation_v5.json")
        )

        print("Checkpoint source: V5")
        print("Completed epochs:", receipt["completed_epochs"])
        print("Training finished:", receipt["training_finished"])
        print("Checkpoint verified:", verified)

        if not receipt["training_finished"]:
            print("Next epoch:", receipt["completed_epochs"] + 1)

    else:

        prior = allocation[
            "source_checkpoint_inventory"
        ][run_id]

        print("Checkpoint source: V4 allocation")
        print("Completed epochs:", prior["completed_epochs"])

        if prior["archive"] is not None:

            archive = Path(prior["archive"])

            print(
                "Checkpoint verified:",
                archive.is_file()
                and sha(archive) == prior["archive_sha256"]
            )

        print("Next epoch:", prior["next_epoch"])

print("\n" + "=" * 65)
print("STATUS: DIAGNOSIS COMPLETE")
print("LOCK DELETED: NO")
print("CHECKPOINT MODIFIED: NO")
print("ADDITIONAL TRAINING: NONE")
print("WORKER B: UNTOUCHED")
print("TEST DATA: LOCKED")
print("=" * 65)
