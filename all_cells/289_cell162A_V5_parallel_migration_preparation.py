# ============================================================
# BI-EDE | Cell 162A
# V5 parallel migration preparation
# No training | No checkpoint modification | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

V4 = ROOT / "stage04_colab_training_v4"
V5 = ROOT / "stage04_colab_parallel_v5"

V5.mkdir(parents=True, exist_ok=True)

EXPECTED_ALLOCATION_SHA = (
    "5f2d114ac807b24cdcaf6f9c99874c6fab"
    "7b949fea16e3362d2475050b525e61"
)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

# 1. Verify original V4 allocation.

allocation_path = V4 / "exclusive_allocation_v4.json"

assert sha(allocation_path) == EXPECTED_ALLOCATION_SHA

allocation = json.loads(
    allocation_path.read_text()
)

assert len(allocation["completed_run_ids"]) == 22
assert len(allocation["colab_remaining_run_ids"]) == 8
assert allocation["test_data_accessed"] is False

print("Original V4 allocation: PASS")

# 2. Ensure the previous training writer has stopped.

lock = V4 / ".active_writer"

assert not lock.exists(), (
    "V4 writer lock still exists. "
    "Do not delete it manually."
)

print("Previous V4 writer lock: CLEAR")

# 3. Preserve original training launcher.

candidates = [
    cell for cell in In[:-1]
    if "# BI-EDE | Cell 161C\n" in cell
    and "def backup_epoch(" in cell
    and "runner.run_definitive(" in cell
]

assert candidates, (
    "Original Cell 161C source not found"
)

source = candidates[-1]

compile(source, "original_v4_launcher", "exec")

launcher = V5 / "original_v4_launcher.py"

if launcher.exists():
    assert launcher.read_text() == source
else:
    launcher.write_text(source)

assert launcher.read_text() == source

print("Original V4 launcher: SAVED")
print("Launcher SHA256:", sha(launcher))

# 4. Verify latest permanent checkpoints.

results = []

for run_id in allocation["colab_remaining_run_ids"]:

    pointer = (
        V4 / "runs" / run_id /
        "latest_verified.json"
    )

    if pointer.exists():

        receipt = json.loads(
            pointer.read_text()
        )

        assert receipt["run_id"] == run_id
        assert receipt["backup_verified"] is True

        assert receipt["allocation_sha256"] == (
            EXPECTED_ALLOCATION_SHA
        )

        archive = Path(receipt["archive"])

        assert archive.is_file()

        assert sha(archive) == (
            receipt["archive_sha256"]
        )

        completed = receipt["completed_epochs"]

        finished = receipt["training_finished"]

        result = {
            "run_id": run_id,
            "completed_epochs": completed,
            "training_finished": finished,
            "next_epoch": (
                None if finished
                else completed + 1
            ),
            "archive": str(archive),
            "archive_sha256":
                receipt["archive_sha256"],
            "checkpoint_verified": True
        }

    else:

        assert run_id not in {
            "T3__efficientnet_b0__seed123",
            "T3__efficientnet_b0__seed2026"
        }, "Previously migrated checkpoint missing"

        result = {
            "run_id": run_id,
            "completed_epochs": 0,
            "training_finished": False,
            "next_epoch": 1,
            "archive": None,
            "checkpoint_verified": False
        }

    results.append(result)

    print(
        run_id,
        "| Epoch:", result["completed_epochs"],
        "| Finished:", result["training_finished"],
        "| Next:", result["next_epoch"]
    )

# 5. Determine remaining worker assignments.

worker_a = [
    r["run_id"]
    for r in results
    if not r["training_finished"]
    and r["run_id"].startswith("T3__")
]

worker_b = [
    r["run_id"]
    for r in results
    if not r["training_finished"]
    and r["run_id"].startswith("T4__")
]

assert set(worker_a).isdisjoint(worker_b)

completed = 22 + sum(
    r["training_finished"]
    for r in results
)

assert completed + len(worker_a) + len(worker_b) == 30

# 6. Permanent migration preparation report.

report = {
    "timestamp": datetime.now(
        timezone.utc
    ).isoformat(),

    "original_v4_allocation_sha256":
        EXPECTED_ALLOCATION_SHA,

    "protocol_sha256":
        allocation["protocol_sha256"],

    "original_launcher_sha256": sha(launcher),

    "overall_completed": completed,

    "worker_a_candidate_queue": worker_a,

    "worker_b_candidate_queue": worker_b,

    "checkpoint_inventory": results,

    "parallel_allocation_frozen": False,

    "additional_training": False,

    "checkpoint_modified": False,

    "test_data_accessed": False
}

stamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

path = V5 / f"migration_preparation_{stamp}.json"

path.write_text(
    json.dumps(report, indent=2)
)

assert json.loads(path.read_text()) == report

print("\n" + "=" * 60)
print("STATUS: CELL 162A COMPLETE")
print("OVERALL COMPLETED:", completed, "/ 30")
print("COLAB A REMAINING:", len(worker_a))
print("COLAB B REMAINING:", len(worker_b))
print("DUPLICATE ASSIGNMENTS: NONE")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("REPORT:", path)
print("SHA256:", sha(path))
print("=" * 60)
