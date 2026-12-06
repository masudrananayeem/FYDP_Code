# ============================================================
# BI-EDE | Cell 166C
# V6 Kaggle migration checkpoint inventory
# CPU only | Read-only checkpoint verification
# No training | No test access
# ============================================================

from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import zipfile
import io
import time
import os
import pandas as pd

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

V4 = ROOT / "stage04_colab_training_v4"
V5 = ROOT / "stage04_colab_parallel_v5"
V6 = ROOT / "stage04_kaggle_migration_v6"

V6.mkdir(parents=True, exist_ok=True)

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

RELEASE_SHA = (
    "a77f9bc63cbc20744ec1dbde4949cd255"
    "60ca2413e3557df7c7eabece88f2628"
)

RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

GATE_SHA = (
    "06f1846e0f6fa1d78a3e84b56c2fc2d4"
    "b22ec70a081c39fb851164a211da7e79"
)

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

def atomic_json(path, obj):

    tmp = path.with_suffix(".partial")

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(tmp, path)

    assert json.loads(path.read_text()) == obj

# ------------------------------------------------------------
# 2. Verify frozen allocation and protocol
# ------------------------------------------------------------

ALLOCATION = V5 / "exclusive_allocation_v5.json"

assert sha(ALLOCATION) == V5_SHA

allocation = json.loads(
    ALLOCATION.read_text()
)

assert sha(
    V4 / "exclusive_allocation_v4.json"
) == V4_SHA

assert sha(
    V5 / "parallel_worker_release.json"
) == RELEASE_SHA

PROTO = ROOT / "definitive_protocol_v1"

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

assert allocation["protocol_sha256"] == PSHA

assert allocation["test_data_accessed"] is False

assert len(allocation["completed_run_ids"]) == 24

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

A_QUEUE = allocation["worker_queues"]["A"]
B_QUEUE = allocation["worker_queues"]["B"]

assert len(A_QUEUE) == 3
assert len(B_QUEUE) == 3

assert set(A_QUEUE).isdisjoint(B_QUEUE)

assert set(allocation["completed_run_ids"]).isdisjoint(
    A_QUEUE + B_QUEUE
)

assert (
    set(allocation["completed_run_ids"])
    | set(A_QUEUE)
    | set(B_QUEUE)
) == set(registry.run_id)

print("Frozen protocol: PASS")
print("V4 allocation: PASS")
print("V5 allocation: PASS")
print("V5 worker release: PASS")
print("Completed pre-V5 experiments: 24")

# ------------------------------------------------------------
# 3. Inspect worker locks without modifying them
# ------------------------------------------------------------

worker_locks = {}

for worker in ["A", "B"]:

    worker_root = V5 / "workers" / worker

    lock = worker_root / ".active_writer"

    worker_locks[worker] = {

        "exists": lock.exists(),

        "content": (
            lock.read_text()
            if lock.exists()
            else None
        )
    }

    print("\nWORKER:", worker)

    print("Writer lock exists:", lock.exists())

    if lock.exists():

        print("Lock metadata:", lock.read_text())

    progress = worker_root / "queue_progress.json"

    if progress.is_file():

        print("Latest progress:")

        print(progress.read_text())

# ------------------------------------------------------------
# 4. Verify checkpoint archive contents
# ------------------------------------------------------------

def verify_archive(
    run_id,
    archive,
    expected_sha,
    expected_allocation,
    completed_epochs,
    training_finished
):

    archive = Path(archive)

    assert archive.is_file()

    assert sha(archive) == expected_sha

    row = registry.loc[
        registry.run_id == run_id
    ]

    assert len(row) == 1

    row = row.iloc[0]

    config_path = (
        PROTO /
        "run_configs" /
        f"{run_id}.json"
    )

    assert sha(config_path) == row.config_sha256

    config = json.loads(
        config_path.read_text()
    )

    with zipfile.ZipFile(archive) as z:

        names = z.namelist()

        assert len(names) == len(set(names))

        m = json.loads(
            z.read("backup_manifest.json")
        )

        assert m["run_id"] == run_id

        assert m["protocol_sha256"] == PSHA

        assert m["config_sha256"] == (
            row.config_sha256
        )

        assert m["allocation_sha256"] == (
            expected_allocation
        )

        assert m["stage04_runner_sha256"] == (
            RUNNER_SHA
        )

        assert m["stage03_gate_sha256"] == (
            GATE_SHA
        )

        assert m["test_data_accessed"] is False

        assert m["completed_epochs"] == (
            completed_epochs
        )

        assert m["training_finished"] == (
            training_finished
        )

        hashes = m["artifact_hashes"]

        protected = m["protected_checkpoints"]

        assert len(protected) == 3

        for name, expected in hashes.items():

            rel = Path(name)

            assert not rel.is_absolute()

            assert ".." not in rel.parts

            assert member_sha(
                z, f"run/{name}"
            ) == expected, name

        for name, expected in protected.items():

            assert hashes[name] == expected

        assert "run_config.json" in hashes
        assert "latest.json" in hashes
        assert "history.csv" in hashes

        assert json.loads(
            z.read("run/run_config.json")
        ) == config

        history = pd.read_csv(
            io.BytesIO(
                z.read("run/history.csv")
            )
        )

        assert len(history) == completed_epochs

        assert history.epoch.astype(int).tolist() == (
            list(range(1, completed_epochs + 1))
        )

        assert member_sha(
            z,
            "recovery/definitive_runner_stage04.py"
        ) == RUNNER_SHA

        assert member_sha(
            z,
            "recovery/stage03_release_gate.json"
        ) == GATE_SHA

        allocation_member = (

            "recovery/exclusive_allocation_v5.json"

            if expected_allocation == V5_SHA

            else "recovery/exclusive_allocation_v4.json"
        )

        assert member_sha(
            z, allocation_member
        ) == expected_allocation

        best = history.sort_values(
            ["challenge_nll", "epoch"]
        ).iloc[0]

        return {

            "verified_artifacts": len(hashes),

            "protected_checkpoints": protected,

            "best_challenge_epoch": int(
                best["epoch"]
            ),

            "best_challenge_nll": float(
                best["challenge_nll"]
            ),

            "challenge_macro_f1": float(
                best["challenge_macro_f1"]
            ),

            "runtime": m["runtime"]
        }

# ------------------------------------------------------------
# 5. Resolve latest checkpoint for each V5 experiment
# ------------------------------------------------------------

results = []
failures = []

for worker in ["A", "B"]:

    for run_id in allocation["worker_queues"][worker]:

        print("\n" + "=" * 60)

        print("WORKER:", worker)
        print("RUN:", run_id)

        pointer = (

            V5 / "workers" / worker /
            "runs" / run_id /
            "latest_verified.json"
        )

        success = False
        last_error = None

        for attempt in range(1, 4):

            try:

                if pointer.is_file():

                    raw = pointer.read_text()

                    receipt = json.loads(raw)

                    assert receipt["run_id"] == run_id

                    assert receipt["backup_verified"] is True

                    assert receipt["allocation_sha256"] == V5_SHA

                    assert receipt["protocol_sha256"] == PSHA

                    archive = Path(receipt["archive"])

                    assert archive.parent.resolve() == (
                        pointer.parent.resolve()
                    )

                    epochs = int(
                        receipt["completed_epochs"]
                    )

                    finished = receipt["training_finished"]

                    archive_hash = receipt["archive_sha256"]

                    detail = verify_archive(

                        run_id,

                        archive,

                        archive_hash,

                        V5_SHA,

                        epochs,

                        finished
                    )

                    # Detect concurrent checkpoint updates.

                    assert pointer.read_text() == raw, (
                        "Checkpoint changed during verification"
                    )

                    source = "V5"

                else:

                    prior = allocation[
                        "source_checkpoint_inventory"
                    ][run_id]

                    epochs = int(
                        prior["completed_epochs"]
                    )

                    finished = prior["training_finished"]

                    archive = prior["archive"]

                    archive_hash = prior["archive_sha256"]

                    if archive is not None:

                        detail = verify_archive(

                            run_id,

                            archive,

                            archive_hash,

                            V4_SHA,

                            epochs,

                            finished
                        )

                        source = "V4"

                    else:

                        assert epochs == 0
                        assert not finished

                        detail = {}

                        source = "NOT_STARTED"

                    assert not pointer.exists(), (
                        "New V5 checkpoint appeared"
                    )

                # Prevent rollback below already observed logs.

                minimum_epochs = {

                    "T3__convnext_tiny__seed42": 9,

                    "T3__convnext_tiny__seed123": 10,

                    "T4__efficientnet_b0__seed42": 8
                }.get(run_id, 0)

                assert epochs >= minimum_epochs, (
                    "Checkpoint older than supplied training log"
                )

                if run_id == "T3__convnext_tiny__seed42":

                    assert finished is True

                result = {

                    "worker": worker,

                    "run_id": run_id,

                    "checkpoint_source": source,

                    "completed_epochs": epochs,

                    "training_finished": finished,

                    "next_epoch": (
                        None if finished
                        else epochs + 1
                    ),

                    "archive": (
                        str(archive)
                        if archive is not None
                        else None
                    ),

                    "archive_sha256": archive_hash,

                    "checkpoint_verified": (
                        archive is not None
                    ),

                    **detail
                }

                results.append(result)

                print("Checkpoint source:", source)

                print("Completed epochs:", epochs)

                print("Training finished:", finished)

                print("Next epoch:", result["next_epoch"])

                print("Archive SHA256:", archive_hash)

                print(
                    "Checkpoint integrity:",
                    "PASS" if archive is not None
                    else "NOT STARTED"
                )

                success = True

                break

            except Exception as exc:

                last_error = repr(exc)

                print(
                    "Verification attempt:",
                    attempt,
                    last_error
                )

                if attempt < 3:
                    time.sleep(3)

        if not success:

            failures.append({

                "worker": worker,

                "run_id": run_id,

                "error": last_error
            })

# ------------------------------------------------------------
# 6. Consolidated migration inventory
# ------------------------------------------------------------

completed_v5 = [

    r["run_id"]

    for r in results

    if r["training_finished"]
]

completed_ids = sorted(

    allocation["completed_run_ids"]

    + completed_v5
)

remaining = [

    r for r in results

    if not r["training_finished"]
]

assert len(results) + len(failures) == 6

overall_completed = len(completed_ids)

if not failures:

    assert overall_completed + len(remaining) == 30

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

report = {

    "timestamp": STAMP,

    "protocol_sha256": PSHA,

    "v5_allocation_sha256": V5_SHA,

    "v5_release_sha256": RELEASE_SHA,

    "stage03_gate_sha256": GATE_SHA,

    "overall_completed": overall_completed,

    "completed_run_ids": completed_ids,

    "remaining_runs": remaining,

    "checkpoint_inventory": results,

    "worker_locks": worker_locks,

    "failures": failures,

    "inventory_complete": not failures,

    "old_workers_stopped_verified": False,

    "v6_allocation_frozen": False,

    "transfer_bundle_created": False,

    "checkpoint_modified": False,

    "additional_training": False,

    "test_data_accessed": False
}

REPORT = V6 / f"checkpoint_inventory_{STAMP}.json"

atomic_json(REPORT, report)

print("\n" + "=" * 65)

print("LATEST CONSOLIDATED TRAINING STATUS")

if results:

    print(
        pd.DataFrame(results)[
            [
                "worker",
                "run_id",
                "completed_epochs",
                "training_finished",
                "next_epoch"
            ]
        ].to_string(index=False)
    )

print("\nSTATUS:",

    "CELL 166C COMPLETE"

    if not failures

    else "CELL 166C REVIEW REQUIRED"
)

print("CONFIRMED COMPLETED:", overall_completed, "/ 30")

print("TRAINING COMPLETION:",
      round(overall_completed / 30 * 100, 2), "%")

print("VERIFIED REMAINING RUNS:", len(remaining))

print("VERIFICATION FAILURES:", len(failures))

print("WORKER LOCKS MODIFIED: NO")

print("ADDITIONAL TRAINING: NONE")

print("TEST DATA: LOCKED")

print("REPORT:", REPORT)

print("REPORT SHA256:", sha(REPORT))

print("=" * 65)
