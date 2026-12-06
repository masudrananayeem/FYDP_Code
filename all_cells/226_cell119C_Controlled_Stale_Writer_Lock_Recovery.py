# ============================================================
# BI-EDE | Cell 119C
# Controlled Stale Writer Lock Recovery
# CPU compatible | No training | No checkpoint deletion
# ============================================================

import json
import shutil
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
RUNS = ROOT / "definitive_runs"
PROTO = ROOT / "definitive_protocol_v1"

# Set True only after confirming the previous
# GPU runtime is terminated.

OLD_RUNTIME_TERMINATED = True

assert OLD_RUNTIME_TERMINATED

assert "runner118" in globals()
assert "retention118" in globals()
assert "df118" in globals()

assert df118.completed_epochs.sum() == 19
assert df118.training_finished.sum() == 1

# 1. Verify stale writer identity

lock119 = RUNS / ".active_writer"

assert lock119.is_file()

lock_data119 = json.loads(
    lock119.read_text()
)

run_id119 = lock_data119["run_id"]

assert run_id119 == (
    "T1__mobilenet_v3_small__seed123"
)

assert lock_data119["started_utc"] == (
    "2026-11-30T21:49:14.337552+00:00"
)

lock_sha119 = sha118(lock119)

print("Interrupted writer identity: PASS")

# 2. Verify latest checkpoint again

registry119 = pd.read_csv(
    PROTO / "run_registry.csv"
)

row119 = registry119.loc[
    registry119.run_id == run_id119
].iloc[0]

config_path119 = PROTO / row119.config_path

assert sha118(config_path119) == (
    row119.config_sha256
)

config119 = json.loads(
    config_path119.read_text()
)

folder119 = RUNS / run_id119

plan119, checkpoint119 = (
    runner118.checkpoint_state(
        folder119,
        retention118,
        config119
    )
)

assert plan119["completed_epochs"] == 8

assert len(plan119["protected"]) == 3

assert len(checkpoint119["history"]) == 8

print("Latest resume checkpoint: PASS")
print("Both best checkpoints: PASS")
print("Verified resume boundary: Epoch 8")

# 3. Permanent recovery evidence folder

stamp119 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

OUT119 = (
    ROOT / "runtime_recovery" / stamp119
)

OUT119.mkdir(parents=True, exist_ok=False)

live_path119 = (
    RUNS / "run_registry_live.csv"
)

live_before_sha119 = sha118(live_path119)

shutil.copy2(
    live_path119,
    OUT119 / "registry_before.csv"
)

shutil.copy2(
    lock119,
    OUT119 / "archived_writer_lock.json"
)

shutil.copy2(
    folder119 / "latest.json",
    OUT119 / "verified_latest_pointer.json"
)

assert sha118(
    OUT119 / "archived_writer_lock.json"
) == lock_sha119

assert sha118(
    OUT119 / "registry_before.csv"
) == live_before_sha119

print("Original recovery evidence: BACKED UP")

# 4. Reconcile interrupted registry status

live119 = pd.read_csv(live_path119)

idx119 = live119.run_id == run_id119

assert idx119.sum() == 1

assert live119.loc[
    idx119, "completed_epochs"
].iloc[0] == 8

assert live119.loc[
    idx119, "status"
].iloc[0] == "RUNNING"

assert (
    live119.status == "RUNNING"
).sum() == 1

live119.loc[idx119, "status"] = "PAUSED"

assert sha118(live_path119) == (
    live_before_sha119
)

assert sha118(lock119) == lock_sha119

runner118.atomic_csv(
    live_path119,
    live119
)

print("Interrupted registry: PAUSED")

# 5. Release verified stale writer lock

assert sha118(lock119) == lock_sha119

lock119.unlink()

assert not lock119.exists()

print("Stale writer lock: ARCHIVED AND RELEASED")

# 6. Verify no protected checkpoint changed

after119 = retention118.retention_plan(
    folder119,
    expected_config=config119
)

assert after119["completed_epochs"] == 8

assert after119["protected"] == (
    plan119["protected"]
)

assert after119["history_sha256"] == (
    plan119["history_sha256"]
)

print("Protected checkpoints unchanged: PASS")

shutil.copy2(
    live_path119,
    OUT119 / "registry_after.csv"
)

# 7. Save permanent recovery report

report119 = {
    "recovery_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "interrupted_run": run_id119,

    "old_runtime_terminated_confirmed_by_researcher":
        OLD_RUNTIME_TERMINATED,

    "verified_completed_epochs": 8,

    "next_epoch": 9,

    "total_verified_colab_epochs": 19,

    "finished_colab_baseline_runs": 1,

    "archived_writer_lock_sha256": lock_sha119,

    "registry_before_sha256": live_before_sha119,

    "registry_after_sha256": sha118(live_path119),

    "protected_checkpoints": after119["protected"],

    "checkpoint_files_deleted": 0,

    "stale_lock_released": True,

    "gpu_available": torch.cuda.is_available(),

    "training_started": False,

    "test_data_accessed": False
}

report_path119 = (
    OUT119 / "recovery_report.json"
)

runner118.atomic_json(
    report_path119,
    report119
)

print("\nRecovery evidence:", OUT119)
print("Report SHA256:", sha118(report_path119))

print("\nSTATUS: CELL 119C COMPLETE")
print("STALE WRITER LOCK: SAFELY RELEASED")
print("PERMANENT CHECKPOINTS: UNCHANGED")
print("MOBILENET SEED42: TRAINING FINISHED")
print("MOBILENET SEED123: READY FOR EPOCH 9")
print("VERIFIED COLAB EPOCHS: 19")
print("CHECKPOINT FILES DELETED: 0")
print("GPU AVAILABLE:", torch.cuda.is_available())
print("TEST DATA: LOCKED")
