# BI-EDE | Cell 140C
# EfficientNet platform migration
# No training | No checkpoint deletion

from pathlib import Path
from datetime import datetime, timezone

import json
import hashlib
import zipfile
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
RUNS = ROOT / "definitive_runs"
PROTO = ROOT / "definitive_protocol_v1"
QUEUE = ROOT / "definitive_queue_v1"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert not (RUNS / ".active_writer").exists(), (
    "Writer lock remains. Do not delete it manually."
)

protocol = PROTO / "frozen_training_protocol.json"

assert sha(protocol) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

old_path = QUEUE / "exclusive_platform_allocation.json"

assert sha(old_path) == (
    "0568f6dfc758f20766939978619af892"
    "2235c9db59660c78bcd706f9709e76e5"
)

old = json.loads(old_path.read_text())

registry = pd.read_csv(PROTO / "run_registry.csv")

assert len(registry) == 30
assert registry.run_id.is_unique

efficient = registry[
    registry.backbone == "efficientnet_b0"
]

assert len(efficient) == 12

# Recheck after stopping the old training queue.

for row in efficient.itertuples(index=False):

    folder = RUNS / row.run_id

    assert not (folder / "latest.json").exists()
    assert not (folder / "history.csv").exists()
    assert not (folder / "run_status.json").exists()
    assert not (folder / "run_config.json").exists()
    assert not list(folder.rglob("*.pth"))
    assert not list(folder.rglob("*.csv"))

    print(row.run_id, "| UNSTARTED: PASS")

# Inspect interrupted MobileNet progress.

mobile = RUNS / "T1__mobilenet_v3_small__seed2026"

assert (mobile / "latest.json").is_file()
assert (mobile / "history.csv").is_file()

mobile_history = pd.read_csv(mobile / "history.csv")

print("\nMobileNet saved epochs:", len(mobile_history))
print("MobileNet latest checkpoint pointer:")
print((mobile / "latest.json").read_text())

# Preserve original allocation.
# Create a separately versioned amendment.

new = dict(old)

new["colab_run_ids"] = sorted(
    registry.loc[
        registry.backbone == "mobilenet_v3_small",
        "run_id"
    ].tolist()
)

new["kaggle_run_ids"] = sorted(
    registry.loc[
        registry.backbone.isin([
            "efficientnet_b0",
            "convnext_tiny"
        ]),
        "run_id"
    ].tolist()
)

new["colab_backbones"] = [
    "mobilenet_v3_small"
]

new["kaggle_backbones"] = [
    "efficientnet_b0",
    "convnext_tiny"
]

new["colab_total_runs"] = 9
new["kaggle_total_runs"] = 21

new["allocation_version"] = 2

new["supersedes_allocation_sha256"] = sha(old_path)

new["migration_reason"] = (
    "Researcher-requested GPU workload redistribution "
    "before any definitive EfficientNet training."
)

new["migrated_run_ids"] = sorted(
    efficient.run_id.tolist()
)

new["migration_checkpoint_transfer"] = False
new["cross_platform_checkpoint_resume"] = False

new["supervisor_approval_verified"] = False
new["test_data_locked"] = True

colab_ids = set(new["colab_run_ids"])
kaggle_ids = set(new["kaggle_run_ids"])

assert len(colab_ids) == 9
assert len(kaggle_ids) == 21
assert not colab_ids.intersection(kaggle_ids)

assert colab_ids | kaggle_ids == set(registry.run_id)

OUT = ROOT / "platform_allocation_v2"
OUT.mkdir(exist_ok=True)

allocation_path = OUT / "exclusive_platform_allocation.json"

content = json.dumps(new, indent=2)

if allocation_path.exists():
    assert allocation_path.read_text() == content
else:
    allocation_path.write_text(content)

report = {
    "original_allocation_preserved": True,
    "frozen_protocol_preserved": True,
    "efficientnet_unstarted_runs": 12,
    "colab_total_runs": 9,
    "kaggle_total_runs": 21,
    "mobile_saved_history_epochs": len(mobile_history),
    "mobile_checkpoint_integrity_review_pending": True,
    "allocation_sha256": sha(allocation_path),
    "old_queue_must_not_be_restarted": True,
    "new_queues_prepared": False,
    "training_started": False,
    "test_data_accessed": False
}

report_path = OUT / "migration_report.json"
report_path.write_text(json.dumps(report, indent=2))

stamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

archive = ROOT / (
    f"BI-EDE_Cell140C_Allocation_V2_{stamp}.zip"
)

with zipfile.ZipFile(
    archive, "x", zipfile.ZIP_DEFLATED
) as z:

    for path in [allocation_path, report_path]:
        z.write(path, path.name)

with zipfile.ZipFile(archive) as z:

    assert z.testzip() is None

    for path in [allocation_path, report_path]:
        assert z.read(path.name) == path.read_bytes()

print("\nSTATUS: CELL 140C COMPLETE")
print("EFFICIENTNET MIGRATION ELIGIBILITY: 12/12 PASS")
print("COLAB ALLOCATION: 9 RUNS")
print("KAGGLE ALLOCATION: 21 RUNS")
print("DUPLICATE RUN IDS: 0")
print("ORIGINAL PROTOCOL: UNCHANGED")
print("ALLOCATION SHA256:", sha(allocation_path))
print("BACKUP:", archive)
print("BACKUP SHA256:", sha(archive))
print("TEST DATA: LOCKED")
