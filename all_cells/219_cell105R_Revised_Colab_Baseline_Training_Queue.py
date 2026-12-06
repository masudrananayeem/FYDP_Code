# ============================================================
# BI-EDE | Cell 105R
# Revised Colab Baseline Training Queue
# MobileNetV3-Small + EfficientNet-B0 ONLY
# ConvNeXt-Tiny reserved for Kaggle
# Resume-safe | Frozen protocol | No test access
# ============================================================

import json
import shutil
import zipfile
import hashlib
import gc
import torch
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

QUEUE105 = ROOT / "definitive_queue_v1"
RUNS105 = ROOT / "definitive_runs"
PROTO104 = ROOT / "definitive_protocol_v1"
RUNNER104 = ROOT / "definitive_runner_v1"

QUEUE105.mkdir(exist_ok=True)

assert torch.cuda.is_available()

# ------------------------------------------------------------
# 1. Verify required runtime variables
# ------------------------------------------------------------

required105 = [
    "sha103",
    "load_module103",
    "registry103",
    "trainer103",
    "retention103",
    "paired103",
    "train103",
    "train_bg103",
    "DATA103",
    "MASK103",
    "POLICY103",
    "BG103",
    "clean104",
    "challenge104",
    "selection104",
    "schedule104",
    "build103",
    "weights103"
]

missing105 = [
    name for name in required105
    if name not in globals()
]

assert not missing105, (
    "Runtime recovery required:", missing105
)

# ------------------------------------------------------------
# 2. Verify frozen protocol and permanent runner
# ------------------------------------------------------------

assert sha103(
    PROTO104 / "frozen_training_protocol.json"
) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

runner_backup105 = ROOT / (
    "BI-EDE_Cell104_Runner_"
    "20261130T202124_679129Z.zip"
)

assert sha103(runner_backup105) == (
    "07fd4162cad18d1f9918f181d0b62b5fa9"
    "88050e5500bf34cf549aedaf7834af"
)

with zipfile.ZipFile(runner_backup105) as z:

    assert z.testzip() is None

    for name in z.namelist():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == sha103(
            RUNNER104 / name
        )

assert not (RUNS105 / ".active_writer").exists(), (
    "Active or stale writer lock exists. "
    "Do not delete manually. Review required."
)

runner105 = load_module103(
    "permanent_runner105R",
    RUNNER104 / "definitive_runner.py"
)

api105 = json.loads(
    (RUNNER104 / "selection_api.json").read_text()
)

print("Frozen protocol: PASS")
print("Permanent runner integrity: PASS")
print("Single-writer check: PASS")

# ------------------------------------------------------------
# 3. EXCLUSIVE PLATFORM ALLOCATION
# ------------------------------------------------------------

colab_backbones105 = [
    "mobilenet_v3_small",
    "efficientnet_b0"
]

kaggle_backbones105 = [
    "convnext_tiny"
]

colab_all105 = registry103[
    registry103.backbone.isin(
        colab_backbones105
    )
].copy()

kaggle_all105 = registry103[
    registry103.backbone.isin(
        kaggle_backbones105
    )
].copy()

assert len(colab_all105) == 21
assert len(kaggle_all105) == 9

assert not (
    set(colab_all105.run_id)
    & set(kaggle_all105.run_id)
)

assert (
    set(colab_all105.run_id)
    | set(kaggle_all105.run_id)
) == set(registry103.run_id)

# Verify ConvNeXt has not already started in Colab.

live105 = pd.read_csv(
    RUNS105 / "run_registry_live.csv"
)

convnext_live105 = live105[
    live105.backbone == "convnext_tiny"
]

assert len(convnext_live105) == 9

assert (
    convnext_live105.completed_epochs == 0
).all(), (
    "ConvNeXt training already exists in Colab. "
    "Allocation review required."
)

for run_id in kaggle_all105.run_id:

    folder = RUNS105 / run_id

    assert not (folder / "latest.json").exists()

    assert not list(folder.glob("*.pth"))

allocation105 = {
    "protocol_sha256": sha103(
        PROTO104 / "frozen_training_protocol.json"
    ),

    "colab_run_ids": sorted(
        colab_all105.run_id.tolist()
    ),

    "kaggle_run_ids": sorted(
        kaggle_all105.run_id.tolist()
    ),

    "colab_backbones": colab_backbones105,

    "kaggle_backbones": kaggle_backbones105,

    "colab_total_runs": 21,
    "kaggle_total_runs": 9,

    "duplicate_run_ids": 0,

    "cross_platform_checkpoint_resume": False,

    "runtime_difference_documented": True,

    "test_data_locked": True
}

allocation_path105 = (
    QUEUE105 / "exclusive_platform_allocation.json"
)

if allocation_path105.exists():

    existing = json.loads(
        allocation_path105.read_text()
    )

    assert existing == allocation105

else:

    runner105.atomic_json(
        allocation_path105,
        allocation105
    )

print("\nEXCLUSIVE PLATFORM ALLOCATION")

print("Colab assigned runs: 21")
print("Kaggle assigned runs: 9")
print("Duplicate run IDs: 0")
print("ConvNeXt checkpoints in Colab: 0")
print("Allocation SHA256:", sha103(allocation_path105))
print("Exclusive allocation: PASS")

# ------------------------------------------------------------
# 4. Revised Stage 03 queue - SIX RUNS ONLY
# ------------------------------------------------------------

queue105 = registry103[
    (registry103.stage == 3)
    & (
        registry103.backbone.isin(
            colab_backbones105
        )
    )
].copy()

assert len(queue105) == 6
assert (queue105.regime == "T1").all()
assert queue105.run_id.is_unique

assert not (
    queue105.backbone == "convnext_tiny"
).any()

print("\nREVISED COLAB BASELINE TRAINING QUEUE")

print(
    queue105[
        ["run_id", "backbone", "seed"]
    ].to_string(index=False)
)

print("\nConvNeXt excluded: PASS")

# ------------------------------------------------------------
# 5. Inspect verified training progress
# ------------------------------------------------------------

def inspect_run105(config):

    folder = RUNS105 / config["run_id"]

    if not (folder / "latest.json").exists():

        assert not list(folder.glob("*.pth")), (
            "Uncommitted checkpoints found",
            folder
        )

        return None

    plan, ckpt = runner105.checkpoint_state(
        folder,
        retention103,
        config
    )

    history = ckpt["history"]

    completed = plan["completed_epochs"]

    assert len(history) == completed

    assert 1 <= completed <= config["epochs"]

    # Replay frozen early-stopping logic.

    state = trainer103.initial_selection()

    stopped = False

    for i, record in enumerate(history):

        assert int(record["epoch"]) == i + 1

        assert not stopped, (
            "Training continued beyond early stopping"
        )

        state, actions = runner105.update_adapter(
            trainer103,
            state,
            i,
            record["clean_nll"],
            record["challenge_nll"],
            api105["input_mode"]
        )

        stopped = bool(
            actions[api105["stop_key"]]
        )

    finished = (
        stopped
        or completed == config["epochs"]
    )

    best_challenge = min(
        history,
        key=lambda x: (
            float(x["challenge_nll"]),
            int(x["epoch"])
        )
    )

    best_clean = min(
        history,
        key=lambda x: (
            float(x["clean_nll"]),
            int(x["epoch"])
        )
    )

    protected = plan["protected"]

    challenge_name = (
        "best_challenge_epoch_"
        f"{int(best_challenge['epoch'])-1:04d}.pth"
    )

    clean_name = (
        "best_clean_epoch_"
        f"{int(best_clean['epoch'])-1:04d}.pth"
    )

    assert challenge_name in protected
    assert clean_name in protected

    summary = {
        "run_id": config["run_id"],

        "platform": "Google Colab",

        "backbone": config["backbone"],

        "seed": int(config["seed"]),

        "completed_epochs": completed,

        "training_finished": finished,

        "stopping_reason": (
            "dual_metric_early_stopping"
            if stopped else
            "maximum_epochs"
            if finished else
            "training_pending"
        ),

        "best_challenge_epoch": int(
            best_challenge["epoch"]
        ),

        "best_clean_epoch": int(
            best_clean["epoch"]
        ),

        "best_challenge_nll": float(
            best_challenge["challenge_nll"]
        ),

        "best_clean_nll": float(
            best_clean["clean_nll"]
        ),

        "challenge_macro_f1": float(
            best_challenge["challenge_macro_f1"]
        ),

        "clean_macro_f1_at_best_challenge": float(
            best_challenge["clean_macro_f1"]
        ),

        "challenge_class_recall": (
            best_challenge["challenge_class_recall"]
        ),

        "total_training_seconds": sum(
            float(x["seconds"])
            for x in history
        ),

        "mean_epoch_training_seconds": (
            sum(
                float(x["seconds"])
                for x in history
            ) / completed
        ),

        "amp_skipped_updates": sum(
            int(x["amp_skipped_updates"])
            for x in history
        ),

        "protected_checkpoints": protected,

        "final_artifact_review_pending": True,

        "test_data_accessed": False
    }

    del ckpt

    return summary

# ------------------------------------------------------------
# 6. Storage safety guard
# ------------------------------------------------------------

parameters105 = {
    "mobilenet_v3_small": 1520931,
    "efficientnet_b0": 4011391,
    "convnext_tiny": 27822435
}

def storage_guard105(config, completed):

    remaining = config["epochs"] - completed

    estimated_bytes = (
        parameters105[config["backbone"]]
        * 4 * 5.5 * remaining
    )

    required = estimated_bytes + 5 * 1024**3

    free = shutil.disk_usage(ROOT).free

    print(
        "Drive free GiB:",
        round(free / 1024**3, 2)
    )

    print(
        "Required safety allowance GiB:",
        round(required / 1024**3, 2)
    )

    assert free > required, (
        "Insufficient storage. "
        "Stop and review safe retention."
    )

# ------------------------------------------------------------
# 7. AUTOMATED COLAB TRAINING QUEUE
# ------------------------------------------------------------

for row in queue105.itertuples(index=False):

    cfg_path = PROTO104 / row.config_path

    assert sha103(cfg_path) == row.config_sha256

    cfg = json.loads(cfg_path.read_text())

    assert cfg["regime"] == "T1"

    assert cfg["backbone"] in colab_backbones105

    assert cfg["run_id"] in allocation105[
        "colab_run_ids"
    ]

    assert cfg["run_id"] not in allocation105[
        "kaggle_run_ids"
    ]

    assert cfg["resolution"] == 384
    assert cfg["batch_size"] == 16
    assert cfg["epochs"] == 25

    print("\n" + "=" * 70)
    print("COLAB BASELINE QUEUE:", cfg["run_id"])
    print("=" * 70)

    before = inspect_run105(cfg)

    summary_path = (
        QUEUE105 / f"{cfg['run_id']}.json"
    )

    # Automatically skip already finished runs.

    if before is not None:

        if before["training_finished"]:

            runner105.atomic_json(
                summary_path,
                before
            )

            print(
                "Training already finished: VERIFIED"
            )

            continue

    completed_before = (
        before["completed_epochs"]
        if before is not None else 0
    )

    storage_guard105(
        cfg,
        completed_before
    )

    print(
        "Verified previous epochs:",
        completed_before
    )

    print(
        "Next epoch:",
        completed_before + 1
    )

    # Frozen training dataset.

    dataset105 = paired103.FallbackPairedDataset(
        train103,
        train_bg103,
        DATA103,
        MASK103,
        POLICY103,
        BG103,
        regime="T1",
        size=384,
        seed=int(cfg["seed"]),
        verify_files=True
    )

    assert len(dataset105) == 1823

    # Resume from latest verified checkpoint.
    # Continue until frozen stopping criteria.

    result105 = runner105.run_definitive(
        root=ROOT,

        config=cfg,

        config_sha=row.config_sha256,

        registry=registry103,

        trainer=trainer103,

        retention=retention103,

        objective=paired103.paired_objective,

        dataset=dataset105,

        clean_dataset=clean104,

        challenge_dataset=challenge104,

        selection=selection104,

        schedule=schedule104,

        build_model=build103,

        weights=weights103,

        selection_api=api105,

        max_new_epochs=25
    )

    after = inspect_run105(cfg)

    assert after is not None

    assert after["training_finished"]

    assert after["completed_epochs"] == (
        result105["completed_epochs"]
    )

    runner105.atomic_json(
        summary_path,
        after
    )

    print("\nCOLAB BASELINE TRAINING FINISHED")

    print(
        "Run:",
        after["run_id"]
    )

    print(
        "Epochs:",
        after["completed_epochs"]
    )

    print(
        "Stopping reason:",
        after["stopping_reason"]
    )

    print(
        "Best challenge NLL:",
        after["best_challenge_nll"]
    )

    print(
        "Challenge Macro-F1:",
        after["challenge_macro_f1"]
    )

    print(
        "Challenge recall H/F/M:",
        after["challenge_class_recall"]
    )

    print("Permanent summary: PASS")

    del dataset105

    gc.collect()
    torch.cuda.empty_cache()

# ------------------------------------------------------------
# 8. Verify all SIX Colab Stage 03 training records
# ------------------------------------------------------------

summaries105 = []

for row in queue105.itertuples(index=False):

    cfg = json.loads(
        (PROTO104 / row.config_path).read_text()
    )

    summary = inspect_run105(cfg)

    assert summary is not None

    assert summary["training_finished"]

    summaries105.append(summary)

results105 = pd.DataFrame(summaries105)

assert len(results105) == 6

assert not (
    results105.backbone == "convnext_tiny"
).any()

summary_file105 = (
    QUEUE105 / "colab_baseline_training_summary.csv"
)

runner105.atomic_csv(
    summary_file105,
    results105
)

# ------------------------------------------------------------
# 9. Permanent queue evidence backup
# ------------------------------------------------------------

backup105 = ROOT / (
    "BI-EDE_Cell105R_Colab_Baseline_"
    + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    + ".zip"
)

evidence105 = [
    allocation_path105,
    summary_file105
]

for run_id in results105.run_id:

    evidence105.append(
        QUEUE105 / f"{run_id}.json"
    )

with zipfile.ZipFile(
    backup105,
    "x",
    zipfile.ZIP_DEFLATED
) as z:

    for path in evidence105:

        assert path.is_file()

        z.write(path, path.name)

with zipfile.ZipFile(backup105) as z:

    assert z.testzip() is None

    for path in evidence105:

        assert hashlib.sha256(
            z.read(path.name)
        ).hexdigest() == sha103(path)

# ------------------------------------------------------------
# 10. Final Colab baseline report
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("COLAB STAGE 03 BASELINE TRAINING SUMMARY")
print("=" * 70)

print(
    results105[
        [
            "backbone",
            "seed",
            "completed_epochs",
            "best_challenge_nll",
            "challenge_macro_f1",
            "stopping_reason"
        ]
    ].to_string(index=False)
)

print(
    "\nTotal Colab baseline epochs:",
    results105.completed_epochs.sum()
)

print(
    "Total Colab baseline training compute hours:",
    round(
        results105.total_training_seconds.sum()
        / 3600,
        4
    )
)

print("\nSummary:", summary_file105)
print("Permanent evidence backup:", backup105)
print("Backup SHA256:", sha103(backup105))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 105R COMPLETE")
print("COLAB BASELINE TRAINING FINISHED: 6/6")
print("KAGGLE CONVNEXT ALLOCATION: 9 RUNS")
print("KAGGLE STAGE 03 ALLOCATION: 3 RUNS")
print("DUPLICATE EXPERIMENTS: 0 IN ALLOCATION")
print("FINAL BASELINE ARTIFACT REVIEW: PENDING")
print("FUSION PREDICTIONS: PENDING")
print("LIVE CHECKPOINT PRUNING: DISABLED")
print("TEST DATA: LOCKED")
