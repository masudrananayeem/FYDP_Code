# ============================================================
# BI-EDE | Cell 105
# Automated Stage 03 Baseline Training Queue
# Resume-safe | Frozen protocol | No test access
# ============================================================

import json
import shutil
import zipfile
import hashlib
import torch
import pandas as pd

from pathlib import Path

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

QUEUE105 = ROOT / "definitive_queue_v1"
RUNS105 = ROOT / "definitive_runs"

QUEUE105.mkdir(exist_ok=True)

assert torch.cuda.is_available()

# ------------------------------------------------------------
# 1. Verify frozen protocol and permanent runner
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
    "Active or stale writer lock. Review before continuing."
)

runner105 = load_module103(
    "permanent_runner105",
    RUNNER104 / "definitive_runner.py"
)

api105 = json.loads(
    (RUNNER104 / "selection_api.json").read_text()
)

print("Frozen protocol: PASS")
print("Permanent runner integrity: PASS")
print("Single-writer check: PASS")

# ------------------------------------------------------------
# 2. Stage 03 queue only
# ------------------------------------------------------------

queue105 = registry103[
    registry103.stage == 3
].copy()

assert len(queue105) == 9
assert (queue105.regime == "T1").all()
assert queue105.run_id.is_unique

print("\nBASELINE TRAINING QUEUE")

print(queue105[
    ["run_id", "backbone", "seed"]
].to_string(index=False))

# ------------------------------------------------------------
# 3. Inspect verified training progress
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
    # Prevent a stopped run from being restarted.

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
        stopped or completed == config["epochs"]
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
            float(x["seconds"]) for x in history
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

    return summary

# ------------------------------------------------------------
# 4. Storage guard
# ------------------------------------------------------------

parameters105 = {
    "mobilenet_v3_small": 1520931,
    "efficientnet_b0": 4011391,
    "convnext_tiny": 27822435
}

def storage_guard105(config, completed):

    remaining = config["epochs"] - completed

    # Conservative allowance for:
    # 1 full resume + up to 2 best weights
    # at each remaining epoch, plus 5 GiB reserve.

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
# 5. Automated training queue
# ------------------------------------------------------------

for row in queue105.itertuples(index=False):

    cfg_path = PROTO104 / row.config_path

    assert sha103(cfg_path) == row.config_sha256

    cfg = json.loads(cfg_path.read_text())

    assert cfg["regime"] == "T1"
    assert cfg["resolution"] == 384
    assert cfg["batch_size"] == 16
    assert cfg["epochs"] == 25

    print("\n" + "=" * 70)
    print("BASELINE QUEUE:", cfg["run_id"])
    print("=" * 70)

    before = inspect_run105(cfg)

    summary_path = (
        QUEUE105 / f"{cfg['run_id']}.json"
    )

    # Automatically skip finished training
    # only after verifying its checkpoint.

    if before is not None:

        if before["training_finished"]:

            runner105.atomic_json(
                summary_path, before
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
        cfg, completed_before
    )

    print(
        "Verified previous epochs:",
        completed_before
    )

    # Reuse unchanged frozen training pipeline.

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

    # Continue until the frozen maximum
    # or valid dual-metric early stopping.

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
        summary_path, after
    )

    print("\nBASELINE TRAINING FINISHED")

    print("Run:", after["run_id"])

    print("Epochs:", after["completed_epochs"])

    print("Stopping reason:",
          after["stopping_reason"])

    print("Best challenge NLL:",
          after["best_challenge_nll"])

    print("Challenge Macro-F1:",
          after["challenge_macro_f1"])

    print("Challenge recall H/F/M:",
          after["challenge_class_recall"])

    print("Permanent summary: PASS")

    del dataset105

    gc.collect()
    torch.cuda.empty_cache()

# ------------------------------------------------------------
# 6. Verify all Stage 03 training records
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

assert len(results105) == 9

runner105.atomic_csv(
    QUEUE105 / "baseline_training_summary.csv",
    results105
)

print("\n" + "=" * 70)
print("STAGE 03 BASELINE TRAINING SUMMARY")
print("=" * 70)

print(results105[
    [
        "backbone",
        "seed",
        "completed_epochs",
        "best_challenge_nll",
        "challenge_macro_f1",
        "stopping_reason"
    ]
].to_string(index=False))

print("\nTotal definitive baseline epochs:",
      results105.completed_epochs.sum())

print(
    "Total baseline training compute hours:",
    round(
        results105.total_training_seconds.sum()
        / 3600, 4
    )
)

print("\nSTATUS: CELL 105 COMPLETE")
print("BASELINE TRAINING FINISHED: 9/9")
print("FINAL BASELINE ARTIFACT REVIEW: PENDING")
print("FUSION PREDICTIONS: PENDING")
print("FORMALLY COMPLETED DEFINITIVE RUNS: 0/30")
print("STAGE 04 TRAINING: 0/21")
print("LIVE CHECKPOINT PRUNING: DISABLED")
print("TEST DATA: LOCKED")
