# ============================================================
# BI-EDE | Cell 104
# Permanent Definitive Runner & First Controlled Epoch
# Stage 03 | Definitive T1 Baseline
# ============================================================

import json
import hashlib
import inspect
import importlib.util
import sys
import tempfile
import zipfile
import shutil
import gc
import os
import copy
import math

import torch
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from torch.utils.data import DataLoader

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

PROTO104 = ROOT / "definitive_protocol_v1"
RUNNER104 = ROOT / "definitive_runner_v1"

RUN_ID104 = "T1__mobilenet_v3_small__seed42"

# First controlled definitive epoch.
MAX_NEW_EPOCHS104 = 1

assert torch.cuda.is_available()

# ------------------------------------------------------------
# 1. Verify preceding cells and current runtime
# ------------------------------------------------------------

assert sha103(
    PROTO104 / "frozen_training_protocol.json"
) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

backup103_path = ROOT / (
    "BI-EDE_Cell103_Preflight_"
    "20261130T201630_728959Z.zip"
)

assert sha103(backup103_path) == (
    "44c117f1199d551bbb2ea7c3988d36f62"
    "e5591086a5bf630410735758bb38d74"
)

for name, item in protocol103["input_artifacts"].items():

    assert sha103(Path(item["path"])) == item["sha256"], name

print("Frozen protocol and input integrity: PASS")
print("Cell 103 evidence: PASS")

# Check actual trainer APIs before using them.

for fn in [
    trainer103.initial_selection,
    trainer103.update_selection,
    trainer103.save_checkpoint,
    trainer103.resume_checkpoint
]:

    print(fn.__name__, inspect.signature(fn))

# ------------------------------------------------------------
# 2. Restore and verify fixed selection caches
# ------------------------------------------------------------

CACHE104 = Path(
    "/content/BI-EDE/validation_cache/"
    "20261130T160718_243619Z"
)

cache_manifest104 = json.loads(
    inputs103["cache_manifest"].read_text()
)

def cache_record104(name):

    records = cache_manifest104["datasets"]

    if isinstance(records, dict):

        return records[name]

    rows = [
        r for r in records
        if r["name"] == name
    ]

    assert len(rows) == 1

    return rows[0]

for name in [
    "selection_clean",
    "selection_challenge"
]:

    folder = CACHE104 / name

    assert folder.is_dir(), folder

    record = cache_record104(name)

    assert sha103(
        folder / "images.npy"
    ) == record["images_sha256"]

    metadata_candidates = list(
        folder.glob("*.json")
    )

    metadata_matches = [
        p for p in metadata_candidates
        if sha103(p) == record["metadata_sha256"]
    ]

    assert len(metadata_matches) == 1, name

    print(name, "| Exact cache integrity: PASS")

cache_module104 = load_module103(
    "definitive_cache104",
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
    / "fixed_evaluation_cache.py"
)

clean104 = cache_module104.FixedEvaluationCache(
    CACHE104 / "selection_clean"
)

challenge104 = cache_module104.FixedEvaluationCache(
    CACHE104 / "selection_challenge"
)

assert len(clean104) == 445
assert len(challenge104) == 1179

print("Clean selection cache: 445")
print("Challenge selection cache: 1179")

# ------------------------------------------------------------
# 3. Permanent runner source
# ------------------------------------------------------------

runner_source104 = r'''
import json
import os
import math
import copy
import gc
import traceback
import torch
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from torch.utils.data import DataLoader

def utc_now():

    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, obj):

    path = Path(path)

    tmp = path.with_name(path.name + ".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2, default=str)
    )

    os.replace(tmp, path)

def atomic_csv(path, frame):

    path = Path(path)

    tmp = path.with_name(path.name + ".tmp")

    frame.to_csv(tmp, index=False)

    os.replace(tmp, path)

def update_adapter(
    trainer, state, epoch,
    clean_nll, challenge_nll,
    input_mode
):

    if input_mode == "float":

        clean = float(clean_nll)
        challenge = float(challenge_nll)

    else:

        clean = {"nll": float(clean_nll)}
        challenge = {"nll": float(challenge_nll)}

    result = trainer.update_selection(
        state,
        epoch,
        clean,
        challenge,
        min_delta=1e-4,
        patience=7
    )

    if isinstance(result, tuple):

        assert len(result) == 2

        state, actions = result

    elif isinstance(result, dict):

        actions = result

    else:

        raise RuntimeError(
            "Unrecognized trainer selection API"
        )

    assert isinstance(state, dict)
    assert isinstance(actions, dict)

    return state, actions

def probe_selection(trainer):

    errors = []

    for mode in ["float", "metrics"]:

        try:

            state = trainer.initial_selection()

            snapshots = []

            # Initial improvement followed by
            # seven unchanged validation epochs.

            for epoch in range(8):

                state, actions = update_adapter(
                    trainer,
                    state,
                    epoch,
                    0.5,
                    0.6,
                    mode
                )

                snapshots.append(
                    copy.deepcopy(actions)
                )

            keys = [
                key for key in snapshots[-1]
                if "stop" in key.lower()
                and isinstance(
                    snapshots[-1][key], bool
                )
                and snapshots[-1][key]
                and not snapshots[0].get(key, False)
            ]

            assert len(keys) == 1, snapshots

            stop_key = keys[0]

            assert not any(
                x.get(stop_key, False)
                for x in snapshots[:7]
            )

            return {
                "input_mode": mode,
                "stop_key": stop_key,
                "dual_metric_patience_test": "PASS"
            }

        except Exception as exc:

            errors.append(repr(exc))

    raise RuntimeError(
        "Selection API verification failed: "
        + str(errors)
    )

def checkpoint_state(
    folder, retention, config
):

    plan = retention.retention_plan(
        folder,
        expected_config=config
    )

    latest_name = next(
        name for name in plan["protected"]
        if name.startswith("resume_epoch_")
    )

    # Trusted internal checkpoint, already
    # verified against its SHA256 reference.

    ckpt = torch.load(
        folder / latest_name,
        map_location="cpu",
        weights_only=False
    )

    assert ckpt["config"] == config

    return plan, ckpt

def validate_predictions(
    clean_pred,
    challenge_pred,
    selection,
    schedule
):

    required = {
        "file_id", "label",
        "p_0", "p_1", "p_2", "nll"
    }

    assert required.issubset(clean_pred.columns)
    assert required.issubset(challenge_pred.columns)

    labels = dict(zip(
        selection.file_id,
        selection.class_id.astype(int)
    ))

    assert len(clean_pred) == 445
    assert clean_pred.file_id.is_unique

    assert set(clean_pred.file_id) == set(labels)

    assert len(challenge_pred) == 1179

    assert challenge_pred.variant_id.is_unique

    expected = set(zip(
        schedule.file_id,
        schedule.variant_id
    ))

    actual = set(zip(
        challenge_pred.file_id,
        challenge_pred.variant_id
    ))

    assert actual == expected

    for pred in [clean_pred, challenge_pred]:

        assert (
            pred.file_id.map(labels).astype(int)
            == pred.label.astype(int)
        ).all()

        probs = pred[
            ["p_0", "p_1", "p_2"]
        ].to_numpy()

        assert torch.isfinite(
            torch.from_numpy(probs)
        ).all().item()

        assert abs(
            probs.sum(axis=1) - 1.0
        ).max() < 1e-5

def run_definitive(
    *,
    root,
    config,
    config_sha,
    registry,
    trainer,
    retention,
    objective,
    dataset,
    clean_dataset,
    challenge_dataset,
    selection,
    schedule,
    build_model,
    weights,
    selection_api,
    max_new_epochs=1
):

    root = Path(root)

    assert config["definitive_experiment"] is True
    assert config["stage"] == 3
    assert config["regime"] == "T1"

    assert len(dataset) == 1823
    assert len(clean_dataset) == 445
    assert len(challenge_dataset) == 1179

    assert config["resolution"] == 384
    assert config["batch_size"] == 16

    runs_root = root / "definitive_runs"
    runs_root.mkdir(exist_ok=True)

    run_id = config["run_id"]

    run_dir = runs_root / run_id
    run_dir.mkdir(exist_ok=True)

    # Separate mutable registry.
    # Never overwrite the frozen original.

    live_path = runs_root / "run_registry_live.csv"

    if live_path.exists():

        live = pd.read_csv(live_path)

    else:

        live = registry.copy()

    assert len(live) == 30

    assert set(live.run_id) == set(registry.run_id)

    row_index = live.index[
        live.run_id == run_id
    ].tolist()

    assert len(row_index) == 1

    idx = row_index[0]

    assert live.loc[idx, "config_sha256"] == config_sha

    assert live.loc[idx, "status"] != "COMPLETE"

    # Single-writer guard.
    # A stale lock requires manual review.

    lock = runs_root / ".active_writer"

    try:

        with open(lock, "x") as f:

            json.dump({
                "run_id": run_id,
                "started_utc": utc_now()
            }, f)

    except FileExistsError:

        raise RuntimeError(
            "An active or stale writer lock exists."
        )

    completed = 0

    def set_status(status, reason):

        live.loc[idx, "status"] = status
        live.loc[idx, "completed_epochs"] = completed

        atomic_csv(live_path, live)

        atomic_json(
            run_dir / "run_status.json",
            {
                "run_id": run_id,
                "status": status,
                "reason": reason,
                "completed_epochs": completed,
                "config_sha256": config_sha,
                "updated_utc": utc_now(),
                "test_data_accessed": False
            }
        )

    try:

        config_path = run_dir / "run_config.json"

        if config_path.exists():

            assert json.loads(
                config_path.read_text()
            ) == config

        else:

            atomic_json(config_path, config)

        set_status("RUNNING", "training")

        device = torch.device("cuda:0")

        model, optimizer, scheduler, scaler = (
            build_model(config)
        )

        latest_path = run_dir / "latest.json"

        if latest_path.exists():

            plan, ckpt = checkpoint_state(
                run_dir,
                retention,
                config
            )

            completed = plan["completed_epochs"]

            state = copy.deepcopy(
                ckpt["selection_state"]
            )

            history = copy.deepcopy(
                ckpt["history"]
            )

            best_refs = copy.deepcopy(
                ckpt["best_refs"]
            )

            del ckpt

            trainer.resume_checkpoint(
                run_dir,
                model,
                optimizer,
                scheduler,
                scaler,
                config
            )

            print(
                "Resuming after",
                completed,
                "verified epochs"
            )

            assert completed < config["epochs"]

        else:

            assert not list(run_dir.glob("*.pth")), (
                "Uncommitted checkpoints found"
            )

            state = trainer.initial_selection()

            history = []
            best_refs = {}

            print("Starting fresh definitive run")

        clean_loader = DataLoader(
            clean_dataset,
            batch_size=16,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        challenge_loader = DataLoader(
            challenge_dataset,
            batch_size=16,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        start_epoch = completed

        end_epoch = min(
            config["epochs"],
            start_epoch + max_new_epochs
        )

        stopped = False

        for epoch in range(start_epoch, end_epoch):

            loader = trainer.make_loader(
                dataset,
                seed=int(config["seed"]),
                epoch=epoch,
                batch_size=16,
                workers=2,
                shuffle=True,
                pin_memory=True
            )

            print(
                "\n", run_id,
                "| Epoch",
                epoch + 1,
                "/", config["epochs"]
            )

            current_lrs = [
                group["lr"]
                for group in optimizer.param_groups
            ]

            train_metrics = trainer.train_epoch(
                model,
                loader,
                optimizer,
                scaler,
                objective,
                weights,
                config["regime"],
                float(config["lambda_js"]),
                device
            )

            assert train_metrics["images_seen"] == 1823
            assert train_metrics["randomized_images"] == 0

            assert abs(
                train_metrics["consistency_loss"]
            ) < 1e-8

            assert math.isfinite(
                train_metrics["mean_batch_loss"]
            )

            updates = int(
                train_metrics["optimizer_updates"]
            )

            skipped = int(
                train_metrics["amp_skipped_updates"]
            )

            assert updates > 0
            assert updates + skipped == len(loader)

            clean_metrics, clean_pred = (
                trainer.evaluate(
                    model,
                    clean_loader,
                    device,
                    challenge=False
                )
            )

            challenge_metrics, challenge_pred = (
                trainer.evaluate(
                    model,
                    challenge_loader,
                    device,
                    challenge=True
                )
            )

            validate_predictions(
                clean_pred,
                challenge_pred,
                selection,
                schedule
            )

            clean_nll = float(clean_metrics["nll"])

            challenge_nll = float(
                challenge_metrics["nll"]
            )

            assert math.isfinite(clean_nll)
            assert math.isfinite(challenge_nll)

            state, actions = update_adapter(
                trainer,
                state,
                epoch,
                clean_nll,
                challenge_nll,
                selection_api["input_mode"]
            )

            stopped = bool(
                actions[selection_api["stop_key"]]
            )

            scheduler.step()

            record = {
                "epoch": epoch + 1,
                "epoch_zero_indexed": epoch,
                **train_metrics,
                "clean_nll": clean_nll,
                "challenge_nll": challenge_nll,
                "clean_macro_f1": float(
                    clean_metrics["macro_f1"]
                ),
                "challenge_macro_f1": float(
                    challenge_metrics["macro_f1"]
                ),
                "clean_accuracy": float(
                    clean_metrics["accuracy"]
                ),
                "challenge_accuracy": float(
                    challenge_metrics["accuracy"]
                ),
                "clean_class_recall": (
                    clean_metrics["class_recall"]
                ),
                "challenge_class_recall": (
                    challenge_metrics["class_recall"]
                ),
                "learning_rates": current_lrs
            }

            history.append(record)

            pred_dir = run_dir / "selection_predictions"

            pred_dir.mkdir(exist_ok=True)

            atomic_csv(
                pred_dir / (
                    f"epoch_{epoch:04d}_clean.csv"
                ),
                clean_pred
            )

            atomic_csv(
                pred_dir / (
                    f"epoch_{epoch:04d}_challenge.csv"
                ),
                challenge_pred
            )

            trainer.save_checkpoint(
                run_dir,
                model,
                optimizer,
                scheduler,
                scaler,
                config,
                epoch,
                state,
                actions,
                history,
                best_refs
            )

            # Read back and verify durable checkpoint.

            plan, saved = checkpoint_state(
                run_dir,
                retention,
                config
            )

            assert plan["completed_epochs"] == epoch + 1

            best_refs = copy.deepcopy(
                saved["best_refs"]
            )

            completed = plan["completed_epochs"]

            del saved

            # Retention is read-only in this version.

            atomic_json(
                run_dir / "retention_plan_latest.json",
                plan
            )

            set_status(
                "RUNNING",
                "epoch checkpoint verified"
            )

            print(
                "Train loss:",
                round(record["mean_batch_loss"], 6)
            )

            print("Clean NLL:", round(clean_nll, 6))

            print(
                "Challenge NLL:",
                round(challenge_nll, 6)
            )

            print(
                "Clean Macro-F1:",
                round(record["clean_macro_f1"], 6)
            )

            print(
                "Challenge Macro-F1:",
                round(record["challenge_macro_f1"], 6)
            )

            print(
                "Challenge recall H/F/M:",
                record["challenge_class_recall"]
            )

            print("Optimizer updates:", updates)
            print("AMP skipped:", skipped)

            print(
                "GPU GiB:",
                record["peak_gpu_gib"]
            )

            print(
                "Training seconds:",
                record["seconds"]
            )

            print(
                "Potential reclaimable MiB:",
                round(
                    plan["reclaimable_bytes"]
                    / 1024**2, 2
                )
            )

            print("Permanent epoch checkpoint: PASS")

            if stopped:

                break

        training_finished = (
            stopped or completed == config["epochs"]
        )

        # COMPLETE is reserved for verified final
        # predictions and fresh-session recovery.

        reason = (
            "Training finished; final artifact verification pending"
            if training_finished
            else "Controlled epoch boundary"
        )

        set_status("PAUSED", reason)

        print("\nRun ID:", run_id)

        print(
            "Verified epochs:",
            completed,
            "/", config["epochs"]
        )

        print("Training finished:", training_finished)
        print("Live pruning: DISABLED")
        print("Registry status: PAUSED")

        return {
            "run_id": run_id,
            "completed_epochs": completed,
            "training_finished": training_finished,
            "status": "PAUSED",
            "last_epoch": history[-1]
        }

    except BaseException as exc:

        atomic_json(
            run_dir / "last_interruption.json",
            {
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "utc": utc_now()
            }
        )

        set_status(
            "PAUSED" if isinstance(
                exc, KeyboardInterrupt
            ) else "FAILED",
            repr(exc)
        )

        raise

    finally:

        if lock.exists():

            lock.unlink()

        gc.collect()

        torch.cuda.empty_cache()
'''

# ------------------------------------------------------------
# 4. Verify trainer selection API
# ------------------------------------------------------------

assert not RUNNER104.exists(), (
    "Permanent runner already exists. Do not overwrite."
)

with tempfile.TemporaryDirectory(
    prefix="BI_EDE_runner104_",
    dir="/content"
) as temp:

    test_module104 = (
        Path(temp) / "definitive_runner.py"
    )

    test_module104.write_text(
        runner_source104,
        encoding="utf-8"
    )

    compile(
        runner_source104,
        str(test_module104),
        "exec"
    )

    runner_test104 = load_module103(
        "runner_test104",
        test_module104
    )

    api104 = runner_test104.probe_selection(
        trainer103
    )

    print("\nSelection API:", api104)

    # --------------------------------------------------------
    # 5. Actual save API compatibility in temporary sandbox
    # --------------------------------------------------------

    test_cfg104 = config103(
        "T1",
        "mobilenet_v3_small",
        42
    )

    test_dir104 = Path(temp) / "save_test"
    test_dir104.mkdir()

    m104, o104, sch104, sc104 = build103(
        test_cfg104
    )

    state104 = trainer103.initial_selection()

    state104, actions104 = (
        runner_test104.update_adapter(
            trainer103,
            state104,
            0,
            0.5,
            0.6,
            api104["input_mode"]
        )
    )

    trainer103.save_checkpoint(
        test_dir104,
        m104,
        o104,
        sch104,
        sc104,
        test_cfg104,
        0,
        state104,
        actions104,
        [{"epoch": 1, "technical_smoke": True}],
        {}
    )

    test_plan104, test_ckpt104 = (
        runner_test104.checkpoint_state(
            test_dir104,
            retention103,
            test_cfg104
        )
    )

    assert test_plan104["completed_epochs"] == 1

    assert len(test_plan104["protected"]) == 3

    assert "selection_state" in test_ckpt104

    print("Actual checkpoint save API: PASS")
    print("Actual checkpoint readback: PASS")

    del test_ckpt104
    del m104, o104, sch104, sc104

    gc.collect()
    torch.cuda.empty_cache()

# ------------------------------------------------------------
# 6. Save permanent runner and evidence
# ------------------------------------------------------------

RUNNER104.mkdir()

runner_file104 = (
    RUNNER104 / "definitive_runner.py"
)

runner_file104.write_text(
    runner_source104,
    encoding="utf-8"
)

(RUNNER104 / "selection_api.json").write_text(
    json.dumps(api104, indent=2)
)

runner_integrity104 = {
    p.name: sha103(p)
    for p in RUNNER104.iterdir()
    if p.is_file()
}

(RUNNER104 / "integrity.json").write_text(
    json.dumps(runner_integrity104, indent=2)
)

backup104 = ROOT / (
    "BI-EDE_Cell104_Runner_"
    + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    + ".zip"
)

with zipfile.ZipFile(
    backup104, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(RUNNER104.iterdir()):

        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup104) as z:

    assert z.testzip() is None

    for name in z.namelist():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == sha103(
            RUNNER104 / name
        )

print("\nPermanent runner: VERIFIED")
print("Runner backup:", backup104)
print("Backup SHA256:", sha103(backup104))

runner104 = load_module103(
    "permanent_runner104",
    runner_file104
)

# ------------------------------------------------------------
# 7. Build first definitive dataset
# ------------------------------------------------------------

cfg104 = config103(
    "T1",
    "mobilenet_v3_small",
    42
)

assert cfg104["run_id"] == RUN_ID104

row104 = registry103[
    registry103.run_id == RUN_ID104
].iloc[0]

dataset104 = paired103.FallbackPairedDataset(
    train103,
    train_bg103,
    DATA103,
    MASK103,
    POLICY103,
    BG103,
    regime="T1",
    size=384,
    seed=42,
    verify_files=True
)

selection104 = manifest103[
    manifest103.proposed_split == "selection"
].copy()

all_schedule104 = pd.read_csv(
    inputs103["revised_challenge_schedule"]
)

schedule104 = all_schedule104[
    all_schedule104.file_id.isin(
        selection104.file_id
    )
].copy()

assert len(dataset104) == 1823
assert len(selection104) == 445
assert len(schedule104) == 1179
assert schedule104.file_id.nunique() == 393

assert shutil.disk_usage(
    ROOT
).free > 5 * 1024**3

# ------------------------------------------------------------
# 8. FIRST DEFINITIVE TRAINING EPOCH
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DEFINITIVE TRAINING START")
print(RUN_ID104)
print("=" * 65)

result104 = runner104.run_definitive(
    root=ROOT,
    config=cfg104,
    config_sha=row104.config_sha256,
    registry=registry103,
    trainer=trainer103,
    retention=retention103,
    objective=paired103.paired_objective,
    dataset=dataset104,
    clean_dataset=clean104,
    challenge_dataset=challenge104,
    selection=selection104,
    schedule=schedule104,
    build_model=build103,
    weights=weights103,
    selection_api=api104,
    max_new_epochs=MAX_NEW_EPOCHS104
)

assert result104["completed_epochs"] == 1

print("\nSTATUS: CELL 104 COMPLETE")
print("PERMANENT RUNNER: VERIFIED")
print("FIRST DEFINITIVE RUN: STARTED")
print("FIRST DEFINITIVE EPOCH: 1/25 VERIFIED")
print("DEFINITIVE RUNS COMPLETE: 0/30")
print("LIVE CHECKPOINT PRUNING: DISABLED")
print("FUSION USED FOR TUNING: 0")
print("TEST DATA: LOCKED")
