# ============================================================
# BI-EDE | Cell 172C
# Formal scientific audit - CPU component
# 30 runs | 340 epochs | No retraining | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import re
import io
import gc
import json
import math
import hashlib
import shutil
import zipfile
import tempfile
import importlib.util

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score, accuracy_score

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

MASTER = (
    ROOT / "master_checkpoint_consolidation_v1"
    / "master_inventory_corrected_v1.json"
)

OUT = ROOT / "formal_training_audit_v1"

OUT.mkdir(parents=True, exist_ok=True)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

MASTER_SHA = (
    "54860cac2320117cd92534a093e938cf"
    "1447f6bbd97f6c290ea6ec7d86b8f639"
)

RUNNER_SHA = (
    "34192fec877d7ab82a3b930ae8157df8"
    "d3f72faebe36c0eee7b16283e329ee97"
)

STAGE04_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

# ------------------------------------------------------------
# 1. Integrity and module utilities
# ------------------------------------------------------------

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

def save_json(path, obj):

    partial = path.with_suffix(".partial")

    partial.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
            allow_nan=False
        )
    )

    os.replace(partial, path)

    json.loads(path.read_text())

def close(a, b, tolerance=1e-6):

    assert math.isfinite(float(a))
    assert math.isfinite(float(b))

    assert abs(float(a) - float(b)) <= tolerance, (
        f"Numerical mismatch: {a} vs {b}"
    )

# ------------------------------------------------------------
# 2. Verify master inventory and frozen protocol
# ------------------------------------------------------------

assert sha(MASTER) == MASTER_SHA

master = json.loads(MASTER.read_text())

assert master["master_inventory_complete"]
assert master["verified_inventory_runs"] == 30
assert master["verified_completed_epochs"] == 340

assert master["failures"] == []
assert master["missing_runs"] == []
assert master["test_data_accessed"] is False

PROTO = ROOT / "definitive_protocol_v1"

protocol_path = PROTO / "frozen_training_protocol.json"

assert sha(protocol_path) == PSHA

protocol = json.loads(
    protocol_path.read_text()
)

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

assert {

    r["run_id"] for r in master["records"]

} == set(registry.run_id)

print("Master inventory: PASS")
print("Frozen protocol: PASS")
print("Experiment identities: 30/30 PASS")

# ------------------------------------------------------------
# 3. Load verified original scientific modules
# ------------------------------------------------------------

TRAINER_PATH = (
    ROOT / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "trainer_core.py"
)

RETENTION_PATH = (
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

RUNNER_PATH = (
    ROOT / "definitive_runner_v1"
    / "definitive_runner.py"
)

STAGE04_PATH = (
    ROOT / "definitive_runner_stage04_v1"
    / "definitive_runner_stage04.py"
)

API_PATH = (
    ROOT / "definitive_runner_v1"
    / "selection_api.json"
)

assert sha(TRAINER_PATH) == (
    protocol["input_artifacts"]["trainer"]["sha256"]
)

assert sha(RUNNER_PATH) == RUNNER_SHA
assert sha(STAGE04_PATH) == STAGE04_SHA

trainer = load_module(
    "audit_trainer", TRAINER_PATH
)

retention = load_module(
    "audit_retention", RETENTION_PATH
)

runner = load_module(
    "audit_baseline_runner", RUNNER_PATH
)

runner4 = load_module(
    "audit_stage04_runner", STAGE04_PATH
)

api = json.loads(API_PATH.read_text())

probed = runner.probe_selection(trainer)

assert probed["input_mode"] == api["input_mode"]
assert probed["stop_key"] == api["stop_key"]

print("Original trainer: VERIFIED")
print("Original baseline runner: VERIFIED")
print("Original Stage 04 runner: VERIFIED")
print("Original selection API replay: PASS")

# ------------------------------------------------------------
# 4. Verify selection manifest and challenge schedule
# ------------------------------------------------------------

MASK_PATH = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_mask_manifest.csv"
)

SCHEDULE_PATH = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_challenge_schedule.csv"
)

assert sha(MASK_PATH) == (
    protocol["input_artifacts"]
    ["revised_mask_manifest"]["sha256"]
)

assert sha(SCHEDULE_PATH) == (
    protocol["input_artifacts"]
    ["revised_challenge_schedule"]["sha256"]
)

manifest = pd.read_csv(MASK_PATH)

train = manifest.loc[
    manifest.proposed_split == "train"
].copy()

selection = manifest.loc[
    manifest.proposed_split == "selection"
].copy()

schedule = pd.read_csv(SCHEDULE_PATH)

schedule = schedule.loc[
    schedule.file_id.isin(selection.file_id)
].copy()

assert len(train) == 1823
assert len(selection) == 445
assert len(schedule) == 1179

assert selection.file_id.is_unique
assert schedule.variant_id.is_unique

assert set(train.file_id).isdisjoint(
    selection.file_id
)

print("Training cohort: 1823")
print("Clean selection cohort: 445")
print("Challenge selection variants: 1179")

# ------------------------------------------------------------
# 5. Recover run folders temporarily
# ------------------------------------------------------------

def recover_run(record, destination):

    archive = record.get("archive")

    if not archive:

        folder = Path(record["run_directory"])

        assert folder.is_dir()

        return folder

    archive = Path(archive)

    assert sha(archive) == (
        record["archive_sha256"]
    )

    with zipfile.ZipFile(archive) as z:

        names = z.namelist()

        assert len(names) == len(set(names))

        config_files = [

            name for name in names

            if Path(name).name == "run_config.json"
        ]

        assert len(config_files) == 1, (
            "Run configuration location ambiguous"
        )

        config_member = config_files[0]

        prefix = config_member[
            :-len("run_config.json")
        ]

        destination.mkdir(
            parents=True,
            exist_ok=False
        )

        for name in names:

            if not name.startswith(prefix):
                continue

            if name.endswith("/"):
                continue

            relative = Path(name[len(prefix):])

            assert not relative.is_absolute()
            assert ".." not in relative.parts

            path = destination / relative

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with z.open(name) as source:

                with open(path, "wb") as target:

                    shutil.copyfileobj(
                        source, target
                    )

        # Stage 04 manifest-level verification.

        if "backup_manifest.json" in names:

            backup = json.loads(
                z.read("backup_manifest.json")
            )

            assert backup["run_id"] == (
                record["run_id"]
            )

            assert backup["training_finished"] is True

            assert backup["completed_epochs"] == (
                record["completed_epochs"]
            )

            assert backup["test_data_accessed"] is False

            for name, expected in (
                backup.get("artifact_hashes", {}).items()
            ):

                path = destination / name

                assert path.is_file(), name
                assert sha(path) == expected, name

    return destination

# ------------------------------------------------------------
# 6. Prediction metric reconstruction
# ------------------------------------------------------------

def audit_predictions(pred, history, prefix):

    labels = pred.label.to_numpy(dtype=int)

    probs = pred[
        ["p_0", "p_1", "p_2"]
    ].to_numpy(dtype=float)

    nll = pred.nll.to_numpy(dtype=float)

    assert np.isfinite(probs).all()
    assert np.isfinite(nll).all()

    assert (probs >= 0).all()
    assert (probs <= 1).all()

    assert (nll >= -1e-7).all()

    assert np.max(
        np.abs(probs.sum(axis=1) - 1)
    ) < 1e-5

    predicted = probs.argmax(axis=1)

    macro_f1 = f1_score(

        labels,

        predicted,

        labels=[0, 1, 2],

        average="macro",

        zero_division=0
    )

    accuracy = accuracy_score(
        labels, predicted
    )

    # Reconstruct recorded metrics independently
    # from saved validation predictions.

    close(
        macro_f1,
        history[f"{prefix}_macro_f1"]
    )

    close(
        accuracy,
        history[f"{prefix}_accuracy"]
    )

    close(
        float(nll.mean()),
        history[f"{prefix}_nll"],
        tolerance=1e-5
    )

    # Cross-check NLL against saved probabilities
    # where probability is safely representable.

    true_prob = probs[
        np.arange(len(labels)), labels
    ]

    safe = true_prob > 1e-7

    if safe.any():

        difference = np.abs(

            -np.log(true_prob[safe])

            - nll[safe]
        )

        assert difference.max() < 1e-3, (
            "Prediction probability/NLL mismatch"
        )

    return len(pred)

# ------------------------------------------------------------
# 7. Full per-experiment audit
# ------------------------------------------------------------

results = []
epoch_records = []
failures = []

records = sorted(
    master["records"],
    key=lambda x: x["run_id"]
)

for number, record in enumerate(records, 1):

    run_id = record["run_id"]

    print("\n" + "-" * 65)
    print(f"AUDITING {number}/30:", run_id)

    try:

        row = registry.loc[
            registry.run_id == run_id
        ].iloc[0]

        cfg_path = PROTO / row.config_path

        assert sha(cfg_path) == row.config_sha256

        cfg = json.loads(
            cfg_path.read_text()
        )

        epochs = int(
            record["completed_epochs"]
        )

        assert cfg["run_id"] == run_id
        assert cfg["epochs"] == 25
        assert cfg["resolution"] == 384
        assert cfg["batch_size"] == 16

        regime = cfg["regime"]

        active_runner = (

            runner if regime == "T1"

            else runner4
        )

        expected_randomized = (

            1594 if regime in {"T2", "T3"}

            else 0
        )

        with tempfile.TemporaryDirectory(
            dir="/content"
        ) as tmp:

            folder = recover_run(

                record,

                Path(tmp) / "run"
            )

            assert json.loads(
                (folder / "run_config.json")
                .read_text()
            ) == cfg

            # Original retention and resume-pointer
            # validation, including checkpoint hashes.

            plan, checkpoint = (
                active_runner.checkpoint_state(
                    folder,
                    retention,
                    cfg
                )
            )

            assert plan["completed_epochs"] == epochs

            protected = plan["protected"]

            assert len(protected) == 3

            if record.get("protected_checkpoints"):

                assert protected == (
                    record["protected_checkpoints"]
                )

            for name, expected in protected.items():

                assert sha(folder / name) == expected

            # Identify actual frozen checkpoint files.

            selected_epochs = {}
            selected_names = {}

            for policy in ["clean", "challenge"]:

                names = [

                    name for name in protected

                    if name.startswith(
                        f"best_{policy}_epoch_"
                    )
                ]

                assert len(names) == 1

                name = names[0]

                match = re.fullmatch(

                    rf"best_{policy}_epoch_(\d+)\.pth",

                    name
                )

                assert match is not None

                selected_epochs[policy] = (
                    int(match.group(1)) + 1
                )

                selected_names[policy] = name

            history = checkpoint["history"]

            assert checkpoint["config"] == cfg

            assert len(history) == epochs

            csv_history = pd.read_csv(
                folder / "history.csv"
            )

            assert len(csv_history) == epochs

            assert csv_history.epoch.tolist() == (
                list(range(1, epochs + 1))
            )

            state = trainer.initial_selection()

            stopped = False

            run_clean_predictions = 0
            run_challenge_predictions = 0
            run_images = 0
            run_randomized = 0
            run_updates = 0
            run_skipped = 0

            per_run_epochs = []

            for i, h in enumerate(history):

                assert not stopped, (
                    "Training continued after stop signal"
                )

                assert h["epoch"] == i + 1
                assert h["epoch_zero_indexed"] == i

                assert h["images_seen"] == 1823

                assert h["randomized_images"] == (
                    expected_randomized
                )

                updates = int(
                    h["optimizer_updates"]
                )

                skipped = int(
                    h["amp_skipped_updates"]
                )

                assert updates > 0
                assert skipped >= 0

                assert updates + skipped == 114

                assert math.isfinite(
                    h["mean_batch_loss"]
                )

                js = float(h["consistency_loss"])

                assert math.isfinite(js)

                if regime == "T3":

                    assert js >= -1e-7

                else:

                    assert abs(js) < 1e-8

                for key in [

                    "images_seen",

                    "randomized_images",

                    "optimizer_updates",

                    "amp_skipped_updates",

                    "mean_batch_loss",

                    "consistency_loss",

                    "clean_nll",

                    "challenge_nll",

                    "clean_macro_f1",

                    "challenge_macro_f1",

                    "clean_accuracy",

                    "challenge_accuracy"
                ]:

                    close(
                        csv_history.iloc[i][key],
                        h[key]
                    )

                pred_root = (
                    folder / "selection_predictions"
                )

                clean_pred = pd.read_csv(

                    pred_root /

                    f"epoch_{i:04d}_clean.csv"
                )

                challenge_pred = pd.read_csv(

                    pred_root /

                    f"epoch_{i:04d}_challenge.csv"
                )

                # Reuse original cohort, label and
                # challenge-variant integrity checks.

                active_runner.validate_predictions(

                    clean_pred,

                    challenge_pred,

                    selection,

                    schedule
                )

                run_clean_predictions += (
                    audit_predictions(
                        clean_pred, h, "clean"
                    )
                )

                run_challenge_predictions += (
                    audit_predictions(
                        challenge_pred, h, "challenge"
                    )
                )

                # Replay original frozen early stopping.

                state, actions = (
                    active_runner.update_adapter(

                        trainer,

                        state,

                        i,

                        h["clean_nll"],

                        h["challenge_nll"],

                        api["input_mode"]
                    )
                )

                stopped = bool(
                    actions[api["stop_key"]]
                )

                run_images += h["images_seen"]

                run_randomized += (
                    h["randomized_images"]
                )

                run_updates += updates
                run_skipped += skipped

                per_run_epochs.append({

                    "run_id": run_id,

                    "regime": regime,

                    "backbone": cfg["backbone"],

                    "seed": cfg["seed"],

                    **h
                })

            assert stopped or epochs == cfg["epochs"]

            assert run_clean_predictions == (
                epochs * 445
            )

            assert run_challenge_predictions == (
                epochs * 1179
            )

            # Verify the protected best checkpoint epochs.
            # Allow the frozen min_delta tolerance.

            for policy, epoch in selected_epochs.items():

                assert 1 <= epoch <= epochs

                metric = f"{policy}_nll"

                selected_nll = history[
                    epoch - 1
                ][metric]

                minimum_nll = min(
                    h[metric] for h in history
                )

                assert (
                    selected_nll - minimum_nll
                ) <= 1e-4 + 1e-8

            challenge = history[
                selected_epochs["challenge"] - 1
            ]

            clean = history[
                selected_epochs["clean"] - 1
            ]

            result = {

                "run_id": run_id,

                "source": record["source"],

                "regime": regime,

                "backbone": cfg["backbone"],

                "seed": int(cfg["seed"]),

                "completed_epochs": epochs,

                "early_stopped": stopped,

                "training_images_seen": run_images,

                "randomized_image_exposures":
                    run_randomized,

                "optimizer_updates": run_updates,

                "amp_skipped_updates": run_skipped,

                "clean_predictions_verified":
                    run_clean_predictions,

                "challenge_predictions_verified":
                    run_challenge_predictions,

                "best_challenge_epoch":
                    selected_epochs["challenge"],

                "best_challenge_nll":
                    challenge["challenge_nll"],

                "challenge_macro_f1":
                    challenge["challenge_macro_f1"],

                "challenge_accuracy":
                    challenge["challenge_accuracy"],

                "best_clean_epoch":
                    selected_epochs["clean"],

                "best_clean_nll":
                    clean["clean_nll"],

                "clean_macro_f1":
                    clean["clean_macro_f1"],

                "clean_accuracy":
                    clean["clean_accuracy"],

                "protected_checkpoints": protected,

                "selected_checkpoint_names":
                    selected_names,

                "training_seconds": sum(

                    float(h["seconds"])

                    for h in history
                ),

                "history_audit_passed": True,

                "prediction_audit_passed": True,

                "early_stopping_replay_passed": True,

                "checkpoint_integrity_passed": True,

                "test_data_accessed": False
            }

            results.append(result)

            epoch_records.extend(
                per_run_epochs
            )

            del checkpoint

        print("Configuration: PASS")
        print("Protected checkpoints: 3/3 PASS")
        print("Epoch history:", epochs, "PASS")
        print("Training exposures: PASS")
        print("Optimizer accounting: PASS")
        print("Early stopping replay: PASS")

        print(

            "Validation predictions:",

            run_clean_predictions
            + run_challenge_predictions,

            "PASS"
        )

        print(
            "Selected challenge epoch:",
            result["best_challenge_epoch"]
        )

        print(
            "Selected challenge Macro-F1:",
            round(
                result["challenge_macro_f1"], 6
            )
        )

        print("RUN AUDIT: PASS")

    except Exception as exc:

        failures.append({

            "run_id": run_id,

            "error_type": type(exc).__name__,

            "error": repr(exc)
        })

        print("RUN AUDIT: FAILED")
        print(type(exc).__name__, repr(exc))

    finally:

        gc.collect()

# ------------------------------------------------------------
# 8. Global scientific accounting
# ------------------------------------------------------------

summary = pd.DataFrame(results)

epochs_frame = pd.DataFrame(epoch_records)

totals = {

    "verified_runs": len(results),

    "verified_epochs": sum(
        r["completed_epochs"]
        for r in results
    ),

    "protected_checkpoints_verified": sum(
        len(r["protected_checkpoints"])
        for r in results
    ),

    "training_images_seen": sum(
        r["training_images_seen"]
        for r in results
    ),

    "randomized_image_exposures": sum(
        r["randomized_image_exposures"]
        for r in results
    ),

    "optimizer_updates": sum(
        r["optimizer_updates"]
        for r in results
    ),

    "amp_skipped_updates": sum(
        r["amp_skipped_updates"]
        for r in results
    ),

    "clean_predictions_verified": sum(
        r["clean_predictions_verified"]
        for r in results
    ),

    "challenge_predictions_verified": sum(
        r["challenge_predictions_verified"]
        for r in results
    )
}

totals["validation_predictions_verified"] = (

    totals["clean_predictions_verified"]

    + totals["challenge_predictions_verified"]
)

expected = {

    "verified_runs": 30,

    "verified_epochs": 340,

    "protected_checkpoints_verified": 90,

    "training_images_seen": 340 * 1823,

    "randomized_image_exposures":
        (105 + 109) * 1594,

    "clean_predictions_verified": 340 * 445,

    "challenge_predictions_verified": 340 * 1179,

    "validation_predictions_verified":
        340 * (445 + 1179)
}

accounting = {

    key: totals[key] == value

    for key, value in expected.items()
}

accounting["optimizer_step_accounting"] = (

    totals["optimizer_updates"]

    + totals["amp_skipped_updates"]

    == totals["verified_epochs"] * 114
)

audit_passed = (

    len(failures) == 0

    and all(accounting.values())
)

# ------------------------------------------------------------
# 9. Permanent audit evidence and thesis tables
# ------------------------------------------------------------

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

RELEASE = OUT / STAMP

RELEASE.mkdir(exist_ok=False)

SUMMARY_PATH = (
    RELEASE / "run_scientific_audit.csv"
)

EPOCH_PATH = (
    RELEASE / "all_epoch_histories.csv"
)

summary.to_csv(
    SUMMARY_PATH, index=False
)

epochs_frame.to_csv(
    EPOCH_PATH, index=False
)

report = {

    "timestamp": STAMP,

    "protocol_sha256": PSHA,

    "master_inventory_sha256": MASTER_SHA,

    "trainer_sha256": sha(TRAINER_PATH),

    "retention_sha256": sha(RETENTION_PATH),

    "baseline_runner_sha256": RUNNER_SHA,

    "stage04_runner_sha256": STAGE04_SHA,

    "selection_api_sha256": sha(API_PATH),

    "totals": totals,

    "expected": expected,

    "accounting": accounting,

    "results": results,

    "failures": failures,

    "cpu_scientific_audit_passed": audit_passed,

    "fresh_model_inference_audit_complete": False,

    "formal_stage04_closeout_complete": False,

    "ensemble_fusion_complete": False,

    "additional_training": False,

    "original_checkpoints_modified": False,

    "test_data_accessed": False,

    "artifact_hashes": {

        SUMMARY_PATH.name: sha(SUMMARY_PATH),

        EPOCH_PATH.name: sha(EPOCH_PATH)
    }
}

REPORT = RELEASE / "scientific_audit_report.json"

save_json(REPORT, report)

# Create a compact permanent evidence archive.

BACKUP = OUT / (
    f"BI-EDE_Cell172C_Audit_{STAMP}.zip"
)

with zipfile.ZipFile(

    BACKUP,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for path in [

        SUMMARY_PATH,

        EPOCH_PATH,

        REPORT
    ]:

        z.write(path, path.name)

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for path in [

        SUMMARY_PATH,

        EPOCH_PATH,

        REPORT
    ]:

        assert hashlib.sha256(
            z.read(path.name)
        ).hexdigest() == sha(path)

assert sha(MASTER) == MASTER_SHA

# ------------------------------------------------------------
# 10. Final audit output
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FORMAL SCIENTIFIC AUDIT - CPU COMPONENT")
print("=" * 70)

for key, value in totals.items():

    print(
        key.replace("_", " ").upper(),
        ":", value
    )

print("\nGLOBAL ACCOUNTING")

for key, passed in accounting.items():

    print(
        key,
        "|", "PASS" if passed else "FAIL"
    )

print("\nAUDIT FAILURES:", len(failures))

for failure in failures:

    print(failure)

if not summary.empty:

    print("\nSELECTED SOURCE VALIDATION RESULTS")

    print(

        summary[

            [

                "run_id",

                "completed_epochs",

                "best_challenge_epoch",

                "challenge_macro_f1",

                "best_challenge_nll"
            ]

        ].to_string(index=False)
    )

print("\nSTATUS:",

      "CELL 172C COMPLETE"

      if audit_passed

      else "CELL 172C REVIEW REQUIRED"
)

print("FRESH MODEL INFERENCE AUDIT: PENDING")
print("ADDITIONAL TRAINING: NONE")
print("ORIGINAL CHECKPOINTS: PRESERVED")
print("TEST DATA: LOCKED")

print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))

print("BACKUP:", BACKUP)
print("BACKUP SHA256:", sha(BACKUP))
print("=" * 70)
