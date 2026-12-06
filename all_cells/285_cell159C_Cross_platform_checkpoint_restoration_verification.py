# ============================================================
# BI-EDE | Cell 159C
# Cross-platform checkpoint restoration verification
# No optimizer updates | No definitive training
# No protocol modification | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import hashlib
import importlib.util
import json
import zipfile
import tempfile
import gc
import sys

import numpy as np
import pandas as pd
import torch
import torchvision

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

RECOVERY = ROOT / "stage04_colab_migration_recovery_v1"

REPORT = RECOVERY / (
    "recovery_report_20261201T160412_055672Z.json"
)

REPORT_SHA = (
    "80c155e75c1354c6c1791a5500cb2962"
    "f006785c06059b44dec60db5c0ca29e1"
)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

DEVICE = torch.device("cuda:0")

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

print("GPU:", torch.cuda.get_device_name(0))

# ------------------------------------------------------------
# 1. Verify frozen artifacts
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

assert sha(REPORT) == REPORT_SHA

recovery = json.loads(REPORT.read_text())

assert recovery["protocol_sha256"] == PSHA
assert recovery["overall_completed"] == 22
assert recovery["recoverable_incomplete_runs"] == 2
assert recovery["failures"] == []
assert recovery["test_data_accessed"] is False

PROTOCOL_DIR = ROOT / "definitive_protocol_v1"

PROTOCOL = PROTOCOL_DIR / "frozen_training_protocol.json"

assert sha(PROTOCOL) == PSHA

protocol = json.loads(PROTOCOL.read_text())

TRAINER_DIR = (
    ROOT /
    "trainer_preparation" /
    "20261130T123617_356696Z"
)

TRAINER_PATH = TRAINER_DIR / "trainer_core.py"

assert sha(TRAINER_PATH) == (
    protocol["input_artifacts"]["trainer"]["sha256"]
)

trainer = load_module(
    "bi_ede_migration_trainer",
    TRAINER_PATH
)

WEIGHT_MANIFEST = (
    TRAINER_DIR / "pretrained_model_manifest.csv"
)

assert sha(WEIGHT_MANIFEST) == (
    protocol["input_artifacts"]
    ["pretrained_model_manifest"]["sha256"]
)

weight_manifest = pd.read_csv(WEIGHT_MANIFEST)

registry = pd.read_csv(
    PROTOCOL_DIR / "run_registry.csv"
)

print("Recovery report: PASS")
print("Frozen protocol: PASS")
print("Original trainer: PASS")
print("Pretrained weight manifest: PASS")

# ------------------------------------------------------------
# 2. Exact state comparison
# ------------------------------------------------------------

def equal_state(a, b):

    if isinstance(a, torch.Tensor):

        return (
            isinstance(b, torch.Tensor)
            and a.shape == b.shape
            and a.dtype == b.dtype
            and torch.equal(
                a.detach().cpu(),
                b.detach().cpu()
            )
        )

    if isinstance(a, np.ndarray):

        return (
            isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and np.array_equal(a, b)
        )

    if isinstance(a, dict):

        return (
            isinstance(b, dict)
            and set(a) == set(b)
            and all(
                equal_state(a[k], b[k])
                for k in a
            )
        )

    if isinstance(a, (tuple, list)):

        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(
                equal_state(x, y)
                for x, y in zip(a, b)
            )
        )

    return bool(a == b)

def checkpoint_value(checkpoint, names):

    found = [
        name for name in names
        if name in checkpoint
    ]

    assert len(found) == 1, (
        f"Checkpoint schema review needed: {names}; "
        f"available keys: {list(checkpoint.keys())}"
    )

    return checkpoint[found[0]]

# ------------------------------------------------------------
# 3. Restore only the two incomplete runs
# ------------------------------------------------------------

pending = [
    r for r in recovery["results"]
    if r["status"] == "RECOVERABLE_CHECKPOINT"
]

assert len(pending) == 2

assert {r["run_id"] for r in pending} == {
    "T3__efficientnet_b0__seed123",
    "T3__efficientnet_b0__seed2026"
}

results = []
failures = []

for record in pending:

    run_id = record["run_id"]

    print("\n" + "=" * 60)
    print("RESTORING:", run_id)

    try:

        archive = Path(
            record["permanent_backup"]
        )

        assert sha(archive) == (
            record["archive_sha256"]
        )

        config_path = (
            PROTOCOL_DIR /
            "run_configs" /
            f"{run_id}.json"
        )

        row = registry.loc[
            registry.run_id == run_id
        ]

        assert len(row) == 1

        assert sha(config_path) == (
            row.iloc[0]["config_sha256"]
        )

        config = json.loads(
            config_path.read_text()
        )

        with tempfile.TemporaryDirectory(
            dir="/content"
        ) as tmp:

            run_dir = Path(tmp) / run_id

            run_dir.mkdir()

            with zipfile.ZipFile(archive) as z:

                manifest = json.loads(
                    z.read("backup_manifest.json")
                )

                assert manifest["run_id"] == run_id
                assert manifest["protocol_sha256"] == PSHA

                assert manifest["test_data_accessed"] is False

                assert manifest["training_finished"] is False

                assert manifest["completed_epochs"] == (
                    record["completed_epochs"]
                )

                assert manifest["protected_checkpoints"] == (
                    record["protected_checkpoints"]
                )

                for name, expected in (
                    manifest["artifact_hashes"].items()
                ):

                    relative = Path(name)

                    assert not relative.is_absolute()
                    assert ".." not in relative.parts

                    destination = run_dir / relative

                    destination.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    with z.open(f"run/{name}") as source:

                        with open(destination, "wb") as target:

                            while True:

                                chunk = source.read(
                                    1024 * 1024
                                )

                                if not chunk:
                                    break

                                target.write(chunk)

                    assert sha(destination) == expected

            print("Archive extraction and hashes: PASS")

            assert json.loads(
                (run_dir / "run_config.json").read_text()
            ) == config

            latest_names = [
                name for name in
                manifest["protected_checkpoints"]
                if name.startswith("resume_epoch_")
            ]

            assert len(latest_names) == 1

            latest = run_dir / latest_names[0]

            checkpoint = torch.load(
                latest,
                map_location="cpu",
                weights_only=False
            )

            assert checkpoint["config"] == config

            assert int(checkpoint["epoch"]) + 1 == (
                record["completed_epochs"]
            )

            assert len(checkpoint["history"]) == (
                record["completed_epochs"]
            )

            print("Checkpoint epoch and history: PASS")

            # Original pretrained weights.

            wm = weight_manifest.loc[
                weight_manifest.backbone ==
                config["backbone"]
            ]

            assert len(wm) == 1

            wm = wm.iloc[0]

            weight_path = (
                ROOT /
                "pretrained_weights" /
                "checkpoints" /
                Path(wm["weight_path"]).name
            )

            weight_sha = wm["weight_sha256"]

            assert sha(weight_path) == weight_sha

            trainer.set_seed(int(config["seed"]))

            model = trainer.make_model(
                config["backbone"],
                int(config["seed"]),
                weight_path,
                weight_sha
            ).to(DEVICE)

            optimizer = trainer.make_optimizer(
                model,
                backbone_lr=config["backbone_lr"],
                head_lr=config["head_lr"],
                weight_decay=config["weight_decay"]
            )

            scheduler = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=config["epochs"],
                    eta_min=0.0
                )
            )

            scaler = torch.amp.GradScaler(
                "cuda",
                init_scale=1024.0
            )

            # Use the original frozen resume function.

            trainer.resume_checkpoint(
                run_dir,
                model,
                optimizer,
                scheduler,
                scaler,
                config
            )

            # Compare against serialized states.

            model_state = checkpoint_value(
                checkpoint,
                [
                    "model",
                    "model_state",
                    "model_state_dict"
                ]
            )

            optimizer_state = checkpoint_value(
                checkpoint,
                [
                    "optimizer",
                    "optimizer_state",
                    "optimizer_state_dict"
                ]
            )

            scheduler_state = checkpoint_value(
                checkpoint,
                [
                    "scheduler",
                    "scheduler_state",
                    "scheduler_state_dict"
                ]
            )

            scaler_state = checkpoint_value(
                checkpoint,
                [
                    "scaler",
                    "scaler_state",
                    "scaler_state_dict"
                ]
            )

            assert equal_state(
                model.state_dict(),
                model_state
            ), "Model state mismatch"

            print("Model state: EXACT MATCH")

            assert equal_state(
                optimizer.state_dict(),
                optimizer_state
            ), "Optimizer state mismatch"

            print("Optimizer state: EXACT MATCH")

            assert equal_state(
                scheduler.state_dict(),
                scheduler_state
            ), "Scheduler state mismatch"

            print("Scheduler state: EXACT MATCH")

            assert equal_state(
                scaler.state_dict(),
                scaler_state
            ), "AMP scaler state mismatch"

            print("AMP scaler state: EXACT MATCH")

            saved_rng = checkpoint_value(
                checkpoint,
                ["rng", "rng_state", "rng_states"]
            )

            assert equal_state(
                trainer.capture_rng(),
                saved_rng
            ), "RNG state mismatch"

            print("RNG state: EXACT MATCH")

            # Synthetic forward only.
            # No real images or test data.

            model.eval()

            x = torch.zeros(
                2, 3, 384, 384,
                device=DEVICE
            )

            with torch.inference_mode():

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    logits = model(x)

            assert logits.shape == (2, 3)
            assert torch.isfinite(logits).all().item()

            # Forward must not modify model parameters/buffers.

            assert equal_state(
                model.state_dict(),
                model_state
            )

            assert equal_state(
                optimizer.state_dict(),
                optimizer_state
            )

            print("Synthetic GPU forward: PASS")

            print("Optimizer updates performed: 0")

            results.append({
                "run_id": run_id,
                "completed_epochs": record["completed_epochs"],
                "next_epoch": record["next_epoch"],
                "archive_sha256": record["archive_sha256"],
                "model_state_exact": True,
                "optimizer_state_exact": True,
                "scheduler_state_exact": True,
                "scaler_state_exact": True,
                "rng_state_exact": True,
                "synthetic_forward_passed": True,
                "optimizer_updates_performed": 0,
                "test_data_accessed": False
            })

            del model, optimizer, scheduler, scaler
            del checkpoint
            del model_state, optimizer_state
            del scheduler_state, scaler_state, saved_rng
            del x, logits

    except Exception as exc:

        failures.append({
            "run_id": run_id,
            "error": str(exc)
        })

        print("RESTORE VERIFICATION FAILED:", str(exc))

    finally:

        gc.collect()
        torch.cuda.empty_cache()

# ------------------------------------------------------------
# 4. Permanent verification report
# ------------------------------------------------------------

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "stage04_colab_compatibility_v1"

OUT.mkdir(parents=True, exist_ok=True)

result_report = {
    "timestamp": STAMP,
    "protocol_sha256": PSHA,
    "source_recovery_report_sha256": REPORT_SHA,
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "verified_runs": len(results),
    "expected_runs": 2,
    "results": results,
    "failures": failures,
    "checkpoint_restore_passed": (
        len(results) == 2 and not failures
    ),
    "next_epoch_numerical_equivalence_verified": False,
    "preprocessing_equivalence_verified": False,
    "migration_authorized": False,
    "additional_training": False,
    "test_data_accessed": False
}

path = OUT / f"restore_verification_{STAMP}.json"

raw = json.dumps(
    result_report,
    indent=2
)

path.write_text(raw)

assert path.read_text() == raw

print("\n" + "=" * 60)

print(
    "STATUS:",
    "CELL 159C COMPLETE"
    if result_report["checkpoint_restore_passed"]
    else "CELL 159C REVIEW REQUIRED"
)

print("EXACT CHECKPOINT RESTORES:",
      len(results), "/ 2")

print("FAILURES:", len(failures))
print("OPTIMIZER UPDATES: 0")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("PERMANENT REPORT:", path)
print("SHA256:", sha(path))
print("=" * 60)
