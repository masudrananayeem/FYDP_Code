# ============================================================
# BI-EDE | Cell 126K
# Fresh Kaggle GPU Checkpoint Recovery Verification
# Three ConvNeXt T1 runs
# No additional training | No test access
# ============================================================

import os

# Match the original independent single-GPU worker.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from pathlib import Path
from datetime import datetime, timezone
from kaggle_secrets import UserSecretsClient
from collections.abc import Mapping

import sys
import gc
import json
import hashlib
import shutil
import zipfile
import tempfile
import platform
import importlib.util
import kagglehub
import numpy as np
import pandas as pd
import PIL
import torch
import torchvision

# ------------------------------------------------------------
# 1. Runtime verification
# ------------------------------------------------------------

assert torch.cuda.is_available()

assert torch.cuda.device_count() == 1, (
    "Run in a fresh notebook before CUDA initialization."
)

assert torch.__version__ == "2.11.0+cu130"
assert torchvision.__version__ == "0.26.0+cu130"
assert "T4" in torch.cuda.get_device_name(0)

DEVICE126 = torch.device("cuda:0")

runtime126 = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "numpy": np.__version__,
    "pillow": PIL.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "visible_gpu_count": torch.cuda.device_count()
}

print(json.dumps(runtime126, indent=2))
print("Fresh GPU runtime: PASS")

# ------------------------------------------------------------
# 2. Paths and helper functions
# ------------------------------------------------------------

candidates126 = [

    Path(
        "/kaggle/input/datasets/mdmahamudulhanhv/"
        "bi-ede-definitive-training-transfer"
    ),

    Path(
        "/kaggle/input/"
        "bi-ede-definitive-training-transfer"
    )

]

found126 = [
    p for p in candidates126 if p.is_dir()
]

assert len(found126) == 1, (
    "Attach bi-ede-definitive-training-transfer."
)

ROOT126 = found126[0]

PROTO126 = ROOT126 / "definitive_protocol_v1"

OUT126 = Path(
    "/kaggle/working/BI-EDE_Fresh_GPU_Recovery"
)

OUT126.mkdir(exist_ok=True)

assert shutil.disk_usage(
    "/kaggle/working"
).free > 5 * 1024**3

def sha126(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load126(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

def equal126(a, b):

    if isinstance(a, torch.Tensor):

        return (
            isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(
                a.detach().cpu(),
                b.detach().cpu()
            )
        )

    if isinstance(a, np.ndarray):

        return (
            isinstance(b, np.ndarray)
            and np.array_equal(a, b)
        )

    if isinstance(a, Mapping):

        return (
            isinstance(b, Mapping)
            and set(a.keys()) == set(b.keys())
            and all(
                equal126(a[k], b[k])
                for k in a
            )
        )

    if isinstance(a, (list, tuple)):

        return (
            isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(
                equal126(x, y)
                for x, y in zip(a, b)
            )
        )

    return bool(a == b)

def verify_state126(checkpoint, actual, label):

    candidates = [

        value

        for value in checkpoint.values()

        if isinstance(value, Mapping)

        and set(value.keys()) == set(actual.keys())

    ]

    assert any(
        equal126(value, actual)
        for value in candidates
    ), f"{label}: restored state mismatch"

    print(label, "| EXACT STATE MATCH")

# ------------------------------------------------------------
# 3. Verify frozen protocol and executable artifacts
# ------------------------------------------------------------

PROTOCOL_SHA126 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol_path126 = (
    PROTO126 / "frozen_training_protocol.json"
)

assert sha126(protocol_path126) == PROTOCOL_SHA126

protocol126 = json.loads(
    protocol_path126.read_text()
)

registry126 = pd.read_csv(
    PROTO126 / "run_registry.csv"
)

assert len(registry126) == 30

trainer_path126 = (
    ROOT126
    / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "trainer_core.py"
)

assert sha126(trainer_path126) == (
    protocol126["input_artifacts"]
    ["trainer"]["sha256"]
)

# Verify runner and retention files against
# their transferred backup archives.

for archive_name, folder_name in [

    (
        "BI-EDE_Cell104_Runner_"
        "20261130T202124_679129Z.zip",
        "definitive_runner_v1"
    ),

    (
        "BI-EDE_Cell102_Retention_"
        "20261130T201306_072936Z.zip",
        "checkpoint_retention_v1"
    )

]:

    matches = list(
        ROOT126.rglob(archive_name)
    )

    if len(matches) == 1:

        with zipfile.ZipFile(matches[0]) as z:

            for name in z.namelist():

                if name.endswith("/"):
                    continue

                path = ROOT126 / folder_name / name

                assert hashlib.sha256(
                    z.read(name)
                ).hexdigest() == sha126(path)

    else:

        # Kaggle may auto-extract the backup ZIP.
        extracted = [

            p for p in ROOT126.rglob(
                archive_name.removesuffix(".zip")
            )

            if p.is_dir()
        ]

        assert len(extracted) == 1, (
            "Transferred backup not located",
            archive_name
        )

        for path in extracted[0].rglob("*"):

            if path.is_file():

                relative = path.relative_to(
                    extracted[0]
                )

                assert sha126(path) == sha126(
                    ROOT126 / folder_name / relative
                )

trainer126 = load126(
    "trainer126",
    trainer_path126
)

runner126 = load126(
    "runner126",
    ROOT126 / "definitive_runner_v1"
    / "definitive_runner.py"
)

retention126 = load126(
    "retention126",
    ROOT126 / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

api126 = json.loads(
    (
        ROOT126 / "definitive_runner_v1"
        / "selection_api.json"
    ).read_text()
)

print("Frozen protocol and transferred trainer: PASS")
print("Runner and retention copies: PASS")

# ------------------------------------------------------------
# 4. Official ConvNeXt pretrained weights
# ------------------------------------------------------------

pretrained_manifest126 = (
    ROOT126
    / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "pretrained_model_manifest.csv"
)

assert sha126(pretrained_manifest126) == (
    protocol126["input_artifacts"]
    ["pretrained_model_manifest"]["sha256"]
)

weights126 = pd.read_csv(
    pretrained_manifest126
)

weight_row126 = weights126.loc[
    weights126.backbone == "convnext_tiny"
]

assert len(weight_row126) == 1

weight_row126 = weight_row126.iloc[0]

matches126 = list(
    (
        ROOT126 / "pretrained_weights"
    ).rglob(
        Path(weight_row126.weight_path).name
    )
)

assert len(matches126) == 1

WEIGHT126 = matches126[0]

WEIGHT_SHA126 = str(
    weight_row126.weight_sha256
)

assert sha126(WEIGHT126) == WEIGHT_SHA126

print("Official pretrained weights: PASS")

# ------------------------------------------------------------
# 5. Verified final remote archives
# ------------------------------------------------------------

RUNS126 = [

    {
        "seed": 42,
        "epochs": 10,
        "version": 4,
        "sha256": (
            "2b48d4389fbe6369013221b7c965721bb"
            "861ef51a3d6d9a89d1aa08f32022d7a"
        )
    },

    {
        "seed": 123,
        "epochs": 10,
        "version": 4,
        "sha256": (
            "2504c9d055dd6ab7f13c08435dae0229e"
            "21a6fd7b41f3c75c36a4a6757d4f8a3"
        )
    },

    {
        "seed": 2026,
        "epochs": 8,
        "version": 3,
        "sha256": (
            "cfd0c3dc6d763eb3bc7642a39bb57b531"
            "de8740b5f6f60099fc71704f7de7e42"
        )
    }

]

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret(
        "KAGGLE_API_TOKEN"
    )
)

results126 = []

# ------------------------------------------------------------
# 6. Automated fresh GPU recovery
# ------------------------------------------------------------

for item in RUNS126:

    seed = item["seed"]

    run_id = f"T1__convnext_tiny__seed{seed}"

    print("\n" + "=" * 65)
    print("FRESH GPU RECOVERY:", run_id)
    print("=" * 65)

    row = registry126.loc[
        registry126.run_id == run_id
    ].iloc[0]

    cfg_path = PROTO126 / row.config_path

    assert sha126(cfg_path) == row.config_sha256

    cfg = json.loads(cfg_path.read_text())

    assert cfg["seed"] == seed
    assert cfg["regime"] == "T1"
    assert cfg["backbone"] == "convnext_tiny"

    handle = (
        "mdmahamudulhanhv/"
        f"bi-ede-cnext-t1-s{seed}-20261130-213847"
        f"/versions/{item['version']}"
    )

    remote = Path(
        kagglehub.dataset_download(handle)
    )

    archives = list(
        remote.rglob("checkpoint_bundle.bin")
    )

    assert len(archives) == 1

    archive = archives[0]

    assert sha126(archive) == item["sha256"]

    print("Remote archive: EXACT SHA256 MATCH")

    with tempfile.TemporaryDirectory(

        prefix=f"fresh_seed{seed}_",

        dir="/kaggle/working"

    ) as temporary:

        temporary = Path(temporary)

        with zipfile.ZipFile(archive) as z:

            manifest = json.loads(
                z.read("backup_manifest.json")
            )

            assert manifest["run_id"] == run_id

            assert manifest["completed_epochs"] == (
                item["epochs"]
            )

            assert manifest["training_finished"] is True

            assert manifest["protocol_sha256"] == (
                PROTOCOL_SHA126
            )

            assert manifest["config_sha256"] == (
                row.config_sha256
            )

            assert manifest["test_data_accessed"] is False

            original_runtime = manifest["runtime"]

            for key in [
                "python",
                "torch",
                "torchvision",
                "numpy",
                "pillow",
                "cuda"
            ]:

                assert key in original_runtime, key

                assert str(original_runtime[key]) == (
                    str(runtime126[key])
                ), f"Runtime mismatch: {key}"

            print("Original worker runtime compatibility: PASS")

            for name in z.namelist():

                assert (
                    temporary / name
                ).resolve().is_relative_to(
                    temporary.resolve()
                )

            z.extractall(temporary)

        folder = temporary / "run"

        for name, expected in (
            manifest["artifact_hashes"].items()
        ):

            assert sha126(folder / name) == expected

        print("All original run artifacts: PASS")

        plan, checkpoint = runner126.checkpoint_state(
            folder,
            retention126,
            cfg
        )

        assert plan["completed_epochs"] == (
            item["epochs"]
        )

        assert plan["protected"] == (
            manifest["protected_checkpoints"]
        )

        assert len(plan["protected"]) == 3

        print("Both best checkpoints and latest resume: PASS")

        # Reconstruct the original training components.

        trainer126.set_seed(seed)

        model = trainer126.make_model(
            "convnext_tiny",
            seed,
            WEIGHT126,
            WEIGHT_SHA126
        ).to(DEVICE126)

        optimizer = trainer126.make_optimizer(
            model,
            backbone_lr=cfg["backbone_lr"],
            head_lr=cfg["head_lr"],
            weight_decay=cfg["weight_decay"]
        )

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg["epochs"],
                eta_min=0
            )
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=1024
        )

        # Restore full training state using frozen trainer.

        resume_result = trainer126.resume_checkpoint(
            folder,
            model,
            optimizer,
            scheduler,
            scaler,
            cfg
        )

        print("Frozen resume function: PASS")

        # Compare recovered states directly
        # against the original verified checkpoint.

        verify_state126(
            checkpoint,
            model.state_dict(),
            "Model"
        )

        verify_state126(
            checkpoint,
            optimizer.state_dict(),
            "Optimizer"
        )

        verify_state126(
            checkpoint,
            scheduler.state_dict(),
            "Scheduler"
        )

        verify_state126(
            checkpoint,
            scaler.state_dict(),
            "AMP scaler"
        )

        assert len(optimizer.state) > 0

        # Replay early stopping.
        # No optimizer step and no new epoch.

        state = trainer126.initial_selection()

        stopped = False

        history = checkpoint["history"]

        assert len(history) == item["epochs"]

        for epoch, record in enumerate(history):

            assert not stopped

            assert int(record["epoch"]) == epoch + 1

            state, actions = runner126.update_adapter(
                trainer126,
                state,
                epoch,
                record["clean_nll"],
                record["challenge_nll"],
                api126["input_mode"]
            )

            stopped = bool(
                actions[api126["stop_key"]]
            )

        assert stopped

        print("Frozen early-stopping replay: PASS")

        # Recover all original selection predictions.

        for epoch in range(item["epochs"]):

            pred_folder = folder / "selection_predictions"

            clean_path = pred_folder / (
                f"epoch_{epoch:04d}_clean.csv"
            )

            challenge_path = pred_folder / (
                f"epoch_{epoch:04d}_challenge.csv"
            )

            clean_pred = pd.read_csv(clean_path)

            challenge_pred = pd.read_csv(challenge_path)

            assert len(clean_pred) == 445
            assert len(challenge_pred) == 1179

            assert clean_pred.file_id.is_unique

            assert challenge_pred.variant_id.is_unique

            for pred in [clean_pred, challenge_pred]:

                probabilities = pred[
                    ["p_0", "p_1", "p_2"]
                ].to_numpy(dtype=float)

                assert np.isfinite(probabilities).all()

                assert (probabilities >= 0).all()

                assert (probabilities <= 1).all()

                assert np.allclose(
                    probabilities.sum(axis=1),
                    1.0,
                    atol=1e-5,
                    rtol=0
                )

        print("All epoch selection predictions: PASS")

        result = {

            "run_id": run_id,

            "seed": seed,

            "completed_epochs": item["epochs"],

            "remote_archive_sha256": item["sha256"],

            "config_sha256": str(row.config_sha256),

            "protected_checkpoints": plan["protected"],

            "model_state_verified": True,

            "optimizer_state_verified": True,

            "scheduler_state_verified": True,

            "scaler_state_verified": True,

            "resume_function_passed": True,

            "early_stopping_verified": True,

            "selection_predictions_recovered": True,

            "new_training_epochs": 0,

            "test_data_accessed": False

        }

        results126.append(result)

        runner126.atomic_json(
            OUT126 / f"{run_id}_recovery.json",
            result
        )

        print("FRESH GPU CHECKPOINT RECOVERY: PASS")

        del model, optimizer, scheduler, scaler
        del checkpoint, resume_result

        gc.collect()

        torch.cuda.empty_cache()

    # Only temporary extracted copies are removed.
    # Original remote and Drive archives remain intact.

# ------------------------------------------------------------
# 7. Fresh Kaggle fusion archive recovery
# ------------------------------------------------------------

FUSION_SHA126 = (
    "b104a18f24769e746c11a8cac61cddb91"
    "344c75e99e8d6b7c35bcc2911ccd7ed"
)

fusion_remote126 = Path(

    kagglehub.dataset_download(

        "mdmahamudulhanhv/"
        "bi-ede-convnext-t1-fusion-predictions"
        "/versions/1"

    )

)

fusion_matches126 = list(
    fusion_remote126.rglob("fusion_bundle.bin")
)

assert len(fusion_matches126) == 1

fusion_archive126 = fusion_matches126[0]

assert sha126(fusion_archive126) == FUSION_SHA126

with zipfile.ZipFile(fusion_archive126) as z:

    integrity = json.loads(
        z.read("integrity.json")
    )

    assert len(integrity) == 20

    for name, expected in integrity.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    report = json.loads(
        z.read("fusion_inference_report.json")
    )

    assert report["protocol_sha256"] == PROTOCOL_SHA126

    assert report["total_prediction_rows"] == 5232

    assert report["checkpoint_evaluations"] == 6

    assert report["test_data_accessed"] is False

print("\nFresh fusion archive recovery: PASS")
print("Fusion prediction rows recovered: 5232")

# ------------------------------------------------------------
# 8. Permanent verification evidence
# ------------------------------------------------------------

assert len(results126) == 3

assert sum(
    r["completed_epochs"]
    for r in results126
) == 28

final126 = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": PROTOCOL_SHA126,

    "runtime": runtime126,

    "verified_runs": 3,

    "verified_epochs": 28,

    "fresh_gpu_checkpoint_recovery": True,

    "full_resume_state_verified": True,

    "fusion_archive_recovery_verified": True,

    "fusion_prediction_rows": 5232,

    "fusion_archive_sha256": FUSION_SHA126,

    "additional_training_epochs": 0,

    "next_epoch_numerical_replay_tested": False,

    "formal_completion_pending": True,

    "stage03_full_gate_passed": False,

    "test_data_accessed": False,

    "runs": results126

}

report_path126 = OUT126 / "recovery_report.json"

runner126.atomic_json(
    report_path126,
    final126
)

summary126 = pd.DataFrame(results126)

runner126.atomic_csv(
    OUT126 / "recovery_summary.csv",
    summary126
)

print("\n" + "=" * 65)
print("FRESH GPU RECOVERY SUMMARY")
print("=" * 65)

print(
    summary126[[
        "seed",
        "completed_epochs",
        "model_state_verified",
        "optimizer_state_verified",
        "scheduler_state_verified",
        "scaler_state_verified"
    ]].to_string(index=False)
)

print("\nRecovery report:", report_path126)

print("Report SHA256:", sha126(report_path126))

print("\nSTATUS: CELL 126K COMPLETE")
print("FRESH GPU CHECKPOINT RECOVERY: 3/3 PASS")
print("MODEL STATE: 3/3 PASS")
print("OPTIMIZER STATE: 3/3 PASS")
print("SCHEDULER STATE: 3/3 PASS")
print("AMP SCALER STATE: 3/3 PASS")
print("VERIFIED EPOCHS: 28")
print("FUSION PREDICTIONS RECOVERED: 5232")
print("ADDITIONAL TRAINING EPOCHS: 0")
print("FORMAL COMPLETION REVIEW: PENDING")
print("TEST DATA: LOCKED")
