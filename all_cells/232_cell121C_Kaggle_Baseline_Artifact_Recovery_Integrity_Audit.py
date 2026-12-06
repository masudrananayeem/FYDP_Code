# ============================================================
# BI-EDE | Cell 121C
# Kaggle Baseline Artifact Recovery & Integrity Audit
# CPU only | No training | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import shutil
import zipfile
import importlib.util
import kagglehub
import pandas as pd
import torch

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
PROTO = ROOT / "definitive_protocol_v1"
RUNNER = ROOT / "definitive_runner_v1"

OUT121 = ROOT / "kaggle_baseline_recovery_v1"
OUT121.mkdir(exist_ok=True)

LOCAL121 = Path("/content/BI-EDE_Kaggle_Baseline_Recovery")
LOCAL121.mkdir(exist_ok=True)

assert not torch.cuda.is_available(), (
    "Use the separate CPU Colab notebook."
)

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

def sha121(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load121(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

# ------------------------------------------------------------
# 1. Verify frozen protocol
# ------------------------------------------------------------

protocol_path121 = (
    PROTO / "frozen_training_protocol.json"
)

assert sha121(protocol_path121) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol121 = json.loads(
    protocol_path121.read_text()
)

registry121 = pd.read_csv(
    PROTO / "run_registry.csv"
)

print("Frozen protocol: PASS")

trainer_path121 = Path(
    protocol121["input_artifacts"]["trainer"]["path"]
)

assert sha121(trainer_path121) == (
    protocol121["input_artifacts"]["trainer"]["sha256"]
)

# Verify runner and retention code.

for archive, folder, expected in [

    (
        ROOT / (
            "BI-EDE_Cell104_Runner_"
            "20261130T202124_679129Z.zip"
        ),
        RUNNER,
        (
            "07fd4162cad18d1f9918f181d0b62b5fa9"
            "88050e5500bf34cf549aedaf7834af"
        )
    ),

    (
        ROOT / (
            "BI-EDE_Cell102_Retention_"
            "20261130T201306_072936Z.zip"
        ),
        ROOT / "checkpoint_retention_v1",
        (
            "775930d172db2156599449d2c35c744643"
            "cb198b29c5b02a1d7e5407326aa77b"
        )
    )

]:

    assert sha121(archive) == expected

    with zipfile.ZipFile(archive) as z:

        for name in z.namelist():

            if name.endswith("/"):
                continue

            assert hashlib.sha256(
                z.read(name)
            ).hexdigest() == sha121(folder / name)

trainer121 = load121(
    "trainer121",
    trainer_path121
)

retention121 = load121(
    "retention121",
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

runner121 = load121(
    "runner121",
    RUNNER / "definitive_runner.py"
)

api121 = json.loads(
    (RUNNER / "selection_api.json").read_text()
)

print("Trainer, runner and retention: PASS")

# ------------------------------------------------------------
# 2. Expected remote checkpoints from Cell 116K
# ------------------------------------------------------------

expected121 = [

    {
        "seed": 42,
        "epochs": 10,
        "dataset": (
            "mdmahamudulhanhv/"
            "bi-ede-cnext-t1-s42-20261130-213847"
        ),
        "sha256": (
            "2b48d4389fbe6369013221b7c965721bb"
            "861ef51a3d6d9a89d1aa08f32022d7a"
        )
    },

    {
        "seed": 123,
        "epochs": 10,
        "dataset": (
            "mdmahamudulhanhv/"
            "bi-ede-cnext-t1-s123-20261130-213847"
        ),
        "sha256": (
            "2504c9d055dd6ab7f13c08435dae0229e"
            "21a6fd7b41f3c75c36a4a6757d4f8a3"
        )
    },

    {
        "seed": 2026,
        "epochs": 8,
        "dataset": (
            "mdmahamudulhanhv/"
            "bi-ede-cnext-t1-s2026-20261130-213847"
        ),
        "sha256": (
            "cfd0c3dc6d763eb3bc7642a39bb57b531"
            "de8740b5f6f60099fc71704f7de7e42"
        )
    }

]

results121 = []

# ------------------------------------------------------------
# 3. Automated recovery of all three completed runs
# ------------------------------------------------------------

for item in expected121:

    seed = item["seed"]

    run_id = f"T1__convnext_tiny__seed{seed}"

    print("\n" + "=" * 65)
    print("RECOVERING:", run_id)
    print("=" * 65)

    row = registry121.loc[
        registry121.run_id == run_id
    ].iloc[0]

    cfg_path = PROTO / row.config_path

    assert sha121(cfg_path) == row.config_sha256

    cfg = json.loads(cfg_path.read_text())

    archive = OUT121 / f"{run_id}.zip"

    if archive.exists():

        assert sha121(archive) == item["sha256"]

        print("Existing Drive archive: VERIFIED")

    else:

        downloaded = Path(
            kagglehub.dataset_download(
                item["dataset"]
            )
        )

        matches = list(
            downloaded.rglob("checkpoint_bundle.bin")
        )

        assert len(matches) == 1

        source = matches[0]

        assert sha121(source) == item["sha256"]

        print("Remote archive SHA256: EXACT MATCH")

        temporary = archive.with_suffix(".copying")

        shutil.copy2(source, temporary)

        assert sha121(temporary) == item["sha256"]

        temporary.replace(archive)

    assert sha121(archive) == item["sha256"]

    print("Permanent Google Drive backup: PASS")

    # Extract into isolated CPU runtime storage.

    destination = LOCAL121 / run_id

    destination.mkdir(exist_ok=True)

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        manifest = json.loads(
            z.read("backup_manifest.json")
        )

        assert manifest["run_id"] == run_id

        assert manifest["completed_epochs"] == (
            item["epochs"]
        )

        assert manifest["training_finished"]

        assert manifest["protocol_sha256"] == (
            sha121(protocol_path121)
        )

        assert manifest["config_sha256"] == (
            row.config_sha256
        )

        assert manifest["test_data_accessed"] is False

        for name in z.namelist():

            assert (
                destination / name
            ).resolve().is_relative_to(
                destination.resolve()
            )

        z.extractall(destination)

    folder = destination / "run"

    for name, expected_sha in (
        manifest["artifact_hashes"].items()
    ):

        assert sha121(folder / name) == expected_sha

    print("All archived run artifacts: PASS")

    # Verify latest full resume state
    # and both best checkpoints.

    plan, checkpoint = runner121.checkpoint_state(
        folder,
        retention121,
        cfg
    )

    assert plan["completed_epochs"] == item["epochs"]

    assert plan["protected"] == (
        manifest["protected_checkpoints"]
    )

    assert len(plan["protected"]) == 3

    history = checkpoint["history"]

    assert len(history) == item["epochs"]

    print("Latest resume state: PASS")
    print("Best clean checkpoint: PASS")
    print("Best challenge checkpoint: PASS")

    # Replay frozen stopping policy.

    state = trainer121.initial_selection()
    stopped = False

    for i, record in enumerate(history):

        assert not stopped

        assert int(record["epoch"]) == i + 1

        state, actions = runner121.update_adapter(
            trainer121,
            state,
            i,
            record["clean_nll"],
            record["challenge_nll"],
            api121["input_mode"]
        )

        stopped = bool(
            actions[api121["stop_key"]]
        )

    assert stopped

    print("Frozen early-stopping replay: PASS")

    best_clean = min(
        history,
        key=lambda x: (
            x["clean_nll"], x["epoch"]
        )
    )

    best_challenge = min(
        history,
        key=lambda x: (
            x["challenge_nll"], x["epoch"]
        )
    )

    assert (
        "best_clean_epoch_"
        f"{int(best_clean['epoch']) - 1:04d}.pth"
    ) in plan["protected"]

    assert (
        "best_challenge_epoch_"
        f"{int(best_challenge['epoch']) - 1:04d}.pth"
    ) in plan["protected"]

    # Verify presence and population size of
    # every epoch's selection predictions.

    predictions = folder / "selection_predictions"

    for epoch in range(item["epochs"]):

        clean_path = (
            predictions / f"epoch_{epoch:04d}_clean.csv"
        )

        challenge_path = (
            predictions / f"epoch_{epoch:04d}_challenge.csv"
        )

        clean_pred = pd.read_csv(clean_path)

        challenge_pred = pd.read_csv(challenge_path)

        assert len(clean_pred) == 445

        assert len(challenge_pred) == 1179

        assert clean_pred.file_id.is_unique

        assert challenge_pred.variant_id.is_unique

    print("All epoch selection prediction files: PASS")

    result = {
        "run_id": run_id,
        "seed": seed,
        "platform": "Kaggle",
        "completed_epochs": item["epochs"],
        "training_finished": True,
        "early_stopping_verified": True,
        "best_clean_epoch": best_clean["epoch"],
        "best_clean_nll": best_clean["clean_nll"],
        "best_challenge_epoch": best_challenge["epoch"],
        "best_challenge_nll": best_challenge[
            "challenge_nll"
        ],
        "challenge_macro_f1": best_challenge[
            "challenge_macro_f1"
        ],
        "total_training_seconds": sum(
            float(x["seconds"]) for x in history
        ),
        "remote_dataset": item["dataset"],
        "archive_sha256": item["sha256"],
        "drive_archive": str(archive),
        "fresh_cpu_runtime_recovery": True,
        "protected_checkpoints": plan["protected"],
        "fusion_predictions_complete": False,
        "test_data_accessed": False
    }

    runner121.atomic_json(
        OUT121 / f"{run_id}_recovery.json",
        result
    )

    results121.append(result)

    print("RUN RECOVERY: PASS")

    del checkpoint

# ------------------------------------------------------------
# 4. Permanent consolidated research evidence
# ------------------------------------------------------------

df121 = pd.DataFrame(results121)

assert len(df121) == 3
assert df121.completed_epochs.sum() == 28

summary121 = OUT121 / "convnext_t1_recovery_summary.csv"

runner121.atomic_csv(
    summary121,
    df121
)

report121 = {
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "verified_runs": 3,
    "verified_epochs": 28,
    "all_remote_archives_recovered": True,
    "all_drive_backups_verified": True,
    "all_stopping_rules_verified": True,
    "selection_prediction_files_verified": True,
    "gpu_resume_test_in_fresh_kaggle_session": False,
    "fusion_predictions_complete": False,
    "stage03_full_gate_passed": False,
    "test_data_accessed": False,
    "runs": results121
}

runner121.atomic_json(
    OUT121 / "recovery_report.json",
    report121
)

print("\nCONVNEXT BASELINE RECOVERY SUMMARY")

print(df121[[
    "seed",
    "completed_epochs",
    "best_challenge_nll",
    "challenge_macro_f1"
]].to_string(index=False))

print(
    "\nMean challenge Macro-F1:",
    df121.challenge_macro_f1.mean()
)

print(
    "Sample SD:",
    df121.challenge_macro_f1.std(ddof=1)
)

print(
    "Total training compute hours:",
    df121.total_training_seconds.sum() / 3600
)

print("\nPermanent backup folder:", OUT121)
print("Summary SHA256:", sha121(summary121))

print("\nSTATUS: CELL 121C COMPLETE")
print("KAGGLE BASELINE RECOVERY: 3/3 PASS")
print("GOOGLE DRIVE CHECKPOINT BACKUP: 3/3 PASS")
print("VERIFIED EPOCHS: 28")
print("EARLY STOPPING REPLAY: 3/3 PASS")
print("FUSION PREDICTIONS: PENDING")
print("FRESH KAGGLE GPU RESUME TEST: PENDING")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
