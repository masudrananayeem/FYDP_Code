# ============================================================
# BI-EDE | Cell 120C
# Definitive Training Runtime Restoration
# Exact cache recovery | Verified checkpoint recovery
# No retraining | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import importlib.util
import zipfile
import shutil
import platform
import kagglehub
import numpy as np
import pandas as pd
import torch
import torchvision
import PIL

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
PROTO104 = ROOT / "definitive_protocol_v1"
RUNNER104 = ROOT / "definitive_runner_v1"
RUNS120 = ROOT / "definitive_runs"

assert ROOT.is_dir()

# ------------------------------------------------------------
# 1. Runtime compatibility
# ------------------------------------------------------------

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

assert platform.python_version() == "3.13.16"
assert torch.__version__ == "2.14.1+cu130"
assert torchvision.__version__ == "0.29.1+cu130"
assert torch.cuda.get_device_name(0) == "Tesla T4"
assert torch.version.cuda == "13.0"

torch.cuda.set_device(0)

print("GPU runtime compatibility: PASS")
print("NumPy:", np.__version__)
print("Pillow:", PIL.__version__)

def sha103(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load_module103(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)

    sys.modules[name] = mod

    spec.loader.exec_module(mod)

    return mod

# ------------------------------------------------------------
# 2. Frozen protocol and allocation
# ------------------------------------------------------------

protocol_path120 = (
    PROTO104 / "frozen_training_protocol.json"
)

assert sha103(protocol_path120) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol103 = json.loads(
    protocol_path120.read_text()
)

allocation_path120 = (
    ROOT / "definitive_queue_v1"
    / "exclusive_platform_allocation.json"
)

assert sha103(allocation_path120) == (
    "0568f6dfc758f20766939978619af8922"
    "235c9db59660c78bcd706f9709e76e5"
)

print("Frozen protocol: PASS")
print("Exclusive allocation: PASS")

# ------------------------------------------------------------
# 3. Restore development datasets
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

owner120 = "mdmahamudulhanhv"

DATA103 = Path(kagglehub.dataset_download(
    f"{owner120}/bi-ede-source-development"
))

MASK103 = Path(kagglehub.dataset_download(
    f"{owner120}/bi-ede-stage02-mask-recovery"
)) / "development_masks/20261130T044749_526056Z"

BUNDLE120 = Path(kagglehub.dataset_download(
    f"{owner120}/bi-ede-stage02-development-release"
))

assert DATA103.name == "1"
assert BUNDLE120.name == "1"
assert MASK103.parents[1].name == "1"

POLICY103 = BUNDLE120 / "policy"
BG103 = BUNDLE120 / "backgrounds"

print("Development datasets: RECOVERED")

# ------------------------------------------------------------
# 4. Verify frozen input artifacts
# ------------------------------------------------------------

inputs103 = {}

for name, item in protocol103[
    "input_artifacts"
].items():

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha103(path) == item["sha256"], name

    inputs103[name] = path

print("Frozen executable inputs: PASS")

# ------------------------------------------------------------
# 5. Verify runner and retention backups
# ------------------------------------------------------------

backups120 = [
    (
        ROOT / (
            "BI-EDE_Cell104_Runner_"
            "20261130T202124_679129Z.zip"
        ),
        RUNNER104,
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
]

for archive, folder, expected in backups120:

    assert sha103(archive) == expected

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        for name in z.namelist():

            if name.endswith("/"):
                continue

            assert hashlib.sha256(
                z.read(name)
            ).hexdigest() == sha103(folder / name)

print("Permanent runner and retention: PASS")

# ------------------------------------------------------------
# 6. Restore trainer modules
# ------------------------------------------------------------

trainer103 = load_module103(
    "restored_trainer103",
    inputs103["trainer"]
)

paired103 = load_module103(
    "restored_paired103",
    inputs103["paired_pipeline"]
)

retention103 = load_module103(
    "restored_retention103",
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

runner104 = load_module103(
    "restored_runner104",
    RUNNER104 / "definitive_runner.py"
)

api104 = json.loads(
    (RUNNER104 / "selection_api.json").read_text()
)

registry103 = pd.read_csv(
    PROTO104 / "run_registry.csv"
)

assert len(registry103) == 30
assert registry103.run_id.is_unique

print("Trainer and registry restoration: PASS")

# ------------------------------------------------------------
# 7. Restore training population
# ------------------------------------------------------------

manifest103 = pd.read_csv(
    inputs103["revised_mask_manifest"]
)

train103 = manifest103[
    manifest103.proposed_split == "train"
].copy()

selection104 = manifest103[
    manifest103.proposed_split == "selection"
].copy()

banks120 = pd.read_csv(
    inputs103["background_bank_manifest"]
)

train_bg103 = banks120[
    banks120.bank == "train"
].copy()

schedule104 = pd.read_csv(
    inputs103["revised_challenge_schedule"]
)

schedule104 = schedule104[
    schedule104.file_id.isin(
        selection104.file_id
    )
].copy()

assert len(train103) == 1823
assert len(selection104) == 445
assert len(schedule104) == 1179
assert len(train_bg103) == 192

weights103 = torch.tensor(
    protocol103["class_weights"],
    dtype=torch.float32,
    device="cuda:0"
)

assert weights103.shape == (3,)

print("Development population: PASS")

# ------------------------------------------------------------
# 8. Recover ORIGINAL exact validation cache
# ------------------------------------------------------------

archive120 = ROOT / (
    "BI-EDE_Exact_Validation_Cache_"
    "20261130T210900_430767Z.zip"
)

assert sha103(archive120) == (
    "86e916249ae791455f2034927ab422aabb"
    "37e9e4a84d5d05cf4a08f44ce39d9c"
)

CACHE120 = Path(
    "/content/BI-EDE/validation_cache/"
    "20261130T160718_243619Z"
)

CACHE120.mkdir(
    parents=True, exist_ok=True
)

assert shutil.disk_usage("/content").free > 4 * 1024**3

cache_manifest120 = json.loads(
    inputs103["cache_manifest"].read_text()
)

with zipfile.ZipFile(archive120) as z:

    for name, count in [
        ("selection_clean", 445),
        ("selection_challenge", 1179)
    ]:

        records = cache_manifest120["datasets"]

        record = (
            records[name]
            if isinstance(records, dict)
            else next(
                r for r in records
                if r["name"] == name
            )
        )

        folder = CACHE120 / name
        folder.mkdir(exist_ok=True)

        for filename, expected in [
            ("images.npy", record["images_sha256"]),
            (
                "metadata.json",
                record["metadata_sha256"]
            )
        ]:

            destination = folder / filename

            if (
                destination.is_file()
                and sha103(destination) == expected
            ):

                continue

            temporary = folder / (
                filename + ".restoring"
            )

            with z.open(
                f"{name}/{filename}"
            ) as source:

                with open(temporary, "wb") as target:

                    shutil.copyfileobj(
                        source, target,
                        length=1024 * 1024
                    )

            assert sha103(temporary) == expected

            temporary.replace(destination)

        array = np.load(
            folder / "images.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        assert array.shape == (
            count, 3, 384, 384
        )

        assert array.dtype == np.float32

        del array

        print(name, "| EXACT SHA256 MATCH")

# Verify original cache loader against permanent backup.

cache_code120 = (
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
    / "fixed_evaluation_cache.py"
)

cache_backup120 = ROOT / (
    "BI-EDE_Cell94C_"
    "20261130T160718_243619Z.zip"
)

assert sha103(cache_backup120) == (
    "1b9e92484594564853031dd600ca0eee7"
    "480ca7f5481670e7fd8987b8831f13f"
)

with zipfile.ZipFile(cache_backup120) as z:

    matches = [
        n for n in z.namelist()
        if Path(n).name == "fixed_evaluation_cache.py"
    ]

    assert len(matches) == 1

    assert hashlib.sha256(
        z.read(matches[0])
    ).hexdigest() == sha103(cache_code120)

cachelib120 = load_module103(
    "restored_cachelib120",
    cache_code120
)

clean104 = cachelib120.FixedEvaluationCache(
    CACHE120 / "selection_clean"
)

challenge104 = cachelib120.FixedEvaluationCache(
    CACHE120 / "selection_challenge"
)

assert len(clean104) == 445
assert len(challenge104) == 1179

print("Original validation cache: 2/2 PASS")

# ------------------------------------------------------------
# 9. Restore original model builder
# ------------------------------------------------------------

wm120 = pd.read_csv(
    inputs103["pretrained_model_manifest"]
)

for row in wm120.itertuples(index=False):

    assert sha103(
        Path(row.weight_path)
    ) == str(row.weight_sha256)

print("Official pretrained weights: PASS")

def build103(config):

    trainer103.set_seed(
        int(config["seed"])
    )

    row = wm120.loc[
        wm120.backbone == config["backbone"]
    ].iloc[0]

    model = trainer103.make_model(
        config["backbone"],
        int(config["seed"]),
        Path(row.weight_path),
        str(row.weight_sha256)
    ).to("cuda:0")

    optimizer = trainer103.make_optimizer(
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

    return model, optimizer, scheduler, scaler

# ------------------------------------------------------------
# 10. Verify existing definitive checkpoints
# ------------------------------------------------------------

recovery120 = []

for seed in [42, 123]:

    run_id = (
        f"T1__mobilenet_v3_small__seed{seed}"
    )

    row = registry103.loc[
        registry103.run_id == run_id
    ].iloc[0]

    cfg_path = PROTO104 / row.config_path

    assert sha103(cfg_path) == row.config_sha256

    cfg = json.loads(cfg_path.read_text())

    plan, ckpt = runner104.checkpoint_state(
        RUNS120 / run_id,
        retention103,
        cfg
    )

    expected_epochs = 11 if seed == 42 else 8

    assert plan["completed_epochs"] == (
        expected_epochs
    )

    state = trainer103.initial_selection()
    stopped = False

    for i, record in enumerate(ckpt["history"]):

        assert not stopped

        state, actions = runner104.update_adapter(
            trainer103,
            state,
            i,
            record["clean_nll"],
            record["challenge_nll"],
            api104["input_mode"]
        )

        stopped = bool(
            actions[api104["stop_key"]]
        )

    assert stopped == (seed == 42)

    recovery120.append({
        "run_id": run_id,
        "completed_epochs": expected_epochs,
        "training_finished": stopped,
        "protected_checkpoints": plan["protected"]
    })

    print(
        run_id,
        "| Verified epochs:", expected_epochs,
        "| Finished:", stopped
    )

    del ckpt

print("All 19 previous epochs: VERIFIED")

# ------------------------------------------------------------
# 11. Controlled stale writer lock recovery
# ------------------------------------------------------------

lock120 = RUNS120 / ".active_writer"

live_path120 = (
    RUNS120 / "run_registry_live.csv"
)

live120 = pd.read_csv(live_path120)

if lock120.exists():

    old_lock120 = json.loads(
        lock120.read_text()
    )

    assert old_lock120["run_id"] == (
        "T1__mobilenet_v3_small__seed123"
    )

    assert old_lock120["started_utc"] == (
        "2026-11-30T21:49:14.337552+00:00"
    )

    print("\nPrevious writer lock found.")

    confirmation120 = input(
        "Is the OLD Colab GPU runtime fully "
        "terminated? Type YES to confirm: "
    ).strip()

    assert confirmation120 == "YES", (
        "Recovery stopped. Lock unchanged."
    )

    stamp120 = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    OUT120 = (
        ROOT / "runtime_recovery" / stamp120
    )

    OUT120.mkdir(
        parents=True, exist_ok=False
    )

    lock_sha120 = sha103(lock120)
    registry_sha120 = sha103(live_path120)

    shutil.copy2(
        lock120,
        OUT120 / "archived_writer_lock.json"
    )

    shutil.copy2(
        live_path120,
        OUT120 / "registry_before.csv"
    )

    assert sha103(
        OUT120 / "archived_writer_lock.json"
    ) == lock_sha120

    assert sha103(
        OUT120 / "registry_before.csv"
    ) == registry_sha120

    idx = live120.run_id == old_lock120["run_id"]

    assert idx.sum() == 1

    assert live120.loc[
        idx, "completed_epochs"
    ].iloc[0] == 8

    assert live120.loc[
        idx, "status"
    ].iloc[0] in ["RUNNING", "PAUSED"]

    assert not (
        (live120.status == "RUNNING") & ~idx
    ).any()

    live120.loc[idx, "status"] = "PAUSED"

    assert sha103(lock120) == lock_sha120
    assert sha103(live_path120) == registry_sha120

    runner104.atomic_csv(
        live_path120,
        live120
    )

    assert sha103(lock120) == lock_sha120

    lock120.unlink()

    shutil.copy2(
        live_path120,
        OUT120 / "registry_after.csv"
    )

    runner104.atomic_json(
        OUT120 / "recovery_report.json",
        {
            "old_runtime_termination_confirmed": True,
            "archived_lock_sha256": lock_sha120,
            "verified_epochs": 19,
            "next_epoch": 9,
            "checkpoint_files_deleted": 0,
            "recovered_runs": recovery120
        }
    )

    print("Stale writer lock: ARCHIVED AND RELEASED")

else:

    print("Stale writer lock: ALREADY ABSENT")

assert not lock120.exists()

assert not (
    pd.read_csv(live_path120).status == "RUNNING"
).any()

# ------------------------------------------------------------
# 12. Final readiness
# ------------------------------------------------------------

required120 = [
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

assert all(
    name in globals()
    for name in required120
)

print("\nSTATUS: CELL 120C COMPLETE")
print("GPU RUNTIME: PASS")
print("FROZEN PROTOCOL: PASS")
print("EXCLUSIVE ALLOCATION: PASS")
print("ORIGINAL VALIDATION CACHE: 2/2 PASS")
print("VERIFIED PREVIOUS EPOCHS: 19")
print("WRITER LOCK: CLEAR")
print("CELL 105R VARIABLES: RESTORED")
print("MOBILENET SEED42: FINISHED")
print("MOBILENET SEED123: READY FOR EPOCH 9")
print("CHECKPOINT FILES DELETED: 0")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
