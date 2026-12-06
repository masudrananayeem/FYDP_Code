# ============================================================
# BI-EDE | Cell 115K
# Dual-GPU Definitive Training
# Two independent ConvNeXt-Tiny runs
# Actual remote checkpoint verification
# ============================================================

import os
import sys
import json
import hashlib
import subprocess
import shutil
import time
import torch

from pathlib import Path
from datetime import datetime, timezone

WORK = Path("/kaggle/working")

assert torch.cuda.device_count() == 2
assert os.environ.get("KAGGLE_API_TOKEN")
assert shutil.which("kaggle")
assert shutil.disk_usage(WORK).free > 8 * 1024**3

# ------------------------------------------------------------
# 1. Verify exclusive platform allocation
# ------------------------------------------------------------

allocation115 = {
    "protocol_sha256": sha109(
        PROTO / "frozen_training_protocol.json"
    ),
    "colab_run_ids": sorted(
        registry109.loc[
            registry109.backbone != "convnext_tiny",
            "run_id"
        ].tolist()
    ),
    "kaggle_run_ids": sorted(
        registry109.loc[
            registry109.backbone == "convnext_tiny",
            "run_id"
        ].tolist()
    ),
    "colab_backbones": [
        "mobilenet_v3_small",
        "efficientnet_b0"
    ],
    "kaggle_backbones": ["convnext_tiny"],
    "colab_total_runs": 21,
    "kaggle_total_runs": 9,
    "duplicate_run_ids": 0,
    "cross_platform_checkpoint_resume": False,
    "runtime_difference_documented": True,
    "test_data_locked": True
}

allocation_sha115 = hashlib.sha256(
    json.dumps(
        allocation115,
        indent=2,
        default=str
    ).encode()
).hexdigest()

assert allocation_sha115 == (
    "0568f6dfc758f20766939978619af8922"
    "235c9db59660c78bcd706f9709e76e5"
)

print("Exclusive allocation SHA256: PASS")

# ------------------------------------------------------------
# 2. Independent GPU worker assignments
# ------------------------------------------------------------

BASE115 = WORK / "BI-EDE_Definitive_Kaggle"

assert not BASE115.exists(), (
    "Existing Kaggle definitive artifacts found. "
    "Recovery required; do not overwrite."
)

BASE115.mkdir()

stamp115 = datetime.now(timezone.utc).strftime(
    "%Y%m%d-%H%M%S"
)

assignments115 = [
    {
        "gpu": 0,
        "seed": 42,
        "run_id": "T1__convnext_tiny__seed42",
        "remote": (
            "mdmahamudulhanhv/"
            f"bi-ede-cnext-t1-s42-{stamp115}"
        )
    },
    {
        "gpu": 1,
        "seed": 123,
        "run_id": "T1__convnext_tiny__seed123",
        "remote": (
            "mdmahamudulhanhv/"
            f"bi-ede-cnext-t1-s123-{stamp115}"
        )
    }
]

assert all(
    row["run_id"] in allocation115["kaggle_run_ids"]
    for row in assignments115
)

(BASE115 / "exclusive_platform_allocation.json").write_text(
    json.dumps(allocation115, indent=2)
)

(BASE115 / "worker_assignments.json").write_text(
    json.dumps(assignments115, indent=2)
)

# ------------------------------------------------------------
# 3. Permanent worker configuration
# ------------------------------------------------------------

settings115 = {
    "research_root": str(ROOT),
    "protocol_root": str(PROTO),
    "data_root": str(DATA),
    "mask_root": str(MASK_RUN),
    "policy_root": str(POLICY),
    "background_root": str(BG),
    "cache_root": str(CACHE112),
    "weight_path": str(WEIGHT112),
    "weight_sha256": WEIGHT_SHA112,
    "protocol_sha256": allocation115["protocol_sha256"],
    "inputs": {
        name: str(path)
        for name, path in inputs109.items()
    },
    "max_new_epochs": 1
}

settings_path115 = BASE115 / "worker_settings.json"

settings_path115.write_text(
    json.dumps(settings115, indent=2)
)

# ------------------------------------------------------------
# 4. Independent training worker source
# ------------------------------------------------------------

worker_source115 = r'''
import os
import sys
import json
import time
import shutil
import hashlib
import zipfile
import platform
import subprocess
import tempfile
import importlib.util

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import torch
import torchvision
import numpy as np
import PIL

BASE = Path(sys.argv[1])
GPU = int(sys.argv[2])

S = json.loads(
    (BASE / "worker_settings.json").read_text()
)

ASSIGN = json.loads(
    (BASE / "worker_assignments.json").read_text()
)[GPU]

ROOT = Path(S["research_root"])
PROTO = Path(S["protocol_root"])

RUN_ID = ASSIGN["run_id"]
SEED = ASSIGN["seed"]
HANDLE = ASSIGN["remote"]

WORKER = BASE / f"gpu_{GPU}"

WORKER.mkdir(exist_ok=False)

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)

    sys.modules[name] = mod

    spec.loader.exec_module(mod)

    return mod

def write_json(path, obj):

    path.write_text(
        json.dumps(obj, indent=2, default=str)
    )

# Each process sees exactly ONE physical GPU.

assert torch.cuda.device_count() == 1

torch.cuda.set_device(0)

DEVICE = torch.device("cuda:0")

print("Physical GPU assignment:", GPU, flush=True)
print("Visible GPU count: 1", flush=True)
print("Run:", RUN_ID, flush=True)
print("Remote backup:", HANDLE, flush=True)

protocol_path = (
    PROTO / "frozen_training_protocol.json"
)

assert sha(protocol_path) == S["protocol_sha256"]

protocol = json.loads(
    protocol_path.read_text()
)

registry = pd.read_csv(
    PROTO / "run_registry.csv"
)

row = registry[
    registry.run_id == RUN_ID
].iloc[0]

cfg_path = PROTO / row.config_path

assert sha(cfg_path) == row.config_sha256

cfg = json.loads(cfg_path.read_text())

assert cfg["regime"] == "T1"
assert cfg["backbone"] == "convnext_tiny"
assert cfg["seed"] == SEED

assert cfg["epochs"] == 25
assert cfg["batch_size"] == 16
assert cfg["resolution"] == 384

inputs = {
    name: Path(path)
    for name, path in S["inputs"].items()
}

for name, path in inputs.items():

    assert sha(path) == (
        protocol["input_artifacts"][name]["sha256"]
    )

trainer = load(
    "trainer_worker",
    inputs["trainer"]
)

paired = load(
    "paired_worker",
    inputs["paired_pipeline"]
)

retention = load(
    "retention_worker",
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

runner = load(
    "runner_worker",
    ROOT / "definitive_runner_v1"
    / "definitive_runner.py"
)

cachelib = load(
    "cache_worker",
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
    / "fixed_evaluation_cache.py"
)

api = json.loads(
    (
        ROOT / "definitive_runner_v1"
        / "selection_api.json"
    ).read_text()
)

manifest = pd.read_csv(
    inputs["revised_mask_manifest"]
)

train = manifest[
    manifest.proposed_split == "train"
].copy()

selection = manifest[
    manifest.proposed_split == "selection"
].copy()

banks = pd.read_csv(
    inputs["background_bank_manifest"]
)

train_bg = banks[
    banks.bank == "train"
].copy()

schedule = pd.read_csv(
    inputs["revised_challenge_schedule"]
)

schedule = schedule[
    schedule.file_id.isin(selection.file_id)
].copy()

assert len(train) == 1823
assert len(selection) == 445
assert len(schedule) == 1179

dataset = paired.FallbackPairedDataset(
    train,
    train_bg,
    Path(S["data_root"]),
    Path(S["mask_root"]),
    Path(S["policy_root"]),
    Path(S["background_root"]),
    regime="T1",
    size=384,
    seed=SEED,
    verify_files=True
)

clean = cachelib.FixedEvaluationCache(
    Path(S["cache_root"]) / "selection_clean"
)

challenge = cachelib.FixedEvaluationCache(
    Path(S["cache_root"]) / "selection_challenge"
)

weights = torch.tensor(
    protocol["class_weights"],
    dtype=torch.float32,
    device=DEVICE
)

assert sha(Path(S["weight_path"])) == (
    S["weight_sha256"]
)

def build(config):

    trainer.set_seed(
        int(config["seed"])
    )

    model = trainer.make_model(
        config["backbone"],
        int(config["seed"]),
        Path(S["weight_path"]),
        S["weight_sha256"]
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

    return model, optimizer, scheduler, scaler

runtime = {
    "platform": "Kaggle",
    "physical_gpu_assignment": GPU,
    "visible_gpu_count": 1,
    "gpu": torch.cuda.get_device_name(0),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "numpy": np.__version__,
    "pillow": PIL.__version__,
    "cuda": torch.version.cuda,
    "run_id": RUN_ID
}

write_json(
    WORKER / "runtime.json",
    runtime
)

# ------------------------------------------------------------
# Actual definitive epoch
# ------------------------------------------------------------

print("\nDEFINITIVE TRAINING START", flush=True)

started = time.time()

result = runner.run_definitive(
    root=WORKER,
    config=cfg,
    config_sha=row.config_sha256,
    registry=registry,
    trainer=trainer,
    retention=retention,
    objective=paired.paired_objective,
    dataset=dataset,
    clean_dataset=clean,
    challenge_dataset=challenge,
    selection=selection,
    schedule=schedule,
    build_model=build,
    weights=weights,
    selection_api=api,
    max_new_epochs=S["max_new_epochs"]
)

training_ended = time.time()

assert result["completed_epochs"] == 1

RUN = (
    WORKER / "definitive_runs" / RUN_ID
)

plan = retention.retention_plan(
    RUN,
    expected_config=cfg
)

assert plan["completed_epochs"] == 1
assert len(plan["protected"]) == 3

print(
    "Actual definitive checkpoint: PASS",
    flush=True
)

# ------------------------------------------------------------
# Package actual checkpoint for remote recovery
# ------------------------------------------------------------

UPLOAD = WORKER / "remote_upload"

UPLOAD.mkdir()

metadata = {
    "title": (
        f"BI-EDE ConvNeXt T1 Seed {SEED} Checkpoint"
    ),
    "id": HANDLE,
    "licenses": [{"name": "other"}],
    "description": (
        "Private thesis recovery artifacts. "
        "No public redistribution license granted."
    )
}

write_json(
    UPLOAD / "dataset-metadata.json",
    metadata
)

# Opaque binary archive preserves nested files
# without relying on Kaggle's folder extraction.

archive = UPLOAD / "checkpoint_bundle.bin"

files = {
    str(p.relative_to(RUN)): p
    for p in RUN.rglob("*")
    if p.is_file()
}

artifact_hashes = {
    name: sha(path)
    for name, path in files.items()
}

backup_manifest = {
    "run_id": RUN_ID,
    "completed_epochs": 1,
    "protocol_sha256": S["protocol_sha256"],
    "config_sha256": row.config_sha256,
    "artifact_hashes": artifact_hashes,
    "protected_checkpoints": plan["protected"],
    "runtime": runtime,
    "test_data_accessed": False
}

with zipfile.ZipFile(
    archive, "x", zipfile.ZIP_STORED
) as z:

    for name, path in files.items():

        z.write(path, f"run/{name}")

    z.writestr(
        "backup_manifest.json",
        json.dumps(backup_manifest, indent=2)
    )

    for name in [
        "worker.py",
        "worker_settings.json",
        "worker_assignments.json",
        "exclusive_platform_allocation.json"
    ]:

        z.write(BASE / name, f"recovery/{name}")

with zipfile.ZipFile(archive) as z:

    assert z.testzip() is None

    for name, expected in artifact_hashes.items():

        h = hashlib.sha256()

        with z.open(f"run/{name}") as f:

            for chunk in iter(
                lambda: f.read(1024 * 1024), b""
            ):
                h.update(chunk)

        assert h.hexdigest() == expected

archive_sha = sha(archive)

print("Backup SHA256:", archive_sha, flush=True)

print(
    "Backup size MiB:",
    round(archive.stat().st_size / 1024**2, 2),
    flush=True
)

print("Uploading actual checkpoint...", flush=True)

# Create private dataset; never pass --public.

subprocess.run(
    [
        "kaggle", "datasets", "create",
        "-p", str(UPLOAD), "-t"
    ],
    check=True,
    timeout=1800
)

# ------------------------------------------------------------
# Download and verify actual remote checkpoint
# ------------------------------------------------------------

remote_verified = False

for attempt in range(1, 16):

    with tempfile.TemporaryDirectory(
        dir=WORKER
    ) as tmp:

        destination = Path(tmp)

        response = subprocess.run(
            [
                "kaggle", "datasets", "download",
                HANDLE,
                "-p", str(destination),
                "--unzip", "-o", "-q"
            ],
            timeout=1800
        )

        matches = list(
            destination.rglob(
                "checkpoint_bundle.bin"
            )
        )

        if (
            response.returncode == 0
            and len(matches) == 1
            and sha(matches[0]) == archive_sha
        ):

            remote_verified = True
            break

    print(
        "Remote verification attempt:", attempt,
        flush=True
    )

    time.sleep(15)

assert remote_verified, (
    "Remote verification failed. "
    "Local checkpoint preserved."
)

report = {
    "run_id": RUN_ID,
    "gpu": GPU,
    "completed_epochs": 1,
    "definitive_experiment": True,
    "training_started_unix": started,
    "training_ended_unix": training_ended,
    "training_wall_seconds": (
        training_ended - started
    ),
    "remote_dataset": HANDLE,
    "remote_archive_sha256": archive_sha,
    "remote_checkpoint_verified": True,
    "protected_checkpoints": plan["protected"],
    "local_checkpoints_deleted": 0,
    "metrics": result["last_epoch"],
    "runtime": runtime,
    "test_data_accessed": False
}

write_json(
    WORKER / "worker_report.json",
    report
)

print("\nACTUAL REMOTE CHECKPOINT: PASS", flush=True)
print("Run:", RUN_ID, flush=True)
print("Completed epoch: 1/25", flush=True)
print("Remote dataset:", HANDLE, flush=True)
print("WORKER COMPLETE", flush=True)
'''

worker_path115 = BASE115 / "worker.py"

compile(
    worker_source115,
    str(worker_path115),
    "exec"
)

worker_path115.write_text(
    worker_source115
)

print("Worker source syntax: PASS")

# ------------------------------------------------------------
# 5. Launch both workers simultaneously
# ------------------------------------------------------------

visible115 = os.environ.get(
    "CUDA_VISIBLE_DEVICES", "0,1"
)

gpu_ids115 = visible115.split(",")

assert len(gpu_ids115) == 2

processes115 = {}
logs115 = {}

for item in assignments115:

    gpu = item["gpu"]

    env = os.environ.copy()

    env["CUDA_VISIBLE_DEVICES"] = (
        gpu_ids115[gpu].strip()
    )

    env["PYTHONUNBUFFERED"] = "1"

    log_path = BASE115 / f"gpu_{gpu}.log"

    log = open(log_path, "w")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(worker_path115),
            str(BASE115),
            str(gpu)
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT
    )

    logs115[gpu] = log

    processes115[gpu] = proc

    print(
        "STARTED GPU", gpu,
        "|", item["run_id"],
        "| PID:", proc.pid,
        flush=True
    )

    print("Backup destination:", item["remote"])

# ------------------------------------------------------------
# 6. Stream both worker logs
# ------------------------------------------------------------

readers115 = {
    gpu: open(BASE115 / f"gpu_{gpu}.log", "r")
    for gpu in processes115
}

try:

    while True:

        for gpu, reader in readers115.items():

            for line in reader:

                print(
                    f"[GPU {gpu}] {line.rstrip()}",
                    flush=True
                )

        if all(
            proc.poll() is not None
            for proc in processes115.values()
        ):

            break

        time.sleep(5)

except KeyboardInterrupt:

    for proc in processes115.values():

        if proc.poll() is None:

            proc.terminate()

    for proc in processes115.values():

        proc.wait()

    raise

finally:

    for reader in readers115.values():
        reader.close()

    for log in logs115.values():
        log.close()

exit_codes115 = {
    gpu: proc.returncode
    for gpu, proc in processes115.items()
}

print("\nWorker exit codes:", exit_codes115)

assert all(
    code == 0
    for code in exit_codes115.values()
), "Worker failure. Preserve all checkpoint files."

# ------------------------------------------------------------
# 7. Verify both definitive epoch records
# ------------------------------------------------------------

reports115 = []

for gpu in [0, 1]:

    path = (
        BASE115 / f"gpu_{gpu}"
        / "worker_report.json"
    )

    assert path.is_file()

    report = json.loads(path.read_text())

    assert report["completed_epochs"] == 1

    assert report["remote_checkpoint_verified"]

    reports115.append(report)

overlap115 = max(
    0.0,
    min(
        r["training_ended_unix"]
        for r in reports115
    )
    - max(
        r["training_started_unix"]
        for r in reports115
    )
)

assert overlap115 > 0

summary115 = {
    "workers": reports115,
    "worker_training_window_overlap_seconds": overlap115,
    "remote_checkpoints_verified": 2,
    "definitive_epochs_completed": 2,
    "definitive_runs_completed": 0,
    "checkpoint_pruning_enabled": False,
    "test_data_accessed": False
}

summary_path115 = (
    BASE115 / "cell115k_summary.json"
)

summary_path115.write_text(
    json.dumps(summary115, indent=2)
)

print("\nDUAL GPU DEFINITIVE TRAINING SUMMARY")

for report in reports115:

    metrics = report["metrics"]

    print("\nRun:", report["run_id"])

    print(
        "Training wall seconds:",
        round(report["training_wall_seconds"], 2)
    )

    print("Clean NLL:", metrics["clean_nll"])
    print("Challenge NLL:", metrics["challenge_nll"])

    print(
        "Challenge Macro-F1:",
        metrics["challenge_macro_f1"]
    )

    print(
        "Remote checkpoint:",
        report["remote_dataset"]
    )

    print(
        "Remote checkpoint SHA256:",
        report["remote_archive_sha256"]
    )

print(
    "\nWorker training window overlap seconds:",
    round(overlap115, 2)
)

print("Summary:", summary_path115)
print("Summary SHA256:", sha109(summary_path115))

print("\nSTATUS: CELL 115K COMPLETE")
print("CONCURRENT WORKERS: 2/2 PASS")
print("ACTUAL DEFINITIVE EPOCHS: 2 VERIFIED")
print("REMOTE MODEL CHECKPOINTS: 2/2 PASS")
print("KAGGLE DEFINITIVE RUNS COMPLETE: 0/9")
print("CHECKPOINT PRUNING: DISABLED")
print("TEST DATA: LOCKED")
