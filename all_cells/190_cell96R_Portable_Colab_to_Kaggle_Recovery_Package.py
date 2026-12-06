# ============================================================
# BI-EDE | Cell 96R
# Portable Colab-to-Kaggle Recovery Package
# CPU compatible | No model training
# ============================================================

import os
import json
import hashlib
import zipfile
import shutil
import torch

from pathlib import Path
from datetime import datetime, timezone
from google.colab import drive

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

HP = ROOT / "hyperparameter_pilot_v1"
PILOT = ROOT / "resolution_pilot_v1"

TRAINER = ROOT / (
    "trainer_preparation/20261130T123617_356696Z"
)

INTEGRATION = ROOT / (
    "gpu_integration/20261130T124016_249552Z"
)

REVISED = ROOT / (
    "revised_mask_policy/20261130T125129_459589Z"
)

FREEZE = ROOT / (
    "resolution_freeze/20261130T160718_243619Z"
)

FINAL = ROOT / (
    "final_integration/20261130T125407_838174Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)

    return h.hexdigest()

# ============================================================
# 1. Verify permanent research evidence
# ============================================================

expected_backups = {

    "BI-EDE_Cell88C_20261130T123617_356696Z.zip":
    "6d8d5996ad6d085958f132f722b68f6cbd4317774af1bc7bc1814bff04fa5c87",

    "BI-EDE_Cell89C_20261130T124016_249552Z.zip":
    "5afcad215ccd7a7c516bda01a484256e7343b05b05b4bf99297facbf72a43452",

    "BI-EDE_Cell91C_20261130T125129_459589Z.zip":
    "b086c07459f2f6cafa24c1e624d2d0ffa64eafb6655998c03ce6d61efd177e4d",

    "BI-EDE_Cell92C_20261130T125407_838174Z.zip":
    "191514dd840972b2f011f1d7989390d8eb888e23c57692e458e798003327afdd",

    "BI-EDE_Cell93C_Pilot_Evidence_20261130T160212_870063Z.zip":
    "f73d69e2b1c0a612d44056d41bb80efdd312a4376b93b8ae36ee2aa3b3d99bf6",

    "BI-EDE_Cell94C_20261130T160718_243619Z.zip":
    "1b9e92484594564853031dd600ca0eee7480ca7f5481670e7fd8987b8831f13f"
}

for name, expected in expected_backups.items():

    assert sha(ROOT / name) == expected, name

    print(name, "| PASS")

for folder in [
    TRAINER, INTEGRATION, REVISED, FINAL, FREEZE
]:

    cp = json.loads(
        (folder / "checkpoint.json").read_text()
    )

    for name, expected in cp["artifacts"].items():

        assert sha(folder / name) == expected

assert sha(
    HP / "frozen_search_plan.json"
) == (
    "1fdbde8b555648b38794025c8d75cb6bad"
    "2d0eb6981995b3ffa1dc06b59a6f8a"
)

assert sha(
    PILOT / "frozen_pilot_plan.json"
) == (
    "7f7cebdb49d6dec18c53148899b049578"
    "bc3b87197de1e7c3cffc1ae00fcf377"
)

print("\nPrevious research evidence: PASS")

# ============================================================
# 2. Recover actual saved checkpoint progress
# ============================================================

trial_names = [
    "HP01_T1_LR_1e-5",
    "HP02_T2_LAMBDA_0",
    "HP03_T3_LAMBDA_0.1",
    "HP04_T3_LAMBDA_0.5",
    "HP05_T3_LAMBDA_1.0"
]

progress = []

print("\nVERIFIED CHECKPOINT STATUS")

for trial in trial_names:

    folder = HP / trial
    pointer_path = folder / "latest.json"

    if not pointer_path.exists():

        progress.append({
            "trial": trial,
            "completed_epochs": 0,
            "next_epoch": 1,
            "status": "not_started"
        })

        print(trial, "| Not started")
        continue

    pointer = json.loads(
        pointer_path.read_text()
    )

    checkpoint_path = folder / pointer["filename"]

    assert checkpoint_path.resolve().is_relative_to(
        folder.resolve()
    )

    assert sha(checkpoint_path) == pointer["sha256"]

    # Only trusted, self-generated checkpoints.

    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    config = json.loads(
        (folder / "run_config.json").read_text()
    )

    assert ckpt["config"] == config

    assert config["search_plan_sha256"] == sha(
        HP / "frozen_search_plan.json"
    )

    for ref in ckpt["best_refs"].values():

        assert sha(
            folder / ref["filename"]
        ) == ref["sha256"]

    epochs = ckpt["epoch"] + 1

    assert len(ckpt["history"]) == epochs

    completion_path = folder / "completion.json"

    if completion_path.exists():

        complete = json.loads(
            completion_path.read_text()
        )

        assert epochs == 5

        for name, expected in complete[
            "artifacts"
        ].items():

            assert sha(folder / name) == expected

    progress.append({

        "trial": trial,

        "completed_epochs": epochs,

        "next_epoch": (
            epochs + 1 if epochs < 5 else None
        ),

        "latest_checkpoint": str(
            checkpoint_path.relative_to(ROOT)
        ),

        "checkpoint_sha256": pointer["sha256"],

        "status": (
            "complete" if completion_path.exists()
            else "resumable"
        )
    })

    print(
        trial,
        "|", epochs, "/5",
        "| Checkpoint: PASS"
    )

    del ckpt

completed = sum(
    r["completed_epochs"] for r in progress
)

assert completed == 9

print("Total recovered pilot epochs:", completed)

# ============================================================
# 3. Verify original 384px reference
# ============================================================

reference = PILOT / "resolution_384"

completion = json.loads(
    (reference / "completion.json").read_text()
)

assert completion["epochs_completed"] == 5

for name, expected in completion["artifacts"].items():

    assert sha(reference / name) == expected

print("Original T1 reference: PASS")

# ============================================================
# 4. Select portable research artifacts
# ============================================================

files = set()

def add_folder(folder):

    assert folder.exists(), folder

    for p in folder.rglob("*"):

        if (
            p.is_file()
            and "__pycache__" not in p.parts
            and not p.name.endswith(".tmp")
        ):

            files.add(p)

for folder in [

    TRAINER,
    INTEGRATION,
    REVISED,
    FINAL,
    FREEZE,
    HP,
    reference

]:

    add_folder(folder)

# Preserve resolution pilot metadata.
# Other resolution model binaries remain in Drive.

for p in PILOT.iterdir():

    if p.is_file() and not p.name.endswith(".tmp"):

        files.add(p)

# Preserve verified official pretrained weights.

import pandas as pd

weight_table = pd.read_csv(
    TRAINER / "pretrained_model_manifest.csv"
)

assert len(weight_table) == 3

for row in weight_table.itertuples():

    p = Path(row.weight_path)

    assert sha(p) == row.weight_sha256

    files.add(p)

# Include compact scientific evidence archives.

for name in expected_backups:

    files.add(ROOT / name)

migration_path = ROOT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

assert sha(migration_path) == (
    "c29eb0b34af79d6c043da896cdf7071c"
    "591d3ff2d48bd89dc926ce4f11719c86"
)

files.add(migration_path)

files = sorted(files)

assert all(
    p.resolve().is_relative_to(ROOT.resolve())
    for p in files
)

total_bytes = sum(
    p.stat().st_size for p in files
)

print("\nPACKAGE CONTENTS")

print("Files:", len(files))

print(
    "Uncompressed size GiB:",
    round(total_bytes / 1024**3, 3)
)

assert shutil.disk_usage(ROOT).free > (
    total_bytes + 1024**3
)

# ============================================================
# 5. Create transfer record
# ============================================================

transfer = {

    "cell": "96R",

    "run_id": RUN,

    "source_platform": "Google Colab",

    "intended_destination": "Kaggle",

    "migration_reason": "Colab GPU usage limit",

    "source_gpu": "Tesla T4",

    "completed_hyperparameter_pilot_epochs": completed,

    "total_new_pilot_epochs": 25,

    "remaining_pilot_epochs": 25 - completed,

    "trial_progress": progress,

    "selected_resolution": 384,

    "selected_backbone_lr": 1e-4,

    "final_lambda_selected": False,

    "definitive_runs_completed": 0,

    "cross_platform_gpu_resume_tested": False,

    "resume_boundary": "completed_epoch",

    "validation_cache_included": False,

    "validation_cache_rebuild_required": True,

    "development_datasets_required": [

        "mdmahamudulhanhv/bi-ede-source-development",

        "mdmahamudulhanhv/bi-ede-stage02-mask-recovery",

        "mdmahamudulhanhv/bi-ede-stage02-development-release"
    ],

    "original_notebook_cell95c_included": False,

    "test_data_access": "locked",

    "artifacts": {}
}

print("\nCalculating artifact hashes...")

for i, p in enumerate(files, 1):

    transfer["artifacts"][
        str(p.relative_to(ROOT))
    ] = sha(p)

    if i % 50 == 0:

        print(
            "Hashed:",
            i, "/", len(files),
            flush=True
        )

# ============================================================
# 6. Create verified portable ZIP
# ============================================================

backup = ROOT / (
    f"BI-EDE_Kaggle_Transfer_{RUN}.zip"
)

temp = ROOT / (
    f"BI-EDE_Kaggle_Transfer_{RUN}.tmp"
)

with zipfile.ZipFile(
    temp, "x", zipfile.ZIP_STORED,
    allowZip64=True
) as z:

    for i, p in enumerate(files, 1):

        z.write(
            p, str(p.relative_to(ROOT))
        )

        if i % 50 == 0:

            print(
                "Packaged:",
                i, "/", len(files),
                flush=True
            )

    z.writestr(
        "transfer_manifest.json",
        json.dumps(transfer, indent=4)
    )

print("\nVerifying ZIP artifacts...")

with zipfile.ZipFile(temp) as z:

    for i, (name, expected) in enumerate(
        transfer["artifacts"].items(), 1
    ):

        h = hashlib.sha256()

        with z.open(name) as f:

            for b in iter(
                lambda: f.read(1048576), b""
            ):

                h.update(b)

        assert h.hexdigest() == expected, name

        if i % 50 == 0:

            print(
                "Verified:",
                i, "/", len(files),
                flush=True
            )

    assert json.loads(
        z.read("transfer_manifest.json")
    ) == transfer

os.replace(temp, backup)

digest = sha(backup)

report_path = ROOT / (
    f"Cell96R_Transfer_Report_{RUN}.json"
)

report_path.write_text(
    json.dumps({

        "archive": str(backup),

        "archive_sha256": digest,

        "archive_size_bytes": backup.stat().st_size,

        "verified_artifacts": len(files),

        "completed_pilot_epochs": completed,

        "transfer_package_verified": True,

        "kaggle_upload_completed": False

    }, indent=4)
)

print("\nTransfer package:", backup)

print(
    "ZIP size MiB:",
    round(backup.stat().st_size / 1024**2, 2)
)

print("SHA256:", digest)
print("Transfer report:", report_path)

print("\nSTATUS: CELL 96R COMPLETE")
print("PORTABLE RECOVERY PACKAGE: PASS")
print("SAVED PILOT EPOCHS: 9/25")
print("REMAINING PILOT EPOCHS: 16")
print("KAGGLE UPLOAD: PENDING")
print("GPU RESUME: PENDING")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
