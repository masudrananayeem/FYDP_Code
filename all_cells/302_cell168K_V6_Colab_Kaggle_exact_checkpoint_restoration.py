# ============================================================
# BI-EDE | Cell 168K
# V6 Colab -> Kaggle exact checkpoint restoration
# Two isolated GPU processes
# No definitive training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import zipfile
import shutil
import subprocess

import torch
import kagglehub
import pandas as pd

OUT = Path("/kaggle/working/BI-EDE_V6_Preflight")
OUT.mkdir(parents=True, exist_ok=True)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

BUNDLE_SHA = (
    "7c512a479331dd67b87dc80fbbe2a1b28"
    "b5aaa00a02913273e1ed3eb51f274f1"
)

INVENTORY_SHA = (
    "ed7e39ffa4515861e795ae5618be1323ea"
    "b2a8df912c5a4e06ba17bc6aaa72ee"
)

V5_SHA = (
    "8457583a67d5d69c95184323946a47afd"
    "f98ee67bfae11d1b6fc13fb03a5c321"
)

GATE_SHA = (
    "06f1846e0f6fa1d78a3e84b56c2fc2d4"
    "b22ec70a081c39fb851164a211da7e79"
)

RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-v6-colab-handoff-ed7e39ff"
)

# ------------------------------------------------------------
# 1. Integrity utilities
# ------------------------------------------------------------

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def member_sha(z, name):

    h = hashlib.sha256()

    with z.open(name) as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def atomic_json(path, obj):

    tmp = path.with_suffix(".partial")

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(tmp, path)

    assert json.loads(path.read_text()) == obj

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

print("GPU 0:", torch.cuda.get_device_name(0))
print("GPU 1:", torch.cuda.get_device_name(1))

# ------------------------------------------------------------
# 2. Verify previous Kaggle attachment preflight
# ------------------------------------------------------------

PREFLIGHT = OUT / "cell165k_auto_attachment.json"

assert sha(PREFLIGHT) == (
    "017eabd0007d60227ac1b23e558689b8e"
    "b6ba49aeb0a6a8361e87d82b7f97e9c"
)

previous = json.loads(PREFLIGHT.read_text())

assert previous["attachment_preflight_passed"]
assert previous["datasets_attached"] == 7
assert previous["stage03_gate_sha256"] == GATE_SHA

paths = {
    key: Path(value)
    for key, value in previous["dataset_paths"].items()
}

assert all(
    p.is_dir() for p in paths.values()
)

ROOT = paths["definitive_transfer"]
PROTO = ROOT / "definitive_protocol_v1"

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = json.loads(
    (PROTO / "frozen_training_protocol.json").read_text()
)

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

print("Previous Kaggle preflight: PASS")
print("Frozen protocol: PASS")

# ------------------------------------------------------------
# 3. Attach new private V6 handoff dataset
# ------------------------------------------------------------

print("\nConnecting V6 transfer dataset...")

TRANSFER = Path(
    kagglehub.dataset_download(
        HANDLE + "/versions/1"
    )
)

matches = list(
    TRANSFER.rglob("v6_transfer_bundle.bin")
)

assert len(matches) == 1

BUNDLE = matches[0]

assert sha(BUNDLE) == BUNDLE_SHA

print("V6 private dataset attachment: PASS")
print("Transfer bundle SHA256: PASS")

# ------------------------------------------------------------
# 4. Verify complete transfer manifest
# ------------------------------------------------------------

CHECKPOINTS = OUT / "source_checkpoints"
CHECKPOINTS.mkdir(exist_ok=True)

with zipfile.ZipFile(BUNDLE) as z:

    names = z.namelist()

    assert len(names) == len(set(names))

    plan = json.loads(
        z.read("v6_transfer_manifest.json")
    )

    assert plan["version"] == "V6"
    assert plan["protocol_sha256"] == PSHA

    assert plan["source_inventory_sha256"] == (
        INVENTORY_SHA
    )

    assert plan["supersedes_allocation_sha256"] == (
        V5_SHA
    )

    assert plan["stage03_gate_sha256"] == GATE_SHA
    assert plan["stage04_runner_sha256"] == RUNNER_SHA

    assert plan["completed_runs"] == 26
    assert plan["remaining_runs"] == 4

    assert plan["old_workers_stopped_user_confirmed"]
    assert plan["training_configuration_changed"] is False

    assert plan["test_data_accessed"] is False

    assert set(names) == (
        set(plan["artifact_hashes"])
        | {"v6_transfer_manifest.json"}
    )

    for name, expected in plan["artifact_hashes"].items():

        assert member_sha(z, name) == expected

    assert member_sha(
        z, "evidence/checkpoint_inventory.json"
    ) == INVENTORY_SHA

    assert member_sha(
        z, "evidence/exclusive_allocation_v5.json"
    ) == V5_SHA

    assert member_sha(
        z, "evidence/stage03_release_gate.json"
    ) == GATE_SHA

    assert member_sha(
        z, "code/definitive_runner_stage04.py"
    ) == RUNNER_SHA

    assert member_sha(
        z, "protocol/frozen_training_protocol.json"
    ) == PSHA

    assert len(plan["checkpoints"]) == 4

    remaining_ids = [
        r["run_id"] for r in plan["checkpoints"]
    ]

    assert len(set(remaining_ids)) == 4

    assert set(remaining_ids).isdisjoint(
        plan["completed_run_ids"]
    )

    assert (
        set(remaining_ids)
        | set(plan["completed_run_ids"])
    ) == set(registry.run_id)

    assert plan["gpu_queues"] == {

        "0": [
            "T3__convnext_tiny__seed123",
            "T3__convnext_tiny__seed2026"
        ],

        "1": [
            "T4__efficientnet_b0__seed123",
            "T4__efficientnet_b0__seed2026"
        ]
    }

    pending = []

    for item in plan["checkpoints"]:

        if item["bundle_member"] is None:

            assert item["completed_epochs"] == 0
            assert item["next_epoch"] == 1
            assert item["archive_sha256"] is None

            continue

        run_id = item["run_id"]

        destination = CHECKPOINTS / f"{run_id}.zip"

        if not destination.exists():

            partial = destination.with_suffix(".partial")

            with z.open(item["bundle_member"]) as source:

                with open(partial, "wb") as target:

                    shutil.copyfileobj(
                        source,
                        target,
                        length=1024 * 1024
                    )

            assert sha(partial) == item["archive_sha256"]

            os.replace(partial, destination)

        assert sha(destination) == item["archive_sha256"]

        pending.append({
            **item,
            "local_archive": str(destination)
        })

assert len(pending) == 2

assert {
    r["run_id"]: r["completed_epochs"]
    for r in pending
} == {

    "T3__convnext_tiny__seed123": 10,

    "T4__efficientnet_b0__seed123": 5
}

print("Transfer manifest: PASS")
print("All bundled artifact hashes: PASS")
print("Exclusive run assignments: PASS")
print("Resume archives: 2/2 PASS")

# ------------------------------------------------------------
# 5. Verify original trainer and pretrained weights manifest
# ------------------------------------------------------------

TRAINER_DIR = (
    ROOT /
    "trainer_preparation/20261130T123617_356696Z"
)

TRAINER_PATH = TRAINER_DIR / "trainer_core.py"

WEIGHT_MANIFEST = (
    TRAINER_DIR / "pretrained_model_manifest.csv"
)

assert sha(TRAINER_PATH) == (
    protocol["input_artifacts"]["trainer"]["sha256"]
)

assert sha(WEIGHT_MANIFEST) == (
    protocol["input_artifacts"]
    ["pretrained_model_manifest"]["sha256"]
)

settings = {

    "research_root": str(ROOT),

    "protocol_root": str(PROTO),

    "trainer_path": str(TRAINER_PATH),

    "trainer_sha256": sha(TRAINER_PATH),

    "weight_manifest": str(WEIGHT_MANIFEST),

    "weight_manifest_sha256": sha(WEIGHT_MANIFEST),

    "protocol_sha256": PSHA,

    "stage03_gate_sha256": GATE_SHA,

    "stage04_runner_sha256": RUNNER_SHA,

    "source_allocation_sha256": V5_SHA,

    "pending": pending
}

SETTINGS = OUT / "v6_restore_settings.json"

atomic_json(SETTINGS, settings)

print("Original trainer: PASS")
print("Original pretrained manifest: PASS")

# ------------------------------------------------------------
# 6. Create isolated GPU restoration worker
# ------------------------------------------------------------

worker_source = r'''
from pathlib import Path

import sys
import json
import hashlib
import zipfile
import tempfile
import shutil
import importlib.util

import torch
import torchvision
import numpy as np
import pandas as pd
import PIL

settings = json.loads(
    Path(sys.argv[1]).read_text()
)

run_id = sys.argv[2]

record = next(
    r for r in settings["pending"]
    if r["run_id"] == run_id
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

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
        f"Unexpected checkpoint schema: {names}; "
        f"keys: {list(checkpoint)}"
    )

    return checkpoint[found[0]]

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

DEVICE = torch.device("cuda:0")

print("Run:", run_id, flush=True)
print("Visible GPU:", torch.cuda.get_device_name(0), flush=True)
print("Visible GPU count: 1", flush=True)

ROOT = Path(settings["research_root"])
PROTO = Path(settings["protocol_root"])

assert sha(
    PROTO / "frozen_training_protocol.json"
) == settings["protocol_sha256"]

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

row = registry.loc[
    registry.run_id == run_id
]

assert len(row) == 1

row = row.iloc[0]

config_path = (
    PROTO / "run_configs" / f"{run_id}.json"
)

assert sha(config_path) == row.config_sha256

config = json.loads(config_path.read_text())

trainer_path = Path(settings["trainer_path"])

assert sha(trainer_path) == settings["trainer_sha256"]

spec = importlib.util.spec_from_file_location(
    "v6_original_trainer",
    trainer_path
)

trainer = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = trainer

spec.loader.exec_module(trainer)

archive = Path(record["local_archive"])

assert sha(archive) == record["archive_sha256"]

with tempfile.TemporaryDirectory(
    dir="/kaggle/working",
    prefix="v6_restore_"
) as tmp:

    run_dir = Path(tmp) / run_id
    run_dir.mkdir()

    with zipfile.ZipFile(archive) as z:

        manifest = json.loads(
            z.read("backup_manifest.json")
        )

        assert manifest["run_id"] == run_id

        assert manifest["protocol_sha256"] == (
            settings["protocol_sha256"]
        )

        assert manifest["config_sha256"] == row.config_sha256

        assert manifest["allocation_sha256"] == (
            settings["source_allocation_sha256"]
        )

        assert manifest["stage03_gate_sha256"] == (
            settings["stage03_gate_sha256"]
        )

        assert manifest["stage04_runner_sha256"] == (
            settings["stage04_runner_sha256"]
        )

        assert manifest["test_data_accessed"] is False
        assert manifest["training_finished"] is False

        assert manifest["completed_epochs"] == (
            record["completed_epochs"]
        )

        assert manifest["protected_checkpoints"] == (
            record["protected_checkpoints"]
        )

        hashes = manifest["artifact_hashes"]

        for name, expected in hashes.items():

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

                    shutil.copyfileobj(
                        source,
                        target,
                        length=1024 * 1024
                    )

            assert sha(destination) == expected

        for name, expected in (
            manifest["protected_checkpoints"].items()
        ):

            assert hashes[name] == expected
            assert sha(run_dir / name) == expected

    print("Archive extraction and hashes: PASS", flush=True)

    assert json.loads(
        (run_dir / "run_config.json").read_text()
    ) == config

    latest_names = [
        name for name in manifest["protected_checkpoints"]
        if name.startswith("resume_epoch_")
    ]

    assert len(latest_names) == 1

    # Trusted project checkpoint with verified SHA256.

    checkpoint = torch.load(

        run_dir / latest_names[0],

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

    print("Frozen configuration and epoch: PASS", flush=True)

    weights_manifest = Path(
        settings["weight_manifest"]
    )

    assert sha(weights_manifest) == (
        settings["weight_manifest_sha256"]
    )

    weights = pd.read_csv(weights_manifest)

    wm = weights.loc[
        weights.backbone == config["backbone"]
    ]

    assert len(wm) == 1

    wm = wm.iloc[0]

    weight_path = (
        ROOT /
        "pretrained_weights/checkpoints" /
        Path(wm["weight_path"]).name
    )

    assert sha(weight_path) == wm["weight_sha256"]

    trainer.set_seed(int(config["seed"]))

    model = trainer.make_model(

        config["backbone"],

        int(config["seed"]),

        weight_path,

        wm["weight_sha256"]

    ).to(DEVICE)

    optimizer = trainer.make_optimizer(

        model,

        backbone_lr=config["backbone_lr"],

        head_lr=config["head_lr"],

        weight_decay=config["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

        T_max=config["epochs"],

        eta_min=0.0
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    trainer.resume_checkpoint(

        run_dir,

        model,

        optimizer,

        scheduler,

        scaler,

        config
    )

    states = [

        (
            "model",
            model.state_dict(),
            ["model", "model_state", "model_state_dict"]
        ),

        (
            "optimizer",
            optimizer.state_dict(),
            ["optimizer", "optimizer_state", "optimizer_state_dict"]
        ),

        (
            "scheduler",
            scheduler.state_dict(),
            ["scheduler", "scheduler_state", "scheduler_state_dict"]
        ),

        (
            "scaler",
            scaler.state_dict(),
            ["scaler", "scaler_state", "scaler_state_dict"]
        ),

        (
            "rng",
            trainer.capture_rng(),
            ["rng", "rng_state", "rng_states"]
        )
    ]

    verified = {}

    for name, actual, aliases in states:

        expected = checkpoint_value(
            checkpoint,
            aliases
        )

        assert equal_state(
            actual,
            expected
        ), f"{name} state mismatch"

        verified[name] = True

        print(
            name.upper(),
            "STATE: EXACT MATCH",
            flush=True
        )

    # Synthetic evaluation-only forward pass.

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

    assert equal_state(
        model.state_dict(),

        checkpoint_value(
            checkpoint,
            ["model", "model_state", "model_state_dict"]
        )
    )

    assert equal_state(
        optimizer.state_dict(),

        checkpoint_value(
            checkpoint,
            ["optimizer", "optimizer_state", "optimizer_state_dict"]
        )
    )

    assert sha(archive) == record["archive_sha256"]

    print("Synthetic forward: PASS", flush=True)
    print("Original archive unchanged: PASS", flush=True)

    result = {

        "run_id": run_id,

        "gpu_assignment": record["gpu_assignment"],

        "gpu": torch.cuda.get_device_name(0),

        "visible_gpu_count": torch.cuda.device_count(),

        "torch": torch.__version__,

        "torchvision": torchvision.__version__,

        "numpy": np.__version__,

        "pillow": PIL.__version__,

        "completed_epochs": record["completed_epochs"],

        "next_epoch": record["next_epoch"],

        "source_archive_sha256": record["archive_sha256"],

        "exact_states": verified,

        "synthetic_forward_passed": True,

        "optimizer_updates": 0,

        "additional_training": False,

        "test_data_accessed": False
    }

    result_path = Path(sys.argv[3])

    result_path.write_text(
        json.dumps(result, indent=2)
    )

    print("RESTORE VERIFICATION: PASS", flush=True)

'''

WORKER = OUT / "v6_restore_worker.py"

compile(
    worker_source,
    str(WORKER),
    "exec"
)

if WORKER.exists():

    assert WORKER.read_text() == worker_source

else:

    WORKER.write_text(worker_source)

assert WORKER.read_text() == worker_source

print("Isolated restore worker: PREPARED")

# ------------------------------------------------------------
# 7. Execute isolated GPU restoration tests
# ------------------------------------------------------------

results = []
failures = []

for record in pending:

    run_id = record["run_id"]

    gpu = record["gpu_assignment"]

    print("\n" + "=" * 65)
    print("RESTORING:", run_id)
    print("PHYSICAL GPU:", gpu)
    print("=" * 65)

    ENV = os.environ.copy()

    ENV["CUDA_VISIBLE_DEVICES"] = str(gpu)
    ENV["PYTHONUNBUFFERED"] = "1"

    result_path = OUT / f"restore_{run_id}.json"

    if result_path.exists():
        result_path.unlink()

    log_path = OUT / f"restore_{run_id}.log"

    with open(log_path, "w") as log:

        process = subprocess.Popen(

            [

                sys.executable,

                str(WORKER),

                str(SETTINGS),

                run_id,

                str(result_path)
            ],

            env=ENV,

            stdout=subprocess.PIPE,

            stderr=subprocess.STDOUT,

            text=True,

            bufsize=1
        )

        for line in process.stdout:

            print(line, end="")

            log.write(line)
            log.flush()

        return_code = process.wait()

    if return_code != 0 or not result_path.is_file():

        failures.append({

            "run_id": run_id,

            "return_code": return_code,

            "log": str(log_path)
        })

        print("RESTORE FAILED:", run_id)

        continue

    item = json.loads(result_path.read_text())

    assert item["run_id"] == run_id

    assert item["source_archive_sha256"] == (
        record["archive_sha256"]
    )

    assert item["completed_epochs"] == (
        record["completed_epochs"]
    )

    assert item["next_epoch"] == record["next_epoch"]

    assert len(item["exact_states"]) == 5

    assert all(item["exact_states"].values())

    assert item["synthetic_forward_passed"]

    assert item["optimizer_updates"] == 0
    assert item["test_data_accessed"] is False

    results.append(item)

# ------------------------------------------------------------
# 8. Final restoration report
# ------------------------------------------------------------

passed = (
    len(results) == 2
    and not failures
)

report = {

    "timestamp": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": PSHA,

    "transfer_bundle_sha256": BUNDLE_SHA,

    "inventory_sha256": INVENTORY_SHA,

    "transfer_dataset": HANDLE,

    "restore_worker_sha256": sha(WORKER),

    "restore_settings_sha256": sha(SETTINGS),

    "completed_runs_preserved": 26,

    "remaining_runs": 4,

    "restored_checkpoints": len(results),

    "results": results,

    "failures": failures,

    "checkpoint_restore_passed": passed,

    "cross_platform_training_equivalence_verified": False,

    "full_training_input_preflight_passed": False,

    "v6_training_authorized": False,

    "definitive_optimizer_updates": 0,

    "additional_training": False,

    "test_data_accessed": False
}

REPORT = OUT / "cell168k_restore_verification.json"

atomic_json(REPORT, report)

print("\n" + "=" * 65)

print(

    "STATUS:",

    "CELL 168K COMPLETE"

    if passed

    else "CELL 168K REVIEW REQUIRED"
)

print("PRIVATE DATASETS: 8/8 CONNECTED")

print("EXACT CHECKPOINT RESTORES:", len(results), "/ 2")

print("FAILURES:", len(failures))

print("COMPLETED MODELS PRESERVED: 26")

print("REMAINING TRAINING RUNS: 4")

print("DEFINITIVE OPTIMIZER UPDATES: 0")

print("ORIGINAL CHECKPOINTS: PRESERVED")

print("TEST DATA: LOCKED")

print("REPORT:", REPORT)

print("REPORT SHA256:", sha(REPORT))

print("=" * 65)
