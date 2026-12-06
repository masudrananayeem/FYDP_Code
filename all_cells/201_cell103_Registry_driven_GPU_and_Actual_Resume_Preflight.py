# ============================================================
# BI-EDE | Cell 103
# Registry-driven GPU and Actual Resume Preflight
# Stage 03 | No definitive training / No test access
# ============================================================

import json
import hashlib
import shutil
import tempfile
import zipfile
import importlib.util
import sys
import gc

import torch
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

PROTO103 = ROOT / "definitive_protocol_v1"
OUT103 = ROOT / "definitive_preflight_v1"

assert not OUT103.exists()
assert torch.cuda.is_available()
assert not (ROOT / "definitive_runs").exists()

DEVICE103 = torch.device("cuda:0")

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
# 1. Verify frozen protocol and all bound inputs
# ------------------------------------------------------------

protocol_file103 = (
    PROTO103 / "frozen_training_protocol.json"
)

assert sha103(protocol_file103) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol103 = json.loads(
    protocol_file103.read_text()
)

integrity103 = json.loads(
    (PROTO103 / "protocol_integrity.json").read_text()
)

for name, expected in integrity103.items():
    assert sha103(PROTO103 / name) == expected

inputs103 = {}

for name, item in protocol103["input_artifacts"].items():

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha103(path) == item["sha256"], name

    inputs103[name] = path

registry103 = pd.read_csv(
    PROTO103 / "run_registry.csv"
)

assert len(registry103) == 30
assert registry103.run_id.is_unique

for row in registry103.itertuples(index=False):

    assert sha103(
        PROTO103 / row.config_path
    ) == row.config_sha256

print("Frozen protocol: PASS")
print("All bound input artifacts: PASS")
print("Run configurations: 30/30 PASS")

# ------------------------------------------------------------
# 2. Load verified trainer and pipelines
# ------------------------------------------------------------

trainer103 = load_module103(
    "definitive_trainer103",
    inputs103["trainer"]
)

paired103 = load_module103(
    "definitive_paired103",
    inputs103["paired_pipeline"]
)

t4mod103 = load_module103(
    "definitive_t4103",
    inputs103["t4_pipeline"]
)

retention_path103 = (
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

retention_integrity103 = json.loads(
    (
        retention_path103.parent
        / "integrity.json"
    ).read_text()
)

assert sha103(retention_path103) == (
    retention_integrity103["checkpoint_retention.py"]
)

retention103 = load_module103(
    "definitive_retention103",
    retention_path103
)

print("Trainer and retention modules: PASS")

# ------------------------------------------------------------
# 3. Development inputs only
# ------------------------------------------------------------

KAGGLE103 = Path(
    "/root/.cache/kagglehub/datasets/mdmahamudulhanhv"
)

DATA103 = (
    KAGGLE103 / "bi-ede-source-development/versions/1"
)

MASK103 = (
    KAGGLE103
    / "bi-ede-stage02-mask-recovery/versions/1"
    / "development_masks/20261130T044749_526056Z"
)

BUNDLE103 = (
    KAGGLE103
    / "bi-ede-stage02-development-release/versions/1"
)

POLICY103 = BUNDLE103 / "policy"
BG103 = BUNDLE103 / "backgrounds"

for p in [
    DATA103, MASK103, BUNDLE103, POLICY103, BG103
]:
    assert p.is_dir(), p

manifest103 = pd.read_csv(
    inputs103["revised_mask_manifest"]
)

train103 = manifest103[
    manifest103.proposed_split == "train"
].copy()

assert len(train103) == 1823

eligible103 = (
    train103.background_randomization_eligible
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
)

assert eligible103.sum() == 1594

banks103 = pd.read_csv(
    inputs103["background_bank_manifest"]
)

train_bg103 = banks103[
    banks103.bank == "train"
].copy()

assert len(train_bg103) == 192

# Fixed 16-image technical smoke batch.
# Contains eligible masks and conservative fallback images.

sample103 = pd.concat([
    train103.loc[eligible103].sample(
        n=12, random_state=42
    ),
    train103.loc[~eligible103].sample(
        n=4, random_state=42
    )
]).reset_index(drop=True)

assert len(sample103) == 16
assert sample103.file_id.is_unique
assert (sample103.proposed_split == "train").all()

weights103 = torch.tensor(
    protocol103["class_weights"],
    dtype=torch.float32,
    device=DEVICE103
)

# ------------------------------------------------------------
# 4. Official pretrained weights
# ------------------------------------------------------------

wm103 = pd.read_csv(
    inputs103["pretrained_model_manifest"]
)

def weight_info103(backbone):

    rows = wm103[wm103.backbone == backbone]

    assert len(rows) == 1

    row = rows.iloc[0]

    path = Path(row.weight_path)

    if not path.is_file():

        path = (
            ROOT / "pretrained_weights"
            / "checkpoints" / path.name
        )

    assert path.is_file(), path

    expected = str(row.weight_sha256)

    assert sha103(path) == expected, backbone

    return path, expected

for backbone in registry103.backbone.unique():
    weight_info103(backbone)

print("All official pretrained weights: PASS")

# ------------------------------------------------------------
# 5. Build model, optimizer, scheduler and AMP scaler
# ------------------------------------------------------------

def build103(config):

    trainer103.set_seed(int(config["seed"]))

    weight_path, weight_sha = weight_info103(
        config["backbone"]
    )

    model = trainer103.make_model(
        config["backbone"],
        int(config["seed"]),
        weight_path,
        weight_sha
    ).to(DEVICE103)

    optimizer = trainer103.make_optimizer(
        model,
        backbone_lr=float(config["backbone_lr"]),
        head_lr=float(config["head_lr"]),
        weight_decay=float(config["weight_decay"])
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["epochs"]),
        eta_min=0.0
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    return model, optimizer, scheduler, scaler

def config103(regime, backbone, seed=42):

    rows = registry103[
        (registry103.regime == regime)
        & (registry103.backbone == backbone)
        & (registry103.seed == seed)
    ]

    assert len(rows) == 1

    row = rows.iloc[0]

    path = PROTO103 / row.config_path

    assert sha103(path) == row.config_sha256

    return json.loads(path.read_text())

# ------------------------------------------------------------
# 6. Registry-driven real GPU training-step tests
# ------------------------------------------------------------

cases103 = [
    ("T1", "mobilenet_v3_small"),
    ("T1", "efficientnet_b0"),
    ("T1", "convnext_tiny"),
    ("T2", "efficientnet_b0"),
    ("T3", "efficientnet_b0"),
    ("T4", "efficientnet_b0")
]

smoke_results103 = []

print("\nREAL GPU TRAINING-STEP PREFLIGHT")

for regime, backbone in cases103:

    cfg = config103(regime, backbone)

    assert cfg["resolution"] == 384
    assert cfg["batch_size"] == 16

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, optimizer, scheduler, scaler = build103(cfg)

    if regime == "T4":

        dataset = t4mod103.T4PairedDataset(
            sample103,
            DATA103,
            size=384,
            seed=42,
            verify_files=True
        )

    else:

        dataset = paired103.FallbackPairedDataset(
            sample103,
            train_bg103,
            DATA103,
            MASK103,
            POLICY103,
            BG103,
            regime=regime,
            size=384,
            seed=42,
            verify_files=True
        )

    loader = trainer103.make_loader(
        dataset,
        seed=42,
        epoch=0,
        batch_size=16,
        workers=0,
        shuffle=True,
        pin_memory=True
    )

    metrics = trainer103.train_epoch(
        model,
        loader,
        optimizer,
        scaler,
        paired103.paired_objective,
        weights103,
        regime,
        float(cfg["lambda_js"]),
        DEVICE103
    )

    assert int(metrics["images_seen"]) == 16
    assert int(metrics["optimizer_updates"]) == 1
    assert int(metrics["amp_skipped_updates"]) == 0

    assert torch.isfinite(
        torch.tensor(metrics["mean_batch_loss"])
    ).item()

    expected_randomized = (
        12 if regime in ["T2", "T3"] else 0
    )

    assert int(metrics["randomized_images"]) == (
        expected_randomized
    )

    if regime != "T3":

        assert abs(
            float(metrics["consistency_loss"])
        ) < 1e-8

    else:

        assert float(metrics["consistency_loss"]) >= 0

    smoke_results103.append({
        "regime": regime,
        "backbone": backbone,
        "resolution": 384,
        "batch_size": 16,
        **metrics,
        "status": "PASS"
    })

    print(
        regime, "|", backbone,
        "| Loss:", round(
            float(metrics["mean_batch_loss"]), 5
        ),
        "| JS:", round(
            float(metrics["consistency_loss"]), 6
        ),
        "| Randomized:", metrics["randomized_images"],
        "| Peak GiB:", round(
            float(metrics["peak_gpu_gib"]), 3
        ),
        "| PASS"
    )

    del model, optimizer, scheduler, scaler
    del dataset, loader

    gc.collect()
    torch.cuda.empty_cache()

assert len(smoke_results103) == 6

# ------------------------------------------------------------
# 7. Actual resume equivalence after checkpoint retention
# ------------------------------------------------------------

PILOT103 = (
    ROOT / "hyperparameter_pilot_v1"
    / "HP02_T2_LAMBDA_0"
)

plan103 = retention103.retention_plan(PILOT103)

assert plan103["completed_epochs"] == 5

original_hashes103 = {
    p.name: sha103(p)
    for p in PILOT103.glob("*.pth")
}

for name in ["latest.json", "history.csv"]:

    original_hashes103[name] = sha103(
        PILOT103 / name
    )

def cpu_snapshot103(obj):

    if isinstance(obj, torch.Tensor):

        return obj.detach().cpu().clone()

    if isinstance(obj, dict):

        return {
            k: cpu_snapshot103(v)
            for k, v in obj.items()
        }

    if isinstance(obj, list):

        return [cpu_snapshot103(v) for v in obj]

    if isinstance(obj, tuple):

        return tuple(
            cpu_snapshot103(v) for v in obj
        )

    return obj

def equal103(a, b):

    if isinstance(a, torch.Tensor):

        return (
            isinstance(b, torch.Tensor)
            and torch.equal(a, b)
        )

    if isinstance(a, dict):

        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(equal103(a[k], b[k]) for k in a)
        )

    if isinstance(a, (list, tuple)):

        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(
                equal103(x, y)
                for x, y in zip(a, b)
            )
        )

    return a == b

def resume_snapshot103(folder, config):

    model, optimizer, scheduler, scaler = build103(
        config
    )

    trainer103.resume_checkpoint(
        folder,
        model,
        optimizer,
        scheduler,
        scaler,
        config
    )

    snapshot = {
        "model": cpu_snapshot103(model.state_dict()),
        "optimizer": cpu_snapshot103(
            optimizer.state_dict()
        ),
        "scheduler": cpu_snapshot103(
            scheduler.state_dict()
        ),
        "scaler": cpu_snapshot103(
            scaler.state_dict()
        ),
        "cpu_rng_probe": torch.rand(16),
        "cuda_rng_probe": torch.rand(
            16, device=DEVICE103
        ).cpu()
    }

    del model, optimizer, scheduler, scaler

    gc.collect()
    torch.cuda.empty_cache()

    return snapshot

with tempfile.TemporaryDirectory(
    prefix="BI_EDE_Cell103_",
    dir="/content"
) as tmp:

    temp103 = Path(tmp)

    full103 = temp103 / "unpruned"
    compact103 = temp103 / "retained"

    full103.mkdir()
    compact103.mkdir()

    # Only temporary copies are used.

    for name, expected in original_hashes103.items():

        shutil.copy2(
            PILOT103 / name,
            full103 / name
        )

        assert sha103(full103 / name) == expected

    keep103 = set(plan103["protected"]) | {
        "latest.json",
        "history.csv"
    }

    for name in keep103:

        shutil.copy2(
            full103 / name,
            compact103 / name
        )

        assert sha103(compact103 / name) == (
            original_hashes103[name]
        )

    compact_plan103 = retention103.retention_plan(
        compact103
    )

    assert compact_plan103["protected"] == (
        plan103["protected"]
    )

    assert compact_plan103["completed_epochs"] == 5
    assert not compact_plan103["removable"]

    latest_name103 = next(
        name for name in plan103["protected"]
        if name.startswith("resume_epoch_")
    )

    # Trusted checkpoint previously verified by SHA256.

    checkpoint103 = torch.load(
        full103 / latest_name103,
        map_location="cpu",
        weights_only=False
    )

    pilot_config103 = checkpoint103["config"]

    del checkpoint103

    snapshot_full103 = resume_snapshot103(
        full103, pilot_config103
    )

    snapshot_compact103 = resume_snapshot103(
        compact103, pilot_config103
    )

    resume_checks103 = {}

    for key in snapshot_full103:

        passed = equal103(
            snapshot_full103[key],
            snapshot_compact103[key]
        )

        assert passed, key

        resume_checks103[key] = "PASS"

        print("Retained resume", key, "| PASS")

    del snapshot_full103, snapshot_compact103

for name, expected in original_hashes103.items():

    assert sha103(PILOT103 / name) == expected

print("Original pilot checkpoints unchanged: PASS")

# ------------------------------------------------------------
# 8. Permanent evidence
# ------------------------------------------------------------

OUT103.mkdir()

smoke_df103 = pd.DataFrame(smoke_results103)

smoke_df103.to_csv(
    OUT103 / "gpu_training_step_preflight.csv",
    index=False
)

report103 = {
    "cell": 103,
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": sha103(protocol_file103),

    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "resolution": 384,
    "batch_size": 16,

    "gpu_smoke_cases": 6,
    "gpu_smoke_cases_passed": 6,

    "resume_equivalence": resume_checks103,

    "original_pilot_files_modified": 0,
    "original_pilot_files_deleted": 0,

    "smoke_batch_file_ids": (
        sample103.file_id.tolist()
    ),

    "definitive_runs_completed": 0,
    "fusion_used_for_tuning": False,
    "test_data_accessed": False,

    "live_runner_integration_pending": True,
    "live_pruning_enabled": False
}

(OUT103 / "preflight_report.json").write_text(
    json.dumps(report103, indent=2)
)

integrity_out103 = {
    p.name: sha103(p)
    for p in sorted(OUT103.iterdir())
    if p.is_file()
}

(OUT103 / "integrity.json").write_text(
    json.dumps(integrity_out103, indent=2)
)

backup103 = ROOT / (
    "BI-EDE_Cell103_Preflight_"
    + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    + ".zip"
)

with zipfile.ZipFile(
    backup103, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT103.iterdir()):

        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup103) as z:

    assert z.testzip() is None

    for name in z.namelist():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == sha103(OUT103 / name)

print("\nGPU PREFLIGHT SUMMARY")

print(smoke_df103[
    [
        "regime",
        "backbone",
        "mean_batch_loss",
        "consistency_loss",
        "randomized_images",
        "peak_gpu_gib",
        "status"
    ]
].to_string(index=False))

print("\nPermanent backup:", backup103)
print("Backup SHA256:", sha103(backup103))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 103 COMPLETE")
print("REGISTRY CONFIGURATIONS: 30/30 VERIFIED")
print("REAL GPU TRAINING-STEP PREFLIGHT: 6/6 PASS")
print("RETAINED CHECKPOINT RESUME: EXACT MATCH")
print("ORIGINAL PILOT CHECKPOINTS: UNCHANGED")
print("LIVE RUNNER INTEGRATION: PENDING")
print("LIVE PRUNING: NOT ENABLED")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
