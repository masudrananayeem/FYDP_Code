# ============================================================
# BI-EDE | Cell 160C
# Colab migration training compatibility
# Disposable smoke tests only
# No definitive training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
from google.colab import userdata

import os
import sys
import gc
import json
import shutil
import hashlib
import zipfile
import tempfile
import importlib.util

import numpy as np
import pandas as pd
import torch
import torchvision
import PIL
import kagglehub

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

DEVICE = torch.device("cuda:0")

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

print("GPU:", torch.cuda.get_device_name(0))

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

RECOVERY_PATH = (
    ROOT /
    "stage04_colab_migration_recovery_v1" /
    "recovery_report_20261201T160412_055672Z.json"
)

RECOVERY_SHA = (
    "80c155e75c1354c6c1791a5500cb2962"
    "f006785c06059b44dec60db5c0ca29e1"
)

RESTORE_PATH = (
    ROOT /
    "stage04_colab_compatibility_v1" /
    "restore_verification_20261201T161116_991621Z.json"
)

RESTORE_SHA = (
    "f8ab1ef48becd9df6b3b200f83bdf0942"
    "68621d7a28dcedcf839d74f75ec8b8b"
)

# ------------------------------------------------------------
# 1. Integrity checks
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

assert sha(RECOVERY_PATH) == RECOVERY_SHA
assert sha(RESTORE_PATH) == RESTORE_SHA

recovery = json.loads(
    RECOVERY_PATH.read_text()
)

restore = json.loads(
    RESTORE_PATH.read_text()
)

assert recovery["overall_completed"] == 22
assert recovery["failures"] == []

assert restore["checkpoint_restore_passed"] is True
assert restore["verified_runs"] == 2
assert restore["failures"] == []

assert recovery["test_data_accessed"] is False
assert restore["test_data_accessed"] is False

PROTO = ROOT / "definitive_protocol_v1"

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = json.loads(
    (PROTO / "frozen_training_protocol.json").read_text()
)

registry = pd.read_csv(
    PROTO / "run_registry.csv"
)

print("Previous recovery and restore reports: PASS")
print("Frozen protocol: PASS")

# ------------------------------------------------------------
# 2. Recover original source development inputs
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

OWNER = "mdmahamudulhanhv"

DATA = Path(
    kagglehub.dataset_download(
        f"{OWNER}/bi-ede-source-development/versions/1"
    )
)

MASK_RUN = Path(
    kagglehub.dataset_download(
        f"{OWNER}/bi-ede-stage02-mask-recovery/versions/1"
    )
) / "development_masks/20261130T044749_526056Z"

BUNDLE = Path(
    kagglehub.dataset_download(
        f"{OWNER}/bi-ede-stage02-development-release/versions/1"
    )
)

POLICY = BUNDLE / "policy"
BG = BUNDLE / "backgrounds"

TRAINER_DIR = (
    ROOT /
    "trainer_preparation/20261130T123617_356696Z"
)

REVISION = (
    ROOT /
    "revised_mask_policy/20261130T125129_459589Z"
)

RESOLUTION = (
    ROOT /
    "resolution_freeze/20261130T160718_243619Z"
)

inputs = {

    "trainer":
        TRAINER_DIR / "trainer_core.py",

    "pretrained_model_manifest":
        TRAINER_DIR / "pretrained_model_manifest.csv",

    "paired_pipeline":
        BUNDLE / "pipeline/fallback_dataset_pipeline.py",

    "t4_pipeline":
        BUNDLE / "pipeline/t4_dataset_pipeline.py",

    "challenge_pipeline":
        BUNDLE / "pipeline/challenge_pipeline.py",

    "challenge_dataset":
        ROOT /
        "gpu_integration/20261130T124016_249552Z"
        / "challenge_dataset.py",

    "revised_mask_manifest":
        REVISION / "revised_mask_manifest.csv",

    "revised_challenge_schedule":
        REVISION / "revised_challenge_schedule.csv",

    "background_bank_manifest":
        BG / "background_bank_manifest.csv",

    "cache_manifest":
        RESOLUTION / "cache_manifest.json",

    "resolution_freeze":
        RESOLUTION / "resolution_freeze.json",

    "hyperparameter_search_plan":
        ROOT / "hyperparameter_pilot_v1/frozen_search_plan.json"
}

assert set(inputs) == set(protocol["input_artifacts"])

for name, path in inputs.items():

    assert path.is_file(), str(path)

    assert sha(path) == (
        protocol["input_artifacts"][name]["sha256"]
    ), name

    print(name, "| PASS")

trainer = load_module(
    "migration_trainer160",
    inputs["trainer"]
)

paired = load_module(
    "migration_paired160",
    inputs["paired_pipeline"]
)

t4 = load_module(
    "migration_t4160",
    inputs["t4_pipeline"]
)

weights_df = pd.read_csv(
    inputs["pretrained_model_manifest"]
)

print("Frozen input artifacts: 12/12 PASS")

# ------------------------------------------------------------
# 3. Verify source-only training manifest
# ------------------------------------------------------------

manifest = pd.read_csv(
    inputs["revised_mask_manifest"]
)

train = manifest[
    manifest.proposed_split == "train"
].copy()

selection = manifest[
    manifest.proposed_split == "selection"
].copy()

fusion = manifest[
    manifest.proposed_split == "fusion"
].copy()

assert len(train) == 1823
assert len(selection) == 445
assert len(fusion) == 236

assert train.file_id.is_unique

assert set(train.file_id).isdisjoint(
    selection.file_id
)

assert set(train.file_id).isdisjoint(
    fusion.file_id
)

def boolean_value(value):

    s = str(value).strip().lower()

    assert s in {"true", "false", "1", "0"}

    return s in {"true", "1"}

eligible = train[
    "background_randomization_eligible"
].map(boolean_value)

assert int(eligible.sum()) == 1594
assert int((~eligible).sum()) == 229

assert train.class_id.value_counts().to_dict() == {
    0: 802,
    1: 258,
    2: 763
}

banks = pd.read_csv(
    inputs["background_bank_manifest"]
)

train_bg = banks[
    banks.bank == "train"
].copy()

assert len(train_bg) == 192

weights = torch.tensor(
    protocol["class_weights"],
    dtype=torch.float32,
    device=DEVICE
)

assert torch.isfinite(weights).all()

print("Training originals: 1823")
print("Randomization eligible: 1594")
print("Standard-view fallback: 229")
print("Training backgrounds: 192")
print("Source partition checks: PASS")

# ------------------------------------------------------------
# 4. Verify exact selection caches
# ------------------------------------------------------------

CACHE_ARCHIVE = ROOT / (
    "BI-EDE_Exact_Validation_Cache_"
    "20261130T210900_430767Z.zip"
)

CACHE_ARCHIVE_SHA = (
    "86e916249ae791455f2034927ab422aabb"
    "37e9e4a84d5d05cf4a08f44ce39d9c"
)

CACHE_ROOT = Path(
    "/content/BI-EDE_Colab_Migration/selection_cache"
)

CACHE_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

CACHE_HASHES = {

    "selection_clean": {

        "images.npy":
            "a34d08c062abf06b198a06ae8c60d5f8b"
            "7155374ad00b9fb060852712f29b657",

        "metadata.json":
            "99bfae7cb0cdaec37e4a10a573ff7b5c"
            "99cb7e20ed2f6b9d4e7403770be5f35d"
    },

    "selection_challenge": {

        "images.npy":
            "5b901a4b75e30bdedca7932cc45e54a2"
            "4231b8f3f2160edf3c60a12664a65618",

        "metadata.json":
            "d9b83947d41168a0eff1906d6e407893"
            "bbc2449296f1e3a4661f36b3125abbd5"
    }
}

missing = []

for folder, files in CACHE_HASHES.items():

    for filename, expected in files.items():

        destination = CACHE_ROOT / folder / filename

        if (
            not destination.is_file()
            or sha(destination) != expected
        ):

            missing.append(
                (folder, filename, expected)
            )

if missing:

    assert CACHE_ARCHIVE.is_file()
    assert sha(CACHE_ARCHIVE) == CACHE_ARCHIVE_SHA

    with zipfile.ZipFile(CACHE_ARCHIVE) as z:

        for folder, filename, expected in missing:

            # Resolve cache files by actual SHA256,
            # rather than assuming archive layout.

            candidates = [
                name for name in z.namelist()
                if not name.endswith("/")
                and Path(name).name in {
                    filename,
                    f"{folder}_{filename}"
                }
            ]

            matches = []

            for name in candidates:

                h = hashlib.sha256()

                with z.open(name) as f:

                    for chunk in iter(
                        lambda: f.read(1024 * 1024),
                        b""
                    ):
                        h.update(chunk)

                if h.hexdigest() == expected:
                    matches.append(name)

            assert matches, (
                f"Exact cache member missing: "
                f"{folder}/{filename}"
            )

            destination = (
                CACHE_ROOT / folder / filename
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            partial = destination.with_suffix(
                ".partial"
            )

            with z.open(matches[0]) as source:

                with open(partial, "wb") as target:

                    shutil.copyfileobj(
                        source, target,
                        length=1024 * 1024
                    )

            assert sha(partial) == expected

            os.replace(partial, destination)

cachelib = load_module(
    "migration_cache160",
    RESOLUTION / "fixed_evaluation_cache.py"
)

for folder, files in CACHE_HASHES.items():

    for filename, expected in files.items():

        assert sha(
            CACHE_ROOT / folder / filename
        ) == expected

    cache = cachelib.FixedEvaluationCache(
        CACHE_ROOT / folder
    )

    expected_rows = (
        445 if folder == "selection_clean"
        else 1179
    )

    assert len(cache) == expected_rows

    item = cache[0]

    assert tuple(item["image"].shape) == (
        3, 384, 384
    )

    assert torch.isfinite(
        torch.as_tensor(item["image"])
    ).all()

    print(folder, "| Exact cache: PASS")

    del cache

# ------------------------------------------------------------
# 5. Select one reproducible development smoke batch
# ------------------------------------------------------------

smoke_frame = pd.concat(

    [
        train.loc[eligible]
        .sort_values("file_id")
        .head(12),

        train.loc[~eligible]
        .sort_values("file_id")
        .head(4)
    ],

    ignore_index=True
)

assert len(smoke_frame) == 16
assert smoke_frame.file_id.is_unique

def make_dataset(frame, regime, seed):

    if regime == "T4":

        return t4.T4PairedDataset(
            frame,
            DATA,
            size=384,
            seed=seed,
            verify_files=True
        )

    return paired.FallbackPairedDataset(
        frame,
        train_bg,
        DATA,
        MASK_RUN,
        POLICY,
        BG,
        regime=regime,
        size=384,
        seed=seed,
        verify_files=True
    )

# Verify matched T2/T3 data generation locally.

d2 = make_dataset(smoke_frame, "T2", 42)
d3 = make_dataset(smoke_frame, "T3", 42)

d2.set_epoch(0)
d3.set_epoch(0)

randomized_count = 0
fallback_count = 0

for i in range(len(smoke_frame)):

    a = d2[i]
    b = d3[i]

    assert a["file_id"] == b["file_id"]
    assert int(a["label"]) == int(b["label"])

    for key in ["view_a", "view_b"]:

        va = torch.as_tensor(a[key])
        vb = torch.as_tensor(b[key])

        assert tuple(va.shape) == (3, 384, 384)
        assert torch.isfinite(va).all()
        assert torch.equal(va, vb)

    assert bool(a["background_randomized"]) == (
        bool(b["background_randomized"])
    )

    randomized_count += int(
        bool(a["background_randomized"])
    )

    fallback_count += int(
        bool(a["fallback_used"])
    )

assert randomized_count == 12
assert fallback_count == 4

print("Local T2/T3 paired-view identity: PASS")
print("Smoke batch: 12 randomized + 4 fallback")

del d2, d3

# ------------------------------------------------------------
# 6. Verify actual disposable training updates
# ------------------------------------------------------------

cases = [

    "T3__efficientnet_b0__seed123",
    "T3__efficientnet_b0__seed2026",
    "T3__convnext_tiny__seed42",
    "T4__efficientnet_b0__seed42"
]

recovered = {

    r["run_id"]: r

    for r in recovery["results"]

    if r["status"] == "RECOVERABLE_CHECKPOINT"
}

results = []

for run_id in cases:

    print("\n" + "=" * 60)
    print("DISPOSABLE SMOKE TEST:", run_id)

    row = registry.loc[
        registry.run_id == run_id
    ]

    assert len(row) == 1

    cfg_path = (
        PROTO /
        "run_configs" /
        f"{run_id}.json"
    )

    assert sha(cfg_path) == (
        row.iloc[0].config_sha256
    )

    config = json.loads(
        cfg_path.read_text()
    )

    seed = int(config["seed"])

    wm = weights_df.loc[
        weights_df.backbone ==
        config["backbone"]
    ]

    assert len(wm) == 1

    wm = wm.iloc[0]

    weight_path = (
        ROOT /
        "pretrained_weights/checkpoints" /
        Path(wm["weight_path"]).name
    )

    assert sha(weight_path) == wm["weight_sha256"]

    trainer.set_seed(seed)

    model = trainer.make_model(
        config["backbone"],
        seed,
        weight_path,
        wm["weight_sha256"]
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

    epoch = 0

    if run_id in recovered:

        record = recovered[run_id]

        archive = Path(
            record["permanent_backup"]
        )

        assert sha(archive) == (
            record["archive_sha256"]
        )

        with tempfile.TemporaryDirectory(
            dir="/content"
        ) as tmp:

            run_dir = Path(tmp) / run_id

            run_dir.mkdir()

            with zipfile.ZipFile(archive) as z:

                m = json.loads(
                    z.read("backup_manifest.json")
                )

                assert m["run_id"] == run_id
                assert m["training_finished"] is False

                for name, expected in (
                    m["artifact_hashes"].items()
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

                            shutil.copyfileobj(
                                source, target
                            )

                    assert sha(destination) == expected

            trainer.resume_checkpoint(
                run_dir,
                model,
                optimizer,
                scheduler,
                scaler,
                config
            )

        epoch = int(record["completed_epochs"])

        print("Recovered state: PASS")
        print("Smoke epoch index:", epoch)

    dataset = make_dataset(
        smoke_frame,
        config["regime"],
        seed
    )

    loader = trainer.make_loader(
        dataset,
        seed=seed,
        epoch=epoch,
        batch_size=16,
        workers=2,
        shuffle=True,
        pin_memory=True
    )

    assert len(loader) == 1

    metrics = trainer.train_epoch(
        model,
        loader,
        optimizer,
        scaler,
        paired.paired_objective,
        weights,
        config["regime"],
        config["lambda_js"],
        DEVICE
    )

    assert metrics["images_seen"] == 16
    assert metrics["optimizer_updates"] == 1
    assert metrics["amp_skipped_updates"] == 0

    assert np.isfinite(
        metrics["mean_batch_loss"]
    )

    assert np.isfinite(
        metrics["consistency_loss"]
    )

    if config["regime"] == "T3":

        assert metrics["randomized_images"] == 12

        assert metrics["consistency_loss"] >= 0

    else:

        assert metrics["randomized_images"] == 0
        assert metrics["consistency_loss"] == 0

    for p in model.parameters():

        assert torch.isfinite(p).all().item()

    if run_id in recovered:

        assert sha(archive) == (
            record["archive_sha256"]
        )

    print(json.dumps(metrics, indent=2))

    print("DISPOSABLE UPDATE: PASS")
    print("Original archive unchanged: PASS")

    results.append({

        "run_id": run_id,
        "recovered_checkpoint": run_id in recovered,
        "epoch_zero_indexed": epoch,
        "metrics": metrics,
        "definitive_checkpoint_written": False
    })

    # Discard all smoke-test model states.

    del model, optimizer, scheduler, scaler
    del dataset, loader

    gc.collect()
    torch.cuda.empty_cache()

assert len(results) == 4

# ------------------------------------------------------------
# 7. Permanent evidence report
# ------------------------------------------------------------

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "stage04_colab_compatibility_v1"

OUT.mkdir(
    parents=True,
    exist_ok=True
)

report = {

    "timestamp": STAMP,

    "protocol_sha256": PSHA,

    "recovery_report_sha256": RECOVERY_SHA,

    "restore_report_sha256": RESTORE_SHA,

    "gpu": torch.cuda.get_device_name(0),

    "torch": torch.__version__,

    "torchvision": torchvision.__version__,

    "numpy": np.__version__,

    "pillow": PIL.__version__,

    "frozen_inputs_verified": 12,

    "exact_selection_caches_verified": 2,

    "local_t2_t3_pair_identity": True,

    "smoke_cases_passed": len(results),

    "results": results,

    "disposable_optimizer_updates": 4,

    "definitive_optimizer_updates": 0,

    "definitive_checkpoints_modified": False,

    "cross_platform_training_bitwise_equivalence": False,

    "kaggle_session_stopped_user_reported": True,

    "supervisor_migration_approval_user_reported": True,

    "migration_allocation_frozen": False,

    "test_data_accessed": False
}

REPORT_PATH = OUT / (
    f"training_compatibility_{STAMP}.json"
)

REPORT_PATH.write_text(
    json.dumps(report, indent=2)
)

assert json.loads(
    REPORT_PATH.read_text()
) == report

print("\n" + "=" * 60)
print("STATUS: CELL 160C COMPLETE")
print("FROZEN INPUTS: 12/12 PASS")
print("EXACT SELECTION CACHES: 2/2 PASS")
print("LOCAL T2/T3 PAIR IDENTITY: PASS")
print("TRAINING SMOKE TESTS: 4/4 PASS")
print("DISPOSABLE OPTIMIZER UPDATES: 4")
print("DEFINITIVE OPTIMIZER UPDATES: 0")
print("ORIGINAL CHECKPOINTS: PRESERVED")
print("TEST DATA: LOCKED")
print("PERMANENT REPORT:", REPORT_PATH)
print("SHA256:", sha(REPORT_PATH))
print("=" * 60)
