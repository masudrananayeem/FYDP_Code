# ============================================================
# BI-EDE | Cell 169K
# V6 final training compatibility preflight
# Four disposable training batches
# No definitive training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import subprocess
import textwrap
import zipfile
import shutil

import pandas as pd
import numpy as np
import torch

OUT = Path("/kaggle/working/BI-EDE_V6_Preflight")

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

RESTORE_SHA = (
    "70ba28845f963c84535f361dccdf7f923"
    "42631c138c1e24768b59819aea1d68f"
)

ATTACH_SHA = (
    "017eabd0007d60227ac1b23e558689b8e"
    "b6ba49aeb0a6a8361e87d82b7f97e9c"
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

def save_json(path, obj):

    tmp = path.with_suffix(".partial")

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(tmp, path)

    assert json.loads(path.read_text()) == obj

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

RESTORE_REPORT = OUT / "cell168k_restore_verification.json"
ATTACH_REPORT = OUT / "cell165k_auto_attachment.json"

assert sha(RESTORE_REPORT) == RESTORE_SHA
assert sha(ATTACH_REPORT) == ATTACH_SHA

restore = json.loads(RESTORE_REPORT.read_text())
attach = json.loads(ATTACH_REPORT.read_text())

assert restore["checkpoint_restore_passed"]
assert restore["restored_checkpoints"] == 2
assert restore["failures"] == []
assert restore["test_data_accessed"] is False

assert attach["attachment_preflight_passed"]
assert attach["datasets_attached"] == 7

print("Previous restore verification: PASS")
print("Previous attachment verification: PASS")

# ------------------------------------------------------------
# 2. Resolve original frozen inputs
# ------------------------------------------------------------

paths = {
    key: Path(value)
    for key, value in attach["dataset_paths"].items()
}

ROOT = paths["definitive_transfer"]
DATA = paths["source_development"]
BUNDLE = paths["stage02_release"]

MASK_RUN = (
    paths["mask_recovery"] /
    "development_masks/20261130T044749_526056Z"
)

POLICY = BUNDLE / "policy"
BG = BUNDLE / "backgrounds"

PROTO = ROOT / "definitive_protocol_v1"

TRAINER = (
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

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = json.loads(
    (PROTO / "frozen_training_protocol.json").read_text()
)

inputs = {

    "trainer":
        TRAINER / "trainer_core.py",

    "pretrained_model_manifest":
        TRAINER / "pretrained_model_manifest.csv",

    "paired_pipeline":
        BUNDLE / "pipeline/fallback_dataset_pipeline.py",

    "t4_pipeline":
        BUNDLE / "pipeline/t4_dataset_pipeline.py",

    "challenge_pipeline":
        BUNDLE / "pipeline/challenge_pipeline.py",

    "challenge_dataset":
        ROOT /
        "gpu_integration/20261130T124016_249552Z" /
        "challenge_dataset.py",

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

assert set(inputs) == set(
    protocol["input_artifacts"]
)

for name, path in inputs.items():

    assert path.is_file(), str(path)

    assert sha(path) == (
        protocol["input_artifacts"][name]["sha256"]
    ), name

    print(name, "| PASS")

print("Frozen input artifacts: 12/12 PASS")

# ------------------------------------------------------------
# 3. Verify frozen source development partitions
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

assert manifest.file_id.is_unique

assert set(train.file_id).isdisjoint(selection.file_id)
assert set(train.file_id).isdisjoint(fusion.file_id)
assert set(selection.file_id).isdisjoint(fusion.file_id)

assert train.class_id.value_counts().to_dict() == {
    0: 802,
    1: 258,
    2: 763
}

def as_bool(value):

    text = str(value).strip().lower()

    assert text in {"true", "false", "1", "0"}

    return text in {"true", "1"}

eligible = train[
    "background_randomization_eligible"
].map(as_bool)

assert int(eligible.sum()) == 1594
assert int((~eligible).sum()) == 229

banks = pd.read_csv(
    inputs["background_bank_manifest"]
)

train_bg = banks[
    banks.bank == "train"
].copy()

assert len(train_bg) == 192

schedule = pd.read_csv(
    inputs["revised_challenge_schedule"]
)

schedule = schedule[
    schedule.file_id.isin(selection.file_id)
].copy()

assert len(schedule) == 1179

print("Training originals: 1823")
print("Eligible for background randomization: 1594")
print("Fallback originals: 229")
print("Training backgrounds: 192")
print("Source partitions: PASS")

# ------------------------------------------------------------
# 4. Verify source training images, masks and backgrounds
# ------------------------------------------------------------

def checked_file(root, relative, expected):

    root = Path(root).resolve()

    path = (root / str(relative)).resolve()

    assert path.is_relative_to(root)

    assert path.is_file(), str(path)

    assert sha(path) == str(expected), str(path)

for i, row in enumerate(
    train.itertuples(index=False), start=1
):

    checked_file(
        DATA,
        row.relative_path,
        row.sha256
    )

    if as_bool(
        row.background_randomization_eligible
    ):

        mask_roots = {

            "cell81_bundle": POLICY,

            "original_mask_recovery": MASK_RUN
        }

        assert row.mask_storage in mask_roots

        checked_file(
            mask_roots[row.mask_storage],
            row.selected_mask_relative_path,
            row.selected_mask_sha256
        )

    if i % 250 == 0 or i == len(train):

        print(
            "Training file audit:",
            i, "/", len(train)
        )

for row in train_bg.itertuples(index=False):

    checked_file(
        BG,
        row.relative_path,
        row.sha256
    )

print("Training images: 1823/1823 PASS")
print("Eligible masks: 1594/1594 PASS")
print("Training backgrounds: 192/192 PASS")

# ------------------------------------------------------------
# 5. Verify exact selection caches
# ------------------------------------------------------------

CACHE_ROOT = paths["exact_validation_cache"]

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

for folder, files in CACHE_HASHES.items():

    for name, expected in files.items():

        path = CACHE_ROOT / folder / name

        assert path.is_file(), str(path)

        assert sha(path) == expected, str(path)

    expected_rows = (
        445 if folder == "selection_clean"
        else 1179
    )

    arr = np.load(
        CACHE_ROOT / folder / "images.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    assert len(arr) == expected_rows

    del arr

    print(folder, "| EXACT CACHE PASS")

# ------------------------------------------------------------
# 6. Recover verified Cell 168K restoration worker
# ------------------------------------------------------------

ORIGINAL_WORKER = OUT / "v6_restore_worker.py"
ORIGINAL_SETTINGS = OUT / "v6_restore_settings.json"

assert sha(ORIGINAL_WORKER) == (
    restore["restore_worker_sha256"]
)

assert sha(ORIGINAL_SETTINGS) == (
    restore["restore_settings_sha256"]
)

settings = json.loads(
    ORIGINAL_SETTINGS.read_text()
)

settings["smoke_inputs"] = {
    name: str(path)
    for name, path in inputs.items()
}

settings["data_root"] = str(DATA)
settings["mask_root"] = str(MASK_RUN)
settings["policy_root"] = str(POLICY)
settings["background_root"] = str(BG)

settings["class_weights"] = protocol["class_weights"]

SMOKE_SETTINGS = OUT / "v6_smoke_settings.json"

save_json(
    SMOKE_SETTINGS,
    settings
)

print("Original restoration worker: VERIFIED")

# ------------------------------------------------------------
# 7. Extend original restore worker with disposable tests
# ------------------------------------------------------------

original_source = ORIGINAL_WORKER.read_text()

injection = r'''

import gc

def load_pipeline(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

source_inputs = settings["smoke_inputs"]

paired = load_pipeline(
    "v6_paired_smoke",
    source_inputs["paired_pipeline"]
)

t4 = load_pipeline(
    "v6_t4_smoke",
    source_inputs["t4_pipeline"]
)

source_frame = pd.read_csv(
    source_inputs["revised_mask_manifest"]
)

train_frame = source_frame[
    source_frame.proposed_split == "train"
].copy()

eligible = train_frame[
    "background_randomization_eligible"
].astype(str).str.lower().isin(["true", "1"])

assert int(eligible.sum()) == 1594

smoke_frame = pd.concat(

    [
        train_frame.loc[eligible]
        .sort_values("file_id").head(12),

        train_frame.loc[~eligible]
        .sort_values("file_id").head(4)
    ],

    ignore_index=True
)

assert len(smoke_frame) == 16

bank = pd.read_csv(
    source_inputs["background_bank_manifest"]
)

train_bg = bank[
    bank.bank == "train"
].copy()

weights_tensor = torch.tensor(
    settings["class_weights"],
    device=DEVICE,
    dtype=torch.float32
)

def smoke_step(cfg, model, optimizer, scaler, epoch):

    seed = int(cfg["seed"])

    if cfg["regime"] == "T4":

        dataset = t4.T4PairedDataset(

            smoke_frame,

            Path(settings["data_root"]),

            size=384,

            seed=seed,

            verify_files=True
        )

    else:

        dataset = paired.FallbackPairedDataset(

            smoke_frame,

            train_bg,

            Path(settings["data_root"]),

            Path(settings["mask_root"]),

            Path(settings["policy_root"]),

            Path(settings["background_root"]),

            regime=cfg["regime"],

            size=384,

            seed=seed,

            verify_files=True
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

        weights_tensor,

        cfg["regime"],

        cfg["lambda_js"],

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

    if cfg["regime"] == "T3":

        assert metrics["randomized_images"] == 12

        assert metrics["consistency_loss"] >= 0

    else:

        assert metrics["randomized_images"] == 0

        assert metrics["consistency_loss"] == 0

    for parameter in model.parameters():

        assert torch.isfinite(
            parameter
        ).all().item()

    print(
        "DISPOSABLE SMOKE:",
        cfg["run_id"],
        flush=True
    )

    print(
        json.dumps(metrics, indent=2),
        flush=True
    )

    return {

        "run_id": cfg["run_id"],

        "epoch_zero_indexed": epoch,

        "metrics": metrics,

        "definitive_checkpoint_written": False
    }

# Test 1: restore checkpoint and perform one disposable update.

smoke_results = [

    smoke_step(

        config,

        model,

        optimizer,

        scaler,

        record["completed_epochs"]
    )
]

# Discard modified model state.
# Do not save any smoke-test weights.

del model, optimizer, scheduler, scaler
del checkpoint, states, actual, expected
del x, logits

gc.collect()
torch.cuda.empty_cache()

# Test 2: corresponding fresh seed 2026 run.

fresh_id = run_id.replace(
    "__seed123",
    "__seed2026"
)

fresh_row = registry.loc[
    registry.run_id == fresh_id
]

assert len(fresh_row) == 1

fresh_path = (
    PROTO /
    "run_configs" /
    f"{fresh_id}.json"
)

assert sha(fresh_path) == (
    fresh_row.iloc[0]["config_sha256"]
)

fresh = json.loads(
    fresh_path.read_text()
)

assert fresh["seed"] == 2026

assert fresh["backbone"] == config["backbone"]
assert fresh["regime"] == config["regime"]

trainer.set_seed(2026)

fresh_model = trainer.make_model(

    fresh["backbone"],

    2026,

    weight_path,

    wm["weight_sha256"]
).to(DEVICE)

fresh_optimizer = trainer.make_optimizer(

    fresh_model,

    backbone_lr=fresh["backbone_lr"],

    head_lr=fresh["head_lr"],

    weight_decay=fresh["weight_decay"]
)

fresh_scaler = torch.amp.GradScaler(
    "cuda",
    init_scale=1024.0
)

smoke_results.append(

    smoke_step(

        fresh,

        fresh_model,

        fresh_optimizer,

        fresh_scaler,

        0
    )
)

del fresh_model, fresh_optimizer, fresh_scaler

gc.collect()
torch.cuda.empty_cache()

assert sha(archive) == record["archive_sha256"]

print("Original archive unchanged: PASS", flush=True)

'''

anchor = "    result = {\n"

assert original_source.count(anchor) == 1

smoke_source = original_source.replace(

    anchor,

    textwrap.indent(
        injection.strip("\n"),
        "    "
    ) + "\n\n" + anchor,

    1
)

old = '        "optimizer_updates": 0,'

new = (
    '        "optimizer_updates": 0,\n'
    '        "disposable_optimizer_updates": 2,\n'
    '        "smoke_results": smoke_results,'
)

assert smoke_source.count(old) == 1

smoke_source = smoke_source.replace(
    old, new, 1
)

SMOKE_WORKER = OUT / "v6_training_smoke_worker.py"

compile(
    smoke_source,
    str(SMOKE_WORKER),
    "exec"
)

if SMOKE_WORKER.exists():

    assert SMOKE_WORKER.read_text() == smoke_source

else:

    SMOKE_WORKER.write_text(smoke_source)

print("Training smoke worker: PREPARED")
print("Code syntax: PASS")

# ------------------------------------------------------------
# 8. Execute both GPU smoke workers
# ------------------------------------------------------------

results = []

for record in settings["pending"]:

    run_id = record["run_id"]
    gpu = record["gpu_assignment"]

    print("\n" + "=" * 65)

    print("SMOKE TEST GPU:", gpu)
    print("RESUME CASE:", run_id)

    env = os.environ.copy()

    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"

    result_path = OUT / f"smoke_{run_id}.json"

    if result_path.exists():
        result_path.unlink()

    log_path = OUT / f"smoke_{run_id}.log"

    with open(log_path, "w") as log:

        proc = subprocess.Popen(

            [

                sys.executable,

                str(SMOKE_WORKER),

                str(SMOKE_SETTINGS),

                run_id,

                str(result_path)
            ],

            env=env,

            stdout=subprocess.PIPE,

            stderr=subprocess.STDOUT,

            text=True,

            bufsize=1
        )

        for line in proc.stdout:

            print(line, end="")
            log.write(line)
            log.flush()

        rc = proc.wait()

    assert rc == 0, (
        f"Smoke test failed: {run_id}; "
        f"review {log_path}"
    )

    assert result_path.is_file()

    result = json.loads(
        result_path.read_text()
    )

    assert result["run_id"] == run_id

    assert result["source_archive_sha256"] == (
        record["archive_sha256"]
    )

    assert all(result["exact_states"].values())

    assert result["disposable_optimizer_updates"] == 2

    assert len(result["smoke_results"]) == 2

    assert result["test_data_accessed"] is False

    results.extend(
        result["smoke_results"]
    )

assert len(results) == 4

assert {r["run_id"] for r in results} == {

    "T3__convnext_tiny__seed123",

    "T3__convnext_tiny__seed2026",

    "T4__efficientnet_b0__seed123",

    "T4__efficientnet_b0__seed2026"
}

for item in results:

    assert item["metrics"]["optimizer_updates"] == 1

    assert item["definitive_checkpoint_written"] is False

# ------------------------------------------------------------
# 9. Save final compatibility report
# ------------------------------------------------------------

report = {

    "timestamp": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": PSHA,

    "restore_report_sha256": RESTORE_SHA,

    "transfer_bundle_sha256":
        restore["transfer_bundle_sha256"],

    "frozen_input_artifacts_verified": 12,

    "training_images_verified": 1823,

    "eligible_masks_verified": 1594,

    "training_backgrounds_verified": 192,

    "exact_selection_caches_verified": 2,

    "smoke_worker_sha256": sha(SMOKE_WORKER),

    "smoke_settings_sha256": sha(SMOKE_SETTINGS),

    "smoke_cases_passed": len(results),

    "results": results,

    "completed_runs_preserved": 26,

    "remaining_runs": 4,

    "disposable_optimizer_updates": 4,

    "definitive_optimizer_updates": 0,

    "training_compatibility_passed": True,

    "cross_platform_bitwise_equivalence_verified": False,

    "v6_training_authorized": False,

    "original_checkpoints_modified": False,

    "test_data_accessed": False
}

REPORT = OUT / "cell169k_training_compatibility.json"

save_json(REPORT, report)

print("\n" + "=" * 65)

print("STATUS: CELL 169K COMPLETE")

print("FROZEN INPUTS: 12/12 PASS")

print("TRAINING IMAGES: 1823/1823 PASS")

print("ELIGIBLE MASKS: 1594/1594 PASS")

print("TRAINING BACKGROUNDS: 192/192 PASS")

print("EXACT SELECTION CACHES: 2/2 PASS")

print("TRAINING SMOKE TESTS: 4/4 PASS")

print("DEFINITIVE OPTIMIZER UPDATES: 0")

print("ORIGINAL CHECKPOINTS: PRESERVED")

print("TEST DATA: LOCKED")

print("REPORT:", REPORT)

print("REPORT SHA256:", sha(REPORT))

print("=" * 65)
