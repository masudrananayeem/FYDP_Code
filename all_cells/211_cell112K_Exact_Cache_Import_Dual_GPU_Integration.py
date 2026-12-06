# ============================================================
# BI-EDE | Cell 112K
# Exact Cache Import & Dual-GPU Integration
# No definitive training / No test access
# ============================================================

import json
import hashlib
import importlib.util
import sys
import shutil
import gc
import platform
import zipfile

import numpy as np
import pandas as pd
import torch
import torchvision
import PIL

from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

assert "inputs109" in globals(), (
    "Run Cell 109K-R first."
)

# ------------------------------------------------------------
# 1. Locate uploaded exact validation cache
# ------------------------------------------------------------

matches = list(
    INPUT.rglob("cache_transfer_manifest.json")
)

if len(matches) == 1:

    CACHE112 = matches[0].parent

elif len(matches) == 0:

    archives = list(INPUT.rglob(
        "BI-EDE_Exact_Validation_Cache_"
        "20261130T210900_430767Z.zip"
    ))

    assert len(archives) == 1, (
        "Attach bi-ede-exact-validation-cache."
    )

    assert sha109(archives[0]) == (
        "86e916249ae791455f2034927ab422aabb"
        "37e9e4a84d5d05cf4a08f44ce39d9c"
    )

    CACHE112 = WORK / "BI-EDE_Exact_Imported_Cache"
    CACHE112.mkdir(exist_ok=True)

    with zipfile.ZipFile(archives[0]) as z:

        assert z.testzip() is None

        for name in z.namelist():

            assert (CACHE112 / name).resolve().is_relative_to(
                CACHE112.resolve()
            )

        z.extractall(CACHE112)

else:

    raise RuntimeError("Multiple cache manifests found.")

print("Exact cache root:", CACHE112)

# ------------------------------------------------------------
# 2. Verify against ORIGINAL frozen cache manifest
# ------------------------------------------------------------

original112 = json.loads(
    inputs109["cache_manifest"].read_text()
)

cache_checks112 = {}

for name, expected_count in [
    ("selection_clean", 445),
    ("selection_challenge", 1179)
]:

    records = original112["datasets"]

    record = (
        records[name]
        if isinstance(records, dict)
        else next(
            r for r in records
            if r["name"] == name
        )
    )

    folder = CACHE112 / name

    assert sha109(folder / "images.npy") == (
        record["images_sha256"]
    ), name

    assert sha109(folder / "metadata.json") == (
        record["metadata_sha256"]
    ), name

    array = np.load(
        folder / "images.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    assert array.shape == (
        expected_count, 3, 384, 384
    )

    assert array.dtype == np.float32

    cache_checks112[name] = {
        "samples": expected_count,
        "images_sha256": record["images_sha256"],
        "metadata_sha256": record["metadata_sha256"],
        "status": "PASS"
    }

    del array

    print(name, "| Original SHA256: EXACT MATCH")

print("Imported validation cache: 2/2 PASS")

# ------------------------------------------------------------
# 3. Diagnose previous cache mismatch, if available
# ------------------------------------------------------------

failed_cache112 = (
    WORK / "BI-EDE_Validation_Cache"
    / "selection_clean"
    / "images_building.npy"
)

diagnosis112 = {"available": False}

if failed_cache112.is_file():

    old = np.load(
        failed_cache112,
        mmap_mode="r",
        allow_pickle=False
    )

    exact = np.load(
        CACHE112 / "selection_clean/images.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    assert old.shape == exact.shape

    max_difference = 0.0
    different_values = 0
    different_images = 0

    for i in range(len(exact)):

        a = np.asarray(old[i])
        b = np.asarray(exact[i])

        assert np.isfinite(a).all()
        assert np.isfinite(b).all()

        difference = np.abs(a - b)

        count = int(np.count_nonzero(a != b))

        different_values += count

        different_images += int(count > 0)

        max_difference = max(
            max_difference,
            float(difference.max())
        )

    diagnosis112 = {
        "available": True,
        "different_images": different_images,
        "different_values": different_values,
        "total_values": int(exact.size),
        "max_absolute_difference": max_difference
    }

    print("\nPREVIOUS CACHE MISMATCH DIAGNOSIS")
    print(json.dumps(diagnosis112, indent=2))

    del old, exact

else:

    print("Previous failed cache unavailable for diagnosis.")

# ------------------------------------------------------------
# 4. Load verified modules
# ------------------------------------------------------------

def load112(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)

    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    return mod

trainer112 = load112(
    "trainer112",
    inputs109["trainer"]
)

paired112 = load112(
    "paired112",
    inputs109["paired_pipeline"]
)

cachelib112 = load112(
    "cachelib112",
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
    / "fixed_evaluation_cache.py"
)

clean112 = cachelib112.FixedEvaluationCache(
    CACHE112 / "selection_clean"
)

challenge112 = cachelib112.FixedEvaluationCache(
    CACHE112 / "selection_challenge"
)

assert len(clean112) == 445
assert len(challenge112) == 1179

assert clean112[0]["image"].shape == (3, 384, 384)
assert challenge112[0]["image"].shape == (3, 384, 384)

print("\nFixed cache dataset loader: PASS")

# ------------------------------------------------------------
# 5. Prepare development training inputs
# ------------------------------------------------------------

manifest112 = pd.read_csv(
    inputs109["revised_mask_manifest"]
)

train112 = manifest112[
    manifest112.proposed_split == "train"
].copy()

assert len(train112) == 1823

eligible112 = (
    train112.background_randomization_eligible
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
)

assert eligible112.sum() == 1594

banks112 = pd.read_csv(
    inputs109["background_bank_manifest"]
)

train_bg112 = banks112[
    banks112.bank == "train"
].copy()

assert len(train_bg112) == 192

sample112 = pd.concat([
    train112.loc[eligible112].sample(
        n=12, random_state=42
    ),
    train112.loc[~eligible112].sample(
        n=4, random_state=42
    )
]).reset_index(drop=True)

assert len(sample112) == 16
assert sample112.file_id.is_unique

# ------------------------------------------------------------
# 6. Verify ConvNeXt official weights
# ------------------------------------------------------------

wm112 = pd.read_csv(
    inputs109["pretrained_model_manifest"]
)

row112 = wm112[
    wm112.backbone == "convnext_tiny"
].iloc[0]

matches112 = list(
    (ROOT / "pretrained_weights").rglob(
        Path(row112.weight_path).name
    )
)

assert len(matches112) == 1

WEIGHT112 = matches112[0]
WEIGHT_SHA112 = str(row112.weight_sha256)

assert sha109(WEIGHT112) == WEIGHT_SHA112

print("ConvNeXt pretrained weights: PASS")

# ------------------------------------------------------------
# 7. Test both Kaggle GPUs
# ------------------------------------------------------------

results112 = []

for gpu_index, regime in [
    (0, "T1"),
    (1, "T1"),
    (0, "T2"),
    (1, "T3")
]:

    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    trainer112.set_seed(42)

    model = trainer112.make_model(
        "convnext_tiny",
        42,
        WEIGHT112,
        WEIGHT_SHA112
    ).to(device)

    optimizer = trainer112.make_optimizer(
        model,
        backbone_lr=1e-4,
        head_lr=1e-3,
        weight_decay=1e-4
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    dataset = paired112.FallbackPairedDataset(
        sample112,
        train_bg112,
        DATA,
        MASK_RUN,
        POLICY,
        BG,
        regime=regime,
        size=384,
        seed=42,
        verify_files=True
    )

    loader = trainer112.make_loader(
        dataset,
        seed=42,
        epoch=0,
        batch_size=16,
        workers=0,
        shuffle=True,
        pin_memory=True
    )

    class_weights = torch.tensor(
        protocol109["class_weights"],
        dtype=torch.float32,
        device=device
    )

    metrics = trainer112.train_epoch(
        model,
        loader,
        optimizer,
        scaler,
        paired112.paired_objective,
        class_weights,
        regime,
        0.1 if regime == "T3" else 0.0,
        device
    )

    assert metrics["images_seen"] == 16
    assert metrics["optimizer_updates"] == 1
    assert metrics["amp_skipped_updates"] == 0

    assert np.isfinite(metrics["mean_batch_loss"])

    assert metrics["randomized_images"] == (
        12 if regime in ["T2", "T3"] else 0
    )

    if regime == "T3":

        assert metrics["consistency_loss"] > 0

    else:

        assert abs(
            metrics["consistency_loss"]
        ) < 1e-8

    results112.append({
        "gpu": gpu_index,
        "regime": regime,
        **metrics,
        "status": "PASS"
    })

    print(
        "GPU", gpu_index,
        "|", regime,
        "| Loss:", round(
            metrics["mean_batch_loss"], 6
        ),
        "| JS:", round(
            metrics["consistency_loss"], 6
        ),
        "| Randomized:", metrics["randomized_images"],
        "| GPU GiB:", round(
            metrics["peak_gpu_gib"], 3
        ),
        "| PASS"
    )

    del model, optimizer, scaler
    del loader, dataset, class_weights

    gc.collect()
    torch.cuda.empty_cache()

torch.cuda.set_device(0)

assert len(results112) == 4

# ------------------------------------------------------------
# 8. Save integration evidence
# ------------------------------------------------------------

OUT112 = WORK / "BI-EDE_Kaggle_Preflight"
OUT112.mkdir(exist_ok=True)

pd.DataFrame(results112).to_csv(
    OUT112 / "cell112k_gpu_preflight.csv",
    index=False
)

report112 = {
    "platform": "Kaggle",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "numpy": np.__version__,
    "pillow": PIL.__version__,
    "cuda": torch.version.cuda,

    "exact_cache_checks": cache_checks112,
    "previous_cache_diagnosis": diagnosis112,

    "gpu_training_step_tests_passed": 4,
    "both_gpus_verified": True,

    "simultaneous_gpu_execution_verified": False,
    "training_numerical_equivalence_verified": False,
    "durable_checkpoint_backup_verified": False,
    "definitive_training_started": False,
    "test_data_accessed": False
}

report_path112 = (
    OUT112 / "cell112k_integration_report.json"
)

report_path112.write_text(
    json.dumps(report112, indent=2)
)

print("\nGPU INTEGRATION SUMMARY")

print(pd.DataFrame(results112)[[
    "gpu",
    "regime",
    "mean_batch_loss",
    "consistency_loss",
    "peak_gpu_gib",
    "status"
]].to_string(index=False))

print("\nReport:", report_path112)
print("Report SHA256:", sha109(report_path112))

print(
    "Working storage free GiB:",
    round(
        shutil.disk_usage(WORK).free / 1024**3,
        2
    )
)

print("\nSTATUS: CELL 112K COMPLETE")
print("IMPORTED VALIDATION CACHE: 2/2 EXACT MATCH")
print("GPU INTEGRATION: 4/4 PASS")
print("BOTH KAGGLE GPUS: VERIFIED")
print("DUAL-GPU CONCURRENT RUNNER: PENDING")
print("DURABLE CHECKPOINT STORAGE: PENDING")
print("KAGGLE DEFINITIVE TRAINING: NOT STARTED")
print("TEST DATA: LOCKED")
