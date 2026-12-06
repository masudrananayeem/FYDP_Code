# ============================================================
# BI-EDE | Cell 110K
# Kaggle GPU Integration and Lossless Validation Cache
# No definitive training / No test access
# ============================================================

import json
import hashlib
import importlib.util
import sys
import gc
import time
import shutil
import platform

import numpy as np
import pandas as pd
import torch
import torchvision

from pathlib import Path

# 1. Verify recovered environment

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

WORK = Path("/kaggle/working")
CACHE110 = WORK / "BI-EDE_Validation_Cache"
CACHE110.mkdir(exist_ok=True)

assert sha109(
    PROTO / "frozen_training_protocol.json"
) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

for name, path in inputs109.items():

    assert sha109(path) == (
        protocol109["input_artifacts"][name]["sha256"]
    )

print("Frozen executable inputs: PASS")

# 2. Import verified modules

def load110(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)

    sys.modules[name] = mod

    spec.loader.exec_module(mod)

    return mod

trainer110 = load110(
    "trainer110",
    inputs109["trainer"]
)

paired110 = load110(
    "paired110",
    inputs109["paired_pipeline"]
)

compositor110 = load110(
    "compositor110",
    inputs109["challenge_pipeline"]
)

adapter110 = load110(
    "adapter110",
    inputs109["challenge_dataset"]
)

print("Trainer module compatibility: PASS")

# 3. Prepare source development populations

manifest110 = pd.read_csv(
    inputs109["revised_mask_manifest"]
)

train110 = manifest110[
    manifest110.proposed_split == "train"
].copy()

selection110 = manifest110[
    manifest110.proposed_split == "selection"
].copy()

eligible110 = (
    selection110.background_randomization_eligible
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
)

eligible_selection110 = selection110[
    eligible110
].copy()

assert len(train110) == 1823
assert len(selection110) == 445
assert len(eligible_selection110) == 393

banks110 = pd.read_csv(
    inputs109["background_bank_manifest"]
)

train_bg110 = banks110[
    banks110.bank == "train"
].copy()

assert len(train_bg110) == 192

schedule110 = pd.read_csv(
    inputs109["revised_challenge_schedule"]
)

schedule110 = schedule110[
    schedule110.file_id.isin(
        eligible_selection110.file_id
    )
].copy()

assert len(schedule110) == 1179
assert schedule110.variant_id.is_unique

print("Development population: PASS")

# 4. Construct original validation datasets

clean110 = paired110.CleanDevelopmentDataset(
    selection110,
    DATA,
    size=384
)

challenge110 = adapter110.FixedChallengeDataset(
    eligible_selection110,
    schedule110,
    banks110,
    DATA,
    MASK_RUN,
    POLICY,
    BG,
    paired110,
    compositor110,
    size=384,
    verify_files=True
)

assert len(clean110) == 445
assert len(challenge110) == 1179

print("Validation dataset construction: PASS")

# 5. Original validation cache metadata

FREEZE110 = (
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
)

cache_manifest110 = json.loads(
    inputs109["cache_manifest"].read_text()
)

def cache_record110(name):

    records = cache_manifest110["datasets"]

    if isinstance(records, dict):
        return records[name]

    rows = [
        row for row in records
        if row["name"] == name
    ]

    assert len(rows) == 1

    return rows[0]

def load_rows110(path):

    obj = json.loads(path.read_text())

    if isinstance(obj, list):
        return obj

    for key in ["rows", "records", "items", "samples"]:

        if (
            isinstance(obj, dict)
            and isinstance(obj.get(key), list)
        ):
            return obj[key]

    raise RuntimeError(
        f"Unrecognized metadata schema: {path}"
    )

# 6. Rebuild float32 cache in original sample order

cache_results110 = []

for name, dataset in [
    ("selection_clean", clean110),
    ("selection_challenge", challenge110)
]:

    start = time.perf_counter()

    record = cache_record110(name)

    metadata_path = (
        FREEZE110 / f"{name}_metadata.json"
    )

    assert metadata_path.is_file()

    assert sha109(metadata_path) == (
        record["metadata_sha256"]
    )

    metadata = load_rows110(metadata_path)

    assert len(metadata) == len(dataset)

    is_challenge = name == "selection_challenge"

    id_key = (
        "variant_id" if is_challenge
        else "file_id"
    )

    index_map = {
        str(row[id_key]): i
        for i, row in enumerate(metadata)
    }

    assert len(index_map) == len(dataset)

    folder = CACHE110 / name

    folder.mkdir(exist_ok=True)

    image_path = folder / "images.npy"

    print("\nBuilding:", name)

    if (
        image_path.is_file()
        and sha109(image_path) ==
        record["images_sha256"]
    ):

        print("Existing cache: VERIFIED")

    else:

        temporary = folder / "images_building.npy"

        array = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float32,
            shape=(len(dataset), 3, 384, 384)
        )

        written = set()

        for i in range(len(dataset)):

            item = dataset[i]

            item_id = str(item[id_key])

            j = index_map[item_id]

            assert j not in written

            image = item["image"]

            if isinstance(image, torch.Tensor):
                image = image.detach().cpu().numpy()

            image = np.asarray(
                image,
                dtype=np.float32
            )

            assert image.shape == (3, 384, 384)
            assert np.isfinite(image).all()

            assert str(item["file_id"]) == (
                str(metadata[j]["file_id"])
            )

            if "label" in metadata[j]:

                assert int(item["label"]) == (
                    int(metadata[j]["label"])
                )

            array[j] = image

            written.add(j)

            if (i + 1) % 160 == 0:

                print(
                    name,
                    i + 1, "/", len(dataset)
                )

        assert len(written) == len(dataset)

        array.flush()

        del array

        actual_sha = sha109(temporary)

        print("Original SHA256:",
              record["images_sha256"])

        print("Rebuilt SHA256:", actual_sha)

        assert actual_sha == (
            record["images_sha256"]
        ), "Cross-platform cache mismatch. Stop for review."

        temporary.replace(image_path)

    shutil.copy2(
        metadata_path,
        folder / "metadata.json"
    )

    assert sha109(image_path) == (
        record["images_sha256"]
    )

    assert sha109(
        folder / "metadata.json"
    ) == record["metadata_sha256"]

    elapsed = time.perf_counter() - start

    cache_results110.append({
        "dataset": name,
        "samples": len(dataset),
        "images_sha256": sha109(image_path),
        "metadata_sha256": sha109(metadata_path),
        "exact_original_cache": True,
        "seconds": elapsed
    })

    print(name, "| Exact original cache: PASS")

# 7. Verified official ConvNeXt pretrained weights

weights_manifest110 = pd.read_csv(
    inputs109["pretrained_model_manifest"]
)

row110 = weights_manifest110[
    weights_manifest110.backbone == "convnext_tiny"
].iloc[0]

weight_name110 = Path(
    row110.weight_path
).name

weight_matches110 = list(
    (ROOT / "pretrained_weights").rglob(
        weight_name110
    )
)

assert len(weight_matches110) == 1

WEIGHT110 = weight_matches110[0]

WEIGHT_SHA110 = str(
    row110.weight_sha256
)

assert sha109(WEIGHT110) == WEIGHT_SHA110

print("\nConvNeXt pretrained weights: PASS")

# 8. Fixed technical smoke batch

train_eligible110 = (
    train110.background_randomization_eligible
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
)

sample110 = pd.concat([
    train110.loc[train_eligible110].sample(
        n=12, random_state=42
    ),
    train110.loc[~train_eligible110].sample(
        n=4, random_state=42
    )
]).reset_index(drop=True)

assert len(sample110) == 16

# 9. Test both GPUs sequentially

gpu_results110 = []

for gpu_index, regime in [
    (0, "T1"),
    (1, "T1"),
    (0, "T2"),
    (1, "T3")
]:

    device = torch.device(
        f"cuda:{gpu_index}"
    )

    torch.cuda.set_device(device)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    trainer110.set_seed(42)

    model = trainer110.make_model(
        "convnext_tiny",
        42,
        WEIGHT110,
        WEIGHT_SHA110
    ).to(device)

    optimizer = trainer110.make_optimizer(
        model,
        backbone_lr=1e-4,
        head_lr=1e-3,
        weight_decay=1e-4
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    dataset = paired110.FallbackPairedDataset(
        sample110,
        train_bg110,
        DATA,
        MASK_RUN,
        POLICY,
        BG,
        regime=regime,
        size=384,
        seed=42,
        verify_files=True
    )

    loader = trainer110.make_loader(
        dataset,
        seed=42,
        epoch=0,
        batch_size=16,
        workers=0,
        shuffle=True,
        pin_memory=True
    )

    weights = torch.tensor(
        protocol109["class_weights"],
        dtype=torch.float32,
        device=device
    )

    metrics = trainer110.train_epoch(
        model,
        loader,
        optimizer,
        scaler,
        paired110.paired_objective,
        weights,
        regime,
        0.1 if regime == "T3" else 0.0,
        device
    )

    assert metrics["images_seen"] == 16
    assert metrics["optimizer_updates"] == 1
    assert metrics["amp_skipped_updates"] == 0

    expected_randomized = (
        12 if regime in ["T2", "T3"] else 0
    )

    assert metrics["randomized_images"] == (
        expected_randomized
    )

    assert np.isfinite(
        metrics["mean_batch_loss"]
    )

    if regime == "T3":

        assert metrics["consistency_loss"] > 0

    else:

        assert abs(
            metrics["consistency_loss"]
        ) < 1e-8

    gpu_results110.append({
        "gpu": gpu_index,
        "backbone": "convnext_tiny",
        "regime": regime,
        "peak_memory_gib": (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        ),
        **metrics,
        "status": "PASS"
    })

    print(
        "GPU:", gpu_index,
        "|", regime,
        "| Loss:", round(
            metrics["mean_batch_loss"], 6
        ),
        "| JS:", round(
            metrics["consistency_loss"], 6
        ),
        "| Randomized:", metrics["randomized_images"],
        "| PASS"
    )

    del model, optimizer, scaler
    del dataset, loader, weights

    gc.collect()
    torch.cuda.empty_cache()

torch.cuda.set_device(0)

assert len(gpu_results110) == 4

# 10. Save local preflight evidence

REPORT110 = (
    WORK / "BI-EDE_Kaggle_Preflight"
)

REPORT110.mkdir(exist_ok=True)

pd.DataFrame(gpu_results110).to_csv(
    REPORT110 / "gpu_integration_preflight.csv",
    index=False
)

report110 = {
    "platform": "Kaggle",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda,

    "validation_caches": cache_results110,
    "gpu_smoke_cases_passed": 4,

    "cross_platform_runtime_identical": False,

    "definitive_training_started": False,
    "test_data_accessed": False
}

report_path110 = (
    REPORT110 / "gpu_integration_report.json"
)

report_path110.write_text(
    json.dumps(report110, indent=2)
)

print("\nGPU INTEGRATION SUMMARY")

print(pd.DataFrame(gpu_results110)[[
    "gpu",
    "regime",
    "mean_batch_loss",
    "consistency_loss",
    "peak_memory_gib",
    "status"
]].to_string(index=False))

print("\nCache location:", CACHE110)

print("Report:", report_path110)
print("Report SHA256:", sha109(report_path110))

print(
    "Working storage free GiB:",
    round(
        shutil.disk_usage(WORK).free / 1024**3,
        2
    )
)

print("\nSTATUS: CELL 110K COMPLETE")
print("VALIDATION CACHE: 2/2 EXACT MATCH")
print("GPU TRAINING-STEP TESTS: 4/4 PASS")
print("BOTH KAGGLE GPUS: VERIFIED")
print("DEFINITIVE TRAINING: NOT STARTED")
print("PARALLEL RUNNER: PENDING")
print("DURABLE CHECKPOINT BACKUP: PENDING")
print("TEST DATA: LOCKED")
