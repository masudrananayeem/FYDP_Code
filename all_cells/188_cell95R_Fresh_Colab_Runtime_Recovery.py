# ============================================================
# BI-EDE | Cell 95R
# Fresh Colab Runtime Recovery
# ============================================================

import os
import sys
import json
import hashlib
import shutil
import platform
import subprocess
import importlib.util

import numpy as np
import pandas as pd
import torch
import torchvision

from pathlib import Path
from google.colab import drive, userdata
from torch.utils.data import DataLoader

torch.set_num_threads(2)

drive.mount("/content/drive")

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# ============================================================
# 1. Recover permanent research evidence
# ============================================================

MIGRATION = PERMANENT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

TRAINER = PERMANENT / (
    "trainer_preparation/20261130T123617_356696Z"
)

INTEGRATION = PERMANENT / (
    "gpu_integration/20261130T124016_249552Z"
)

REVISED = PERMANENT / (
    "revised_mask_policy/20261130T125129_459589Z"
)

FREEZE94 = PERMANENT / (
    "resolution_freeze/20261130T160718_243619Z"
)

PILOT95 = PERMANENT / "resolution_pilot_v1"

OUT95 = PERMANENT / "hyperparameter_pilot_v1"

migration = json.loads(MIGRATION.read_text())

assert sha(
    OUT95 / "frozen_search_plan.json"
) == (
    "1fdbde8b555648b38794025c8d75cb6bad"
    "2d0eb6981995b3ffa1dc06b59a6f8a"
)

plan95 = json.loads(
    (OUT95 / "frozen_search_plan.json").read_text()
)

assert sha(
    PILOT95 / "frozen_pilot_plan.json"
) == (
    "7f7cebdb49d6dec18c53148899b049578"
    "bc3b87197de1e7c3cffc1ae00fcf377"
)

old_plan95 = json.loads(
    (PILOT95 / "frozen_pilot_plan.json").read_text()
)

print("Frozen research plans: PASS")

# ============================================================
# 2. Verify saved epoch checkpoints
# ============================================================

trial_names = [
    "HP01_T1_LR_1e-5",
    "HP02_T2_LAMBDA_0",
    "HP03_T3_LAMBDA_0.1",
    "HP04_T3_LAMBDA_0.5",
    "HP05_T3_LAMBDA_1.0"
]

completed_epochs = 0

print("\nCHECKPOINT RECOVERY STATUS")

for name in trial_names:

    folder = OUT95 / name
    pointer_path = folder / "latest.json"

    if not pointer_path.exists():

        print(name, "| Not started")
        continue

    pointer = json.loads(
        pointer_path.read_text()
    )

    checkpoint_path = (
        folder / pointer["filename"]
    )

    assert checkpoint_path.resolve().is_relative_to(
        folder.resolve()
    )

    assert sha(checkpoint_path) == pointer["sha256"]

    # Trusted, self-generated research checkpoint only.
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
        OUT95 / "frozen_search_plan.json"
    )

    for ref in ckpt["best_refs"].values():

        assert sha(
            folder / ref["filename"]
        ) == ref["sha256"]

    epochs = ckpt["epoch"] + 1

    assert len(ckpt["history"]) == epochs

    assert 1 <= epochs <= 5

    completed_epochs += epochs

    print(
        name,
        "| Completed:", epochs, "/5",
        "| Checkpoint: PASS"
    )

    if epochs < 5:

        print(
            "Next epoch:", epochs + 1
        )

    del ckpt

print(
    "\nVerified new pilot epochs:",
    completed_epochs, "/25"
)

# ============================================================
# 3. GPU and runtime compatibility
# ============================================================

print("\nCUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available(), (
    "GPU unavailable. Saved checkpoints are safe."
)

current_runtime = {

    "platform": "Google Colab",

    "gpu": torch.cuda.get_device_name(0),

    "python": platform.python_version(),

    "torch": str(torch.__version__),

    "torchvision": str(torchvision.__version__),

    "cuda": torch.version.cuda
}

print("Current runtime:", current_runtime)
print("Original runtime:", old_plan95["runtime"])

assert current_runtime == old_plan95["runtime"], (
    "Runtime configuration changed. "
    "Report this output before resuming."
)

print("Runtime compatibility: PASS")

# ============================================================
# 4. Restore the three development datasets
# ============================================================

try:
    import kagglehub

except ImportError:

    subprocess.check_call([
        sys.executable,
        "-m", "pip", "install", "-q", "kagglehub"
    ])

    import kagglehub

OWNER = "mdmahamudulhanhv"

slugs = [

    "bi-ede-source-development",

    "bi-ede-stage02-mask-recovery",

    "bi-ede-stage02-development-release"
]

os.environ["KAGGLE_API_TOKEN"] = (
    userdata.get("KAGGLE_API_TOKEN")
)

downloaded95 = {}

try:

    for slug in slugs:

        print("\nRestoring:", slug)

        downloaded95[slug] = Path(
            kagglehub.dataset_download(
                f"{OWNER}/{slug}"
            )
        )

        print(downloaded95[slug])

finally:

    os.environ.pop("KAGGLE_API_TOKEN", None)

DATA = Path(migration["source_root"])
MASK_RUN = Path(migration["original_mask_root"])
BUNDLE = Path(migration["stage02_bundle"])
BG = Path(migration["background_root"])

POLICY = BUNDLE / "policy"

assert DATA.exists()
assert MASK_RUN.exists()
assert BUNDLE.exists()

assert sha(DATA / "manifest.csv") == (
    old_plan95["source_manifest_sha256"]
)

integrity = json.loads(
    (BUNDLE / "release/bundle_integrity.json")
    .read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():

    assert sha(BUNDLE / name) == expected, name

print("Development dataset recovery: PASS")
print("Stage 02 integrity: 465/465 PASS")

# ============================================================
# 5. Restore trainer and preprocessing modules
# ============================================================

trainer_path = TRAINER / "trainer_core.py"

paired_path = (
    BUNDLE / "pipeline/fallback_dataset_pipeline.py"
)

challenge_path = (
    BUNDLE / "pipeline/challenge_pipeline.py"
)

adapter_path = (
    INTEGRATION / "challenge_dataset.py"
)

for path, key in [

    (trainer_path, "trainer_sha256"),

    (paired_path, "paired_pipeline_sha256"),

    (challenge_path, "challenge_pipeline_sha256"),

    (adapter_path, "challenge_adapter_sha256")
]:

    assert sha(path) == old_plan95[key]

trainer = load_module(
    "bi_ede_trainer", trainer_path
)

pipeline = load_module(
    "bi_ede_pipeline", paired_path
)

challenge = load_module(
    "bi_ede_challenge", challenge_path
)

adapter = load_module(
    "bi_ede_adapter", adapter_path
)

cachelib = load_module(
    "fixed_evaluation_cache",
    FREEZE94 / "fixed_evaluation_cache.py"
)

checkpoint94 = json.loads(
    (FREEZE94 / "checkpoint.json").read_text()
)

for name, expected in checkpoint94["artifacts"].items():

    assert sha(FREEZE94 / name) == expected

print("Trainer and pipeline recovery: PASS")

# ============================================================
# 6. Restore source-only research population
# ============================================================

manifest_path = (
    REVISED / "revised_mask_manifest.csv"
)

schedule_path = (
    REVISED / "revised_challenge_schedule.csv"
)

assert sha(manifest_path) == (
    old_plan95["revised_policy_sha256"]
)

assert sha(schedule_path) == (
    old_plan95["revised_schedule_sha256"]
)

policy = pd.read_csv(
    manifest_path, keep_default_na=False
)

train = policy.loc[
    policy["proposed_split"].eq("train")
].sort_values("file_id").reset_index(drop=True)

selection = policy.loc[
    policy["proposed_split"].eq("selection")
].sort_values("file_id").reset_index(drop=True)

eligible_selection = selection.loc[
    selection["background_randomization_eligible"]
].copy()

schedule = pd.read_csv(
    schedule_path, keep_default_na=False
)

selection_schedule = schedule.loc[
    schedule["validated_partition"].eq("selection")
].copy()

banks = pd.read_csv(
    BG / "background_bank_manifest.csv",
    keep_default_na=False
)

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values("asset_id").reset_index(drop=True)

assert len(train) == 1823
assert len(selection) == 445
assert len(eligible_selection) == 393
assert len(selection_schedule) == 1179

assert train[
    "background_randomization_eligible"
].sum() == 1594

weight_table = pd.read_csv(
    TRAINER / "pretrained_model_manifest.csv"
).set_index("backbone")

weight_row = weight_table.loc["efficientnet_b0"]

WEIGHT_PATH = Path(weight_row["weight_path"])
WEIGHT_SHA = weight_row["weight_sha256"]

assert sha(WEIGHT_PATH) == (
    old_plan95["pretrained_sha256"]
)

print("Source population: PASS")
print("Pretrained weights: PASS")

# ============================================================
# 7. Rebuild original lossless validation cache
# ============================================================

cache_manifest95 = json.loads(
    (FREEZE94 / "cache_manifest.json").read_text()
)

CACHE = Path(cache_manifest95["cache_root"])

CACHE.mkdir(parents=True, exist_ok=True)

clean_original = pipeline.CleanDevelopmentDataset(
    selection, DATA, 384
)

challenge_original = adapter.FixedChallengeDataset(

    frame=eligible_selection,

    schedule=selection_schedule,

    backgrounds=banks,

    data_root=DATA,

    original_mask_root=MASK_RUN,

    policy_root=POLICY,

    bg_root=BG,

    preprocessing=pipeline,

    compositor=challenge,

    size=384,

    verify_files=True
)

datasets = {

    "selection_clean": clean_original,

    "selection_challenge": challenge_original
}

for record in cache_manifest95["datasets"]:

    name = record["name"]

    folder = CACHE / name

    folder.mkdir(parents=True, exist_ok=True)

    array_path = folder / "images.npy"

    saved_metadata = (
        FREEZE94 / f"{name}_metadata.json"
    )

    assert sha(saved_metadata) == (
        record["metadata_sha256"]
    )

    metadata = json.loads(
        saved_metadata.read_text()
    )

    if (
        array_path.exists()
        and sha(array_path) == record["images_sha256"]
    ):

        print(name, "| Existing cache verified")

    else:

        print("\nRebuilding:", name, flush=True)

        dataset = datasets[name]

        array = np.lib.format.open_memmap(

            array_path,

            mode="w+",

            dtype=np.float32,

            shape=(len(dataset), 3, 384, 384)
        )

        loader = DataLoader(

            dataset,

            batch_size=16,

            num_workers=2,

            shuffle=False
        )

        offset = 0

        for batch in loader:

            values = batch["image"].cpu().numpy()

            assert values.dtype == np.float32
            assert np.isfinite(values).all()

            n = len(values)

            array[offset:offset+n] = values

            for i in range(n):

                row = metadata["rows"][offset+i]

                assert row["file_id"] == str(
                    batch["file_id"][i]
                )

                assert row["label"] == int(
                    batch["label"][i]
                )

                for key in [
                    "variant_id",
                    "background_asset_id"
                ]:

                    if key in batch:

                        assert row[key] == str(
                            batch[key][i]
                        )

            offset += n

            if offset % 160 == 0:

                print(
                    name,
                    offset, "/", len(dataset),
                    flush=True
                )

        assert offset == len(dataset)

        array.flush()
        del array

        assert sha(array_path) == (
            record["images_sha256"]
        ), "Rebuilt cache differs from original"

    shutil.copy2(
        saved_metadata,
        folder / "metadata.json"
    )

    assert sha(folder / "metadata.json") == (
        record["metadata_sha256"]
    )

    print(
        name,
        "| Exact original cache SHA256: PASS"
    )

# ============================================================
# 8. Final recovery status
# ============================================================

print("\nSTATUS: CELL 95R COMPLETE")
print("GPU RUNTIME: PASS")
print("SAVED CHECKPOINTS: VERIFIED")
print("DEVELOPMENT DATASETS: RESTORED")
print("TRAINER AND PIPELINE: RESTORED")
print("LOSSLESS VALIDATION CACHE: RESTORED")

print(
    "COMPLETED PILOT EPOCHS:",
    completed_epochs, "/25"
)

print("READY TO RESUME CELL 95C")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
