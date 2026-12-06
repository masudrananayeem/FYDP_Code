# ============================================================
# BI-EDE | Stage 03 | Cell 94C
# Final Resolution Freeze + Lossless Validation Cache
# ============================================================

import os
import gc
import json
import time
import shutil
import hashlib
import zipfile
import importlib.util
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from datetime import datetime, timezone
from torch.utils.data import DataLoader

assert torch.cuda.is_available()

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

PILOT = PERMANENT / "resolution_pilot_v1"

BACKUP93 = PERMANENT / (
    "BI-EDE_Cell93C_Pilot_Evidence_20261130T160212_870063Z.zip"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT94 = PERMANENT / "resolution_freeze" / RUN

CACHE = Path("/content/BI-EDE") / "validation_cache" / RUN

SIZE = 384

def sha94(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Verify actual resolution pilot results
# ============================================================

assert sha94(BACKUP93) == (
    "f73d69e2b1c0a612d44056d41bb80efdd"
    "312a4376b93b8ae36ee2aa3b3d99bf6"
)

plan_path = PILOT / "frozen_pilot_plan.json"

assert sha94(plan_path) == (
    "7f7cebdb49d6dec18c53148899b049578"
    "bc3b87197de1e7c3cffc1ae00fcf377"
)

plan = json.loads(plan_path.read_text())

comparison_path = (
    PILOT / "resolution_pilot_comparison.csv"
)

pilot_report = json.loads(
    (PILOT / "resolution_pilot_report.json")
    .read_text()
)

assert sha94(comparison_path) == (
    pilot_report["comparison_sha256"]
)

comparison = pd.read_csv(comparison_path)

assert len(comparison) == 3

assert comparison[
    "epochs_completed"
].eq(5).all()

assert set(comparison["resolution"]) == {
    224, 320, 384
}

for size in [224, 320, 384]:

    folder = PILOT / f"resolution_{size}"

    completion = json.loads(
        (folder / "completion.json").read_text()
    )

    assert completion["epochs_completed"] == 5

    for name, expected in completion[
        "artifacts"
    ].items():

        assert sha94(
            folder / name
        ) == expected, name

    print(
        f"Resolution {size}: "
        "checkpoint and artifact integrity PASS"
    )

reference = comparison.sort_values(
    ["best_challenge_nll", "resolution"]
).iloc[0]

eligible = comparison.loc[

    (
        comparison["best_challenge_nll"]
        <= reference["best_challenge_nll"] + 0.01
    )

    &

    (
        comparison["clean_nll_at_best_challenge"]
        <= reference["clean_nll_at_best_challenge"] + 0.02
    )
]

selected = int(
    eligible.sort_values(
        "resolution"
    ).iloc[0]["resolution"]
)

assert selected == 384

assert pilot_report[
    "numerical_recommendation"
] == selected

assert comparison[
    "amp_skipped_updates_total"
].eq(0).all()

print("\nFrozen selection rule: PASS")
print("Selected common resolution:", selected)

OUT94.mkdir(parents=True, exist_ok=False)

# ============================================================
# 2. Load previously verified dataset factories
# ============================================================

# Cell 93C must have completed in this runtime.
# These are the existing verified factory and modules.

assert callable(make_datasets)

assert sha94(manifest_path) == (
    plan["revised_policy_sha256"]
)

assert sha94(schedule_path) == (
    plan["revised_schedule_sha256"]
)

assert sha94(trainer_path) == (
    plan["trainer_sha256"]
)

assert sha94(paired_path) == (
    plan["paired_pipeline_sha256"]
)

assert sha94(challenge_path) == (
    plan["challenge_pipeline_sha256"]
)

assert sha94(adapter_path) == (
    plan["challenge_adapter_sha256"]
)

train94, clean94, challenge94 = (
    make_datasets(SIZE)
)

assert len(train94) == 1823
assert len(clean94) == 445
assert len(challenge94) == 1179

assert train[
    "proposed_split"
].eq("train").all()

assert selection[
    "proposed_split"
].eq("selection").all()

assert selection_schedule[
    "validated_partition"
].eq("selection").all()

print("Source-only cache scope: PASS")

# ============================================================
# 3. Freeze resolution and preprocessing
# ============================================================

freeze = {

    "cell": "94C",

    "run_id": RUN,

    "selected_resolution": SIZE,

    "common_resolution_all_backbones": True,

    "resolution_pilot_runs": 3,

    "resolution_pilot_epochs": 15,

    "pilot_backbone": "efficientnet_b0",

    "pilot_regime": "T1",

    "pilot_seed": 42,

    "selection_rule": plan["selection_rule"],

    "best_challenge_nll": float(
        reference["best_challenge_nll"]
    ),

    "clean_nll_at_best_challenge": float(
        reference["clean_nll_at_best_challenge"]
    ),

    "challenge_macro_f1": float(
        reference["challenge_f1_at_best_challenge"]
    ),

    "challenge_recall_mosaic": float(
        reference["challenge_recall_mosaic"]
    ),

    "classwise_tradeoff": (
        "384 improved Healthy and Fungal challenge recall, "
        "but Mosaic challenge recall was lower."
    ),

    "visual_review_supports_higher_resolution": True,

    "training_preprocessing_changed": False,

    "revised_policy_sha256": sha94(manifest_path),

    "revised_schedule_sha256": sha94(schedule_path),

    "pilot_plan_sha256": sha94(plan_path),

    "pilot_comparison_sha256": sha94(comparison_path),

    "pipeline_sha256": sha94(paired_path),

    "challenge_pipeline_sha256": sha94(challenge_path),

    "challenge_adapter_sha256": sha94(adapter_path),

    "final_resolution_frozen": True,

    "final_hyperparameters_frozen": False,

    "definitive_training_authorized": False,

    "test_data_access": "locked"
}

(OUT94 / "resolution_freeze.json").write_text(
    json.dumps(freeze, indent=4)
)

comparison.to_csv(
    OUT94 / "resolution_pilot_comparison.csv",
    index=False
)

print("Resolution freeze record: SAVED")

# ============================================================
# 4. Check local disk before lossless cache creation
# ============================================================

CACHE.mkdir(parents=True, exist_ok=False)

required = (

    (len(clean94) + len(challenge94))

    * 3 * SIZE * SIZE * 4
)

free = shutil.disk_usage(
    CACHE
).free

print(
    "\nRequired cache GiB:",
    round(required / 1024**3, 3)
)

print(
    "Available disk GiB:",
    round(free / 1024**3, 3)
)

assert free > required + 2 * 1024**3

# ============================================================
# 5. Reusable lossless cached Dataset
# ============================================================

cache_module = r'''

import json
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset

class FixedEvaluationCache(Dataset):

    def __init__(self, folder):

        self.folder = Path(folder)

        self.metadata = json.loads(
            (self.folder / "metadata.json").read_text()
        )

        self.rows = self.metadata["rows"]
        self.array = None

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        if self.array is None:

            self.array = np.load(
                self.folder / "images.npy",
                mmap_mode="r",
                allow_pickle=False
            )

        row = dict(self.rows[index])

        row["image"] = torch.from_numpy(
            self.array[index].copy()
        )

        return row

'''

cache_module_path = (
    OUT94 / "fixed_evaluation_cache.py"
)

cache_module_path.write_text(cache_module)

spec = importlib.util.spec_from_file_location(
    "fixed_evaluation_cache",
    cache_module_path
)

cachelib = importlib.util.module_from_spec(spec)

spec.loader.exec_module(cachelib)

# ============================================================
# 6. Build exact float32 validation cache
# ============================================================

def build_cache(dataset, name):

    folder = CACHE / name

    folder.mkdir(
        parents=True, exist_ok=False
    )

    array_path = folder / "images.npy"

    array = np.lib.format.open_memmap(

        array_path,

        mode="w+",

        dtype=np.float32,

        shape=(len(dataset), 3, SIZE, SIZE)
    )

    loader = DataLoader(

        dataset,

        batch_size=16,

        num_workers=2,

        shuffle=False
    )

    rows = []
    offset = 0

    started = time.perf_counter()

    for batch in loader:

        values = (
            batch["image"].cpu().numpy()
        )

        assert values.dtype == np.float32
        assert np.isfinite(values).all()

        n = len(values)

        array[offset:offset+n] = values

        assert np.array_equal(
            array[offset:offset+n],
            values
        )

        for i in range(n):

            row = {

                "file_id": str(
                    batch["file_id"][i]
                ),

                "label": int(
                    batch["label"][i]
                )
            }

            for key in [
                "variant_id",
                "background_asset_id"
            ]:

                if key in batch:

                    row[key] = str(
                        batch[key][i]
                    )

            rows.append(row)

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

    metadata = {

        "name": name,

        "resolution": SIZE,

        "dtype": "float32",

        "shape": [
            len(dataset), 3, SIZE, SIZE
        ],

        "encoding": "lossless_numpy",

        "rows": rows,

        "images_sha256": sha94(array_path),

        "policy_sha256": sha94(manifest_path),

        "schedule_sha256": sha94(schedule_path),

        "preprocessing_sha256": sha94(paired_path),

        "challenge_adapter_sha256": sha94(adapter_path),

        "challenge_pipeline_sha256": sha94(challenge_path)
    }

    (folder / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    cached = cachelib.FixedEvaluationCache(
        folder
    )

    # Independent recomputation and readback.

    sample_indices = np.linspace(

        0, len(dataset)-1,

        num=12,

        dtype=int
    )

    for i in sample_indices:

        original = dataset[int(i)]
        restored = cached[int(i)]

        assert original["file_id"] == (
            restored["file_id"]
        )

        assert int(original["label"]) == (
            restored["label"]
        )

        assert torch.equal(
            original["image"],
            restored["image"]
        )

        for key in [
            "variant_id",
            "background_asset_id"
        ]:

            if key in original:

                assert original[key] == (
                    restored[key]
                )

    assert sha94(array_path) == (
        metadata["images_sha256"]
    )

    print(
        name,
        "| Cached:", len(cached),
        "| Exact sampled readback: 12/12 PASS"
    )

    return cached, {

        "name": name,

        "images": len(cached),

        "size_gib": (
            array_path.stat().st_size / 1024**3
        ),

        "build_seconds": (
            time.perf_counter() - started
        ),

        "images_sha256": sha94(array_path),

        "metadata_sha256": sha94(
            folder / "metadata.json"
        ),

        "exact_readback_samples": 12
    }

cached_clean, clean_record = build_cache(
    clean94, "selection_clean"
)

cached_challenge, challenge_record = build_cache(
    challenge94, "selection_challenge"
)

assert len(cached_clean) == 445
assert len(cached_challenge) == 1179

print("\nLossless cache creation: PASS")

# ============================================================
# 7. Measure actual DataLoader speed
# ============================================================

def loader_benchmark(dataset, name, workers):

    loader = DataLoader(

        dataset,

        batch_size=16,

        shuffle=False,

        num_workers=workers,

        pin_memory=True
    )

    started = time.perf_counter()

    seen = 0

    for batch in loader:

        seen += len(batch["file_id"])

        if seen >= 96:
            break

    seconds = time.perf_counter() - started

    return {

        "dataset": name,

        "workers": workers,

        "images": seen,

        "seconds": seconds,

        "images_per_second": (
            seen / seconds
        )
    }

speed_records = []

for ds, name in [

    (clean94, "original_clean"),

    (cached_clean, "cached_clean"),

    (challenge94, "original_challenge"),

    (cached_challenge, "cached_challenge")
]:

    row = loader_benchmark(
        ds, name, workers=2
    )

    speed_records.append(row)

    print(
        name,
        "| images/sec:",
        round(row["images_per_second"], 3)
    )

speed = pd.DataFrame(speed_records)

print("\nVALIDATION DATALOADER BENCHMARK")

print(
    speed.round(4).to_string(index=False)
)

speed.to_csv(
    OUT94 / "validation_cache_benchmark.csv",
    index=False
)

cache_manifest = {

    "cache_root": str(CACHE),

    "resolution": SIZE,

    "local_runtime_cache": True,

    "requires_rebuild_after_runtime_reset": True,

    "cache_encoding": "lossless_float32_numpy",

    "datasets": [

        clean_record,

        challenge_record
    ],

    "training_augmentation_cached": False,

    "fusion_cached": False,

    "test_data_cached": False,

    "training_images_excluded": 0
}

(OUT94 / "cache_manifest.json").write_text(
    json.dumps(cache_manifest, indent=4)
)

# ============================================================
# 8. Permanent lightweight metadata backup
# ============================================================

for name in [

    "selection_clean",

    "selection_challenge"
]:

    shutil.copy2(

        CACHE / name / "metadata.json",

        OUT94 / f"{name}_metadata.json"
    )

report94 = {

    "cell": "94C",

    "run_id": RUN,

    "resolution_frozen": 384,

    "cache_images": 1624,

    "clean_images": 445,

    "challenge_variants": 1179,

    "cache_lossless": True,

    "cache_readback_tests_passed": 24,

    "cache_local_only": True,

    "model_training_performed": False,

    "hyperparameter_pilot_pending": True,

    "final_hyperparameters_frozen": False,

    "definitive_runs_completed": 0,

    "test_data_access": "locked"
}

(OUT94 / "cell94_report.json").write_text(
    json.dumps(report94, indent=4)
)

artifacts94 = {

    p.name: sha94(p)

    for p in OUT94.iterdir()

    if p.is_file()
}

(OUT94 / "checkpoint.json").write_text(
    json.dumps(
        {"artifacts": artifacts94},
        indent=4
    )
)

backup94 = PERMANENT / (
    f"BI-EDE_Cell94C_{RUN}.zip"
)

with zipfile.ZipFile(

    backup94,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for p in sorted(OUT94.iterdir()):

        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup94) as z:

    assert z.testzip() is None

    for name, expected in artifacts94.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\nOutput directory:", OUT94)
print("Runtime cache:", CACHE)
print("Permanent backup:", backup94)
print("Backup SHA256:", sha94(backup94))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 94C COMPLETE")
print("FINAL RESOLUTION: 384 x 384")
print("LOSSLESS VALIDATION CACHE: PASS")
print("CACHED CLEAN IMAGES: 445")
print("CACHED CHALLENGE VARIANTS: 1179")
print("HYPERPARAMETER PILOT: PENDING")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
