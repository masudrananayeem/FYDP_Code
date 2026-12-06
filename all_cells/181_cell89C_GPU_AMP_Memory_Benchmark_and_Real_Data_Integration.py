# ============================================================
# BI-EDE | Stage 03 | Cell 89C
# GPU AMP, Memory Benchmark and Real Data Integration
# ============================================================

import gc
import json
import time
import hashlib
import zipfile
import importlib.util
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from datetime import datetime, timezone

torch.set_num_threads(2)

assert torch.cuda.is_available()

DEVICE = "cuda:0"
SIZE = 320
SEED = 42

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

PREV = PERMANENT / (
    "trainer_preparation/20261130T123617_356696Z"
)

MIGRATION = PERMANENT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

BACKUP88 = PERMANENT / (
    "BI-EDE_Cell88C_20261130T123617_356696Z.zip"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = PERMANENT / "gpu_integration" / RUN

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module

# ============================================================
# 1. Verify previous evidence
# ============================================================

assert sha(BACKUP88) == (
    "6d8d5996ad6d085958f132f722b68f6cbd"
    "4317774af1bc7bc1814bff04fa5c87"
)

assert sha(MIGRATION) == (
    "c29eb0b34af79d6c043da896cdf7071c"
    "591d3ff2d48bd89dc926ce4f11719c86"
)

checkpoint = json.loads(
    (PREV / "checkpoint.json").read_text()
)

for name, expected in checkpoint["artifacts"].items():

    assert sha(PREV / name) == expected, name

migration = json.loads(
    MIGRATION.read_text()
)

DATA = Path(migration["source_root"])
MASK_RUN = Path(migration["original_mask_root"])
BUNDLE = Path(migration["stage02_bundle"])
BG = Path(migration["background_root"])

POLICY = BUNDLE / "policy"

integrity = json.loads(
    (BUNDLE / "release/bundle_integrity.json")
    .read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():

    assert sha(BUNDLE / name) == expected

assert sha(DATA / "manifest.csv") == (
    migration["source_manifest_sha256"]
)

assert sha(POLICY / "mask_fallback_manifest.csv") == (
    migration["policy_manifest_sha256"]
)

trainer = load_module(
    "bi_ede_trainer",
    PREV / "trainer_core.py"
)

pipeline = load_module(
    "bi_ede_pipeline",
    BUNDLE / "pipeline/fallback_dataset_pipeline.py"
)

t4 = load_module(
    "bi_ede_t4",
    BUNDLE / "pipeline/t4_dataset_pipeline.py"
)

challenge = load_module(
    "bi_ede_challenge",
    BUNDLE / "pipeline/challenge_pipeline.py"
)

print("Previous evidence: PASS")
print("Stage 02 integrity: PASS")
print("GPU:", torch.cuda.get_device_name(0))

OUT.mkdir(parents=True, exist_ok=False)

# ============================================================
# 2. Prepare source-only data
# ============================================================

policy = pd.read_csv(
    POLICY / "mask_fallback_manifest.csv",
    keep_default_na=False
)

source = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns],
    source
)

assert len(policy) == 2504
assert policy["file_id"].is_unique

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

train = policy.loc[
    policy["proposed_split"].eq("train")
].copy().reset_index(drop=True)

selection = policy.loc[
    policy["proposed_split"].eq("selection")
].copy().reset_index(drop=True)

fusion = policy.loc[
    policy["proposed_split"].eq("fusion")
].copy().reset_index(drop=True)

assert len(train) == 1823
assert len(selection) == 445
assert len(fusion) == 236

assert train[
    "background_randomization_eligible"
].sum() == 1641

weights = torch.tensor([
    1823 / (3 * 802),
    1823 / (3 * 258),
    1823 / (3 * 763)
], dtype=torch.float32)

banks = pd.read_csv(
    BG / "background_bank_manifest.csv",
    keep_default_na=False
)

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values("asset_id").reset_index(drop=True)

assert len(train_bg) == 192
assert banks["asset_id"].is_unique

weight_table = pd.read_csv(
    PREV / "pretrained_model_manifest.csv"
).set_index("backbone")

assert len(weight_table) == 3

for r in weight_table.itertuples():

    assert sha(
        Path(r.weight_path)
    ) == r.weight_sha256

print("Source population: PASS")
print("Source group isolation: PASS")
print("Pretrained weight integrity: 3/3 PASS")

def new_model(backbone):

    row = weight_table.loc[backbone]

    return trainer.make_model(
        backbone,
        seed=SEED,
        weight_path=Path(row["weight_path"]),
        expected_sha=row["weight_sha256"]
    )

# ============================================================
# 3. Reusable challenge Dataset implementation
# ============================================================

challenge_adapter = r'''

import hashlib
import numpy as np
import torch

from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset

class FixedChallengeDataset(Dataset):

    def __init__(
        self, frame, schedule, backgrounds,
        data_root, original_mask_root,
        policy_root, bg_root,
        preprocessing, compositor,
        size=320, verify_files=True
    ):

        assert frame["file_id"].is_unique

        assert frame[
            "background_randomization_eligible"
        ].all()

        assert frame["proposed_split"].isin(
            ["selection", "fusion"]
        ).all()

        assert set(frame["file_id"]) == set(
            schedule["file_id"]
        )

        assert schedule["variant_id"].is_unique

        assert schedule.groupby(
            "file_id"
        ).size().eq(3).all()

        self.frame = frame.set_index("file_id")

        self.schedule = schedule.reset_index(
            drop=True
        )

        self.backgrounds = backgrounds.set_index(
            "asset_id"
        )

        self.data_root = Path(data_root)
        self.original_mask_root = Path(original_mask_root)
        self.policy_root = Path(policy_root)
        self.bg_root = Path(bg_root)

        self.preprocessing = preprocessing
        self.compositor = compositor

        self.size = size
        self.verify_files = verify_files

    def __len__(self):

        return len(self.schedule)

    def __getitem__(self, idx):

        v = self.schedule.iloc[idx]

        r = self.frame.loc[v["file_id"]]

        bg = self.backgrounds.loc[
            v["validated_asset_id"]
        ]

        assert bg["bank"] == (
            r["proposed_split"] + "_challenge"
        )

        assert bg["family"] == v["validated_family"]

        source_path = (
            self.data_root / r["relative_path"]
        )

        if r["mask_storage"] == "cell81_bundle":

            mask_root = self.policy_root

        elif r["mask_storage"] == "original_mask_recovery":

            mask_root = self.original_mask_root

        else:

            raise RuntimeError("Invalid mask storage")

        mask_path = (
            mask_root / r["selected_mask_relative_path"]
        )

        bg_path = (
            self.bg_root / bg["relative_path"]
        )

        if self.verify_files:

            for path, expected in [
                (source_path, r["sha256"]),
                (mask_path, r["selected_mask_sha256"]),
                (bg_path, bg["sha256"])
            ]:

                assert (
                    self.preprocessing.file_sha(path)
                    == expected
                )

        image = self.preprocessing.load_rgb(
            source_path
        )

        with Image.open(mask_path) as im:
            mask = im.convert("L")

        clean, foreground = (
            self.compositor.aligned_letterbox(
                image, mask, self.size
            )
        )

        with Image.open(bg_path) as im:

            background = np.array(
                ImageOps.fit(
                    im.convert("RGB"),
                    (self.size, self.size),
                    method=Image.Resampling.BILINEAR
                )
            )

        composite = self.compositor.compose_challenge(
            clean, foreground, background
        )

        assert np.array_equal(
            composite[foreground],
            clean[foreground]
        )

        normalized = (
            self.preprocessing.normalize_imagenet(
                composite
            )
        )

        return {

            "file_id": v["file_id"],

            "variant_id": v["variant_id"],

            "label": int(r["class_id"]),

            "image": torch.from_numpy(normalized),

            "background_asset_id": v[
                "validated_asset_id"
            ]
        }

'''

challenge_path = OUT / "challenge_dataset.py"

challenge_path.write_text(challenge_adapter)

adapter = load_module(
    "bi_ede_challenge_dataset",
    challenge_path
)

schedule = pd.read_csv(
    BUNDLE / (
        "evidence/cell83/"
        "verified_challenge_schedule.csv"
    ),
    keep_default_na=False
)

assert len(schedule) == 1869
assert schedule["variant_id"].is_unique

assert schedule.groupby(
    "file_id"
).size().eq(3).all()

assert schedule.groupby(
    "file_id"
)["validated_family"].nunique().eq(3).all()

assert schedule[
    "validated_partition"
].value_counts().to_dict() == {
    "selection": 1215,
    "fusion": 654
}

eligible_validation = policy.loc[
    policy["proposed_split"].isin(
        ["selection", "fusion"]
    )
    & policy["background_randomization_eligible"]
].copy()

assert len(eligible_validation) == 623

assert set(schedule["file_id"]) == set(
    eligible_validation["file_id"]
)

asset_lookup = banks.set_index("asset_id")

assert schedule[
    "validated_asset_id"
].map(asset_lookup["bank"]).eq(
    schedule["validated_partition"] + "_challenge"
).all()

assert schedule[
    "validated_asset_id"
].map(asset_lookup["family"]).eq(
    schedule["validated_family"]
).all()

def make_challenge(frame, variants, size=SIZE):

    return adapter.FixedChallengeDataset(
        frame=frame,
        schedule=variants,
        backgrounds=banks,
        data_root=DATA,
        original_mask_root=MASK_RUN,
        policy_root=POLICY,
        bg_root=BG,
        preprocessing=pipeline,
        compositor=challenge,
        size=size,
        verify_files=True
    )

for partition, expected in [
    ("selection", 1215),
    ("fusion", 654)
]:

    frame = eligible_validation.loc[
        eligible_validation[
            "proposed_split"
        ].eq(partition)
    ]

    variants = schedule.loc[
        schedule[
            "validated_partition"
        ].eq(partition)
    ]

    ds = make_challenge(frame, variants)

    assert len(ds) == expected

    print(
        f"Full {partition} challenge Dataset: "
        f"{len(ds)} variants CONFIGURED"
    )

# ============================================================
# 4. Actual training DataLoader integration
# No model updates using real images
# ============================================================

sample = train.groupby(
    ["class_id", "mask_qa_status"],
    group_keys=False
).head(1).reset_index(drop=True)

assert len(sample) == 9

def make_paired(frame, regime, size=SIZE):

    return pipeline.FallbackPairedDataset(
        frame=frame,
        backgrounds=train_bg,
        data_root=DATA,
        original_mask_root=MASK_RUN,
        policy_root=POLICY,
        bg_root=BG,
        regime=regime,
        size=size,
        seed=SEED,
        verify_files=True
    )

datasets = {

    regime: make_paired(sample, regime)

    for regime in ["T1", "T2", "T3"]
}

datasets["T4"] = t4.T4PairedDataset(
    sample,
    DATA,
    size=SIZE,
    seed=SEED,
    verify_files=True
)

batches = {}

for regime, ds in datasets.items():

    loader = trainer.make_loader(
        ds,
        seed=SEED,
        epoch=0,
        batch_size=9,
        workers=0,
        shuffle=False
    )

    batch = next(iter(loader))

    assert batch["view_a"].shape == (
        9, 3, SIZE, SIZE
    )

    assert batch["view_b"].shape == (
        9, 3, SIZE, SIZE
    )

    assert torch.isfinite(
        batch["view_a"]
    ).all()

    assert torch.isfinite(
        batch["view_b"]
    ).all()

    batches[regime] = batch

    print(
        f"{regime} real-data DataLoader: PASS"
    )

assert (
    batches["T1"]["file_id"]
    == batches["T2"]["file_id"]
    == batches["T3"]["file_id"]
    == batches["T4"]["file_id"]
)

assert all(
    torch.equal(
        batch["label"],
        batches["T1"]["label"]
    )
    for batch in batches.values()
)

assert torch.equal(
    batches["T1"]["view_a"],
    batches["T2"]["view_a"]
)

assert torch.equal(
    batches["T2"]["view_a"],
    batches["T3"]["view_a"]
)

assert torch.equal(
    batches["T2"]["view_b"],
    batches["T3"]["view_b"]
)

assert batches["T2"][
    "background_randomized"
].sum().item() == 6

assert batches["T2"][
    "fallback_used"
].sum().item() == 3

assert not batches["T4"][
    "background_randomized"
].any()

print("Cross-regime alignment: PASS")
print("Randomized samples: 6")
print("Fallback samples: 3")

# ============================================================
# 5. Actual source validation DataLoader smoke test
# ============================================================

validation_sample = selection.groupby(
    ["class_id", "background_randomization_eligible"],
    group_keys=False
).head(1).reset_index(drop=True)

assert len(validation_sample) == 6

clean_ds = pipeline.CleanDevelopmentDataset(
    validation_sample,
    DATA,
    SIZE
)

clean_batch = next(iter(DataLoader(
    clean_ds,
    batch_size=6,
    shuffle=False
)))

assert clean_batch["image"].shape == (
    6, 3, SIZE, SIZE
)

challenge_sample = eligible_validation.loc[
    eligible_validation[
        "proposed_split"
    ].eq("selection")
].groupby(
    "class_id",
    group_keys=False
).head(1)

assert len(challenge_sample) == 3

sample_schedule = schedule.loc[
    schedule["file_id"].isin(
        challenge_sample["file_id"]
    )
]

challenge_ds = make_challenge(
    challenge_sample,
    sample_schedule
)

assert len(challenge_ds) == 9

challenge_batch = next(iter(DataLoader(
    challenge_ds,
    batch_size=9,
    shuffle=False
)))

assert challenge_batch["image"].shape == (
    9, 3, SIZE, SIZE
)

assert torch.isfinite(
    challenge_batch["image"]
).all()

print("Clean validation DataLoader: PASS")
print("Fixed challenge DataLoader: PASS")

# ============================================================
# 6. Real-image GPU forward integration
# Inference only; no optimization
# ============================================================

model = new_model(
    "mobilenet_v3_small"
).to(DEVICE)

model.eval()

with torch.inference_mode():

    for regime, batch in batches.items():

        paired = torch.cat([
            batch["view_a"],
            batch["view_b"]
        ]).to(DEVICE)

        logits = model(paired)

        assert logits.shape == (18, 3)
        assert torch.isfinite(logits).all()

        print(
            f"{regime} real-image GPU forward: PASS"
        )

    for name, batch in [

        ("clean", clean_batch),
        ("challenge", challenge_batch)

    ]:

        logits = model(
            batch["image"].to(DEVICE)
        )

        assert logits.shape == (
            len(batch["file_id"]), 3
        )

        assert torch.isfinite(logits).all()

        print(
            f"{name} validation GPU forward: PASS"
        )

del model, logits, paired
gc.collect()
torch.cuda.empty_cache()

# ============================================================
# 7. Synthetic GPU AMP training benchmark
# Actual weight updates use SYNTHETIC inputs only
# ============================================================

class SyntheticGPUData(Dataset):

    def __init__(self, count, size):

        self.count = count
        self.size = size

    def __len__(self):

        return self.count

    def __getitem__(self, i):

        g = torch.Generator().manual_seed(
            10000 + i
        )

        a = torch.randn(
            3, self.size, self.size,
            generator=g
        )

        b = a + 0.05 * torch.randn(
            a.shape,
            generator=g
        )

        return {

            "file_id": f"SYNTHETIC_{i}",

            "view_a": a,

            "view_b": b,

            "label": i % 3,

            "background_randomized": i % 2 == 0
        }

def synthetic_benchmark(backbone, batch_size):

    trainer.set_seed(SEED)

    model = new_model(backbone).to(DEVICE)

    optimizer = trainer.make_optimizer(
        model,
        backbone_lr=1e-4,
        head_lr=1e-3,
        weight_decay=1e-4
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True,
        init_scale=1024.0
    )

    ds = SyntheticGPUData(
        count=2 * batch_size,
        size=SIZE
    )

    loader = trainer.make_loader(
        ds,
        seed=SEED,
        epoch=0,
        batch_size=batch_size,
        workers=0,
        shuffle=False
    )

    torch.cuda.synchronize()

    metrics = trainer.train_epoch(
        model=model,
        loader=loader,
        optimizer=optimizer,
        scaler=scaler,
        objective=pipeline.paired_objective,
        weights=weights,
        regime="T3",
        lambda_js=0.5,
        device=DEVICE
    )

    torch.cuda.synchronize()

    assert metrics["images_seen"] == (
        2 * batch_size
    )

    assert metrics["optimizer_updates"] > 0

    return {

        "backbone": backbone,

        "input_size": SIZE,

        "source_batch_size": batch_size,

        "combined_view_batch_size": 2 * batch_size,

        "synthetic_images": 2 * batch_size,

        "optimizer_updates": metrics[
            "optimizer_updates"
        ],

        "amp_skipped_updates": metrics[
            "amp_skipped_updates"
        ],

        "peak_gpu_gib": metrics[
            "peak_gpu_gib"
        ],

        "peak_reserved_gpu_gib": (
            torch.cuda.max_memory_reserved()
            / 1024**3
        ),

        "elapsed_seconds": metrics["seconds"],

        "synthetic_images_per_second": metrics[
            "images_per_second"
        ],

        "status": "PASS"
    }

benchmark_records = []

print("\nSYNTHETIC GPU AMP BENCHMARK")

for backbone in trainer.BACKBONES:

    for batch_size in [8, 16]:

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        try:

            row = synthetic_benchmark(
                backbone, batch_size
            )

        except torch.cuda.OutOfMemoryError:

            row = {

                "backbone": backbone,

                "input_size": SIZE,

                "source_batch_size": batch_size,

                "combined_view_batch_size": (
                    2 * batch_size
                ),

                "status": "OOM"
            }

        benchmark_records.append(row)

        print(
            backbone,
            "| Batch:", batch_size,
            "| Status:", row["status"],
            "| Peak GPU GiB:",
            row.get("peak_gpu_gib", None),
            flush=True
        )

        gc.collect()
        torch.cuda.empty_cache()

benchmark = pd.DataFrame(
    benchmark_records
)

benchmark.to_csv(
    OUT / "synthetic_gpu_benchmark.csv",
    index=False
)

print("\nGPU BENCHMARK SUMMARY")

print(
    benchmark.round(4).to_string(index=False)
)

# ============================================================
# 8. Common tested batch-size feasibility
# ============================================================

common_candidates = []

for batch_size in [8, 16]:

    frame = benchmark.loc[
        benchmark["source_batch_size"].eq(
            batch_size
        )
    ]

    assert len(frame) == 3

    if frame["status"].eq("PASS").all():

        if frame[
            "amp_skipped_updates"
        ].eq(0).all():

            common_candidates.append(
                batch_size
            )

print(
    "\nCommon successful batch sizes:",
    common_candidates
)

recommended_batch = (

    max(common_candidates)

    if common_candidates

    else None
)

print(
    "Provisional batch-size candidate:",
    recommended_batch
)

# Not a frozen batch size.
# Resolution pilot can change memory requirements.

# ============================================================
# 9. Permanent execution report
# ============================================================

report = {

    "cell": "89C",

    "run_id": RUN,

    "platform": "Google Colab",

    "gpu": torch.cuda.get_device_name(0),

    "vram_gib": (
        torch.cuda.get_device_properties(0)
        .total_memory / 1024**3
    ),

    "real_data_training_loader_tested": True,

    "real_data_regimes_tested": [
        "T1", "T2", "T3", "T4"
    ],

    "real_training_images_forward_only": 9,

    "real_images_used_for_weight_updates": 0,

    "clean_validation_smoke_images": 6,

    "challenge_smoke_variants": 9,

    "configured_challenge_variants": 1869,

    "synthetic_gpu_benchmark_trials": 6,

    "successful_amp_trials": int(
        benchmark["status"].eq("PASS").sum()
    ),

    "common_tested_batch_sizes": (
        common_candidates
    ),

    "provisional_batch_size": recommended_batch,

    "benchmark_resolution": SIZE,

    "benchmark_lambda": 0.5,

    "benchmark_is_research_performance": False,

    "final_resolution_frozen": False,

    "final_batch_size_frozen": False,

    "real_epoch_duration_measured": False,

    "gpu_checkpoint_resume_tested": False,

    "visual_qa_provenance_remediation_pending": True,

    "supervisor_approval_amendment10_verified": False,

    "resolution_pilot_authorized": False,

    "definitive_training_authorized": False,

    "definitive_runs_completed": 0,

    "test_data_access": "locked",

    "trainer_sha256": sha(
        PREV / "trainer_core.py"
    ),

    "challenge_dataset_sha256": sha(
        challenge_path
    ),

    "source_manifest_sha256": sha(
        DATA / "manifest.csv"
    ),

    "policy_manifest_sha256": sha(
        POLICY / "mask_fallback_manifest.csv"
    )
}

(OUT / "gpu_integration_report.json").write_text(
    json.dumps(report, indent=4)
)

artifacts = {

    str(p.relative_to(OUT)): sha(p)

    for p in OUT.rglob("*")

    if p.is_file()
    and "__pycache__" not in p.parts
}

(OUT / "checkpoint.json").write_text(
    json.dumps(
        {"artifacts": artifacts},
        indent=4
    )
)

# ============================================================
# 10. Immediate permanent backup
# ============================================================

backup = PERMANENT / (
    f"BI-EDE_Cell89C_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for name in artifacts:

        z.write(
            OUT / name,
            name
        )

    z.write(
        OUT / "checkpoint.json",
        "checkpoint.json"
    )

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for name, expected in artifacts.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\nOutput directory:", OUT)
print("Permanent backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 89C COMPLETE")
print("REAL DATA INTEGRATION: PASS")
print("FIXED CHALLENGE DATALOADER: PASS")

print(
    "COMMON GPU AMP BATCH:",
    recommended_batch
    if recommended_batch is not None
    else "BLOCKED"
)

print("RESOLUTION PILOT: APPROVAL PENDING")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
