# ============================================================
# BI-EDE | Stage 03 | Cell 92C
# Revised Pipeline Integration and GPU Checkpoint Recovery
# ============================================================

import json
import gc
import hashlib
import zipfile
import importlib.util
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from datetime import datetime, timezone

assert torch.cuda.is_available()

DEVICE = "cuda:0"
SEED = 42

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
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

MIGRATION = PERMANENT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = PERMANENT / "final_integration" / RUN

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)
    return h.hexdigest()

# 1. Verify previous evidence

backups = {
    "BI-EDE_Cell88C_20261130T123617_356696Z.zip":
    "6d8d5996ad6d085958f132f722b68f6cbd4317774af1bc7bc1814bff04fa5c87",

    "BI-EDE_Cell89C_20261130T124016_249552Z.zip":
    "5afcad215ccd7a7c516bda01a484256e7343b05b05b4bf99297facbf72a43452",

    "BI-EDE_Cell91C_20261130T125129_459589Z.zip":
    "b086c07459f2f6cafa24c1e624d2d0ffa64eafb6655998c03ce6d61efd177e4d"
}

for filename, expected in backups.items():

    assert sha(
        PERMANENT / filename
    ) == expected

for folder in [TRAINER, INTEGRATION, REVISED]:

    checkpoint = json.loads(
        (folder / "checkpoint.json").read_text()
    )

    for name, expected in checkpoint["artifacts"].items():

        assert sha(folder / name) == expected, name

assert sha(MIGRATION) == (
    "c29eb0b34af79d6c043da896cdf7071c"
    "591d3ff2d48bd89dc926ce4f11719c86"
)

migration = json.loads(MIGRATION.read_text())

DATA = Path(migration["source_root"])
MASK_RUN = Path(migration["original_mask_root"])
BUNDLE = Path(migration["stage02_bundle"])
BG = Path(migration["background_root"])

POLICY = BUNDLE / "policy"

integrity = json.loads(
    (BUNDLE / "release/bundle_integrity.json").read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():

    assert sha(BUNDLE / name) == expected

print("Previous evidence: PASS")
print("Stage 02 artifact integrity: PASS")

# 2. Load verified modules

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module

trainer = load_module(
    "bi_ede_trainer",
    TRAINER / "trainer_core.py"
)

pipeline = load_module(
    "bi_ede_pipeline",
    BUNDLE / "pipeline/fallback_dataset_pipeline.py"
)

challenge = load_module(
    "bi_ede_challenge",
    BUNDLE / "pipeline/challenge_pipeline.py"
)

adapter = load_module(
    "bi_ede_adapter",
    INTEGRATION / "challenge_dataset.py"
)

t4 = load_module(
    "bi_ede_t4",
    BUNDLE / "pipeline/t4_dataset_pipeline.py"
)

# 3. Verify revised manifest and source isolation

assert sha(DATA / "manifest.csv") == (
    migration["source_manifest_sha256"]
)

source = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

parent = pd.read_csv(
    POLICY / "mask_fallback_manifest.csv",
    keep_default_na=False
)

manifest_path = REVISED / "revised_mask_manifest.csv"
schedule_path = REVISED / "revised_challenge_schedule.csv"

policy = pd.read_csv(
    manifest_path, keep_default_na=False
)

schedule = pd.read_csv(
    schedule_path, keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns], source
)

assert len(policy) == 2504
assert policy["file_id"].is_unique

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

assert policy[
    "background_randomization_eligible"
].sum() == 2199

assert policy[
    "background_randomization_eligible"
].equals(policy["background_js_eligible"])

assert not (
    policy["background_randomization_eligible"]
    & ~parent["background_randomization_eligible"]
).any()

changed = (
    parent["background_randomization_eligible"]
    & ~policy["background_randomization_eligible"]
)

assert changed.sum() == 65

pd.testing.assert_frame_equal(
    policy.loc[~changed, parent.columns],
    parent.loc[~changed]
)

assert policy.loc[
    ~policy["background_randomization_eligible"],
    "selected_mask_relative_path"
].eq("").all()

train = policy.loc[
    policy["proposed_split"].eq("train")
].reset_index(drop=True)

selection = policy.loc[
    policy["proposed_split"].eq("selection")
].reset_index(drop=True)

fusion = policy.loc[
    policy["proposed_split"].eq("fusion")
].reset_index(drop=True)

assert len(train) == 1823
assert len(selection) == 445
assert len(fusion) == 236

assert train[
    "background_randomization_eligible"
].sum() == 1594

eligible_val = policy.loc[
    policy["proposed_split"].isin(
        ["selection", "fusion"]
    )
    & policy["background_randomization_eligible"]
].copy()

assert len(eligible_val) == 605
assert len(schedule) == 1815

assert schedule["variant_id"].is_unique

assert set(schedule["file_id"]) == set(
    eligible_val["file_id"]
)

assert schedule.groupby(
    "file_id"
).size().eq(3).all()

assert schedule.groupby(
    "file_id"
)["validated_family"].apply(
    lambda x: set(x) == {
        "neutral", "soil", "vegetation"
    }
).all()

original_schedule = pd.read_csv(
    BUNDLE / (
        "evidence/cell83/"
        "verified_challenge_schedule.csv"
    ),
    keep_default_na=False
)

expected_schedule = original_schedule.loc[
    original_schedule["file_id"].isin(
        eligible_val["file_id"]
    )
]

pd.testing.assert_frame_equal(
    schedule.reset_index(drop=True),
    expected_schedule.reset_index(drop=True)
)

print("Revised source manifest: PASS")
print("Source group isolation: PASS")
print("Challenge schedule integrity: PASS")

# Verify all retained mask versions.

eligible = policy.loc[
    policy["background_randomization_eligible"]
]

for r in eligible.itertuples(index=False):

    if r.mask_storage == "cell81_bundle":
        root = POLICY

    elif r.mask_storage == "original_mask_recovery":
        root = MASK_RUN

    else:
        raise RuntimeError("Invalid mask storage")

    path = root / r.selected_mask_relative_path

    assert path.resolve().is_relative_to(
        root.resolve()
    )

    assert sha(path) == r.selected_mask_sha256

print("Revised selected mask integrity: 2199/2199 PASS")

OUT.mkdir(parents=True, exist_ok=False)

# 4. Revised DataLoader integration

banks = pd.read_csv(
    BG / "background_bank_manifest.csv",
    keep_default_na=False
)

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values("asset_id").reset_index(drop=True)

assert len(train_bg) == 192

sample = train.groupby(
    ["class_id", "background_randomization_eligible"],
    group_keys=False
).head(1).reset_index(drop=True)

assert len(sample) == 6

challenge_sample = eligible_val.loc[
    eligible_val["proposed_split"].eq("selection")
].groupby(
    "class_id", group_keys=False
).head(1)

sample_schedule = schedule.loc[
    schedule["file_id"].isin(
        challenge_sample["file_id"]
    )
]

records = []

for size in [224, 320, 384]:

    paired = {}

    for regime in ["T1", "T2", "T3"]:

        ds = pipeline.FallbackPairedDataset(
            frame=sample,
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

        paired[regime] = next(iter(
            DataLoader(ds, batch_size=6)
        ))

    ds4 = t4.T4PairedDataset(
        sample, DATA,
        size=size,
        seed=SEED,
        verify_files=True
    )

    paired["T4"] = next(iter(
        DataLoader(ds4, batch_size=6)
    ))

    for regime, batch in paired.items():

        assert batch["view_a"].shape == (
            6, 3, size, size
        )

        assert batch["view_b"].shape == (
            6, 3, size, size
        )

        assert torch.isfinite(batch["view_a"]).all()
        assert torch.isfinite(batch["view_b"]).all()

        assert batch["file_id"] == paired["T1"]["file_id"]

        assert torch.equal(
            batch["label"],
            paired["T1"]["label"]
        )

    assert torch.equal(
        paired["T1"]["view_a"],
        paired["T2"]["view_a"]
    )

    assert torch.equal(
        paired["T2"]["view_a"],
        paired["T3"]["view_a"]
    )

    assert torch.equal(
        paired["T2"]["view_b"],
        paired["T3"]["view_b"]
    )

    b = paired["T2"]

    for i in range(6):

        if b["background_randomized"][i]:

            m = b["mask_a"][i]

            assert m.any()
            assert not m.all()

            assert torch.equal(
                b["view_a"][i][:, m],
                b["view_b"][i][:, m]
            )

        else:

            assert b["fallback_used"][i]
            assert not b["mask_a"][i].any()

            assert torch.equal(
                paired["T1"]["view_b"][i],
                b["view_b"][i]
            )

    assert b["background_randomized"].sum() == 3
    assert b["fallback_used"].sum() == 3

    clean_ds = pipeline.CleanDevelopmentDataset(
        selection.groupby(
            "class_id",
            group_keys=False
        ).head(1),
        DATA,
        size
    )

    clean_batch = next(iter(
        DataLoader(clean_ds, batch_size=3)
    ))

    challenge_ds = adapter.FixedChallengeDataset(
        frame=challenge_sample,
        schedule=sample_schedule,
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

    cb = next(iter(
        DataLoader(challenge_ds, batch_size=9)
    ))

    assert clean_batch["image"].shape == (
        3, 3, size, size
    )

    assert cb["image"].shape == (
        9, 3, size, size
    )

    assert torch.isfinite(clean_batch["image"]).all()
    assert torch.isfinite(cb["image"]).all()

    records.append({
        "resolution": size,
        "paired_regimes_tested": 4,
        "training_sample_images": 6,
        "challenge_sample_variants": 9,
        "foreground_preservation": True,
        "fallback_execution": True,
        "status": "PASS"
    })

    print(
        f"Resolution {size}: T1-T4, clean, "
        "challenge and fallback PASS"
    )

pd.DataFrame(records).to_csv(
    OUT / "resolution_integration_tests.csv",
    index=False
)

# 5. Synthetic GPU checkpoint resume

# No real research images are used for weight updates.

class SyntheticPairs(Dataset):

    def __init__(self):

        g = torch.Generator().manual_seed(92)

        self.a = torch.randn(
            12, 3, 16, 16,
            generator=g
        )

        self.b = self.a + 0.1 * torch.randn(
            self.a.shape,
            generator=g
        )

    def __len__(self):
        return 12

    def __getitem__(self, i):

        return {
            "file_id": f"SYNTHETIC_{i}",
            "view_a": self.a[i],
            "view_b": self.b[i],
            "label": i % 3,
            "background_randomized": i % 2 == 0
        }

weights = torch.tensor([
    1823 / (3 * 802),
    1823 / (3 * 258),
    1823 / (3 * 763)
], dtype=torch.float32)

def components():

    trainer.set_seed(SEED)

    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(768, 32),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(32, 3)
    ).to(DEVICE)

    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-3
    )

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True,
        init_scale=1024.0
    )

    return model, opt, sched, scaler

config = {
    "synthetic_gpu_test_only": True,
    "seed": SEED,
    "lambda_js": 0.5,
    "regime": "T3",
    "batch_size": 4,
    "trainer_sha256": sha(
        TRAINER / "trainer_core.py"
    ),
    "policy_sha256": sha(manifest_path)
}

def synthetic_epoch(model, opt, sched, scaler, epoch):

    loader = trainer.make_loader(
        SyntheticPairs(),
        seed=SEED,
        epoch=epoch,
        batch_size=4
    )

    metrics = trainer.train_epoch(
        model, loader, opt, scaler,
        pipeline.paired_objective,
        weights,
        "T3",
        0.5,
        DEVICE
    )

    assert metrics["optimizer_updates"] == 3
    assert metrics["amp_skipped_updates"] == 0

    sched.step()

    return {
        "epoch": epoch,
        **metrics
    }

model, opt, sched, scaler = components()

first = synthetic_epoch(
    model, opt, sched, scaler, 0
)

# Fixed numbers used only to test checkpoint selection.
# They are NOT measured validation performance.

state, actions = trainer.update_selection(
    trainer.initial_selection(),
    0, 1.0, 1.1
)

TEST_DIR = OUT / "synthetic_gpu_checkpoint"

refs = trainer.save_checkpoint(
    TEST_DIR,
    model, opt, sched, scaler,
    config,
    0,
    state,
    actions,
    [first],
    {}
)

assert set(refs) == {"clean", "challenge"}

continuous = synthetic_epoch(
    model, opt, sched, scaler, 1
)

expected_state = {
    k: v.detach().cpu().clone()
    for k, v in model.state_dict().items()
}

model2, opt2, sched2, scaler2 = components()

restored = trainer.resume_checkpoint(
    TEST_DIR,
    model2, opt2, sched2, scaler2,
    config
)

assert restored["epoch"] == 0

resumed = synthetic_epoch(
    model2, opt2, sched2, scaler2,
    restored["epoch"] + 1
)

max_difference = 0.0
exact = True

for name, value in model2.state_dict().items():

    current = value.detach().cpu()
    expected = expected_state[name]

    exact &= torch.equal(current, expected)

    max_difference = max(
        max_difference,
        float(
            (current - expected).abs().max()
        )
    )

    assert torch.allclose(
        current, expected,
        rtol=1e-5, atol=1e-6
    ), name

assert sched.state_dict() == sched2.state_dict()

assert scaler.state_dict() == scaler2.state_dict()

for key in [
    "mean_batch_loss",
    "mean_batch_classification",
    "consistency_loss"
]:

    assert np.isclose(
        continuous[key],
        resumed[key],
        rtol=1e-5,
        atol=1e-6
    )

print("\nGPU AMP checkpoint write/read: PASS")
print("GPU resumed epoch: PASS")
print("Scheduler recovery: PASS")
print("AMP scaler recovery: PASS")
print("Exact parameter replay:", exact)
print("Maximum parameter difference:", max_difference)

del model, model2, opt, opt2
gc.collect()
torch.cuda.empty_cache()

# 6. Save permanent integration evidence

report = {
    "cell": "92C",
    "run_id": RUN,
    "platform": "Google Colab",
    "gpu": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),

    "development_images": 2504,
    "randomization_eligible": 2199,
    "fallback_images": 305,

    "training_images": 1823,
    "training_eligible": 1594,
    "training_fallback": 229,

    "challenge_images": 605,
    "challenge_variants": 1815,

    "resolution_smoke_tests": [224, 320, 384],
    "resolution_integration_passed": True,

    "gpu_checkpoint_resume_passed": True,
    "gpu_resume_exact_parameter_replay": bool(exact),
    "gpu_resume_max_parameter_difference": max_difference,

    "gpu_resume_test_type": "synthetic_same_runtime",

    "fresh_runtime_resume_tested": False,
    "cross_platform_resume_tested": False,

    "source_manifest_sha256": sha(
        DATA / "manifest.csv"
    ),

    "revised_policy_sha256": sha(manifest_path),
    "revised_schedule_sha256": sha(schedule_path),

    "real_images_used_for_weight_updates": 0,

    "final_resolution_frozen": False,
    "final_hyperparameters_frozen": False,

    "supervisor_approval_verified": False,
    "original_scientific_gate_passed": False,
    "resolution_pilot_authorized": False,
    "definitive_training_authorized": False,

    "definitive_runs_completed": 0,
    "test_data_access": "locked"
}

(OUT / "integration_report.json").write_text(
    json.dumps(report, indent=4)
)

artifacts = {
    str(p.relative_to(OUT)): sha(p)
    for p in OUT.rglob("*")
    if p.is_file()
}

(OUT / "checkpoint.json").write_text(
    json.dumps({"artifacts": artifacts}, indent=4)
)

backup = PERMANENT / f"BI-EDE_Cell92C_{RUN}.zip"

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():

            z.write(
                p, str(p.relative_to(OUT))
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

print("\nSTATUS: CELL 92C COMPLETE")
print("REVISED PIPELINE INTEGRATION: PASS")
print("RESOLUTION COMPATIBILITY: 3/3 PASS")
print("GPU CHECKPOINT RESUME: PASS")
print("RESOLUTION PILOT: APPROVAL PENDING")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
