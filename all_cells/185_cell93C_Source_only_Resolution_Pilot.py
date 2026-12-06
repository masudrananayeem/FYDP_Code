# ============================================================
# BI-EDE | Stage 03 | Scientific Cell 93C
# Source-only Resolution Pilot
# EfficientNet-B0 | T1 | Seed 42
# 224 vs 320 vs 384 | 5 epochs each
# ============================================================

import os
import gc
import json
import time
import hashlib
import zipfile
import importlib.util
import platform

import numpy as np
import pandas as pd
import torch
import torchvision

from pathlib import Path
from datetime import datetime, timezone
from torch.utils.data import DataLoader

assert torch.cuda.is_available()

DEVICE = "cuda:0"
SEED = 42
BATCH_SIZE = 16
EPOCHS = 5
WORKERS = 2
RESOLUTIONS = [224, 320, 384]

torch.set_num_threads(2)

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

FINAL = PERMANENT / (
    "final_integration/20261130T125407_838174Z"
)

MIGRATION = PERMANENT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

OUT = PERMANENT / "resolution_pilot_v1"

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):

            h.update(block)

    return h.hexdigest()

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()

def atomic_json(obj, path):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(obj, indent=4)
    )

    os.replace(temp, path)

def atomic_csv(frame, path):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(temp, index=False)

    os.replace(temp, path)

# ============================================================
# 1. Verify previous evidence
# ============================================================

backups = {

    "BI-EDE_Cell88C_20261130T123617_356696Z.zip":
    "6d8d5996ad6d085958f132f722b68f6cbd4317774af1bc7bc1814bff04fa5c87",

    "BI-EDE_Cell89C_20261130T124016_249552Z.zip":
    "5afcad215ccd7a7c516bda01a484256e7343b05b05b4bf99297facbf72a43452",

    "BI-EDE_Cell91C_20261130T125129_459589Z.zip":
    "b086c07459f2f6cafa24c1e624d2d0ffa64eafb6655998c03ce6d61efd177e4d",

    "BI-EDE_Cell92C_20261130T125407_838174Z.zip":
    "191514dd840972b2f011f1d7989390d8eb888e23c57692e458e798003327afdd"
}

for name, expected in backups.items():

    assert sha(
        PERMANENT / name
    ) == expected, name

for folder in [
    TRAINER,
    INTEGRATION,
    REVISED,
    FINAL
]:

    checkpoint = json.loads(
        (folder / "checkpoint.json").read_text()
    )

    for name, expected in checkpoint["artifacts"].items():

        assert sha(folder / name) == expected, name

assert sha(MIGRATION) == (
    "c29eb0b34af79d6c043da896cdf7071c"
    "591d3ff2d48bd89dc926ce4f11719c86"
)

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

    assert sha(BUNDLE / name) == expected, name

print("Previous evidence: PASS")
print("Stage 02 integrity: PASS")

# ============================================================
# 2. Record supervisor-reported approval
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

approval_path = OUT / "pilot_approval.json"

if not approval_path.exists():

    approval = {

        "amendment": "BI-EDE-A10-revised",

        "approval_status": (
            "researcher_reported_supervisor_approval"
        ),

        "researcher_confirmation": "yes",

        "approved_scope_reported": [

            "305 uncertain-mask fallbacks",

            "Reduced common challenge cohort",

            "Source-only resolution model pilot"
        ],

        "independent_written_approval_verified": False,

        "original_scientific_gate_passed": False,

        "stage01_pathology_limitation_retained": True,

        "residual_halo_limitation_retained": True,

        "independent_segmentation_validation": False,

        "resolution_pilot_authorized": True,

        "definitive_training_authorized": False,

        "test_data_access": "locked",

        "recorded_utc": utc_now()
    }

    atomic_json(
        approval, approval_path
    )

approval = json.loads(
    approval_path.read_text()
)

assert approval[
    "resolution_pilot_authorized"
]

assert not approval[
    "definitive_training_authorized"
]

print("Researcher-reported supervisor approval: RECORDED")

# ============================================================
# 3. Load verified modules
# ============================================================

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module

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

# ============================================================
# 4. Source-only pilot population
# ============================================================

manifest_path = REVISED / "revised_mask_manifest.csv"

schedule_path = REVISED / (
    "revised_challenge_schedule.csv"
)

assert sha(DATA / "manifest.csv") == (
    migration["source_manifest_sha256"]
)

source = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

policy = pd.read_csv(
    manifest_path,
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
].sort_values("file_id").reset_index(drop=True)

selection = policy.loc[
    policy["proposed_split"].eq("selection")
].sort_values("file_id").reset_index(drop=True)

assert len(train) == 1823
assert len(selection) == 445

assert train["class_id"].value_counts().to_dict() == {
    0: 802,
    1: 258,
    2: 763
}

assert train[
    "background_randomization_eligible"
].sum() == 1594

assert (
    ~train["background_randomization_eligible"]
).sum() == 229

assert set(train["file_id"]).isdisjoint(
    selection["file_id"]
)

eligible_selection = selection.loc[
    selection["background_randomization_eligible"]
].copy()

assert len(eligible_selection) == 393

assert eligible_selection[
    "class_id"
].value_counts().to_dict() == {

    0: 170,
    1: 56,
    2: 167
}

schedule = pd.read_csv(
    schedule_path,
    keep_default_na=False
)

selection_schedule = schedule.loc[
    schedule["validated_partition"].eq(
        "selection"
    )
].copy()

assert len(selection_schedule) == 1179

assert set(
    selection_schedule["file_id"]
) == set(
    eligible_selection["file_id"]
)

assert selection_schedule[
    "variant_id"
].is_unique

assert selection_schedule.groupby(
    "file_id"
).size().eq(3).all()

banks = pd.read_csv(
    BG / "background_bank_manifest.csv",
    keep_default_na=False
)

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values(
    "asset_id"
).reset_index(drop=True)

weights = torch.tensor([

    1823 / (3 * 802),

    1823 / (3 * 258),

    1823 / (3 * 763)

], dtype=torch.float32)

print("Training images:", len(train))
print("Clean selection:", len(selection))
print("Challenge selection:", len(eligible_selection))
print("Challenge variants:", len(selection_schedule))
print("Source group isolation: PASS")
print("Fusion images used for tuning: 0")
print("Internal/external test images used: 0")

# ============================================================
# 5. Verify pretrained EfficientNet-B0
# ============================================================

weight_table = pd.read_csv(
    TRAINER / "pretrained_model_manifest.csv"
).set_index("backbone")

weight_row = weight_table.loc["efficientnet_b0"]

WEIGHT_PATH = Path(
    weight_row["weight_path"]
)

WEIGHT_SHA = weight_row["weight_sha256"]

assert sha(WEIGHT_PATH) == WEIGHT_SHA

print("EfficientNet-B0 pretrained weights: PASS")

# ============================================================
# 6. Freeze pilot plan BEFORE training
# ============================================================

pilot_plan = {

    "experiment_type": "resolution_pilot_only",

    "backbone": "efficientnet_b0",

    "regime": "T1",

    "seed": SEED,

    "resolutions": RESOLUTIONS,

    "epochs_per_resolution": EPOCHS,

    "batch_size": BATCH_SIZE,

    "combined_view_batch_size": (
        2 * BATCH_SIZE
    ),

    "optimizer": "AdamW",

    "backbone_lr": 1e-4,

    "head_lr": 1e-3,

    "weight_decay": 1e-4,

    "scheduler": "CosineAnnealingLR",

    "lambda_js": 0.0,

    "amp": True,

    "amp_initial_scale": 1024.0,

    "num_workers": WORKERS,

    "training_images": 1823,

    "clean_selection_images": 445,

    "challenge_selection_images": 393,

    "challenge_selection_variants": 1179,

    "class_weights": weights.tolist(),

    "class_balanced_sampler": False,

    "early_stopping_enabled": False,

    "source_manifest_sha256": sha(
        DATA / "manifest.csv"
    ),

    "revised_policy_sha256": sha(manifest_path),

    "revised_schedule_sha256": sha(schedule_path),

    "trainer_sha256": sha(trainer_path),

    "paired_pipeline_sha256": sha(paired_path),

    "challenge_pipeline_sha256": sha(challenge_path),

    "challenge_adapter_sha256": sha(adapter_path),

    "pretrained_sha256": WEIGHT_SHA,

    "approval_sha256": sha(approval_path),

    "selection_rule": {

        "primary": "minimum_challenge_nll",

        "challenge_near_tie_tolerance": 0.01,

        "clean_nll_guardrail": 0.02,

        "near_tie_preference": "smaller_resolution",

        "final_review": [

            "lesion_visibility",

            "macro_f1",

            "class_recall",

            "actual_epoch_duration"
        ]
    },

    "runtime": {

        "platform": "Google Colab",

        "gpu": torch.cuda.get_device_name(0),

        "python": platform.python_version(),

        "torch": str(torch.__version__),

        "torchvision": str(torchvision.__version__),

        "cuda": torch.version.cuda
    },

    "fusion_used_for_tuning": False,

    "test_data_access": "locked",

    "definitive_experiment": False
}

plan_path = OUT / "frozen_pilot_plan.json"

if plan_path.exists():

    assert json.loads(
        plan_path.read_text()
    ) == pilot_plan, (
        "Pilot configuration changed. "
        "Do not silently resume."
    )

else:

    atomic_json(
        pilot_plan, plan_path
    )

PLAN_SHA = sha(plan_path)

print("\nPilot protocol frozen: PASS")
print("Pilot plan SHA256:", PLAN_SHA)

# ============================================================
# 7. Dataset factories
# ============================================================

def make_datasets(size):

    training_ds = pipeline.FallbackPairedDataset(

        frame=train,

        backgrounds=train_bg,

        data_root=DATA,

        original_mask_root=MASK_RUN,

        policy_root=POLICY,

        bg_root=BG,

        regime="T1",

        size=size,

        seed=SEED,

        verify_files=True
    )

    clean_ds = pipeline.CleanDevelopmentDataset(

        selection,

        DATA,

        size
    )

    challenge_ds = adapter.FixedChallengeDataset(

        frame=eligible_selection,

        schedule=selection_schedule,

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

    assert len(training_ds) == 1823
    assert len(clean_ds) == 445
    assert len(challenge_ds) == 1179

    return training_ds, clean_ds, challenge_ds

# ============================================================
# 8. Train one resolution with automatic epoch resume
# ============================================================

def run_resolution(size):

    run_dir = OUT / f"resolution_{size}"

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {

        **pilot_plan,

        "resolution": size,

        "pilot_plan_sha256": PLAN_SHA
    }

    config_path = run_dir / "run_config.json"

    if config_path.exists():

        assert json.loads(
            config_path.read_text()
        ) == config

    else:

        atomic_json(
            config, config_path
        )

    completion_path = (
        run_dir / "completion.json"
    )

    if completion_path.exists():

        completed = json.loads(
            completion_path.read_text()
        )

        assert completed[
            "config_sha256"
        ] == trainer.config_sha(config)

        assert completed["epochs_completed"] == EPOCHS

        for name, expected in completed[
            "artifacts"
        ].items():

            assert sha(
                run_dir / name
            ) == expected, name

        print(
            f"\nResolution {size}: "
            "already completed; verified and skipped."
        )

        return completed["summary"]

    trainer.set_seed(SEED)

    model = trainer.make_model(

        "efficientnet_b0",

        seed=SEED,

        weight_path=WEIGHT_PATH,

        expected_sha=WEIGHT_SHA

    ).to(DEVICE)

    optimizer = trainer.make_optimizer(

        model,

        backbone_lr=1e-4,

        head_lr=1e-3,

        weight_decay=1e-4
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(

            optimizer,

            T_max=EPOCHS
        )
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=True,

        init_scale=1024.0
    )

    training_ds, clean_ds, challenge_ds = (
        make_datasets(size)
    )

    clean_loader = DataLoader(

        clean_ds,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=WORKERS,

        pin_memory=True
    )

    challenge_loader = DataLoader(

        challenge_ds,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=WORKERS,

        pin_memory=True
    )

    history = []

    state = trainer.initial_selection()

    best_refs = {}

    start_epoch = 0

    # Recover only from verified completed epochs.

    if (run_dir / "latest.json").exists():

        recovered = trainer.resume_checkpoint(

            run_dir,

            model,

            optimizer,

            scheduler,

            scaler,

            config
        )

        start_epoch = recovered["epoch"] + 1

        history = recovered["history"]

        state = recovered["selection_state"]

        best_refs = recovered["best_refs"]

        assert len(history) == start_epoch

        assert start_epoch <= EPOCHS

        print(

            f"Resolution {size}: "

            f"resuming after {start_epoch} "

            "completed epochs."
        )

    print("\n" + "=" * 64)

    print(
        f"TRAINING RESOLUTION: {size} x {size}"
    )

    print("=" * 64)

    for epoch in range(
        start_epoch, EPOCHS
    ):

        started = time.perf_counter()

        # Same seed and epoch-based shuffling
        # at every candidate resolution.

        training_loader = trainer.make_loader(

            training_ds,

            seed=SEED,

            epoch=epoch,

            batch_size=BATCH_SIZE,

            workers=WORKERS,

            shuffle=True,

            pin_memory=True
        )

        current_lrs = [
            g["lr"]
            for g in optimizer.param_groups
        ]

        train_metrics = trainer.train_epoch(

            model=model,

            loader=training_loader,

            optimizer=optimizer,

            scaler=scaler,

            objective=pipeline.paired_objective,

            weights=weights,

            regime="T1",

            lambda_js=0.0,

            device=DEVICE
        )

        assert train_metrics[
            "images_seen"
        ] == 1823

        assert train_metrics[
            "randomized_images"
        ] == 0

        assert train_metrics[
            "consistency_loss"
        ] == 0.0

        validation_started = time.perf_counter()

        clean_metrics, clean_predictions = (
            trainer.evaluate(

                model,

                clean_loader,

                DEVICE,

                challenge=False
            )
        )

        challenge_metrics, challenge_predictions = (
            trainer.evaluate(

                model,

                challenge_loader,

                DEVICE,

                challenge=True
            )
        )

        assert clean_metrics[
            "original_images"
        ] == 445

        assert challenge_metrics[
            "original_images"
        ] == 393

        assert challenge_metrics[
            "variants"
        ] == 1179

        assert set(
            clean_predictions["file_id"]
        ) == set(
            selection["file_id"]
        )

        assert set(
            challenge_predictions["variant_id"]
        ) == set(
            selection_schedule["variant_id"]
        )

        # Explicitly verify evaluation label alignment.

        truth = selection.set_index(
            "file_id"
        )["class_id"]

        for predictions in [

            clean_predictions,

            challenge_predictions
        ]:

            assert predictions["label"].eq(

                predictions["file_id"].map(truth)

            ).all()

        validation_seconds = (
            time.perf_counter()
            - validation_started
        )

        # Independent checkpoint policies.

        state, actions = (
            trainer.update_selection(

                state,

                epoch,

                clean_metrics["nll"],

                challenge_metrics["nll"],

                min_delta=1e-4,

                patience=7
            )
        )

        # Save image/variant predictions for auditing.

        atomic_csv(

            clean_predictions,

            run_dir / (
                f"clean_predictions_epoch_"
                f"{epoch:04d}.csv"
            )
        )

        atomic_csv(

            challenge_predictions,

            run_dir / (
                f"challenge_predictions_epoch_"
                f"{epoch:04d}.csv"
            )
        )

        scheduler.step()

        row = {

            "resolution": size,

            "epoch": epoch + 1,

            **train_metrics,

            "clean_nll": clean_metrics["nll"],

            "clean_macro_f1": (
                clean_metrics["macro_f1"]
            ),

            "clean_accuracy": (
                clean_metrics["accuracy"]
            ),

            "clean_balanced_accuracy": (
                clean_metrics["balanced_accuracy"]
            ),

            "challenge_nll": (
                challenge_metrics["nll"]
            ),

            "challenge_macro_f1": (
                challenge_metrics["macro_f1"]
            ),

            "challenge_accuracy": (
                challenge_metrics["accuracy"]
            ),

            "challenge_balanced_accuracy": (
                challenge_metrics["balanced_accuracy"]
            ),

            "backbone_lr": current_lrs[0],

            "head_lr": current_lrs[1],

            "validation_seconds": validation_seconds,

            "epoch_compute_seconds": (
                time.perf_counter() - started
            ),

            "new_best_clean": actions["clean"],

            "new_best_challenge": actions["challenge"]
        }

        for cls, name in enumerate([

            "healthy",

            "fungal",

            "mosaic"
        ]):

            row[f"clean_recall_{name}"] = (
                clean_metrics["class_recall"][cls]
            )

            row[f"challenge_recall_{name}"] = (
                challenge_metrics["class_recall"][cls]
            )

        history.append(row)

        # Permanent epoch checkpoint.

        best_refs = trainer.save_checkpoint(

            run_dir,

            model,

            optimizer,

            scheduler,

            scaler,

            config,

            epoch,

            state,

            actions,

            history,

            best_refs
        )

        # Verify latest checkpoint after Drive write.

        pointer = json.loads(

            (run_dir / "latest.json")
            .read_text()
        )

        latest_path = (
            run_dir / pointer["filename"]
        )

        assert sha(latest_path) == (
            pointer["sha256"]
        )

        elapsed = (
            time.perf_counter() - started
        )

        print(

            f"\n[{size}px] "

            f"Epoch {epoch+1}/{EPOCHS} | "

            f"Train loss: "
            f"{row['mean_batch_loss']:.4f} | "

            f"Clean NLL: "
            f"{row['clean_nll']:.4f} | "

            f"Challenge NLL: "
            f"{row['challenge_nll']:.4f}"
        )

        print(

            f"Clean Macro-F1: "

            f"{row['clean_macro_f1']:.4f} | "

            f"Challenge Macro-F1: "

            f"{row['challenge_macro_f1']:.4f}"
        )

        print(

            "Clean recall H/F/M:",

            np.round(
                clean_metrics["class_recall"],
                4
            ).tolist()
        )

        print(

            "GPU memory:",

            round(row["peak_gpu_gib"], 3),

            "GiB | AMP skipped:",

            row["amp_skipped_updates"]
        )

        print(

            "Training + validation + checkpoint:",

            round(elapsed, 2),

            "seconds"
        )

        print(

            "Latest checkpoint:",

            round(
                latest_path.stat().st_size / 1024**2,
                2
            ),

            "MiB | Verified Drive backup: PASS",

            flush=True
        )

    # ========================================================
    # Summarize both independent checkpoint policies
    # ========================================================

    history_frame = pd.DataFrame(history)

    assert len(history_frame) == EPOCHS

    best_challenge_epoch = (
        state["best_challenge_epoch"] + 1
    )

    best_clean_epoch = (
        state["best_clean_epoch"] + 1
    )

    bc = history_frame.loc[

        history_frame["epoch"].eq(
            best_challenge_epoch
        )

    ].iloc[0]

    bl = history_frame.loc[

        history_frame["epoch"].eq(
            best_clean_epoch
        )

    ].iloc[0]

    summary = {

        "resolution": size,

        "epochs_completed": EPOCHS,

        "best_challenge_epoch": best_challenge_epoch,

        "best_challenge_nll": float(
            bc["challenge_nll"]
        ),

        "clean_nll_at_best_challenge": float(
            bc["clean_nll"]
        ),

        "clean_f1_at_best_challenge": float(
            bc["clean_macro_f1"]
        ),

        "challenge_f1_at_best_challenge": float(
            bc["challenge_macro_f1"]
        ),

        "best_clean_epoch": best_clean_epoch,

        "best_clean_nll": float(
            bl["clean_nll"]
        ),

        "clean_f1_at_best_clean": float(
            bl["clean_macro_f1"]
        ),

        "challenge_nll_at_best_clean": float(
            bl["challenge_nll"]
        ),

        "clean_recall_healthy": float(
            bc["clean_recall_healthy"]
        ),

        "clean_recall_fungal": float(
            bc["clean_recall_fungal"]
        ),

        "clean_recall_mosaic": float(
            bc["clean_recall_mosaic"]
        ),

        "challenge_recall_healthy": float(
            bc["challenge_recall_healthy"]
        ),

        "challenge_recall_fungal": float(
            bc["challenge_recall_fungal"]
        ),

        "challenge_recall_mosaic": float(
            bc["challenge_recall_mosaic"]
        ),

        "mean_epoch_compute_seconds": float(

            history_frame[
                "epoch_compute_seconds"
            ].mean()
        ),

        "total_compute_seconds": float(

            history_frame[
                "epoch_compute_seconds"
            ].sum()
        ),

        "peak_gpu_gib": float(

            history_frame[
                "peak_gpu_gib"
            ].max()
        ),

        "amp_skipped_updates_total": int(

            history_frame[
                "amp_skipped_updates"
            ].sum()
        ),

        "parameters": sum(

            p.numel()

            for p in model.parameters()
        )
    }

    atomic_json(

        summary,

        run_dir / "pilot_summary.json"
    )

    # Keep all pilot artifacts immutable after completion.

    artifacts = {

        str(p.relative_to(run_dir)): sha(p)

        for p in run_dir.rglob("*")

        if p.is_file()
        and p.name != "completion.json"
        and not p.name.endswith(".tmp")
    }

    completion = {

        "resolution": size,

        "epochs_completed": EPOCHS,

        "config_sha256": trainer.config_sha(config),

        "summary": summary,

        "best_checkpoint_refs": best_refs,

        "artifacts": artifacts,

        "completed_utc": utc_now()
    }

    atomic_json(

        completion,

        completion_path
    )

    print(

        f"\nResolution {size}: "

        "5/5 pilot epochs COMPLETE"
    )

    print(

        "Best challenge epoch:",

        best_challenge_epoch
    )

    print(

        "Best clean epoch:",

        best_clean_epoch
    )

    return summary

# ============================================================
# 9. Execute all three resolution pilots
# ============================================================

summaries = []

for size in RESOLUTIONS:

    gc.collect()

    torch.cuda.empty_cache()

    try:

        result = run_resolution(size)

        summaries.append(result)

    except Exception as error:

        failure = {

            "resolution": size,

            "error_type": type(error).__name__,

            "error": str(error),

            "recorded_utc": utc_now(),

            "automatic_batch_size_change": False,

            "completed_epochs_preserved": True
        }

        atomic_json(

            failure,

            OUT / f"failure_{size}.json"
        )

        print(

            f"\nPILOT INTERRUPTED AT {size}px"
        )

        print(

            "Completed epoch checkpoints remain in Drive."
        )

        raise

    finally:

        gc.collect()

        torch.cuda.empty_cache()

# ============================================================
# 10. Compare actual pilot results
# ============================================================

comparison = pd.DataFrame(summaries)

assert len(comparison) == 3

assert comparison[
    "epochs_completed"
].eq(EPOCHS).all()

assert comparison[
    "resolution"
].tolist() == RESOLUTIONS

reference = comparison.sort_values(

    ["best_challenge_nll", "resolution"]

).iloc[0]

best_nll = float(

    reference["best_challenge_nll"]
)

reference_clean = float(

    reference["clean_nll_at_best_challenge"]
)

comparison["within_challenge_tolerance"] = (

    comparison["best_challenge_nll"]
    <= best_nll + 0.01
)

comparison["within_clean_guardrail"] = (

    comparison["clean_nll_at_best_challenge"]
    <= reference_clean + 0.02
)

candidates = comparison.loc[

    comparison["within_challenge_tolerance"]

    & comparison["within_clean_guardrail"]
]

assert len(candidates) >= 1

recommendation = int(

    candidates.sort_values(
        "resolution"
    ).iloc[0]["resolution"]
)

atomic_csv(

    comparison,

    OUT / "resolution_pilot_comparison.csv"
)

print("\n" + "=" * 70)
print("ACTUAL RESOLUTION PILOT RESULTS")
print("=" * 70)

display_columns = [

    "resolution",

    "best_challenge_epoch",

    "best_challenge_nll",

    "clean_nll_at_best_challenge",

    "clean_f1_at_best_challenge",

    "challenge_f1_at_best_challenge",

    "best_clean_nll",

    "mean_epoch_compute_seconds",

    "peak_gpu_gib"
]

print(

    comparison[display_columns]

    .round(5)

    .to_string(index=False)
)

print("\nCLASS-WISE RECALL AT BEST CHALLENGE CHECKPOINT")

print(

    comparison[[

        "resolution",

        "clean_recall_healthy",

        "clean_recall_fungal",

        "clean_recall_mosaic",

        "challenge_recall_healthy",

        "challenge_recall_fungal",

        "challenge_recall_mosaic"

    ]].round(4).to_string(index=False)
)

print("\nNumerical resolution recommendation:", recommendation)

print(

    "Total measured training/validation compute hours:",

    round(

        comparison[
            "total_compute_seconds"
        ].sum() / 3600,

        4
    )
)

# ============================================================
# 11. Permanent scientific report
# ============================================================

report = {

    "cell": "93C",

    "experiment_type": "source_only_resolution_pilot",

    "pilot_runs_completed": 3,

    "pilot_epochs_completed": 15,

    "backbone": "efficientnet_b0",

    "regime": "T1",

    "seed": SEED,

    "tested_resolutions": RESOLUTIONS,

    "batch_size": BATCH_SIZE,

    "numerical_recommendation": recommendation,

    "lowest_challenge_nll_resolution": int(
        reference["resolution"]
    ),

    "requires_final_visual_and_metric_review": True,

    "amp_skipped_updates_total": int(

        comparison[
            "amp_skipped_updates_total"
        ].sum()
    ),

    "final_resolution_frozen": False,

    "final_hyperparameters_frozen": False,

    "definitive_runs_completed": 0,

    "pilot_runs_count_as_definitive": False,

    "fusion_used_for_tuning": False,

    "internal_test_images_used": 0,

    "external_target_images_used": 0,

    "test_data_access": "locked",

    "pilot_plan_sha256": PLAN_SHA,

    "comparison_sha256": sha(

        OUT / "resolution_pilot_comparison.csv"
    ),

    "completed_utc": utc_now()
}

atomic_json(

    report,

    OUT / "resolution_pilot_report.json"
)

# Compact scientific report backup.
# Large checkpoints remain in their Drive run folders.

RUN = datetime.now(timezone.utc).strftime(

    "%Y%m%dT%H%M%S_%fZ"
)

backup = PERMANENT / (

    f"BI-EDE_Cell93C_Pilot_Evidence_{RUN}.zip"
)

evidence_files = [

    p for p in OUT.rglob("*")

    if p.is_file()

    and p.suffix in {".csv", ".json"}

    and not p.name.endswith(".tmp")
]

with zipfile.ZipFile(

    backup,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for p in sorted(evidence_files):

        z.write(

            p,

            str(p.relative_to(OUT))
        )

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in evidence_files:

        name = str(
            p.relative_to(OUT)
        )

        assert hashlib.sha256(

            z.read(name)

        ).hexdigest() == sha(p)

print("\nPilot directory:", OUT)

print("Permanent evidence backup:", backup)

print("Backup SHA256:", sha(backup))

print("Backup integrity: PASS")

print("\nSTATUS: CELL 93C COMPLETE")

print("RESOLUTION PILOT RUNS: 3/3")

print("PILOT EPOCHS: 15/15")

print("RECOMMENDED RESOLUTION:", recommendation)

print("FINAL RESOLUTION FREEZE: PENDING REVIEW")

print("DEFINITIVE RUNS: 0/30")

print("TEST DATA: LOCKED")
