# ============================================================
# BI-EDE | Cell 95C
# Bounded Source-only Hyperparameter and Lambda Pilot
# ============================================================

import os
import gc
import json
import time
import hashlib
import zipfile
import shutil
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from datetime import datetime, timezone
from torch.utils.data import DataLoader

assert torch.cuda.is_available()

SIZE95 = 384
SEED95 = 42
BATCH95 = 16
EPOCHS95 = 5
WORKERS95 = 2
DEVICE95 = "cuda:0"

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

PILOT95 = PERMANENT / "resolution_pilot_v1"

FREEZE94 = PERMANENT / (
    "resolution_freeze/20261130T160718_243619Z"
)

OUT95 = PERMANENT / "hyperparameter_pilot_v1"

BACKUP94 = PERMANENT / (
    "BI-EDE_Cell94C_20261130T160718_243619Z.zip"
)

# ============================================================
# 1. Evidence verification
# ============================================================

def sha95(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for b in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(b)

    return h.hexdigest()

def now95():

    return datetime.now(
        timezone.utc
    ).isoformat()

def write_json95(obj, path):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(obj, indent=4)
    )

    os.replace(temp, path)

def write_csv95(frame, path):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(temp, index=False)

    os.replace(temp, path)

assert sha95(BACKUP94) == (
    "1b9e92484594564853031dd600ca0eee"
    "7480ca7f5481670e7fd8987b8831f13f"
)

checkpoint94 = json.loads(
    (FREEZE94 / "checkpoint.json").read_text()
)

for name, expected in checkpoint94["artifacts"].items():

    assert sha95(
        FREEZE94 / name
    ) == expected, name

freeze95 = json.loads(
    (FREEZE94 / "resolution_freeze.json").read_text()
)

assert freeze95["selected_resolution"] == 384
assert freeze95["final_resolution_frozen"]

old_plan95 = json.loads(
    (PILOT95 / "frozen_pilot_plan.json").read_text()
)

assert sha95(
    PILOT95 / "frozen_pilot_plan.json"
) == (
    "7f7cebdb49d6dec18c53148899b049578"
    "bc3b87197de1e7c3cffc1ae00fcf377"
)

assert old_plan95["batch_size"] == BATCH95
assert old_plan95["epochs_per_resolution"] == EPOCHS95
assert old_plan95["seed"] == SEED95

assert sha95(manifest_path) == (
    old_plan95["revised_policy_sha256"]
)

assert sha95(schedule_path) == (
    old_plan95["revised_schedule_sha256"]
)

assert sha95(trainer_path) == (
    old_plan95["trainer_sha256"]
)

assert sha95(paired_path) == (
    old_plan95["paired_pipeline_sha256"]
)

assert sha95(challenge_path) == (
    old_plan95["challenge_pipeline_sha256"]
)

assert sha95(adapter_path) == (
    old_plan95["challenge_adapter_sha256"]
)

assert sha95(WEIGHT_PATH) == (
    old_plan95["pretrained_sha256"]
)

print("Previous evidence: PASS")
print("Frozen resolution: 384 x 384")
print("Pretrained weight integrity: PASS")

# ============================================================
# 2. Verify lossless cache
# ============================================================

cache_manifest95 = json.loads(
    (FREEZE94 / "cache_manifest.json").read_text()
)

cache_root95 = Path(CACHE)

for record in cache_manifest95["datasets"]:

    folder = cache_root95 / record["name"]

    assert sha95(
        folder / "images.npy"
    ) == record["images_sha256"]

    assert sha95(
        folder / "metadata.json"
    ) == record["metadata_sha256"]

clean95 = cachelib.FixedEvaluationCache(
    cache_root95 / "selection_clean"
)

challenge95 = cachelib.FixedEvaluationCache(
    cache_root95 / "selection_challenge"
)

assert len(clean95) == 445
assert len(challenge95) == 1179

assert len(train) == 1823
assert len(selection) == 445
assert len(eligible_selection) == 393

assert train[
    "proposed_split"
].eq("train").all()

assert selection[
    "proposed_split"
].eq("selection").all()

assert train[
    "background_randomization_eligible"
].sum() == 1594

assert (
    ~train["background_randomization_eligible"]
).sum() == 229

assert set(train["file_id"]).isdisjoint(
    selection["file_id"]
)

assert set(
    r["file_id"] for r in clean95.rows
) == set(selection["file_id"])

assert set(
    r["variant_id"] for r in challenge95.rows
) == set(selection_schedule["variant_id"])

truth95 = selection.set_index(
    "file_id"
)["class_id"]

for ds in [clean95, challenge95]:

    for row in ds.rows:

        assert int(row["label"]) == int(
            truth95.loc[row["file_id"]]
        )

print("Lossless validation cache integrity: PASS")
print("Training population: 1823")
print("Clean selection: 445")
print("Challenge selection: 393 images / 1179 variants")
print("Fusion used for tuning: 0")
print("Test images accessed: 0")

# ============================================================
# 3. Recover existing T1 reference
# ============================================================

REF95 = PILOT95 / "resolution_384"

ref_completion = json.loads(
    (REF95 / "completion.json").read_text()
)

assert ref_completion["epochs_completed"] == 5

for name, expected in ref_completion["artifacts"].items():

    assert sha95(
        REF95 / name
    ) == expected, name

reference_summary = ref_completion["summary"]

reference95 = {

    "trial": "HP00_EXISTING_T1",

    "regime": "T1",

    "backbone_lr": 1e-4,

    "lambda_js": 0.0,

    "epochs_completed": 5,

    "best_challenge_epoch": reference_summary[
        "best_challenge_epoch"
    ],

    "best_challenge_nll": reference_summary[
        "best_challenge_nll"
    ],

    "best_clean_epoch": reference_summary[
        "best_clean_epoch"
    ],

    "best_clean_nll": reference_summary[
        "best_clean_nll"
    ],

    "clean_nll_at_best_challenge": reference_summary[
        "clean_nll_at_best_challenge"
    ],

    "clean_f1_at_best_challenge": reference_summary[
        "clean_f1_at_best_challenge"
    ],

    "challenge_f1_at_best_challenge": reference_summary[
        "challenge_f1_at_best_challenge"
    ],

    "challenge_recall_healthy": reference_summary[
        "challenge_recall_healthy"
    ],

    "challenge_recall_fungal": reference_summary[
        "challenge_recall_fungal"
    ],

    "challenge_recall_mosaic": reference_summary[
        "challenge_recall_mosaic"
    ],

    "reused_existing_pilot": True
}

print(
    "Existing T1 reference NLL:",
    reference95["best_challenge_nll"]
)

print("Existing T1 reference: VERIFIED")

# ============================================================
# 4. Freeze bounded search before new training
# ============================================================

OUT95.mkdir(
    parents=True, exist_ok=True
)

plan95 = {

    "experiment": "bounded_source_only_hyperparameter_pilot",

    "backbone": "efficientnet_b0",

    "resolution": 384,

    "seed": 42,

    "batch_size": 16,

    "epochs_per_trial": 5,

    "num_workers": WORKERS95,

    "backbone_lr_candidates": [
        1e-4, 1e-5
    ],

    "head_lr": 1e-3,

    "weight_decay": 1e-4,

    "optimizer": "AdamW",

    "scheduler": "CosineAnnealingLR",

    "lambda_candidates": [
        0.1, 0.5, 1.0
    ],

    "t2_lambda": 0.0,

    "lr_selection_rule": (
        "Minimum T1 challenge NLL. "
        "Exact ties prefer existing reference."
    ),

    "lambda_selection_rule": (
        "Minimum T3 challenge NLL. "
        "Exact ties prefer smaller lambda."
    ),

    "t2_t3_comparison_reported_regardless_of_outcome": True,

    "t1_reference_reused": True,

    "new_trials": 5,

    "new_epochs": 25,

    "early_stopping_enabled_in_pilot": False,

    "source_manifest_sha256": old_plan95[
        "source_manifest_sha256"
    ],

    "revised_policy_sha256": sha95(manifest_path),

    "revised_schedule_sha256": sha95(schedule_path),

    "trainer_sha256": sha95(trainer_path),

    "paired_pipeline_sha256": sha95(paired_path),

    "challenge_pipeline_sha256": sha95(challenge_path),

    "challenge_adapter_sha256": sha95(adapter_path),

    "pretrained_sha256": sha95(WEIGHT_PATH),

    "resolution_freeze_sha256": sha95(
        FREEZE94 / "resolution_freeze.json"
    ),

    "reference_completion_sha256": sha95(
        REF95 / "completion.json"
    ),

    "cache_manifest_sha256": sha95(
        FREEZE94 / "cache_manifest.json"
    ),

    "runtime": old_plan95["runtime"],

    "supervisor_approval_scope": (
        "Researcher-reported approval for revised "
        "mask policy and resolution pilot; "
        "no independently verified written extension."
    ),

    "fusion_used_for_tuning": False,

    "definitive_experiment": False,

    "test_data_access": "locked"
}

plan_path95 = OUT95 / "frozen_search_plan.json"

if plan_path95.exists():

    assert json.loads(
        plan_path95.read_text()
    ) == plan95

else:

    write_json95(
        plan95, plan_path95
    )

PLAN_SHA95 = sha95(plan_path95)

print("\nBounded hyperparameter search: FROZEN")
print("Plan SHA256:", PLAN_SHA95)

print(
    "Drive free space GiB:",
    round(
        shutil.disk_usage(PERMANENT).free
        / 1024**3,
        2
    )
)

# ============================================================
# 5. Reusable pilot runner
# ============================================================

weights95 = torch.tensor([

    1823 / (3 * 802),

    1823 / (3 * 258),

    1823 / (3 * 763)

], dtype=torch.float32)

def run_trial95(trial, regime, lr, lam):

    assert regime in {"T1", "T2", "T3"}
    assert regime == "T3" or lam == 0.0

    folder = OUT95 / trial

    folder.mkdir(
        parents=True, exist_ok=True
    )

    config = {

        "trial": trial,

        "regime": regime,

        "backbone": "efficientnet_b0",

        "resolution": SIZE95,

        "seed": SEED95,

        "batch_size": BATCH95,

        "epochs": EPOCHS95,

        "backbone_lr": lr,

        "head_lr": 1e-3,

        "weight_decay": 1e-4,

        "lambda_js": lam,

        "search_plan_sha256": PLAN_SHA95,

        "definitive_experiment": False
    }

    config_path = folder / "run_config.json"

    if config_path.exists():

        assert json.loads(
            config_path.read_text()
        ) == config

    else:

        write_json95(
            config, config_path
        )

    completion_path = (
        folder / "completion.json"
    )

    # Verified completed trials are skipped.

    if completion_path.exists():

        complete = json.loads(
            completion_path.read_text()
        )

        assert complete["config_sha256"] == (
            trainer.config_sha(config)
        )

        assert complete["epochs_completed"] == 5

        for name, expected in complete[
            "artifacts"
        ].items():

            assert sha95(
                folder / name
            ) == expected

        print(
            trial,
            "already complete: VERIFIED"
        )

        return complete["summary"]

    # Independent ImageNet initialization.

    model = trainer.make_model(

        "efficientnet_b0",

        seed=SEED95,

        weight_path=WEIGHT_PATH,

        expected_sha=WEIGHT_SHA

    ).to(DEVICE95)

    optimizer = trainer.make_optimizer(

        model,

        backbone_lr=lr,

        head_lr=1e-3,

        weight_decay=1e-4
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(

            optimizer,

            T_max=EPOCHS95
        )
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=True,

        init_scale=1024.0
    )

    training_ds = pipeline.FallbackPairedDataset(

        frame=train,

        backgrounds=train_bg,

        data_root=DATA,

        original_mask_root=MASK_RUN,

        policy_root=POLICY,

        bg_root=BG,

        regime=regime,

        size=SIZE95,

        seed=SEED95,

        verify_files=True
    )

    assert len(training_ds) == 1823

    clean_loader = DataLoader(

        clean95,

        batch_size=BATCH95,

        shuffle=False,

        num_workers=WORKERS95,

        pin_memory=True
    )

    challenge_loader = DataLoader(

        challenge95,

        batch_size=BATCH95,

        shuffle=False,

        num_workers=WORKERS95,

        pin_memory=True
    )

    state = trainer.initial_selection()
    history = []
    refs = {}
    start_epoch = 0

    # Epoch-boundary checkpoint recovery.

    if (folder / "latest.json").exists():

        restored = trainer.resume_checkpoint(

            folder,

            model,

            optimizer,

            scheduler,

            scaler,

            config
        )

        start_epoch = restored["epoch"] + 1

        state = restored["selection_state"]

        history = restored["history"]

        refs = restored["best_refs"]

        assert len(history) == start_epoch
        assert start_epoch <= EPOCHS95

        print(

            trial,

            "resuming after",

            start_epoch,

            "completed epochs"
        )

    print("\n" + "=" * 65)

    print(
        trial,
        "|", regime,
        "| LR:", lr,
        "| Lambda:", lam
    )

    print("=" * 65, flush=True)

    for epoch in range(
        start_epoch, EPOCHS95
    ):

        started = time.perf_counter()

        loader = trainer.make_loader(

            training_ds,

            seed=SEED95,

            epoch=epoch,

            batch_size=BATCH95,

            workers=WORKERS95,

            shuffle=True,

            pin_memory=True
        )

        current_lrs = [

            g["lr"]

            for g in optimizer.param_groups
        ]

        train_metrics = trainer.train_epoch(

            model=model,

            loader=loader,

            optimizer=optimizer,

            scaler=scaler,

            objective=pipeline.paired_objective,

            weights=weights95,

            regime=regime,

            lambda_js=lam,

            device=DEVICE95
        )

        assert train_metrics[
            "images_seen"
        ] == 1823

        expected_randomized = (
            0 if regime == "T1" else 1594
        )

        assert train_metrics[
            "randomized_images"
        ] == expected_randomized

        if regime != "T3":

            assert train_metrics[
                "consistency_loss"
            ] == 0.0

        validation_start = time.perf_counter()

        clean_metrics, clean_preds = (
            trainer.evaluate(

                model,

                clean_loader,

                DEVICE95,

                challenge=False
            )
        )

        challenge_metrics, challenge_preds = (
            trainer.evaluate(

                model,

                challenge_loader,

                DEVICE95,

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
            clean_preds["file_id"]
        ) == set(selection["file_id"])

        assert set(
            challenge_preds["variant_id"]
        ) == set(selection_schedule["variant_id"])

        for predictions in [
            clean_preds, challenge_preds
        ]:

            assert predictions["label"].eq(

                predictions["file_id"].map(
                    truth95
                )

            ).all()

        validation_seconds = (

            time.perf_counter()
            - validation_start
        )

        state, actions = trainer.update_selection(

            state,

            epoch,

            clean_metrics["nll"],

            challenge_metrics["nll"],

            min_delta=1e-4,

            patience=7
        )

        write_csv95(

            clean_preds,

            folder / (
                f"clean_predictions_epoch_{epoch:04d}.csv"
            )
        )

        write_csv95(

            challenge_preds,

            folder / (
                f"challenge_predictions_epoch_{epoch:04d}.csv"
            )
        )

        scheduler.step()

        row = {

            "trial": trial,

            "regime": regime,

            "epoch": epoch + 1,

            "lambda_js": lam,

            "backbone_lr": current_lrs[0],

            "head_lr": current_lrs[1],

            **train_metrics,

            "clean_nll": clean_metrics["nll"],

            "challenge_nll": challenge_metrics["nll"],

            "clean_macro_f1": clean_metrics[
                "macro_f1"
            ],

            "challenge_macro_f1": challenge_metrics[
                "macro_f1"
            ],

            "clean_balanced_accuracy": clean_metrics[
                "balanced_accuracy"
            ],

            "challenge_balanced_accuracy": challenge_metrics[
                "balanced_accuracy"
            ],

            "validation_seconds": validation_seconds,

            "epoch_compute_seconds": (
                time.perf_counter() - started
            ),

            "new_best_clean": actions["clean"],

            "new_best_challenge": actions["challenge"]
        }

        for i, name in enumerate([

            "healthy", "fungal", "mosaic"
        ]):

            row[f"clean_recall_{name}"] = (
                clean_metrics["class_recall"][i]
            )

            row[f"challenge_recall_{name}"] = (
                challenge_metrics["class_recall"][i]
            )

        history.append(row)

        refs = trainer.save_checkpoint(

            folder,

            model,

            optimizer,

            scheduler,

            scaler,

            config,

            epoch,

            state,

            actions,

            history,

            refs
        )

        pointer = json.loads(

            (folder / "latest.json")
            .read_text()
        )

        latest = folder / pointer["filename"]

        assert sha95(latest) == pointer["sha256"]

        elapsed = time.perf_counter() - started

        print(

            f"[{trial}] Epoch {epoch+1}/5 | "

            f"Loss: {row['mean_batch_loss']:.4f} | "

            f"JS: {row['consistency_loss']:.6f} | "

            f"Clean NLL: {row['clean_nll']:.4f} | "

            f"Challenge NLL: {row['challenge_nll']:.4f}"
        )

        print(

            f"Clean F1: {row['clean_macro_f1']:.4f} | "

            f"Challenge F1: "
            f"{row['challenge_macro_f1']:.4f}"
        )

        print(

            "Challenge recall H/F/M:",

            np.round(
                challenge_metrics["class_recall"],
                4
            ).tolist()
        )

        print(

            "Randomized images:",

            row["randomized_images"],

            "| AMP skipped:",

            row["amp_skipped_updates"]
        )

        print(

            "GPU GiB:",

            round(row["peak_gpu_gib"], 3),

            "| Validation seconds:",

            round(validation_seconds, 2),

            "| Total epoch seconds:",

            round(elapsed, 2)
        )

        print(

            "Permanent epoch checkpoint: PASS",

            flush=True
        )

    # Independent best checkpoint summaries.

    hist = pd.DataFrame(history)

    assert len(hist) == EPOCHS95

    bc_epoch = state["best_challenge_epoch"] + 1

    bl_epoch = state["best_clean_epoch"] + 1

    bc = hist.loc[
        hist["epoch"].eq(bc_epoch)
    ].iloc[0]

    bl = hist.loc[
        hist["epoch"].eq(bl_epoch)
    ].iloc[0]

    result = {

        "trial": trial,

        "regime": regime,

        "backbone_lr": lr,

        "lambda_js": lam,

        "epochs_completed": 5,

        "best_challenge_epoch": bc_epoch,

        "best_challenge_nll": float(
            bc["challenge_nll"]
        ),

        "best_clean_epoch": bl_epoch,

        "best_clean_nll": float(
            bl["clean_nll"]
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

            hist["epoch_compute_seconds"].mean()
        ),

        "mean_validation_seconds": float(

            hist["validation_seconds"].mean()
        ),

        "total_compute_seconds": float(

            hist["epoch_compute_seconds"].sum()
        ),

        "peak_gpu_gib": float(

            hist["peak_gpu_gib"].max()
        ),

        "amp_skipped_updates_total": int(

            hist["amp_skipped_updates"].sum()
        ),

        "reused_existing_pilot": False
    }

    write_json95(

        result,

        folder / "pilot_summary.json"
    )

    artifacts = {

        str(p.relative_to(folder)): sha95(p)

        for p in folder.rglob("*")

        if p.is_file()

        and p.name != "completion.json"

        and not p.name.endswith(".tmp")
    }

    write_json95({

        "config_sha256": trainer.config_sha(config),

        "epochs_completed": 5,

        "summary": result,

        "best_checkpoint_refs": refs,

        "artifacts": artifacts,

        "completed_utc": now95()

    }, completion_path)

    print(

        f"\n{trial}: 5/5 epochs COMPLETE",

        flush=True
    )

    print(

        "Best challenge NLL:",

        result["best_challenge_nll"]
    )

    return result

def execute95(trial, regime, lr, lam):

    gc.collect()
    torch.cuda.empty_cache()

    try:

        return run_trial95(
            trial, regime, lr, lam
        )

    except Exception as e:

        write_json95({

            "trial": trial,

            "error_type": type(e).__name__,

            "error": str(e),

            "completed_epochs_preserved": True,

            "automatic_config_change": False,

            "recorded_utc": now95()

        }, OUT95 / f"failure_{trial}.json")

        print(

            "\nPILOT INTERRUPTED:",

            trial,

            "| Saved checkpoints remain in Drive."
        )

        raise

    finally:

        gc.collect()
        torch.cuda.empty_cache()

# ============================================================
# 6. Phase A: Common backbone learning rate selection
# ============================================================

alternative95 = execute95(

    "HP01_T1_LR_1e-5",

    "T1",

    1e-5,

    0.0
)

lr_results95 = pd.DataFrame([

    reference95,

    alternative95
])

lr_results95 = lr_results95.sort_values(

    ["best_challenge_nll", "trial"]
)

chosen_lr95 = float(

    lr_results95.iloc[0]["backbone_lr"]
)

assert chosen_lr95 in {
    1e-4, 1e-5
}

write_csv95(

    lr_results95,

    OUT95 / "learning_rate_comparison.csv"
)

lr_decision95 = {

    "selected_backbone_lr": chosen_lr95,

    "head_lr": 1e-3,

    "selection_rule": "minimum_T1_challenge_NLL",

    "comparison_sha256": sha95(

        OUT95 / "learning_rate_comparison.csv"
    ),

    "search_plan_sha256": PLAN_SHA95
}

lr_path95 = OUT95 / "learning_rate_decision.json"

if lr_path95.exists():

    assert json.loads(
        lr_path95.read_text()
    ) == lr_decision95

else:

    write_json95(
        lr_decision95, lr_path95
    )

print("\nLEARNING RATE PILOT RESULTS")

print(

    lr_results95[[

        "trial",

        "backbone_lr",

        "best_challenge_nll",

        "best_clean_nll",

        "challenge_f1_at_best_challenge"

    ]].round(6).to_string(index=False)
)

print(
    "Selected backbone LR:", chosen_lr95
)

# ============================================================
# 7. Phase B: Matched T2 and T3 consistency-loss pilot
# ============================================================

lambda_trials95 = [

    ("HP02_T2_LAMBDA_0", "T2", 0.0),

    ("HP03_T3_LAMBDA_0.1", "T3", 0.1),

    ("HP04_T3_LAMBDA_0.5", "T3", 0.5),

    ("HP05_T3_LAMBDA_1.0", "T3", 1.0)
]

lambda_results95 = []

for trial, regime, lam in lambda_trials95:

    result = execute95(

        trial,

        regime,

        chosen_lr95,

        lam
    )

    lambda_results95.append(result)

lambda_frame95 = pd.DataFrame(
    lambda_results95
)

assert len(lambda_frame95) == 4

assert lambda_frame95[
    "epochs_completed"
].eq(5).all()

assert lambda_frame95[
    "backbone_lr"
].eq(chosen_lr95).all()

t2_result95 = lambda_frame95.loc[

    lambda_frame95["regime"].eq("T2")

].iloc[0]

t3_candidates95 = lambda_frame95.loc[

    lambda_frame95["regime"].eq("T3")

].sort_values([

    "best_challenge_nll",

    "lambda_js"
])

best_t395 = t3_candidates95.iloc[0]

chosen_lambda95 = float(

    best_t395["lambda_js"]
)

assert chosen_lambda95 in {
    0.1, 0.5, 1.0
}

write_csv95(

    lambda_frame95,

    OUT95 / "lambda_pilot_comparison.csv"
)

# ============================================================
# 8. Final pilot comparison
# ============================================================

all_results95 = pd.DataFrame([

    reference95,

    alternative95,

    *lambda_results95
])

assert len(all_results95) == 6

write_csv95(

    all_results95,

    OUT95 / "all_pilot_results.csv"
)

display95 = [

    "trial",

    "regime",

    "backbone_lr",

    "lambda_js",

    "best_challenge_epoch",

    "best_challenge_nll",

    "best_clean_nll",

    "clean_f1_at_best_challenge",

    "challenge_f1_at_best_challenge"
]

print("\n" + "=" * 75)
print("ACTUAL HYPERPARAMETER PILOT RESULTS")
print("=" * 75)

print(

    all_results95[display95]

    .round(6)

    .to_string(index=False)
)

print("\nCHALLENGE CLASS-WISE RECALL")

print(

    all_results95[[

        "trial",

        "challenge_recall_healthy",

        "challenge_recall_fungal",

        "challenge_recall_mosaic"

    ]].round(4).to_string(index=False)
)

delta95 = float(

    best_t395["best_challenge_nll"]

    - t2_result95["best_challenge_nll"]
)

f1_delta95 = float(

    best_t395["challenge_f1_at_best_challenge"]

    - t2_result95["challenge_f1_at_best_challenge"]
)

print("\nSelected backbone LR:", chosen_lr95)

print("Selected lambda:", chosen_lambda95)

print("T3 minus T2 challenge NLL:", delta95)

print("T3 minus T2 challenge F1:", f1_delta95)

print(

    "T3 lower challenge NLL than T2:",

    delta95 < 0
)

new_results95 = all_results95.loc[

    ~all_results95["reused_existing_pilot"]
]

assert len(new_results95) == 5

print("\nACTUAL NEW PILOT COMPUTE")

print(

    new_results95[[

        "trial",

        "mean_epoch_compute_seconds",

        "mean_validation_seconds",

        "peak_gpu_gib",

        "amp_skipped_updates_total"

    ]].round(4).to_string(index=False)
)

print(

    "New pilot compute hours:",

    round(

        new_results95[
            "total_compute_seconds"
        ].sum() / 3600,

        4
    )
)

# ============================================================
# 9. Permanent selection and convergence report
# ============================================================

decision95 = {

    "cell": "95C",

    "resolution": 384,

    "pilot_backbone": "efficientnet_b0",

    "pilot_seed": 42,

    "selected_backbone_lr": chosen_lr95,

    "selected_head_lr": 1e-3,

    "selected_lambda": chosen_lambda95,

    "weight_decay": 1e-4,

    "optimizer": "AdamW",

    "scheduler": "CosineAnnealingLR",

    "batch_size": 16,

    "new_pilot_trials_completed": 5,

    "reused_pilot_trials": 1,

    "new_pilot_epochs_completed": 25,

    "t3_minus_t2_challenge_nll": delta95,

    "t3_minus_t2_challenge_f1": f1_delta95,

    "t3_outperformed_t2_on_challenge_nll": (
        delta95 < 0
    ),

    "short_pilot_establishes_convergence": False,

    "final_epoch_budget_requires_review": True,

    "final_hyperparameter_freeze_pending": True,

    "fresh_runtime_checkpoint_recovery_pending": True,

    "definitive_training_authorized": False,

    "definitive_runs_completed": 0,

    "pilot_trials_count_as_definitive": False,

    "fusion_used_for_tuning": False,

    "test_data_access": "locked",

    "search_plan_sha256": PLAN_SHA95,

    "all_results_sha256": sha95(

        OUT95 / "all_pilot_results.csv"
    ),

    "completed_utc": now95()
}

write_json95(

    decision95,

    OUT95 / "hyperparameter_pilot_report.json"
)

# ============================================================
# 10. Compact permanent evidence backup
# ============================================================

RUN95 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

backup95 = PERMANENT / (

    f"BI-EDE_Cell95C_Pilot_Evidence_{RUN95}.zip"
)

evidence95 = [

    p for p in OUT95.rglob("*")

    if p.is_file()

    and p.suffix in {".csv", ".json"}

    and not p.name.endswith(".tmp")
]

with zipfile.ZipFile(

    backup95,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for p in sorted(evidence95):

        z.write(

            p,

            str(p.relative_to(OUT95))
        )

with zipfile.ZipFile(backup95) as z:

    assert z.testzip() is None

    for p in evidence95:

        assert hashlib.sha256(

            z.read(
                str(p.relative_to(OUT95))
            )

        ).hexdigest() == sha95(p)

print("\nPilot directory:", OUT95)

print("Permanent evidence backup:", backup95)

print("Backup SHA256:", sha95(backup95))

print("Backup integrity: PASS")

print("\nSTATUS: CELL 95C COMPLETE")

print("NEW PILOT TRIALS: 5/5")

print("NEW PILOT EPOCHS: 25/25")

print("REUSED T1 REFERENCE: PASS")

print("FINAL RESOLUTION: 384")

print("SELECTED BACKBONE LR:", chosen_lr95)

print("SELECTED LAMBDA:", chosen_lambda95)

print("FINAL TRAINING PROTOCOL: PENDING REVIEW")

print("DEFINITIVE RUNS: 0/30")

print("TEST DATA: LOCKED")
