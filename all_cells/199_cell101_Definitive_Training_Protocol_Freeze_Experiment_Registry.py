# ============================================================
# BI-EDE | Cell 101
# Definitive Training Protocol Freeze & Experiment Registry
# Stage 03 | S3.04
# No model training / No test access
# ============================================================

import json
import hashlib
import zipfile
import shutil
import itertools
import uuid
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Paths and safety
# ------------------------------------------------------------

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
OUT101 = ROOT / "definitive_protocol_v1"

assert ROOT.is_dir()
assert not OUT101.exists(), "Existing protocol found. Do not overwrite."

assert not (ROOT / "definitive_runs").exists(), (
    "Existing definitive runs found. Review before freezing."
)

def sha101(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def write101(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True),
        encoding="utf-8"
    )

STAMP101 = datetime.now(timezone.utc).isoformat()

# ------------------------------------------------------------
# 2. Verify previous frozen evidence
# ------------------------------------------------------------

evidence101 = {
    "resolution_pilot": (
        ROOT / "BI-EDE_Cell93C_Pilot_Evidence_20261130T160212_870063Z.zip",
        "f73d69e2b1c0a612d44056d41bb80efdd312a4376b93b8ae36ee2aa3b3d99bf6"
    ),
    "resolution_freeze": (
        ROOT / "BI-EDE_Cell94C_20261130T160718_243619Z.zip",
        "1b9e92484594564853031dd600ca0eee7480ca7f5481670e7fd8987b8831f13f"
    ),
    "hyperparameter_pilot": (
        ROOT / "BI-EDE_Cell95C_Pilot_Evidence_20261130T200607_024203Z.zip",
        "d0a66ce712cc2c3cc614993ed330402c5c2cf54796a3bb9573c8f03aca0f1cec"
    ),
    "revised_mask_policy": (
        ROOT / "BI-EDE_Cell91C_20261130T125129_459589Z.zip",
        "b086c07459f2f6cafa24c1e624d2d0ffa64eafb6655998c03ce6d61efd177e4d"
    )
}

verified_evidence101 = {}

for name, (path, expected) in evidence101.items():
    assert path.is_file(), path
    actual = sha101(path)
    assert actual == expected, name

    verified_evidence101[name] = {
        "file": path.name,
        "sha256": actual
    }

    print(name, "| PASS")

search_plan101 = (
    ROOT / "hyperparameter_pilot_v1/frozen_search_plan.json"
)

assert sha101(search_plan101) == (
    "1fdbde8b555648b38794025c8d75cb6bad2d0eb6981995b3ffa1dc06b59a6f8a"
)

for trial in [
    "HP01_T1_LR_1e-5",
    "HP02_T2_LAMBDA_0",
    "HP03_T3_LAMBDA_0.1",
    "HP04_T3_LAMBDA_0.5",
    "HP05_T3_LAMBDA_1.0"
]:
    p = ROOT / "hyperparameter_pilot_v1" / trial / "completion.json"
    assert p.is_file(), p

print("Frozen pilot evidence: PASS")
print("All five pilot completion records: PRESENT")

# ------------------------------------------------------------
# 3. Bind definitive protocol to development artifacts
# ------------------------------------------------------------

REV101 = (
    ROOT / "revised_mask_policy/20261130T125129_459589Z"
)

manifest101 = REV101 / "revised_mask_manifest.csv"
schedule101 = REV101 / "revised_challenge_schedule.csv"

trainer101 = (
    ROOT / "trainer_preparation/20261130T123617_356696Z"
)

adapter101 = (
    ROOT / "gpu_integration/20261130T124016_249552Z"
)

bundle101 = Path(
    "/root/.cache/kagglehub/datasets/"
    "mdmahamudulhanhv/"
    "bi-ede-stage02-development-release/versions/1"
)

inputs101 = {
    "revised_mask_manifest": manifest101,
    "revised_challenge_schedule": schedule101,
    "trainer": trainer101 / "trainer_core.py",
    "pretrained_model_manifest": (
        trainer101 / "pretrained_model_manifest.csv"
    ),
    "challenge_dataset": adapter101 / "challenge_dataset.py",
    "paired_pipeline": (
        bundle101 / "pipeline/fallback_dataset_pipeline.py"
    ),
    "challenge_pipeline": (
        bundle101 / "pipeline/challenge_pipeline.py"
    ),
    "t4_pipeline": (
        bundle101 / "pipeline/t4_dataset_pipeline.py"
    ),
    "background_bank_manifest": (
        bundle101 / "backgrounds/background_bank_manifest.csv"
    ),
    "resolution_freeze": (
        ROOT / "resolution_freeze/"
        "20261130T160718_243619Z/resolution_freeze.json"
    ),
    "cache_manifest": (
        ROOT / "resolution_freeze/"
        "20261130T160718_243619Z/cache_manifest.json"
    ),
    "hyperparameter_search_plan": search_plan101
}

input_hashes101 = {}

for name, path in inputs101.items():
    assert path.is_file(), path

    input_hashes101[name] = {
        "path": str(path),
        "sha256": sha101(path)
    }

print("Definitive input artifact hashes: RECORDED")

# ------------------------------------------------------------
# 4. Verify development population and eligibility
# ------------------------------------------------------------

df101 = pd.read_csv(manifest101)

assert len(df101) == 2504
assert df101.file_id.is_unique

split101 = df101.proposed_split.value_counts().to_dict()

assert split101 == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}, split101

eligible101 = (
    df101.background_randomization_eligible
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
)

assert int(eligible101.sum()) == 2199
assert int((~eligible101).sum()) == 305

train101 = df101[df101.proposed_split == "train"].copy()

counts101 = (
    train101.class_id.astype(int)
    .value_counts()
    .sort_index()
    .to_dict()
)

assert counts101 == {
    0: 802,
    1: 258,
    2: 763
}

weights101 = [
    len(train101) / (3 * counts101[c])
    for c in range(3)
]

eligible_split101 = (
    df101.loc[eligible101]
    .proposed_split.value_counts().to_dict()
)

assert eligible_split101 == {
    "train": 1594,
    "selection": 393,
    "fusion": 212
}

schedule_df101 = pd.read_csv(schedule101)

assert len(schedule_df101) == 1815
assert schedule_df101.variant_id.is_unique

assert set(schedule_df101.file_id) == set(
    df101.loc[
        eligible101 &
        df101.proposed_split.isin(["selection", "fusion"]),
        "file_id"
    ]
)

assert (
    schedule_df101.groupby("file_id").size() == 3
).all()

print("\nDevelopment population: PASS")
print("Train:", len(train101))
print("Selection: 445")
print("Fusion: 236")
print("Eligible masks:", int(eligible101.sum()))
print("Fallback images:", int((~eligible101).sum()))
print("Class counts:", counts101)
print("Class weights:", weights101)
print("Challenge variants:", len(schedule_df101))

# ------------------------------------------------------------
# 5. Record supervisor authorization and limitations
# ------------------------------------------------------------

approval101 = {
    "recorded_utc": STAMP101,
    "approval_type": "researcher_reported_supervisor_approval",
    "researcher_confirmation": "yes",
    "scope": (
        "Definitive training under revised methodology "
        "and completed source-only pilot results"
    ),
    "definitive_training_scope_approved": True,
    "independent_written_approval_verified": False,
    "original_scientific_quality_gates_fully_passed": False,
    "limitations": [
        "Independent pathology verification unavailable",
        "Fungal subtype equivalence unresolved",
        "Plant identifiers unavailable",
        "Proxy groups are not verified plant identities",
        "Mask ground truth unavailable",
        "Visual mask QA is provisional and AI-assisted",
        "Earlier visual-review provenance limitations",
        "Residual boundary artifacts possible",
        "305 conservative fallback images",
        "1177 unflagged masks accepted by automated criteria",
        "Reduced eligible challenge population",
        "Synthetic challenge is not field-generalization proof",
        "Hyperparameter pilot approval was not separately "
        "confirmed before execution",
        "Execution environment changed from original "
        "Kaggle-only plan to Colab"
    ],
    "external_endpoint": (
        "Broad existing-label agreement, not independently "
        "confirmed pathological diagnosis"
    ),
    "test_access_authorized": False
}

# ------------------------------------------------------------
# 6. Freeze common training protocol
# ------------------------------------------------------------

protocol101 = {
    "protocol_version": "BI-EDE_Definitive_v1",
    "architecture_reference": "V2.1",
    "frozen_utc": STAMP101,

    "resolution": 384,
    "batch_size": 16,
    "paired_forward_views": 32,

    "optimizer": "AdamW",
    "backbone_lr": 1e-4,
    "head_lr": 1e-3,
    "weight_decay": 1e-4,

    "scheduler": "CosineAnnealingLR",
    "scheduler_T_max": 25,
    "scheduler_eta_min": 0.0,

    "max_epochs": 25,
    "early_stopping_patience": 7,
    "early_stopping_min_delta": 1e-4,

    "seeds": [42, 123, 2026],
    "amp": True,
    "amp_initial_scale": 1024.0,
    "dataloader_workers": 2,

    "pretrained": "verified_official_ImageNet",
    "full_backbone_finetuning": True,
    "head_only_warmup": False,

    "class_order": [
        "Healthy",
        "Fungal",
        "Mosaic_Virus"
    ],

    "class_counts": counts101,
    "class_weights": weights101,
    "classification_loss": "mean_two_view_weighted_CE",

    "lambda_by_regime": {
        "T1": 0.0,
        "T2": 0.0,
        "T3": 0.1,
        "T4": 0.0
    },

    "consistency_loss": (
        "FP32 symmetric Jensen-Shannon divergence"
    ),
    "js_reduction": (
        "eligible_randomized_images_masked_full_batch_mean"
    ),

    "view_policy": {
        "T1": "two_standard_white_background_views",
        "T2": "standard_plus_background_randomized_if_eligible",
        "T3": "same_as_T2_plus_masked_JS",
        "T4": "two_generic_strong_augmentation_views"
    },

    "fallback_policy": (
        "uncertain_masks_use_two_standard_views_no_JS"
    ),

    "selection": {
        "primary": "minimum_unweighted_challenge_NLL",
        "sensitivity": "minimum_unweighted_clean_NLL",
        "ties": "earliest_epoch",
        "challenge_weighting": "equal_per_original_image",
        "early_stop": "both_selection_metrics_plateau"
    },

    "development_population": {
        "train": 1823,
        "selection_clean": 445,
        "selection_challenge_images": 393,
        "selection_challenge_variants": 1179,
        "fusion_clean": 236,
        "fusion_challenge_images": 212,
        "fusion_challenge_variants": 636
    },

    "ensemble": {
        "primary": "uniform_soft_voting",
        "secondary": "source_fusion_NLL_optimized_soft_voting",
        "weight_grid_step": 0.05,
        "tie_break": [
            "closest_to_uniform",
            "lexicographic"
        ],
        "separate_by_seed_and_checkpoint_policy": True
    },

    "checkpoint_policy": {
        "retain_best_challenge": True,
        "retain_best_clean": True,
        "retain_latest_full_resume_state": True,
        "retain_all_epoch_metrics": True,
        "verify_hash_before_resume": True,
        "resume_boundary": "epoch",
        "automatic_pruning_enabled": False,
        "safe_retention_implementation_required": True,
        "single_writer_required": True
    },

    "convergence_policy": (
        "25 epochs is the common initial maximum. "
        "If convergence is inadequate, stop for a "
        "documented source-only protocol review. "
        "Do not silently change an active run's budget "
        "or scheduler. Do not use test results."
    ),

    "pilot_runs_count_as_definitive": False,
    "fusion_used_for_hyperparameter_tuning": False,
    "test_data_locked": True,

    "input_artifacts": input_hashes101,
    "previous_evidence": verified_evidence101,

    "definitive_runs_planned": 30,
    "runner_preflight_required": True
}

# ------------------------------------------------------------
# 7. Create protocol and experiment registry
# ------------------------------------------------------------

TMP101 = ROOT / f"_protocol_staging_{uuid.uuid4().hex}"
TMP101.mkdir()

CONFIGS101 = TMP101 / "run_configs"
CONFIGS101.mkdir()

write101(TMP101 / "supervisor_approval.json", approval101)
write101(TMP101 / "frozen_training_protocol.json", protocol101)

protocol_sha101 = sha101(
    TMP101 / "frozen_training_protocol.json"
)

backbones101 = [
    "mobilenet_v3_small",
    "efficientnet_b0",
    "convnext_tiny"
]

registry101 = []

for regime, backbone, seed in itertools.product(
    ["T1", "T2", "T3", "T4"],
    backbones101,
    [42, 123, 2026]
):
    if regime == "T4" and backbone != "efficientnet_b0":
        continue

    run_id = f"{regime}__{backbone}__seed{seed}"

    config = {
        "run_id": run_id,
        "regime": regime,
        "backbone": backbone,
        "seed": seed,
        "stage": 3 if regime == "T1" else 4,
        "resolution": 384,
        "batch_size": 16,
        "epochs": 25,
        "backbone_lr": 1e-4,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "lambda_js": 0.1 if regime == "T3" else 0.0,
        "protocol_sha256": protocol_sha101,
        "definitive_experiment": True
    }

    cfg_file = CONFIGS101 / f"{run_id}.json"

    write101(cfg_file, config)

    registry101.append({
        "run_id": run_id,
        "stage": config["stage"],
        "regime": regime,
        "backbone": backbone,
        "seed": seed,
        "lambda_js": config["lambda_js"],
        "max_epochs": 25,
        "status": "PENDING",
        "completed_epochs": 0,
        "config_path": f"run_configs/{cfg_file.name}",
        "config_sha256": sha101(cfg_file),
        "protocol_sha256": protocol_sha101
    })

reg101 = pd.DataFrame(registry101)

assert len(reg101) == 30
assert reg101.run_id.is_unique

assert reg101.regime.value_counts().to_dict() == {
    "T1": 9,
    "T2": 9,
    "T3": 9,
    "T4": 3
}

assert reg101.groupby("seed").size().to_dict() == {
    42: 10,
    123: 10,
    2026: 10
}

assert len(reg101[reg101.stage == 3]) == 9
assert len(reg101[reg101.stage == 4]) == 21

reg101.to_csv(
    TMP101 / "run_registry.csv",
    index=False
)

# ------------------------------------------------------------
# 8. Integrity manifest and permanent backup
# ------------------------------------------------------------

integrity101 = {
    str(p.relative_to(TMP101)): sha101(p)
    for p in sorted(TMP101.rglob("*"))
    if p.is_file()
}

write101(
    TMP101 / "protocol_integrity.json",
    integrity101
)

assert not OUT101.exists()

TMP101.rename(OUT101)

backup101 = ROOT / (
    "BI-EDE_Cell101_Protocol_"
    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    + ".zip"
)

with zipfile.ZipFile(
    backup101, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT101.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT101))

with zipfile.ZipFile(backup101) as z:

    assert z.testzip() is None

    for name in z.namelist():

        actual = hashlib.sha256(z.read(name)).hexdigest()

        assert actual == sha101(OUT101 / name), name

for name, expected in integrity101.items():
    assert sha101(OUT101 / name) == expected

# ------------------------------------------------------------
# 9. Final report
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FROZEN DEFINITIVE EXPERIMENT REGISTRY")
print("=" * 65)

print(reg101[
    [
        "regime",
        "backbone",
        "seed",
        "lambda_js",
        "status"
    ]
].to_string(index=False))

print("\nEXPERIMENT DISTRIBUTION")

print(pd.crosstab(
    reg101.backbone,
    reg101.regime,
    margins=True
))

print("\nProtocol SHA256:", protocol_sha101)
print("Protocol directory:", OUT101)
print("Permanent backup:", backup101)
print("Backup SHA256:", sha101(backup101))
print("Backup integrity: PASS")

print("\nDrive free space GiB:",
      round(shutil.disk_usage(ROOT).free / 1024**3, 2))

print("\nSTATUS: CELL 101 COMPLETE")
print("SUPERVISOR APPROVAL: RESEARCHER-REPORTED")
print("FINAL TRAINING PROTOCOL: FROZEN")
print("EXPERIMENT REGISTRY: 30/30 CREATED")
print("STAGE 03 BASELINE RUNS: 0/9")
print("STAGE 04 PROPOSED RUNS: 0/21")
print("DEFINITIVE RUNS: 0/30")
print("RUNNER PREFLIGHT: PENDING")
print("SAFE CHECKPOINT RETENTION: PENDING")
print("ORIGINAL SCIENTIFIC LIMITATIONS: RETAINED")
print("TEST DATA: LOCKED")
