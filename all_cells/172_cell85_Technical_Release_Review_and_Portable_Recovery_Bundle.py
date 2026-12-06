# ============================================================
# BI-EDE | Stage 02 | Scientific Cell 85
# Technical Release Review and Portable Recovery Bundle
# ============================================================

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Stage02"

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")
DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

BG = ROOT / (
    "background_banks/20261130T065405_677016Z/development"
)

STAGES = {
    81: ROOT / "fallback_policy/20261130T090116_556878Z",
    82: ROOT / "fallback_dataset_pipeline/20261130T090746_884525Z",
    83: ROOT / "full_challenge_validation/20261130T091419_110399Z",
    84: ROOT / "full_training_verification/20261130T092622_800844Z"
}

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "stage02_release" / RUN

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Verify data isolation and previous backups
# ============================================================

assert DATA.is_dir()
assert REC.is_dir()

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

expected_backups = {
    "BI-EDE_Cell81_20261130T090116_556878Z.zip":
    "1c7d409e669ace820f853e2db7927ff67bd120a65deddd680a4f3179c88ec364",

    "BI-EDE_Cell82_20261130T090746_884525Z.zip":
    "41de9e8bb66ab4f258411c191f64ff4a0d2dcb5c00556a076c11c61284042c2d",

    "BI-EDE_Cell83_20261130T091419_110399Z.zip":
    "f36a4d9343f20a758b70bcbb1d8efb6f4ad2b80a674817a9c1a9e5d5f027802c",

    "BI-EDE_Cell84_20261130T092622_800844Z.zip":
    "2d416ac2187b12fc50a1fc44dd1ab68e38f79ed4ec977952247e343e19e0f4ed",

    "BI-EDE_Development_BG_20261130T065405_677016Z.zip":
    "2ee26dac7ff09f9bdb88e3c2370a5ee3b3bccc4f11e1129fe0513a6a268e5dcd"
}

for name, expected in expected_backups.items():

    assert sha(WORK / name) == expected, name

for cell, folder in STAGES.items():

    checkpoint = json.loads(
        (folder / "checkpoint.json").read_text()
    )

    for name, expected in checkpoint["artifacts"].items():

        assert sha(folder / name) == expected, name

    print(f"Cell {cell} artifact integrity: PASS")

print("Previous backup integrity: PASS")
print("Development-only isolation: PASS")

# ============================================================
# 2. Verify consolidated technical evidence
# ============================================================

POLICY = STAGES[81]

policy_path = POLICY / "mask_fallback_manifest.csv"

policy = pd.read_csv(
    policy_path, keep_default_na=False
)

source = pd.read_csv(
    DATA / "manifest.csv", keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns],
    source
)

assert len(policy) == 2504
assert policy["file_id"].is_unique

assert policy["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

assert policy["mask_qa_status"].value_counts().to_dict() == {
    "automated_unflagged": 1177,
    "visual_provisional_acceptance": 1087,
    "uncertain_fallback": 240
}

assert policy[
    "background_randomization_eligible"
].sum() == 2264

amendment = json.loads(
    (POLICY / "amendment_10.json").read_text()
)

r82 = json.loads(
    (STAGES[82] / "pipeline_tests.json").read_text()
)

r83 = json.loads(
    (
        STAGES[83]
        / "challenge_validation_report.json"
    ).read_text()
)

r84 = json.loads(
    (
        STAGES[84]
        / "full_pipeline_verification.json"
    ).read_text()
)

assert amendment["source_images_excluded"] == 0

assert r82["paired_dataloader_smoke_test_passed"]
assert r82["loss_unit_tests_passed"]

assert r83["challenge_variants_validated"] == 1869
assert r83["foreground_preservation_passed"]
assert r83["equal_image_nll_unit_test_passed"]

assert r84["full_training_t2_verification_passed"]
assert r84["full_training_t4_verification_passed"]
assert r84["cross_regime_smoke_test_passed"]

assert r84[
    "remaining_clean_validation_images_verified"
] == 58

assert not r84["model_training_performed"]

print("Consolidated technical evidence: PASS")
print("Source population unchanged: PASS")
print("Source group isolation: PASS")

# ============================================================
# 3. Verify selected mask assets
# ============================================================

eligible = policy.loc[
    policy["background_randomization_eligible"]
].copy()

corrected_count = 0

for r in eligible.itertuples(index=False):

    if r.mask_storage == "cell81_bundle":

        path = POLICY / r.selected_mask_relative_path
        corrected_count += 1

    elif r.mask_storage == "original_mask_recovery":

        path = MASK_RUN / r.selected_mask_relative_path

    else:

        raise RuntimeError(
            f"Unexpected mask storage: {r.mask_storage}"
        )

    assert sha(path) == r.selected_mask_sha256

assert corrected_count == 52

print("Eligible mask integrity: 2264/2264 PASS")
print("Portable corrected masks:", corrected_count)

# ============================================================
# 4. Verify development background assets
# ============================================================

bg_manifest = BG / "background_bank_manifest.csv"

banks = pd.read_csv(
    bg_manifest, keep_default_na=False
)

assert len(banks) == 384
assert banks["asset_id"].is_unique
assert banks["sha256"].is_unique

assert banks["bank"].value_counts().to_dict() == {
    "train": 192,
    "selection_challenge": 96,
    "fusion_challenge": 96
}

assert banks["class_assignment"].eq("none").all()

train_mechanisms = set(
    banks.loc[
        banks["bank"].eq("train"),
        "generation_mechanism"
    ]
)

challenge_mechanisms = set(
    banks.loc[
        ~banks["bank"].eq("train"),
        "generation_mechanism"
    ]
)

assert train_mechanisms.isdisjoint(
    challenge_mechanisms
)

background_files = {}

for r in banks.itertuples(index=False):

    path = BG / r.relative_path

    assert path.resolve().is_relative_to(
        BG.resolve()
    )

    assert sha(path) == r.sha256

    background_files[r.relative_path] = path

print("Development backgrounds: 384/384 PASS")
print("Training generation:", train_mechanisms)
print("Challenge generation:", challenge_mechanisms)
print("Independent generation mechanisms: PASS")

# ============================================================
# 5. Verify separate diagnostic archive
# Without extracting or inspecting diagnostic images
# ============================================================

diagnostic_hash = (
    "25b7bd0f759c36862df921db5af0c8cdd"
    "cc8738b80142b671fa81b9ea73bc5e3"
)

diagnostic_matches = [
    p for p in WORK.glob("*.zip")
    if "diagnostic" in p.name.lower()
    and sha(p) == diagnostic_hash
]

diagnostic_archive_verified = (
    len(diagnostic_matches) > 0
)

print(
    "Separate diagnostic archive available:",
    diagnostic_archive_verified
)

# Diagnostic archive must NOT enter the
# development release bundle.

# ============================================================
# 6. Scientific quality gate review
# ============================================================

OUT.mkdir(parents=True, exist_ok=False)

gate_rows = [

    {
        "task": "S2.01",
        "description": "Resolution and lesion visibility",
        "status": "PENDING_STAGE03_PILOT"
    },

    {
        "task": "S2.02",
        "description": "Conservative mask reconstruction",
        "status": "TECHNICAL_PASS"
    },

    {
        "task": "S2.03",
        "description": "Visual mask QA",
        "status": "CONDITIONAL_FALLBACK",
        "limitation": (
            "240 uncertain masks excluded from "
            "background randomization only"
        )
    },

    {
        "task": "S2.04",
        "description": "Independent background banks",
        "status": "TECHNICAL_PASS",
        "limitation": (
            "Synthetic backgrounds; not real field scenes"
        )
    },

    {
        "task": "S2.05",
        "description": "Foreground-preserving compositing",
        "status": "CONDITIONAL",
        "limitation": (
            "Residual halo; mask-defined equality "
            "does not prove biological foreground accuracy"
        )
    },

    {
        "task": "S2.06",
        "description": "Standard augmentation",
        "status": "TECHNICAL_PASS_AT_320"
    },

    {
        "task": "S2.07",
        "description": "Normalization and class weighting",
        "status": "TECHNICAL_PASS"
    },

    {
        "task": "S2.08",
        "description": "Datasets and dataloaders",
        "status": "TECHNICAL_PASS_AT_320"
    },

    {
        "task": "S2.09",
        "description": "Fixed challenge validation",
        "status": "CONDITIONAL",
        "limitation": (
            "623 eligible images; selection Fungal "
            "57 instead of previous minimum 60"
        )
    },

    {
        "task": "S2.10",
        "description": "T4 strong augmentation",
        "status": "PROVISIONAL_TECHNICAL_PASS",
        "limitation": (
            "Full numerical validation; "
            "visual safety based on previous pilot"
        )
    }
]

gate = pd.DataFrame(gate_rows).fillna("")

gate.to_csv(
    OUT / "stage02_quality_gate_review.csv",
    index=False
)

print("\nSTAGE 02 QUALITY GATE REVIEW")

print(
    gate[[
        "task",
        "description",
        "status"
    ]].to_string(index=False)
)

# ============================================================
# 7. Define portable recovery paths
# ============================================================

recovery_config = {

    "project": "BI-EDE",

    "architecture": "V2.1 with proposed Amendment 10",

    "required_private_inputs": [
        "bi-ede-source-development",
        "bi-ede-stage02-mask-recovery",
        "bi-ede-stage02-development-release"
    ],

    "bundle_paths": {

        "mask_policy": "policy/mask_fallback_manifest.csv",

        "corrected_masks": "policy/selected_corrected_masks",

        "paired_dataset": "pipeline/fallback_dataset_pipeline.py",

        "challenge_pipeline": "pipeline/challenge_pipeline.py",

        "t4_dataset": "pipeline/t4_dataset_pipeline.py",

        "challenge_schedule": "policy/eligible_challenge_manifest.csv",

        "background_root": "backgrounds",

        "background_manifest": (
            "backgrounds/background_bank_manifest.csv"
        )
    },

    "original_mask_root_relative_to_recovery_dataset": (
        "development_masks/20261130T044749_526056Z"
    ),

    "source_manifest_sha256": sha(
        DATA / "manifest.csv"
    ),

    "policy_manifest_sha256": sha(policy_path),

    "provisional_resolution": 320,

    "final_resolution_frozen": False,

    "seeds": [42, 123, 2026],

    "planned_backbones": [
        "mobilenet_v3_small",
        "efficientnet_b0",
        "convnext_tiny"
    ],

    "planned_definitive_runs": 30
}

(OUT / "recovery_config.json").write_text(
    json.dumps(recovery_config, indent=4)
)

# ============================================================
# 8. Release decision - no fabricated approval
# ============================================================

release = {

    "cell": 85,
    "run_id": RUN,

    "technical_preparation_complete_at_320": True,

    "original_stage02_quality_gate_passed": False,

    "conditional_release_package_ready": True,

    "researcher_approved_fallback_policy": True,

    "supervisor_approval_for_amendment10_verified": False,

    "stage03_gpu_preflight_authorized": True,

    "stage03_resolution_pilot_authorized": False,

    "definitive_training_authorized": False,

    "stage01_pathology_limitation_retained": True,

    "ground_truth_segmentation_available": False,

    "development_images": 2504,
    "training_images": 1823,

    "randomization_eligible": 2264,
    "uncertain_fallback": 240,

    "provisionally_visually_accepted": 1087,
    "automated_unflagged": 1177,

    "challenge_images": 623,
    "challenge_variants": 1869,

    "diagnostic_archive_verified": (
        diagnostic_archive_verified
    ),

    "diagnostic_archive_in_release_bundle": False,

    "internal_test_in_release_bundle": False,
    "external_target_in_release_bundle": False,

    "remaining_requirements": [

        "Supervisor approval of amended mask fallback "
        "and reduced challenge cohort",

        "Document residual halo and thumbnail-based "
        "AI-assisted mask review limitations",

        "Source-only resolution pilot and lesion visibility review",

        "Final preprocessing, training and hyperparameter freeze",

        "Fresh GPU-session restore verification"
    ],

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat()
}

(OUT / "stage02_release_record.json").write_text(
    json.dumps(release, indent=4)
)

# ============================================================
# 9. Assemble portable development bundle
# ============================================================

bundle = {}

def add_file(name, path):

    assert name not in bundle, name
    assert path.is_file(), path

    bundle[name] = path

# Eligibility manifest and all corrected masks

for path in POLICY.rglob("*"):

    if path.is_file():

        add_file(
            "policy/" + str(path.relative_to(POLICY)),
            path
        )

# Three reusable pipeline modules

for name in [

    "fallback_dataset_pipeline.py",
    "challenge_pipeline.py",
    "t4_dataset_pipeline.py"
]:

    add_file(
        "pipeline/" + name,
        STAGES[84] / name
    )

# Development background assets only

add_file(
    "backgrounds/background_bank_manifest.csv",
    bg_manifest
)

for name, path in background_files.items():

    add_file(
        "backgrounds/" + name,
        path
    )

# Previous numerical verification evidence

for cell in [82, 83, 84]:

    folder = STAGES[cell]

    for path in folder.iterdir():

        if (
            path.is_file()
            and path.suffix in {".csv", ".json"}
        ):

            add_file(
                f"evidence/cell{cell}/{path.name}",
                path
            )

# Release records

for path in OUT.iterdir():

    if path.is_file():

        add_file(
            "release/" + path.name,
            path
        )

bundle_hashes = {
    name: sha(path)
    for name, path in sorted(bundle.items())
}

integrity_path = OUT / "bundle_integrity.json"

integrity_path.write_text(
    json.dumps(bundle_hashes, indent=4)
)

add_file(
    "release/bundle_integrity.json",
    integrity_path
)

backup = WORK / (
    f"BI-EDE_Stage02_Development_Release_{RUN}.zip"
)

with zipfile.ZipFile(
    backup,
    "x",
    zipfile.ZIP_STORED
) as z:

    for name, path in sorted(bundle.items()):

        z.write(path, name)

# ============================================================
# 10. Verify portable archive
# ============================================================

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == set(bundle)

    for name, path in bundle.items():

        h = hashlib.sha256()

        with z.open(name) as f:

            for block in iter(
                lambda: f.read(1024 * 1024), b""
            ):
                h.update(block)

        assert h.hexdigest() == sha(path), name

backup_hash = sha(backup)

backup.with_suffix(".zip.sha256").write_text(
    f"{backup_hash}  {backup.name}\n"
)

print("\nPORTABLE RELEASE BUNDLE")

print("Packaged files:", len(bundle))

print(
    "Bundle size MiB:",
    round(backup.stat().st_size / 1024**2, 2)
)

print("Corrected masks:", corrected_count)
print("Development backgrounds:", len(background_files))
print("Reusable pipeline modules: 3")

print("Internal test images packaged: 0")
print("External target images packaged: 0")
print("Diagnostic background assets packaged: 0")

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", backup_hash)
print("Backup integrity: PASS")

print("\nSTATUS: CELL 85 COMPLETE")
print("STAGE 02 TECHNICAL PACKAGE: READY")
print("ORIGINAL SCIENTIFIC GATE: NOT PASSED")
print("CONDITIONAL PILOT RELEASE: APPROVAL PENDING")
print("FINAL RESOLUTION: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
