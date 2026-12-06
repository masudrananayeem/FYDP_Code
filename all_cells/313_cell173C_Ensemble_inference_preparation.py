# ============================================================
# BI-EDE | Cell 173C
# Ensemble inference preparation
# Freeze selected checkpoints and inventory fusion evidence
# CPU only | No retraining | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import ast
import json
import hashlib
import zipfile
import os

import pandas as pd
import numpy as np

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "ensemble_inference_preparation_v1"

OUT.mkdir(parents=True, exist_ok=True)

MASTER = (
    ROOT / "master_checkpoint_consolidation_v1"
    / "master_inventory_corrected_v1.json"
)

AUDIT = (
    ROOT / "formal_training_audit_v1"
    / "20261202T035450_693753Z"
    / "scientific_audit_report.json"
)

PROTO = ROOT / "definitive_protocol_v1"

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

MASTER_SHA = (
    "54860cac2320117cd92534a093e938cf"
    "1447f6bbd97f6c290ea6ec7d86b8f639"
)

AUDIT_SHA = (
    "620fcba5690ee8414ad5dfdabc6df59bf"
    "adbe00c3cfadc8d09aef394036cf1f3"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify all scientific release evidence
# ------------------------------------------------------------

assert sha(MASTER) == MASTER_SHA
assert sha(AUDIT) == AUDIT_SHA

protocol_path = (
    PROTO / "frozen_training_protocol.json"
)

assert sha(protocol_path) == PSHA

master = json.loads(MASTER.read_text())
audit = json.loads(AUDIT.read_text())
protocol = json.loads(protocol_path.read_text())

assert master["master_inventory_complete"]

assert audit["cpu_scientific_audit_passed"]

assert audit["master_inventory_sha256"] == MASTER_SHA

assert audit["protocol_sha256"] == PSHA

assert audit["failures"] == []

assert audit["totals"]["verified_runs"] == 30

assert audit["totals"]["verified_epochs"] == 340

assert audit["totals"][
    "protected_checkpoints_verified"
] == 90

assert audit["totals"][
    "validation_predictions_verified"
] == 552160

assert audit["test_data_accessed"] is False

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

master_map = {
    row["run_id"]: row
    for row in master["records"]
}

audit_map = {
    row["run_id"]: row
    for row in audit["results"]
}

assert set(master_map) == set(registry.run_id)

assert set(audit_map) == set(registry.run_id)

print("Master inventory: PASS")
print("Corrected scientific audit: PASS")
print("Frozen experiment identities: 30/30 PASS")

# ------------------------------------------------------------
# 2. Freeze the two selected checkpoint policies
# ------------------------------------------------------------

tasks = []

for row in registry.itertuples(index=False):

    run_id = row.run_id

    m = master_map[run_id]
    a = audit_map[run_id]

    cfg_path = PROTO / row.config_path

    assert sha(cfg_path) == row.config_sha256

    cfg = json.loads(cfg_path.read_text())

    assert cfg["run_id"] == run_id

    assert a["checkpoint_integrity_passed"]
    assert a["history_audit_passed"]
    assert a["prediction_audit_passed"]
    assert a["early_stopping_replay_passed"]

    assert a["completed_epochs"] == (
        m["completed_epochs"]
    )

    protected = a["protected_checkpoints"]

    assert len(protected) == 3

    for policy in ["challenge", "clean"]:

        filename = (
            a["selected_checkpoint_names"][policy]
        )

        assert filename in protected

        epoch = int(
            a[f"best_{policy}_epoch"]
        )

        assert filename == (
            f"best_{policy}_epoch_{epoch - 1:04d}.pth"
        )

        tasks.append({

            "run_id": run_id,

            "regime": cfg["regime"],

            "backbone": cfg["backbone"],

            "seed": int(cfg["seed"]),

            "policy": policy,

            "selected_epoch": epoch,

            "checkpoint_filename": filename,

            "checkpoint_sha256":
                protected[filename],

            "source": m["source"],

            "archive": m.get("archive"),

            "archive_sha256":
                m.get("archive_sha256"),

            "run_directory":
                m.get("run_directory"),

            "config_path": str(cfg_path),

            "config_sha256":
                row.config_sha256,

            "selection_nll":
                a[f"best_{policy}_nll"],

            "selection_macro_f1":
                a[f"{policy}_macro_f1"],

            "primary_checkpoint":
                policy == "challenge"
        })

assert len(tasks) == 60

assert len({

    (t["run_id"], t["policy"])

    for t in tasks

}) == 60

print("Selected checkpoint policies: 60/60 FROZEN")

# ------------------------------------------------------------
# 3. Verify common source development cohorts
# ------------------------------------------------------------

MASK = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_mask_manifest.csv"
)

SCHEDULE = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_challenge_schedule.csv"
)

assert sha(MASK) == (

    protocol["input_artifacts"]
    ["revised_mask_manifest"]["sha256"]
)

assert sha(SCHEDULE) == (

    protocol["input_artifacts"]
    ["revised_challenge_schedule"]["sha256"]
)

manifest = pd.read_csv(MASK)

schedule = pd.read_csv(SCHEDULE)

selection = manifest.loc[
    manifest.proposed_split == "selection"
].copy()

fusion = manifest.loc[
    manifest.proposed_split == "fusion"
].copy()

selection_challenge = schedule.loc[
    schedule.file_id.isin(selection.file_id)
].copy()

fusion_challenge = schedule.loc[
    schedule.file_id.isin(fusion.file_id)
].copy()

assert len(selection) == 445
assert len(selection_challenge) == 1179

assert len(fusion) == 236
assert len(fusion_challenge) == 636

assert fusion.file_id.is_unique

assert fusion_challenge.variant_id.is_unique

assert fusion_challenge.groupby(
    "file_id"
).size().eq(3).all()

assert fusion_challenge.file_id.nunique() == 212

assert set(selection.file_id).isdisjoint(
    fusion.file_id
)

train_ids = set(

    manifest.loc[
        manifest.proposed_split == "train",
        "file_id"
    ]
)

assert train_ids.isdisjoint(
    fusion.file_id
)

print("Training/selection/fusion isolation: PASS")
print("Clean fusion images:", len(fusion))
print("Challenge fusion images:", 212)
print("Challenge fusion variants:", 636)

# ------------------------------------------------------------
# 4. Inventory previously generated fusion predictions
# ------------------------------------------------------------

OLD_FUSION = (
    ROOT / "stage04_fusion_completion_v3"
)

labels = dict(zip(

    fusion.file_id,

    fusion.class_id.astype(int)
))

expected_variants = set(zip(

    fusion_challenge.file_id,

    fusion_challenge.variant_id
))

def validate_fusion_predictions(frame, challenge):

    required = {

        "file_id", "label",

        "p_0", "p_1", "p_2", "nll"
    }

    assert required.issubset(frame.columns)

    if challenge:

        assert len(frame) == 636

        assert frame.variant_id.is_unique

        assert set(zip(

            frame.file_id,

            frame.variant_id

        )) == expected_variants

    else:

        assert len(frame) == 236

        assert frame.file_id.is_unique

        assert set(frame.file_id) == set(labels)

    expected_labels = frame.file_id.map(labels)

    assert expected_labels.notna().all()

    assert np.array_equal(

        expected_labels.to_numpy(dtype=int),

        frame.label.to_numpy(dtype=int)
    )

    probs = frame[
        ["p_0", "p_1", "p_2"]
    ].to_numpy(dtype=float)

    assert np.isfinite(probs).all()

    assert (probs >= 0).all()
    assert (probs <= 1).all()

    assert np.max(
        np.abs(probs.sum(axis=1) - 1)
    ) < 1e-5

    nll = frame.nll.to_numpy(dtype=float)

    assert np.isfinite(nll).all()
    assert (nll >= -1e-7).all()

    return len(frame)

existing = []
pending = []
review = []

for task in tasks:

    run_id = task["run_id"]

    policy = task["policy"]

    folder = OLD_FUSION / run_id / policy

    clean_path = (
        folder / "fusion_clean_predictions.csv"
    )

    challenge_path = (
        folder / "fusion_challenge_predictions.csv"
    )

    receipt_path = (
        folder / "prediction_receipt.json"
    )

    required_paths = [

        clean_path,

        challenge_path,

        receipt_path
    ]

    if not all(
        p.is_file() for p in required_paths
    ):

        pending.append({

            "run_id": run_id,

            "policy": policy,

            "reason": "Existing prediction files incomplete"
        })

        continue

    try:

        clean = pd.read_csv(clean_path)

        challenge = pd.read_csv(challenge_path)

        clean_count = validate_fusion_predictions(

            clean, False
        )

        challenge_count = (
            validate_fusion_predictions(
                challenge, True
            )
        )

        receipt = json.loads(
            receipt_path.read_text()
        )

        existing.append({

            "run_id": run_id,

            "policy": policy,

            "expected_checkpoint_sha256":
                task["checkpoint_sha256"],

            "clean_path": str(clean_path),

            "clean_sha256": sha(clean_path),

            "clean_rows": clean_count,

            "challenge_path":
                str(challenge_path),

            "challenge_sha256":
                sha(challenge_path),

            "challenge_rows": challenge_count,

            "receipt_path": str(receipt_path),

            "receipt_sha256": sha(receipt_path),

            "cohort_integrity_passed": True,

            # Do not authorize reuse until the original
            # receipt and checkpoint provenance are matched.

            "checkpoint_provenance_reverified": False
        })

    except Exception as exc:

        review.append({

            "run_id": run_id,

            "policy": policy,

            "error": repr(exc)
        })

assert (

    len(existing)

    + len(pending)

    + len(review)

) == 60

print("\nEXISTING FUSION INVENTORY")

print("Structurally valid policy pairs:", len(existing))

print("Pending policy pairs:", len(pending))

print("Review required:", len(review))

print("Existing prediction rows:", sum(

    x["clean_rows"] + x["challenge_rows"]

    for x in existing
))

if existing:

    sample = existing[0]

    print("\nORIGINAL PREDICTION RECEIPT SAMPLE")

    print(json.dumps(

        json.loads(
            Path(sample["receipt_path"]).read_text()
        ),

        indent=2
    ))

    run_folder = (
        OLD_FUSION / sample["run_id"]
    )

    for name in [

        "fusion_completion.json",

        "integrity.json"
    ]:

        path = run_folder / name

        if path.is_file():

            print("\nORIGINAL", name)

            print(path.read_text())

# ------------------------------------------------------------
# 5. Verify exact validation cache implementation
# ------------------------------------------------------------

CACHE_ROOT = (
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
)

CACHE_MANIFEST = (
    CACHE_ROOT / "cache_manifest.json"
)

CACHE_LIB = (
    CACHE_ROOT / "fixed_evaluation_cache.py"
)

assert sha(CACHE_MANIFEST) == (

    protocol["input_artifacts"]
    ["cache_manifest"]["sha256"]
)

assert CACHE_LIB.is_file()

cache_manifest = json.loads(
    CACHE_MANIFEST.read_text()
)

print("\nORIGINAL CACHE MANIFEST")

print(json.dumps(
    cache_manifest, indent=2
))

cache_source = CACHE_LIB.read_text()

cache_tree = ast.parse(cache_source)

classes = [

    node for node in cache_tree.body

    if isinstance(node, ast.ClassDef)

    and node.name == "FixedEvaluationCache"
]

assert len(classes) == 1

print("\nORIGINAL FIXED CACHE CLASS")

print(ast.get_source_segment(

    cache_source,

    classes[0]
))

print("Cache implementation SHA256:", sha(CACHE_LIB))

# ------------------------------------------------------------
# 6. Identify exact fusion cache evidence on Drive
# ------------------------------------------------------------

FUSION_CACHE_ARCHIVE_SHA = (
    "6ab5b446f9971e3d1860e044368283fad"
    "5c78a4b0d189355852e7f4c928c804d"
)

candidate_archives = set()

for pattern in [

    "*Cell122*.zip",

    "*cell122*.zip",

    "*fusion*cache*.zip",

    "*Fusion*Cache*.zip"
]:

    candidate_archives.update(

        ROOT.rglob(pattern)
    )

cache_archives = []

for path in sorted(candidate_archives):

    if not path.is_file():
        continue

    digest = sha(path)

    item = {

        "path": str(path),

        "sha256": digest,

        "matches_known_fusion_cache_archive":
            digest == FUSION_CACHE_ARCHIVE_SHA
    }

    cache_archives.append(item)

    if digest == FUSION_CACHE_ARCHIVE_SHA:

        print("\nVERIFIED FUSION CACHE ARCHIVE:", path)

        with zipfile.ZipFile(path) as z:

            print("\nArchive members:")

            print("\n".join(z.namelist()[:40]))

            assert len(z.namelist()) == len(
                set(z.namelist())
            )

print("\nFusion cache archive candidates:", len(cache_archives))

print(json.dumps(
    cache_archives, indent=2
))

# ------------------------------------------------------------
# 7. Recover original model-loading interface
# ------------------------------------------------------------

TRAINER = (
    ROOT / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "trainer_core.py"
)

assert sha(TRAINER) == (

    protocol["input_artifacts"]
    ["trainer"]["sha256"]
)

source = TRAINER.read_text()

tree = ast.parse(source)

trainer_functions = {}

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        if node.name in [

            "make_model",

            "save_checkpoint"
        ]:

            trainer_functions[node.name] = (
                ast.get_source_segment(
                    source, node
                )
            )

assert set(trainer_functions) == {

    "make_model",

    "save_checkpoint"
}

for name, function_source in trainer_functions.items():

    print("\nORIGINAL TRAINER FUNCTION:", name)

    print(function_source)

# ------------------------------------------------------------
# 8. Freeze seed-matched ensemble composition
# ------------------------------------------------------------

backbones = [

    "mobilenet_v3_small",

    "efficientnet_b0",

    "convnext_tiny"
]

ensembles = []

for regime in ["T1", "T2", "T3"]:

    for seed in [42, 123, 2026]:

        for policy in ["challenge", "clean"]:

            members = [

                f"{regime}__{backbone}__seed{seed}"

                for backbone in backbones
            ]

            assert all(
                member in master_map
                for member in members
            )

            ensembles.append({

                "regime": regime,

                "seed": seed,

                "policy": policy,

                "backbone_order": backbones,

                "member_run_ids": members,

                "uniform_weights": [

                    1 / 3,

                    1 / 3,

                    1 / 3
                ],

                "optimized_weights": None,

                "weight_optimization_pending": True
            })

assert len(ensembles) == 18

print("\nSeed-matched ensembles: 9")

print("Ensemble checkpoint-policy combinations: 18")

# ------------------------------------------------------------
# 9. Save permanent inference preparation evidence
# ------------------------------------------------------------

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

RELEASE = OUT / STAMP

RELEASE.mkdir(exist_ok=False)

TASKS = RELEASE / "selected_checkpoint_tasks.csv"

pd.DataFrame(tasks).to_csv(
    TASKS, index=False
)

assert len(pd.read_csv(TASKS)) == 60

report = {

    "timestamp": STAMP,

    "protocol_sha256": PSHA,

    "master_inventory_sha256": MASTER_SHA,

    "scientific_audit_sha256": AUDIT_SHA,

    "selected_checkpoint_tasks": tasks,

    "selected_checkpoint_policy_count": 60,

    "ensemble_compositions": ensembles,

    "ensemble_policy_count": 18,

    "fusion_cohorts": {

        "clean_images": 236,

        "challenge_images": 212,

        "challenge_variants": 636
    },

    "existing_structurally_valid_predictions":
        existing,

    "pending_predictions": pending,

    "prediction_review": review,

    "cache_manifest": cache_manifest,

    "cache_manifest_sha256":
        sha(CACHE_MANIFEST),

    "cache_module_path": str(CACHE_LIB),

    "cache_module_sha256":
        sha(CACHE_LIB),

    "fusion_cache_archive_candidates":
        cache_archives,

    "trainer_functions": trainer_functions,

    "trainer_sha256": sha(TRAINER),

    "task_inventory_sha256": sha(TASKS),

    "checkpoint_selection_frozen": True,

    "fresh_inference_audit_complete": False,

    "previous_fusion_reuse_authorized": False,

    "optimized_weights_frozen": False,

    "additional_training": False,

    "test_data_accessed": False
}

REPORT = RELEASE / (
    "ensemble_inference_preparation.json"
)

with open(REPORT, "x") as f:

    json.dump(
        report,
        f,
        indent=2,
        default=str
    )

BACKUP = OUT / (
    f"BI-EDE_Cell173C_{STAMP}.zip"
)

with zipfile.ZipFile(

    BACKUP,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    z.write(REPORT, REPORT.name)

    z.write(TASKS, TASKS.name)

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for path in [REPORT, TASKS]:

        assert hashlib.sha256(

            z.read(path.name)

        ).hexdigest() == sha(path)

assert sha(MASTER) == MASTER_SHA

assert sha(AUDIT) == AUDIT_SHA

print("\n" + "=" * 70)

print("STATUS: CELL 173C COMPLETE")

print("AUDITED RUNS: 30/30")

print("SELECTED CHECKPOINT POLICIES: 60/60")

print("ENSEMBLE COMPOSITIONS: 9")

print("ENSEMBLE POLICY COMBINATIONS: 18")

print("EXISTING FUSION POLICY PAIRS:", len(existing))

print("PENDING FUSION POLICY PAIRS:", len(pending))

print("FUSION REVIEW REQUIRED:", len(review))

print("CHECKPOINT SELECTION: FROZEN")

print("FRESH INFERENCE: PENDING")

print("OPTIMIZED WEIGHTS: PENDING")

print("ADDITIONAL TRAINING: NONE")

print("TEST DATA: LOCKED")

print("REPORT:", REPORT)

print("REPORT SHA256:", sha(REPORT))

print("BACKUP:", BACKUP)

print("BACKUP SHA256:", sha(BACKUP))

print("=" * 70)
