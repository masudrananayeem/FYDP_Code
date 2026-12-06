# ============================================================
# BI-EDE | Cell 145C
# Consolidated Stage 03 review and Kaggle master preparation
# All 21 remaining runs assigned to Kaggle
# CPU only | No retraining | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
from google.colab import drive, userdata
from itertools import product

import os, json, hashlib, zipfile, shutil
import tempfile, subprocess, time, ast, io
import numpy as np
import pandas as pd
import torch

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
PROTO = ROOT / "definitive_protocol_v1"
RUNS = ROOT / "definitive_runs"
OUT = ROOT / "kaggle_master_stage04_v3"

assert ROOT.is_dir()
assert not torch.cuda.is_available()
assert not (RUNS / ".active_writer").exists()

OUT.mkdir(exist_ok=True)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def readj(p):
    return json.loads(Path(p).read_text())

def savej(p, obj):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, p)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = readj(
    PROTO / "frozen_training_protocol.json"
)

registry = pd.read_csv(PROTO / "run_registry.csv")

assert len(registry) == 30
assert registry.run_id.is_unique

report_path = (
    ROOT / "Cell144C_Consolidated_Baseline_Report.json"
)

assert sha(report_path) == (
    "0d758ff47c06dc038f987322b1dc1c577"
    "f92e104fe2d67a4c627ecf155996867"
)

baseline_report = readj(report_path)

assert baseline_report["baseline_training_finished"] == 9
assert baseline_report["verified_definitive_epochs"] == 94
assert baseline_report["verified_fusion_prediction_rows"] == 15696
assert not baseline_report["test_data_accessed"]

print("Consolidated baseline report: PASS")

# ------------------------------------------------------------
# 1. Baseline scientific review evidence
# ------------------------------------------------------------

backbones = [
    "mobilenet_v3_small",
    "efficientnet_b0",
    "convnext_tiny"
]

seeds = [42, 123, 2026]

MOBILE = ROOT / "colab_baseline_completion_v1"
EFF = ROOT / "efficientnet_baseline_completion_v2"
CONV = ROOT / "convnext_t1_completion_v1"

review = []
curves = []

for backbone in backbones:

    for seed in seeds:

        rid = f"T1__{backbone}__seed{seed}"

        if backbone == "mobilenet_v3_small":
            hp = MOBILE / rid / "verified_history.csv"
        elif backbone == "efficientnet_b0":
            hp = EFF / rid / "verified_history.csv"
        else:
            hp = CONV / f"{rid}_history.csv"

        h = pd.read_csv(hp)

        assert h.epoch.tolist() == list(
            range(1, len(h) + 1)
        )

        numeric = [
            "mean_batch_loss",
            "clean_nll",
            "challenge_nll",
            "clean_macro_f1",
            "challenge_macro_f1"
        ]

        assert np.isfinite(h[numeric].to_numpy()).all()

        clean = h.sort_values(
            ["clean_nll", "epoch"]
        ).iloc[0]

        challenge = h.sort_values(
            ["challenge_nll", "epoch"]
        ).iloc[0]

        first = h.iloc[0]
        last = h.iloc[-1]

        recall = ast.literal_eval(
            str(challenge["challenge_class_recall"])
        )

        assert len(recall) == 3
        assert all(0 <= x <= 1 for x in recall)

        review.append({
            "run_id": rid,
            "backbone": backbone,
            "seed": seed,
            "epochs": len(h),
            "best_clean_epoch": int(clean.epoch),
            "best_clean_nll": float(clean.clean_nll),
            "best_challenge_epoch": int(challenge.epoch),
            "best_challenge_nll": float(challenge.challenge_nll),
            "challenge_macro_f1": float(
                challenge.challenge_macro_f1
            ),
            "healthy_recall": float(recall[0]),
            "fungal_recall": float(recall[1]),
            "mosaic_recall": float(recall[2]),
            "initial_train_loss": float(first.mean_batch_loss),
            "final_train_loss": float(last.mean_batch_loss),
            "final_clean_nll": float(last.clean_nll),
            "final_challenge_nll": float(last.challenge_nll),
            "challenge_nll_increase_after_best": float(
                last.challenge_nll - challenge.challenge_nll
            ),
            "amp_skipped_updates": int(
                h.amp_skipped_updates.sum()
            ),
            "early_stopping_verified_previously": True,
            "overfitting_signal": bool(
                last.mean_batch_loss < first.mean_batch_loss
                and last.challenge_nll > challenge.challenge_nll
            ),
            "history_sha256": sha(hp)
        })

        h.insert(0, "run_id", rid)
        curves.append(h)

review_df = pd.DataFrame(review)

assert len(review_df) == 9
assert review_df.epochs.sum() == 94

review_df.to_csv(
    OUT / "baseline_scientific_review.csv",
    index=False
)

pd.concat(curves, ignore_index=True).to_csv(
    OUT / "baseline_learning_curves.csv",
    index=False
)

aggregate = review_df.groupby("backbone").agg(
    mean_macro_f1=("challenge_macro_f1", "mean"),
    sd_macro_f1=("challenge_macro_f1", "std"),
    mean_healthy_recall=("healthy_recall", "mean"),
    mean_fungal_recall=("fungal_recall", "mean"),
    mean_mosaic_recall=("mosaic_recall", "mean"),
    epochs=("epochs", "sum")
)

aggregate.to_csv(
    OUT / "baseline_aggregate_metrics.csv"
)

print("\nBASELINE SCIENTIFIC REVIEW")
print(aggregate.to_string())

print("\nCLASS-WISE RECALL AND OVERFITTING")
print(review_df[[
    "run_id",
    "healthy_recall",
    "fungal_recall",
    "mosaic_recall",
    "overfitting_signal"
]].to_string(index=False))

# ------------------------------------------------------------
# 2. Fit secondary baseline fusion weights
# Source fusion challenge only
# ------------------------------------------------------------

CONV_FUSION = (
    ROOT / "convnext_t1_fusion_recovery_v1"
    / "BI-EDE_ConvNeXt_T1_Fusion_20261201T002751_059201Z.zip"
)

assert sha(CONV_FUSION) == (
    "b104a18f24769e746c11a8cac61cddb913"
    "44c75e99e8d6b7c35bcc2911ccd7ed"
)

def fusion_predictions(backbone, seed, policy):

    rid = f"T1__{backbone}__seed{seed}"
    filename = "fusion_challenge_predictions.csv"

    if backbone == "convnext_tiny":

        with zipfile.ZipFile(CONV_FUSION) as z:

            member = f"{rid}/{policy}/{filename}"

            integrity = json.loads(
                z.read("integrity.json")
            )

            raw = z.read(member)

            assert hashlib.sha256(
                raw
            ).hexdigest() == integrity[member]

            return pd.read_csv(io.BytesIO(raw))

    folder = MOBILE if backbone == backbones[0] else EFF

    run_folder = folder / rid

    integrity = readj(run_folder / "integrity.json")

    relative = f"{policy}/{filename}"

    path = run_folder / relative

    assert sha(path) == integrity[relative]

    return pd.read_csv(path)

grid = [
    (i / 20, j / 20, (20-i-j) / 20)
    for i in range(21)
    for j in range(21-i)
]

assert len(grid) == 231

fusion_results = []

for seed in seeds:

    for policy in ["best_challenge", "best_clean"]:

        frames = []

        for backbone in backbones:

            f = fusion_predictions(
                backbone, seed, policy
            )

            f = f.sort_values(
                ["file_id", "variant_id"]
            ).reset_index(drop=True)

            assert len(f) == 636
            assert f.variant_id.is_unique
            assert f.file_id.nunique() == 212

            assert (f.groupby("file_id").size() == 3).all()

            probs = f[["p_0", "p_1", "p_2"]].to_numpy()

            assert np.isfinite(probs).all()
            assert (probs >= 0).all()
            assert np.max(
                np.abs(probs.sum(axis=1) - 1)
            ) < 1e-5

            frames.append(f)

        keys = ["file_id", "variant_id", "label"]

        for f in frames[1:]:
            assert f[keys].equals(frames[0][keys])

        y = frames[0].label.to_numpy(dtype=int)

        assert np.isin(y, [0, 1, 2]).all()

        probabilities = np.stack([
            f[["p_0", "p_1", "p_2"]].to_numpy(
                dtype=np.float64
            )
            for f in frames
        ])

        def nll(weights):

            p = np.tensordot(
                np.asarray(weights, dtype=np.float64),
                probabilities,
                axes=1
            )

            true_p = p[np.arange(len(y)), y]

            losses = -np.log(
                np.clip(true_p, 1e-12, 1.0)
            )

            # Equal original-image weight.
            return float(
                pd.DataFrame({
                    "id": frames[0].file_id,
                    "loss": losses
                }).groupby("id").loss.mean().mean()
            )

        uniform = (1/3, 1/3, 1/3)

        scores = [(nll(w), w) for w in grid]

        minimum = min(x[0] for x in scores)

        tied = [
            (loss, w)
            for loss, w in scores
            if abs(loss - minimum) <= 1e-12
        ]

        best_loss, best_weights = min(
            tied,
            key=lambda x: (
                sum((w - 1/3)**2 for w in x[1]),
                x[1]
            )
        )

        fusion_results.append({
            "regime": "T1",
            "seed": seed,
            "checkpoint_policy": policy,
            "backbone_order": backbones,
            "uniform_weights": list(uniform),
            "uniform_fusion_nll": nll(uniform),
            "secondary_weights": list(best_weights),
            "weighted_fusion_nll": best_loss,
            "fusion_original_images": 212,
            "fusion_variants": 636,
            "grid_step": 0.05,
            "grid_candidates": 231,
            "numerical_tie_tolerance": 1e-12,
            "probability_floor": 1e-12,
            "test_data_accessed": False
        })

assert len(fusion_results) == 6

savej(
    OUT / "T1_fusion_weights.json",
    fusion_results
)

print("\nT1 FUSION WEIGHTS: 6/6 PREPARED")

for r in fusion_results:

    print(
        r["seed"],
        r["checkpoint_policy"],
        "| Uniform NLL:",
        round(r["uniform_fusion_nll"], 6),
        "| Weighted NLL:",
        round(r["weighted_fusion_nll"], 6),
        "| Weights:",
        r["secondary_weights"]
    )

# ------------------------------------------------------------
# 3. MobileNet fresh-session recovery packages
# ------------------------------------------------------------

mobile_reports = {
    x["run_id"]: x
    for x in baseline_report["mobilenet"]
}

mobile_archives = {}

for seed in seeds:

    rid = f"T1__mobilenet_v3_small__seed{seed}"

    folder = RUNS / rid

    item = mobile_reports[rid]

    protected = item["protected_checkpoints"]

    assert len(protected) == 3

    for name, expected in protected.items():
        assert sha(folder / name) == expected

    files = {}

    for p in sorted(folder.rglob("*")):

        if not p.is_file():
            continue

        name = str(p.relative_to(folder))

        if p.suffix == ".pth" and name not in protected:
            continue

        if p.name.endswith((".tmp", ".copying")):
            continue

        files[name] = p

    hashes = {
        name: sha(p)
        for name, p in files.items()
    }

    for name, expected in protected.items():
        assert hashes[name] == expected

    row = registry.loc[
        registry.run_id == rid
    ].iloc[0]

    manifest = {
        "run_id": rid,
        "completed_epochs": item["completed_epochs"],
        "training_finished": True,
        "protocol_sha256": PSHA,
        "config_sha256": row.config_sha256,
        "protected_checkpoints": protected,
        "artifact_hashes": hashes,
        "original_training_platform": "Colab",
        "cross_platform_training_resume_allowed": False,
        "test_data_accessed": False
    }

    archive = OUT / f"{rid}_recovery.zip"

    if not archive.exists():

        with zipfile.ZipFile(
            archive, "x", zipfile.ZIP_STORED
        ) as z:

            for name, p in files.items():
                z.write(p, f"run/{name}")

            z.writestr(
                "backup_manifest.json",
                json.dumps(manifest, indent=2)
            )

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        assert json.loads(
            z.read("backup_manifest.json")
        ) == manifest

        for name, expected in hashes.items():

            assert hashlib.sha256(
                z.read(f"run/{name}")
            ).hexdigest() == expected

    mobile_archives[archive.name] = sha(archive)

    print(rid, "| Recovery archive: PASS")

# ------------------------------------------------------------
# 4. Proposed exclusive platform allocation V3
# ------------------------------------------------------------

old_alloc_path = (
    ROOT / "platform_allocation_v2"
    / "exclusive_platform_allocation.json"
)

assert sha(old_alloc_path) == (
    "a31fc429454842ec3f3a9f92d841a2f00"
    "ec2476549c1a85f7e54b8177cf4c6f5"
)

old_alloc = readj(old_alloc_path)

remaining = registry[
    registry.regime.isin(["T2", "T3", "T4"])
].copy()

assert len(remaining) == 21

# Ensure no Stage 04 run has started in Colab.

for rid in remaining.run_id:

    folder = RUNS / rid

    assert not (folder / "latest.json").exists()
    assert not (folder / "history.csv").exists()
    assert not (folder / "run_config.json").exists()
    assert not list(folder.rglob("*.pth"))

colab_ids = sorted(
    registry.loc[
        (registry.regime == "T1") &
        (registry.backbone == "mobilenet_v3_small"),
        "run_id"
    ]
)

kaggle_ids = sorted(
    set(registry.run_id) - set(colab_ids)
)

assert len(colab_ids) == 3
assert len(kaggle_ids) == 27

allocation = {
    **old_alloc,
    "allocation_version": 3,
    "supersedes_allocation_sha256": sha(old_alloc_path),
    "colab_run_ids": colab_ids,
    "kaggle_run_ids": kaggle_ids,
    "colab_total_runs": 3,
    "kaggle_total_runs": 27,
    "colab_backbones": ["mobilenet_v3_small"],
    "kaggle_backbones": backbones,
    "remaining_stage04_kaggle_runs": 21,
    "duplicate_run_ids": 0,
    "cross_platform_checkpoint_resume": False,
    "supervisor_approval_verified": False,
    "migration_reason": (
        "Researcher requested all remaining training on Kaggle."
    ),
    "mobile_t1_vs_t2_t3_platform_confound": True,
    "test_data_locked": True
}

allocation_path = OUT / "exclusive_platform_allocation.json"

savej(allocation_path, allocation)

ASHA = sha(allocation_path)

print("\nV3 candidate allocation: PREPARED")
print("Remaining Kaggle runs: 21")
print("Allocation SHA256:", ASHA)

# ------------------------------------------------------------
# 5. Prepare one 21-run master worker
# Reuse previously verified Kaggle automation
# ------------------------------------------------------------

old_worker = (
    ROOT / "stage04_kaggle_automation_v1"
    / "worker133.py"
)

assert sha(old_worker) == (
    "f180e18bd3a4f553a8104dff0a5eae632"
    "eccbfa527363ac0c09bd9f35e17c507"
)

worker = old_worker.read_text()

def replace_once(old, new):

    global worker

    assert worker.count(old) == 1, (
        "Source pattern mismatch", old[:120]
    )

    worker = worker.replace(old, new, 1)

replace_once(
    'assert cfg["regime"] in {"T2", "T3"}',
    'assert cfg["regime"] in {"T2", "T3", "T4"}'
)

replace_once(
    'assert cfg["backbone"] == "convnext_tiny"',
    '''assert cfg["backbone"] == ASSIGN["backbone"]
assert cfg["backbone"] in {
    "mobilenet_v3_small",
    "efficientnet_b0",
    "convnext_tiny"
}
if cfg["regime"] == "T4":
    assert cfg["backbone"] == "efficientnet_b0"
'''
)

replace_once(
    '''    "0568f6dfc758f20766939978619af892"
    "2235c9db59660c78bcd706f9709e76e5"''',
    f'    "{ASHA}"'
)

# Select official pretrained weights by backbone.

replace_once(
    'HANDLE = ASSIGN["remote"]',
    '''HANDLE = ASSIGN["remote"]

weight_entry = S["weights_by_backbone"][ASSIGN["backbone"]]
S["weight_path"] = weight_entry["path"]
S["weight_sha256"] = weight_entry["sha256"]
'''
)

# Replace only the original dataset-construction block.

tree = ast.parse(worker)

dataset_nodes = [
    node for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(t, ast.Name) and t.id == "dataset"
        for t in node.targets
    )
]

assert len(dataset_nodes) == 1

dataset_source = ast.get_source_segment(
    worker, dataset_nodes[0]
)

new_dataset = '''
if cfg["regime"] == "T4":

    t4 = load(
        "t4_worker",
        inputs["t4_pipeline"]
    )

    dataset = t4.T4PairedDataset(
        train,
        Path(S["data_root"]),
        size=384,
        seed=SEED,
        verify_files=True
    )

else:
''' + "\n".join(
    "    " + line
    for line in dataset_source.splitlines()
)

replace_once(dataset_source, new_dataset)

replace_once(
    '''f"BI-EDE ConvNeXt {cfg['regime']} Seed {SEED} Checkpoint"''',
    '''f"BI-EDE {cfg['backbone']} {cfg['regime']} Seed {SEED} Checkpoint"'''
)

ast.parse(worker)

compile(
    worker,
    "worker133.py",
    "exec"
)

(OUT / "worker133.py").write_text(worker)

# ------------------------------------------------------------
# 6. Master queue and backbone-specific weight manifest
# ------------------------------------------------------------

short = {
    "mobilenet_v3_small": "mobile",
    "efficientnet_b0": "effnet",
    "convnext_tiny": "cnext"
}

assignments = []

for regime in ["T2", "T3", "T4"]:

    for backbone in backbones:

        if regime == "T4" and backbone != "efficientnet_b0":
            continue

        for seed in seeds:

            rid = f"{regime}__{backbone}__seed{seed}"

            row = registry.loc[
                registry.run_id == rid
            ].iloc[0]

            assert sha(
                PROTO / row.config_path
            ) == row.config_sha256

            assert rid in kaggle_ids

            assignments.append({
                "run_id": rid,
                "regime": regime,
                "backbone": backbone,
                "seed": seed,
                "worker_dir": rid,
                "remote": (
                    "mdmahamudulhanhv/"
                    f"bi-ede-{short[backbone]}-"
                    f"{regime.lower()}-s{seed}-v3"
                ),
                "config_sha256": row.config_sha256
            })

assert len(assignments) == 21

assert {
    a["run_id"] for a in assignments
} == set(remaining.run_id)

assert len({
    a["remote"] for a in assignments
}) == 21

queue = {
    "assignments": assignments,
    "remote_backup_interval_epochs": 3,
    "verified_local_retention": True,
    "protocol_sha256": PSHA,
    "allocation_sha256": ASHA,
    "stage03_release_required": True,
    "cross_platform_resume_allowed": False,
    "test_data_locked": True
}

savej(OUT / "queue133.json", queue)

settings = readj(
    ROOT / "stage04_kaggle_launcher_v1"
    / "worker_settings_template.json"
)

entry = protocol["input_artifacts"][
    "pretrained_model_manifest"
]

weight_manifest = Path(entry["path"])

assert sha(weight_manifest) == entry["sha256"]

weights_df = pd.read_csv(weight_manifest)

weights_by_backbone = {}

for backbone in backbones:

    row = weights_df.loc[
        weights_df.backbone == backbone
    ]

    assert len(row) == 1
    row = row.iloc[0]

    path = Path(row.weight_path)

    assert sha(path) == row.weight_sha256

    weights_by_backbone[backbone] = {
        "path": str(
            Path(settings["research_root"])
            / "pretrained_weights/checkpoints"
            / path.name
        ),
        "sha256": row.weight_sha256
    }

settings["weights_by_backbone"] = weights_by_backbone

settings["stage03_gate_path"] = None
settings["stage03_gate_sha256"] = None
settings["stage04_runner_path"] = None

savej(
    OUT / "worker_settings_template.json",
    settings
)

runner = (
    ROOT / "definitive_runner_stage04_v1"
    / "definitive_runner_stage04.py"
)

assert sha(runner) == (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

shutil.copy2(
    runner,
    OUT / "definitive_runner_stage04.py"
)

savej(
    OUT / "preparation_report.json",
    {
        "protocol_sha256": PSHA,
        "allocation_sha256": ASHA,
        "baseline_runs": 9,
        "baseline_epochs": 94,
        "baseline_fusion_predictions": 15696,
        "baseline_fusion_weight_sets": 6,
        "scientific_review_evidence_prepared": True,
        "scientific_review_final_approval": False,
        "mobile_recovery_archives": mobile_archives,
        "master_queue_runs": 21,
        "master_worker_sha256": sha(OUT / "worker133.py"),
        "fresh_gpu_recovery_pending": [
            "mobilenet_v3_small",
            "efficientnet_b0"
        ],
        "supervisor_allocation_approval_pending": True,
        "master_launcher_execution_pending": True,
        "stage03_full_gate_passed": False,
        "definitive_stage04_training_started": False,
        "test_data_accessed": False
    }
)

# ------------------------------------------------------------
# 7. Permanent master transfer package
# ------------------------------------------------------------

files = [
    p for p in sorted(OUT.iterdir())
    if p.is_file()
    and p.name != "integrity.json"
    and not p.name.endswith(".tmp")
]

integrity = {
    p.name: sha(p)
    for p in files
}

savej(OUT / "integrity.json", integrity)

ARCHIVE = ROOT / "BI-EDE_Kaggle_Master_Stage04_V3.zip"

if not ARCHIVE.exists():

    with zipfile.ZipFile(
        ARCHIVE, "x", zipfile.ZIP_STORED
    ) as z:

        for p in files + [OUT / "integrity.json"]:
            z.write(p, p.name)

with zipfile.ZipFile(ARCHIVE) as z:

    assert z.testzip() is None

    assert json.loads(
        z.read("integrity.json")
    ) == integrity

    for name, expected in integrity.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

archive_sha = sha(ARCHIVE)

print("\nMASTER TRANSFER ARCHIVE: PASS")
print("Archive SHA256:", archive_sha)

# ------------------------------------------------------------
# 8. Private Kaggle upload and read-back verification
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-stage04-master-transfer-v3"
)

with tempfile.TemporaryDirectory() as tmp:

    upload = Path(tmp)

    shutil.copy2(
        ARCHIVE,
        upload / "master_bundle.bin"
    )

    savej(
        upload / "dataset-metadata.json",
        {
            "title": "BI-EDE Stage04 Master Transfer V3",
            "id": HANDLE,
            "licenses": [{"name": "other"}]
        }
    )

    response = subprocess.run(
        [
            "kaggle", "datasets", "create",
            "-p", str(upload)
        ],
        capture_output=True,
        text=True,
        timeout=300
    )

    print(response.stdout)
    print(response.stderr)

verified = False

for attempt in range(12):

    with tempfile.TemporaryDirectory() as tmp:

        response = subprocess.run(
            [
                "kaggle", "datasets", "download",
                HANDLE,
                "-p", tmp,
                "--unzip", "-o", "-q"
            ],
            capture_output=True,
            text=True,
            timeout=180
        )

        matches = list(
            Path(tmp).rglob("master_bundle.bin")
        )

        if response.returncode == 0 and len(matches) == 1:

            assert sha(matches[0]) == archive_sha

            verified = True
            break

    time.sleep(10)

assert verified, "Remote backup pending; Drive archive preserved"

print("\nSTATUS: CELL 145C COMPLETE")
print("BASELINE REVIEW EVIDENCE: 9/9")
print("BASELINE FUSION WEIGHTS: 6/6")
print("MOBILENET RECOVERY PACKAGES: 3/3")
print("MASTER KAGGLE QUEUE: 21/21 PREPARED")
print("PRIVATE KAGGLE TRANSFER: VERIFIED")
print("MASTER WORKER SHA256:", sha(OUT / "worker133.py"))
print("ALLOCATION SHA256:", ASHA)
print("ARCHIVE SHA256:", archive_sha)
print("DATASET:", HANDLE)
print("FINAL SCIENTIFIC REVIEW: PENDING")
print("FRESH GPU RECOVERY: PENDING")
print("STAGE 03 RELEASE: PENDING")
print("DEFINITIVE TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
