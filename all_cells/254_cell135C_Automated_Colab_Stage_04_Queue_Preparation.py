# ============================================================
# BI-EDE | Cell 135C
# Automated Colab Stage 04 Queue Preparation
# T2 + T3 + T4 | 15 independent experiments
# CPU only | No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import ast
import json
import hashlib
import zipfile
import pandas as pd
import torch

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()
assert not torch.cuda.is_available()

OUT135 = ROOT / "stage04_colab_automation_v1"
PROTO135 = ROOT / "definitive_protocol_v1"

PROTOCOL_SHA135 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

RUNNER_SHA135 = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

ALLOCATION_SHA135 = (
    "0568f6dfc758f20766939978619af892"
    "2235c9db59660c78bcd706f9709e76e5"
)

def sha135(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify frozen protocol and existing preparation artifacts
# ------------------------------------------------------------

protocol_path135 = (
    PROTO135 / "frozen_training_protocol.json"
)

assert sha135(protocol_path135) == PROTOCOL_SHA135

runner_path135 = (
    ROOT / "definitive_runner_stage04_v1"
    / "definitive_runner_stage04.py"
)

assert sha135(runner_path135) == RUNNER_SHA135

allocation_path135 = (
    ROOT / "definitive_queue_v1"
    / "exclusive_platform_allocation.json"
)

assert sha135(allocation_path135) == ALLOCATION_SHA135

allocation135 = json.loads(
    allocation_path135.read_text()
)

assert allocation135["duplicate_run_ids"] == 0

assert allocation135[
    "cross_platform_checkpoint_resume"
] is False

assert allocation135["test_data_locked"] is True

registry135 = pd.read_csv(
    PROTO135 / "run_registry.csv"
)

assert len(registry135) == 30
assert registry135.run_id.is_unique

print("Frozen protocol: PASS")
print("Stage 04 runner: PASS")
print("Exclusive platform allocation: PASS")

# ------------------------------------------------------------
# 2. Construct ordered 15-run Colab queue
# ------------------------------------------------------------

assignments135 = []

for regime in ["T2", "T3", "T4"]:

    backbones = (
        ["efficientnet_b0"]
        if regime == "T4"
        else [
            "mobilenet_v3_small",
            "efficientnet_b0"
        ]
    )

    for backbone in backbones:

        for seed in [42, 123, 2026]:

            run_id = (
                f"{regime}__{backbone}__seed{seed}"
            )

            row = registry135.loc[
                registry135.run_id == run_id
            ]

            assert len(row) == 1

            row = row.iloc[0]

            cfg_path = PROTO135 / row.config_path

            assert sha135(cfg_path) == (
                row.config_sha256
            )

            cfg = json.loads(cfg_path.read_text())

            assert cfg["stage"] == 4
            assert cfg["regime"] == regime
            assert cfg["backbone"] == backbone
            assert cfg["seed"] == seed

            assert cfg["resolution"] == 384
            assert cfg["batch_size"] == 16
            assert cfg["epochs"] == 25

            assert cfg["lambda_js"] == (
                0.1 if regime == "T3" else 0.0
            )

            assert run_id in allocation135[
                "colab_run_ids"
            ]

            assert run_id not in allocation135[
                "kaggle_run_ids"
            ]

            assignments135.append({

                "run_id": run_id,
                "regime": regime,
                "backbone": backbone,
                "seed": seed,
                "config_path": str(row.config_path),
                "config_sha256": str(
                    row.config_sha256
                )

            })

assert len(assignments135) == 15

assert len({
    x["run_id"] for x in assignments135
}) == 15

expected_ids135 = {

    run_id

    for run_id in allocation135["colab_run_ids"]

    if run_id.startswith(
        ("T2__", "T3__", "T4__")
    )

}

assert {
    x["run_id"] for x in assignments135
} == expected_ids135

queue135 = {

    "protocol_sha256": PROTOCOL_SHA135,

    "runner_sha256": RUNNER_SHA135,

    "allocation_sha256": ALLOCATION_SHA135,

    "assignments": assignments135,

    "maximum_epochs": 25,

    "early_stopping_patience": 7,

    "automatic_epoch_block_size": 3,

    "checkpoint_every_epoch": True,

    "automatic_checkpoint_resume": True,

    "automatic_model_switching": True,

    "live_checkpoint_pruning": False,

    "stage03_release_required": True,

    "cross_platform_resume_allowed": False,

    "test_data_locked": True

}

print("Colab Stage 04 queue: 15/15 PASS")
print("Duplicate run IDs: 0")

# ------------------------------------------------------------
# 3. Recover exact selection cache metadata hashes
# ------------------------------------------------------------

cache_archive135 = ROOT / (
    "BI-EDE_Exact_Validation_Cache_"
    "20261130T210900_430767Z.zip"
)

assert sha135(cache_archive135) == (
    "86e916249ae791455f2034927ab422aab"
    "b37e9e4a84d5d05cf4a08f44ce39d9c"
)

cache_metadata135 = {}

with zipfile.ZipFile(cache_archive135) as z:

    for name in [
        "selection_clean",
        "selection_challenge"
    ]:

        cache_metadata135[name] = (
            hashlib.sha256(
                z.read(f"{name}/metadata.json")
            ).hexdigest()
        )

queue135["cache_metadata_sha256"] = (
    cache_metadata135
)

print("Exact selection metadata hashes: 2/2 PASS")

# ------------------------------------------------------------
# 4. Prepare standalone automated Colab queue
# ------------------------------------------------------------

source135 = r'''
# BI-EDE | Colab Stage 04 automated queue

from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import gc
import json
import math
import hashlib
import shutil
import zipfile
import platform
import importlib.util

import torch
import torchvision
import numpy as np
import pandas as pd
import PIL

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

def atomic_json(path, obj):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2, default=str)
    )

    os.replace(tmp, path)

def read_json(path):

    return json.loads(Path(path).read_text())

def verify_backup_member(
    archive, archive_sha, filename, actual_path
):

    assert sha(archive) == archive_sha

    with zipfile.ZipFile(archive) as z:

        matches = [
            name for name in z.namelist()
            if Path(name).name == filename
        ]

        assert len(matches) == 1

        assert hashlib.sha256(
            z.read(matches[0])
        ).hexdigest() == sha(actual_path)

def run_colab_stage04(
    root,
    cache_root,
    stage03_gate_path,
    stage03_gate_sha
):

    root = Path(root)

    cache_root = Path(cache_root)

    package = Path(__file__).resolve().parent

    integrity = read_json(
        package / "integrity.json"
    )

    for name, expected in integrity.items():

        assert sha(package / name) == expected

    queue = read_json(
        package / "colab_queue135.json"
    )

    proto = root / "definitive_protocol_v1"

    protocol_path = (
        proto / "frozen_training_protocol.json"
    )

    assert sha(protocol_path) == (
        "384a5b42a17042e2cb4ac55e58ea1bf114"
        "eebbe3ac51c6a4dff76e09eabe26d0"
    )

    protocol = read_json(protocol_path)

    registry = pd.read_csv(
        proto / "run_registry.csv"
    )

    assert len(registry) == 30
    assert registry.run_id.is_unique

    runner_path = (
        root / "definitive_runner_stage04_v1"
        / "definitive_runner_stage04.py"
    )

    assert sha(runner_path) == (
        "bfd4fb5e291df9d202e841923bd329103"
        "d7c5815eda6206d6e5f0cee8a75ef37"
    )

    runner = load_module(
        "colab_stage04_runner",
        runner_path
    )

    allocation_path = (
        root / "definitive_queue_v1"
        / "exclusive_platform_allocation.json"
    )

    assert sha(allocation_path) == (
        "0568f6dfc758f20766939978619af892"
        "2235c9db59660c78bcd706f9709e76e5"
    )

    allocation = read_json(allocation_path)

    assignments = queue["assignments"]

    assert len(assignments) == 15

    assert {
        x["run_id"] for x in assignments
    } == {

        run_id

        for run_id in allocation["colab_run_ids"]

        if run_id.startswith(
            ("T2__", "T3__", "T4__")
        )

    }

    assert not (

        {x["run_id"] for x in assignments}

        & set(allocation["kaggle_run_ids"])

    )

    # --------------------------------------------------------
    # Mandatory Stage 03 release verification
    # --------------------------------------------------------

    first = assignments[0]

    first_config = read_json(
        proto / first["config_path"]
    )

    runner.verify_stage03_release(
        stage03_gate_path,
        stage03_gate_sha,
        first_config,
        registry
    )

    print("Stage 03 release gate: PASS")

    # --------------------------------------------------------
    # Runtime compatibility
    # --------------------------------------------------------

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    assert torch.__version__ == "2.14.1+cu130"
    assert torchvision.__version__ == "0.29.1+cu130"

    assert np.__version__ == "2.4.6"
    assert PIL.__version__ == "11.3.0"

    assert "T4" in torch.cuda.get_device_name(0)

    device = torch.device("cuda:0")

    runtime = {

        "platform": "Colab",

        "gpu": torch.cuda.get_device_name(0),

        "python": platform.python_version(),

        "torch": torch.__version__,

        "torchvision": torchvision.__version__,

        "numpy": np.__version__,

        "pillow": PIL.__version__,

        "cuda": torch.version.cuda,

        "visible_gpu_count": torch.cuda.device_count()

    }

    print("Colab GPU compatibility: PASS")

    # --------------------------------------------------------
    # Verified frozen executable inputs
    # --------------------------------------------------------

    inputs = {}

    for name, entry in protocol[
        "input_artifacts"
    ].items():

        path = Path(entry["path"])

        assert path.is_file(), name

        assert sha(path) == entry["sha256"], name

        inputs[name] = path

    trainer = load_module(
        "stage04_colab_trainer",
        inputs["trainer"]
    )

    paired = load_module(
        "stage04_colab_paired",
        inputs["paired_pipeline"]
    )

    t4 = load_module(
        "stage04_colab_t4",
        inputs["t4_pipeline"]
    )

    retention_path = (
        root / "checkpoint_retention_v1"
        / "checkpoint_retention.py"
    )

    verify_backup_member(

        root / (
            "BI-EDE_Cell102_Retention_"
            "20261130T201306_072936Z.zip"
        ),

        (
            "775930d172db2156599449d2c35c744643"
            "cb198b29c5b02a1d7e5407326aa77b"
        ),

        "checkpoint_retention.py",

        retention_path

    )

    retention = load_module(
        "stage04_colab_retention",
        retention_path
    )

    cachelib_path = (

        root / "resolution_freeze"

        / "20261130T160718_243619Z"

        / "fixed_evaluation_cache.py"

    )

    verify_backup_member(

        root / (
            "BI-EDE_Cell94C_"
            "20261130T160718_243619Z.zip"
        ),

        (
            "1b9e92484594564853031dd600ca0eee7"
            "480ca7f5481670e7fd8987b8831f13f"
        ),

        "fixed_evaluation_cache.py",

        cachelib_path

    )

    cachelib = load_module(
        "stage04_colab_cachelib",
        cachelib_path
    )

    api = runner.probe_selection(trainer)

    assert api["input_mode"] == "float"
    assert api["stop_key"] == "early_stop"

    print("Frozen training modules: PASS")

    # --------------------------------------------------------
    # Recover original development dataset paths
    # --------------------------------------------------------

    migration_path = root / (
        "Cell87C_Migration_"
        "20261130T123303_832972Z.json"
    )

    assert sha(migration_path) == (
        "c29eb0b34af79d6c043da896cdf7071c5"
        "91d3ff2d48bd89dc926ce4f11719c86"
    )

    migration = read_json(migration_path)

    data_root = Path(migration["source_root"])

    mask_root = Path(
        migration["original_mask_root"]
    )

    bundle_root = Path(
        migration["stage02_bundle"]
    )

    background_root = Path(
        migration["background_root"]
    )

    policy_root = bundle_root / "policy"

    for path in [

        data_root,
        mask_root,
        policy_root,
        background_root

    ]:

        assert path.is_dir(), str(path)

    assert sha(data_root / "manifest.csv") == (
        migration["source_manifest_sha256"]
    )

    manifest = pd.read_csv(
        inputs["revised_mask_manifest"]
    )

    train = manifest[
        manifest.proposed_split == "train"
    ].copy()

    selection = manifest[
        manifest.proposed_split == "selection"
    ].copy()

    banks = pd.read_csv(
        inputs["background_bank_manifest"]
    )

    train_bg = banks[
        banks.bank == "train"
    ].copy()

    schedule = pd.read_csv(
        inputs["revised_challenge_schedule"]
    )

    schedule = schedule[
        schedule.file_id.isin(selection.file_id)
    ].copy()

    assert len(train) == 1823
    assert len(selection) == 445
    assert len(schedule) == 1179
    assert len(train_bg) == 192

    eligible = (

        train.background_randomization_eligible

        .astype(str)

        .str.lower()

        .isin(["true", "1"])

    )

    assert int(eligible.sum()) == 1594

    assert int((~eligible).sum()) == 229

    print("Frozen development population: PASS")

    # --------------------------------------------------------
    # Verify exact shared validation caches
    # --------------------------------------------------------

    image_hashes = {

        "selection_clean": (
            "a34d08c062abf06b198a06ae8c60d5f8b"
            "7155374ad00b9fb060852712f29b657"
        ),

        "selection_challenge": (
            "5b901a4b75e30bdedca7932cc45e54a2"
            "4231b8f3f2160edf3c60a12664a65618"
        )

    }

    for name, expected in image_hashes.items():

        folder = cache_root / name

        assert sha(
            folder / "images.npy"
        ) == expected

        assert sha(
            folder / "metadata.json"
        ) == queue[
            "cache_metadata_sha256"
        ][name]

    clean = cachelib.FixedEvaluationCache(
        cache_root / "selection_clean"
    )

    challenge = cachelib.FixedEvaluationCache(
        cache_root / "selection_challenge"
    )

    assert len(clean) == 445
    assert len(challenge) == 1179

    print("Exact selection caches: 2/2 PASS")

    # --------------------------------------------------------
    # Official pretrained weights
    # --------------------------------------------------------

    pretrained = pd.read_csv(
        inputs["pretrained_model_manifest"]
    )

    model_weights = {}

    for backbone in [

        "mobilenet_v3_small",
        "efficientnet_b0"

    ]:

        row = pretrained.loc[
            pretrained.backbone == backbone
        ]

        assert len(row) == 1

        row = row.iloc[0]

        path = Path(row.weight_path)

        assert sha(path) == row.weight_sha256

        model_weights[backbone] = (
            path, str(row.weight_sha256)
        )

    weights = torch.tensor(

        protocol["class_weights"],

        dtype=torch.float32,

        device=device

    )

    print("Official pretrained weights: 2/2 PASS")

    # --------------------------------------------------------
    # Regime-specific training dataset
    # --------------------------------------------------------

    def make_dataset(config):

        regime = config["regime"]
        seed = int(config["seed"])

        if regime == "T4":

            assert config["backbone"] == (
                "efficientnet_b0"
            )

            dataset = t4.T4PairedDataset(

                train,

                data_root,

                size=384,

                seed=seed,

                verify_files=True

            )

        else:

            assert regime in {"T2", "T3"}

            dataset = paired.FallbackPairedDataset(

                train,

                train_bg,

                data_root,

                mask_root,

                policy_root,

                background_root,

                regime=regime,

                size=384,

                seed=seed,

                verify_files=True

            )

        assert len(dataset) == 1823

        return dataset

    def build(config):

        seed = int(config["seed"])

        trainer.set_seed(seed)

        path, expected_sha = model_weights[
            config["backbone"]
        ]

        model = trainer.make_model(

            config["backbone"],

            seed,

            path,

            expected_sha

        ).to(device)

        optimizer = trainer.make_optimizer(

            model,

            backbone_lr=config["backbone_lr"],

            head_lr=config["head_lr"],

            weight_decay=config["weight_decay"]

        )

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(

                optimizer,

                T_max=config["epochs"],

                eta_min=0.0

            )
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=1024
        )

        return model, optimizer, scheduler, scaler

    # --------------------------------------------------------
    # Verified checkpoint inspection
    # --------------------------------------------------------

    runs_root = root / "definitive_runs"

    assert not (
        runs_root / ".active_writer"
    ).exists(), (
        "An active or stale writer lock exists."
    )

    def inspect_run(config):

        folder = runs_root / config["run_id"]

        if not (folder / "latest.json").exists():

            assert not list(folder.glob("*.pth"))

            assert not (
                folder / "history.csv"
            ).exists()

            return None, False, []

        plan, checkpoint = runner.checkpoint_state(

            folder,

            retention,

            config

        )

        history = checkpoint["history"]

        state = trainer.initial_selection()

        stopped = False

        for i, record in enumerate(history):

            assert not stopped

            assert int(record["epoch"]) == i + 1

            state, actions = runner.update_adapter(

                trainer,

                state,

                i,

                record["clean_nll"],

                record["challenge_nll"],

                api["input_mode"]

            )

            stopped = bool(actions[api["stop_key"]])

        finished = (

            stopped

            or plan["completed_epochs"] == (
                config["epochs"]
            )

        )

        return plan, finished, history

    # --------------------------------------------------------
    # Runtime evidence and automatic queue lock
    # --------------------------------------------------------

    output = root / "stage04_colab_execution_v1"

    output.mkdir(exist_ok=True)

    lock = output / ".queue_active"

    with open(lock, "x") as f:

        json.dump({

            "pid": os.getpid(),

            "started_utc": datetime.now(
                timezone.utc
            ).isoformat()

        }, f)

    finished_runs = []

    try:

        runtime_path = output / "runtime.json"

        if runtime_path.exists():

            assert read_json(runtime_path) == runtime

        else:

            atomic_json(runtime_path, runtime)

        # Each assigned run is automatically started,
        # resumed or skipped if already finished.

        for item in assignments:

            run_id = item["run_id"]

            cfg_path = proto / item["config_path"]

            assert sha(cfg_path) == (
                item["config_sha256"]
            )

            config = read_json(cfg_path)

            runner.verify_stage04_config(config)

            assert config["run_id"] == run_id

            print("\n" + "=" * 65)

            print("COLAB STAGE 04 QUEUE:", run_id)

            print("=" * 65)

            plan, finished, history = inspect_run(config)

            if not finished:

                dataset = make_dataset(config)

                while not finished:

                    completed = (

                        plan["completed_epochs"]

                        if plan is not None else 0

                    )

                    block = min(

                        queue["automatic_epoch_block_size"],

                        config["epochs"] - completed

                    )

                    assert block > 0

                    # Conservative local storage estimate.
                    # No automatic checkpoint deletion.

                    params = {

                        "mobilenet_v3_small": 1520931,

                        "efficientnet_b0": 4011391

                    }[config["backbone"]]

                    required_bytes = (

                        5 * 1024**3

                        + block * (
                            params * 4 * 6
                            + 64 * 1024**2
                        )

                    )

                    assert shutil.disk_usage(root).free > (
                        required_bytes
                    ), (
                        "Storage guard stopped training. "
                        "Existing checkpoints preserved."
                    )

                    result = runner.run_definitive(

                        root=root,

                        config=config,

                        config_sha=item["config_sha256"],

                        registry=registry,

                        trainer=trainer,

                        retention=retention,

                        objective=paired.paired_objective,

                        dataset=dataset,

                        clean_dataset=clean,

                        challenge_dataset=challenge,

                        selection=selection,

                        schedule=schedule,

                        build_model=build,

                        weights=weights,

                        selection_api=api,

                        stage03_gate_path=stage03_gate_path,

                        stage03_gate_sha=stage03_gate_sha,

                        max_new_epochs=block

                    )

                    plan, finished, history = (
                        inspect_run(config)
                    )

                    assert plan["completed_epochs"] > (
                        completed
                    )

                    assert plan["completed_epochs"] == (
                        result["completed_epochs"]
                    )

                    assert finished == (
                        result["training_finished"]
                    )

                    atomic_json(

                        output / f"{run_id}_progress.json",

                        {

                            "run_id": run_id,

                            "completed_epochs": (
                                plan["completed_epochs"]
                            ),

                            "training_finished": finished,

                            "protected_checkpoints": (
                                plan["protected"]
                            ),

                            "test_data_accessed": False

                        }

                    )

                del dataset

            else:

                print(
                    "Training already finished: VERIFIED"
                )

            assert finished

            # Verify all saved selection predictions.

            folder = runs_root / run_id

            for epoch in range(
                plan["completed_epochs"]
            ):

                pred_dir = folder / (
                    "selection_predictions"
                )

                clean_pred = pd.read_csv(

                    pred_dir / (
                        f"epoch_{epoch:04d}_clean.csv"
                    )

                )

                challenge_pred = pd.read_csv(

                    pred_dir / (
                        f"epoch_{epoch:04d}_challenge.csv"
                    )

                )

                runner.validate_predictions(

                    clean_pred,

                    challenge_pred,

                    selection,

                    schedule

                )

            best_clean = min(

                history,

                key=lambda x: (
                    x["clean_nll"], x["epoch"]
                )

            )

            best_challenge = min(

                history,

                key=lambda x: (
                    x["challenge_nll"], x["epoch"]
                )

            )

            report = {

                "run_id": run_id,

                "regime": config["regime"],

                "backbone": config["backbone"],

                "seed": config["seed"],

                "completed_epochs": (
                    plan["completed_epochs"]
                ),

                "training_finished": True,

                "best_clean_epoch": best_clean["epoch"],

                "best_clean_nll": best_clean["clean_nll"],

                "best_challenge_epoch": (
                    best_challenge["epoch"]
                ),

                "best_challenge_nll": (
                    best_challenge["challenge_nll"]
                ),

                "challenge_macro_f1": (
                    best_challenge["challenge_macro_f1"]
                ),

                "total_training_seconds": sum(
                    x["seconds"] for x in history
                ),

                "protected_checkpoints": (
                    plan["protected"]
                ),

                "selection_predictions_verified": True,

                "formal_artifact_review_pending": True,

                "fusion_predictions_complete": False,

                "test_data_accessed": False

            }

            atomic_json(

                output / f"{run_id}_summary.json",

                report

            )

            finished_runs.append(report)

            atomic_json(

                output / "queue_progress.json",

                {

                    "finished_runs": len(finished_runs),

                    "total_runs": 15,

                    "runs": finished_runs,

                    "test_data_accessed": False

                }

            )

            print(
                "TRAINING FINISHED:",
                run_id
            )

            print(
                "COLAB STAGE 04 PROGRESS:",
                len(finished_runs),
                "/ 15"
            )

            gc.collect()
            torch.cuda.empty_cache()

        assert len(finished_runs) == 15

        runner.atomic_csv(

            output / "stage04_colab_training_summary.csv",

            pd.DataFrame(finished_runs)

        )

        atomic_json(

            output / "training_completion.json",

            {

                "finished_runs": 15,

                "all_training_finished": True,

                "formal_artifact_review_pending": True,

                "fusion_predictions_complete": False,

                "test_data_accessed": False,

                "runs": finished_runs

            }

        )

        print("COLAB STAGE 04 TRAINING: 15/15 FINISHED")

        print("FORMAL ARTIFACT REVIEW: PENDING")

        print("TEST DATA: LOCKED")

    finally:

        lock.unlink(missing_ok=True)
'''

# ------------------------------------------------------------
# 5. Syntax validation - no GPU execution
# ------------------------------------------------------------

ast.parse(source135)

compile(
    source135,
    "run_colab_stage04.py",
    "exec"
)

print("Colab queue executable syntax: PASS")

# ------------------------------------------------------------
# 6. Save permanent preparation package
# ------------------------------------------------------------

OUT135.mkdir(exist_ok=True)

report135 = {

    "protocol_sha256": PROTOCOL_SHA135,

    "runner_sha256": RUNNER_SHA135,

    "allocation_sha256": ALLOCATION_SHA135,

    "colab_stage04_runs": 15,

    "T2_runs": 6,

    "T3_runs": 6,

    "T4_runs": 3,

    "automatic_epoch_blocks": 3,

    "automatic_model_switching": True,

    "checkpoint_resume_implemented": True,

    "storage_guard_implemented": True,

    "live_checkpoint_pruning": False,

    "stage03_release_required": True,

    "syntax_validation_passed": True,

    "actual_gpu_execution_tested": False,

    "actual_queue_execution_tested": False,

    "training_started": False,

    "test_data_accessed": False

}

package135 = {

    "run_colab_stage04.py": source135,

    "colab_queue135.json": json.dumps(
        queue135, indent=2
    ),

    "preparation_report.json": json.dumps(
        report135, indent=2
    )

}

for name, content in package135.items():

    path = OUT135 / name

    if path.exists():

        assert path.read_text() == content

    else:

        with open(path, "x") as f:

            f.write(content)

integrity135 = {

    name: sha135(OUT135 / name)

    for name in package135

}

integrity_path135 = OUT135 / "integrity.json"

integrity_text135 = json.dumps(
    integrity135,
    indent=2
)

if integrity_path135.exists():

    assert (
        integrity_path135.read_text()
        == integrity_text135
    )

else:

    integrity_path135.write_text(
        integrity_text135
    )

# ------------------------------------------------------------
# 7. Permanent verified backup
# ------------------------------------------------------------

stamp135 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

archive135 = ROOT / (
    f"BI-EDE_Stage04_Colab_Queue_{stamp135}.zip"
)

with zipfile.ZipFile(

    archive135,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for name in package135:

        z.write(
            OUT135 / name,
            name
        )

    z.write(
        integrity_path135,
        "integrity.json"
    )

with zipfile.ZipFile(archive135) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == (
        set(integrity135) | {"integrity.json"}
    )

    for name, expected in integrity135.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    assert json.loads(
        z.read("integrity.json")
    ) == integrity135

# ------------------------------------------------------------
# 8. Final status
# ------------------------------------------------------------

print("\nCOLAB STAGE 04 AUTOMATED QUEUE")

print(

    pd.DataFrame(assignments135)[[

        "regime",

        "backbone",

        "seed",

        "run_id"

    ]].to_string(index=False)

)

print("\nExecutable:", OUT135 / "run_colab_stage04.py")

print(
    "Executable SHA256:",
    sha135(OUT135 / "run_colab_stage04.py")
)

print("Permanent archive:", archive135)

print("Archive SHA256:", sha135(archive135))

print("\nSTATUS: CELL 135C COMPLETE")
print("COLAB STAGE 04 QUEUE: 15/15 PREPARED")
print("AUTOMATIC MODEL SWITCHING: IMPLEMENTED")
print("AUTOMATIC EPOCH PROGRESSION: IMPLEMENTED")
print("CHECKPOINT RESUME: IMPLEMENTED")
print("STORAGE GUARD: IMPLEMENTED")
print("EXECUTABLE SYNTAX: PASS")
print("PERMANENT BACKUP: PASS")
print("ACTUAL GPU EXECUTION: PENDING")
print("STAGE 03 RELEASE GATE: REQUIRED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
