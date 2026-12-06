# ============================================================
# BI-EDE | Cell 161C
# V4 exclusive Colab allocation and automatic training queue
# Resume 2 runs + train 6 new runs
# Verified permanent backup after every epoch
# Test data remains locked
# ============================================================

from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone

import os
import gc
import sys
import json
import shutil
import hashlib
import zipfile
import tempfile

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "stage04_colab_training_v4"
OUT.mkdir(parents=True, exist_ok=True)

PREP = OUT / "frozen_environment_preparation.py"

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def utc_now():

    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, obj):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(tmp, path)

    assert json.loads(path.read_text()) == obj

# ------------------------------------------------------------
# 1. Recover verified preparation code from Cell 160C
# Exclude every disposable training smoke test.
# ------------------------------------------------------------

if not PREP.exists():

    candidates = [

        cell for cell in In[:-1]

        if "# BI-EDE | Cell 160C\n" in cell

        and "# 5. Select one reproducible development smoke batch"
        in cell

        and "def make_dataset(" in cell
    ]

    assert candidates, (
        "Original Cell 160C missing from history"
    )

    source = candidates[-1]

    marker = (
        "# 5. Select one reproducible development smoke batch"
    )

    assert source.count(marker) == 1

    preparation = source.split(marker)[0]

    compile(
        preparation,
        str(PREP),
        "exec"
    )

    PREP.write_text(preparation)

    atomic_json(
        OUT / "preparation_integrity.json",
        {"sha256": sha(PREP)}
    )

assert sha(PREP) == json.loads(
    (OUT / "preparation_integrity.json").read_text()
)["sha256"]

print("Original preparation code: VERIFIED")

# Recreate the environment and verify frozen inputs.
# This section does not perform optimizer updates.

exec(
    compile(
        PREP.read_text(),
        str(PREP),
        "exec"
    ),
    globals()
)

# ------------------------------------------------------------
# 2. Verify the approved compatibility report
# ------------------------------------------------------------

COMPAT = ROOT / (
    "stage04_colab_compatibility_v1/"
    "training_compatibility_20261201T161834_428515Z.json"
)

COMPAT_SHA = (
    "130cb646ee1d552c73f220c2da936525"
    "0718b99122180f3307fae233b2f844a9"
)

assert sha(COMPAT) == COMPAT_SHA

compatibility = json.loads(
    COMPAT.read_text()
)

assert compatibility["smoke_cases_passed"] == 4
assert compatibility["frozen_inputs_verified"] == 12
assert compatibility["exact_selection_caches_verified"] == 2

assert compatibility["local_t2_t3_pair_identity"]
assert compatibility["definitive_optimizer_updates"] == 0
assert compatibility["test_data_accessed"] is False

assert compatibility[
    "kaggle_session_stopped_user_reported"
]

assert compatibility[
    "supervisor_migration_approval_user_reported"
]

runtime = {

    "platform": "Colab",

    "python": sys.version.split()[0],

    "gpu": torch.cuda.get_device_name(0),

    "torch": torch.__version__,

    "torchvision": torchvision.__version__,

    "numpy": np.__version__,

    "pillow": PIL.__version__,

    "cuda": torch.version.cuda
}

for key in [
    "gpu",
    "torch",
    "torchvision",
    "numpy",
    "pillow"
]:

    assert runtime[key] == compatibility[key], (
        f"Runtime changed: {key}. "
        "Repeat compatibility verification."
    )

print("Colab training compatibility: PASS")

# ------------------------------------------------------------
# 3. Verify original runner and Stage 03 release gate
# ------------------------------------------------------------

RUNNER_PATH = ROOT / (
    "definitive_runner_stage04_v1/"
    "definitive_runner_stage04.py"
)

RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

assert sha(RUNNER_PATH) == RUNNER_SHA

runner = load_module(
    "migration_runner161",
    RUNNER_PATH
)

GATE_PATH = ROOT / (
    "stage04_fusion_completion_v3/"
    "stage03_release_gate.json"
)

GATE_SHA = recovery["stage03_gate_sha256"]

assert sha(GATE_PATH) == GATE_SHA

gate = json.loads(GATE_PATH.read_text())

assert gate["stage03_full_gate_passed"] is True

assert gate["protocol_sha256"] == PSHA

assert gate["test_data_accessed"] is False

# Verify retention and selection API against
# previously verified original backup archives.

def verify_backup_member(
    archive,
    archive_sha,
    local_file
):

    assert sha(archive) == archive_sha

    with zipfile.ZipFile(archive) as z:

        matches = [

            name for name in z.namelist()

            if not name.endswith("/")

            and Path(name).name == local_file.name
        ]

        assert matches

        expected = sha(local_file)

        member_hashes = [

            hashlib.sha256(
                z.read(name)
            ).hexdigest()

            for name in matches
        ]

        assert expected in member_hashes

RETENTION_PATH = ROOT / (
    "checkpoint_retention_v1/"
    "checkpoint_retention.py"
)

verify_backup_member(

    ROOT / (
        "BI-EDE_Cell102_Retention_"
        "20261130T201306_072936Z.zip"
    ),

    (
        "775930d172db2156599449d2c35c744643"
        "cb198b29c5b02a1d7e5407326aa77b"
    ),

    RETENTION_PATH
)

retention = load_module(
    "migration_retention161",
    RETENTION_PATH
)

API_PATH = ROOT / (
    "definitive_runner_v1/selection_api.json"
)

verify_backup_member(

    ROOT / (
        "BI-EDE_Cell104_Runner_"
        "20261130T202124_679129Z.zip"
    ),

    (
        "07fd4162cad18d1f9918f181d0b62b5fa"
        "988050e5500bf34cf549aedaf7834af"
    ),

    API_PATH
)

api = json.loads(API_PATH.read_text())

print("Original Stage 04 runner: PASS")
print("Original retention utility: PASS")
print("Original selection API: PASS")
print("Stage 03 release gate: PASS")

# ------------------------------------------------------------
# 4. Freeze V4 migration allocation
# ------------------------------------------------------------

MASTER_ARCHIVE = ROOT / (
    "BI-EDE_Kaggle_Master_Stage04_V3.zip"
)

MASTER_SHA = (
    "b7adaaff8966ba05b306ccff1bcee0d73"
    "a001901e591031ab0eec999b7c0d66c"
)

V3_SHA = (
    "767e190c1f848d5f9555c4e06b0d005d"
    "dc9cb7089af8ee41bf9c2e51ef94dd9e"
)

assert sha(MASTER_ARCHIVE) == MASTER_SHA

with zipfile.ZipFile(MASTER_ARCHIVE) as z:

    matches = [

        name for name in z.namelist()

        if Path(name).name ==
        "exclusive_platform_allocation.json"
    ]

    assert len(matches) == 1

    v3_raw = z.read(matches[0])

    assert hashlib.sha256(
        v3_raw
    ).hexdigest() == V3_SHA

    allocation_v3 = json.loads(v3_raw)

QUEUE = [

    "T3__efficientnet_b0__seed123",
    "T3__efficientnet_b0__seed2026",

    "T3__convnext_tiny__seed42",
    "T3__convnext_tiny__seed123",
    "T3__convnext_tiny__seed2026",

    "T4__efficientnet_b0__seed42",
    "T4__efficientnet_b0__seed123",
    "T4__efficientnet_b0__seed2026"
]

records = {

    r["run_id"]: r

    for r in recovery["results"]
}

completed_ids = sorted(

    gate["completed_t1_run_ids"]

    + [

        r["run_id"]

        for r in recovery["results"]

        if r["status"] == "TRAINING_COMPLETE"
    ]
)

assert len(completed_ids) == 22

assert set(QUEUE).isdisjoint(completed_ids)

assert set(QUEUE) | set(completed_ids) == (
    set(registry.run_id)
)

assert set(QUEUE).issubset(
    allocation_v3["kaggle_run_ids"]
)

allocation = {

    "version": "V4",

    "protocol_sha256": PSHA,

    "supersedes_allocation_sha256": V3_SHA,

    "recovery_report_sha256": RECOVERY_SHA,

    "restore_report_sha256": RESTORE_SHA,

    "compatibility_report_sha256": COMPAT_SHA,

    "completed_run_ids": completed_ids,

    "colab_remaining_run_ids": QUEUE,

    "kaggle_remaining_run_ids": [],

    "supervisor_approval_user_reported": True,

    "old_kaggle_session_stopped_user_reported": True,

    "training_configuration_changed": False,

    "backup_interval_epochs": 1,

    "runtime": runtime,

    "limitations": [

        "Platform migration is a potential confound.",

        "Exact checkpoint states restored.",

        "Cross-platform next-epoch bitwise equivalence "
        "has not been established.",

        "Local paired-view smoke tests passed.",

        "Exact selection evaluation caches retained."
    ],

    "test_data_accessed": False
}

ALLOCATION_PATH = OUT / "exclusive_allocation_v4.json"

if ALLOCATION_PATH.exists():

    assert json.loads(
        ALLOCATION_PATH.read_text()
    ) == allocation

else:

    atomic_json(
        ALLOCATION_PATH,
        allocation
    )

ALLOCATION_SHA = sha(ALLOCATION_PATH)

print("V4 exclusive allocation: FROZEN")

print("Allocation SHA256:", ALLOCATION_SHA)

print("Completed runs preserved:", len(completed_ids))
print("Remaining Colab runs:", len(QUEUE))

# ------------------------------------------------------------
# 5. Rebuild frozen dataset interfaces
# ------------------------------------------------------------

schedule = pd.read_csv(
    inputs["revised_challenge_schedule"]
)

schedule = schedule[
    schedule.file_id.isin(selection.file_id)
].copy()

assert len(schedule) == 1179

clean = cachelib.FixedEvaluationCache(
    CACHE_ROOT / "selection_clean"
)

challenge = cachelib.FixedEvaluationCache(
    CACHE_ROOT / "selection_challenge"
)

assert len(clean) == 445
assert len(challenge) == 1179

def build_dataset(config):

    seed = int(config["seed"])

    if config["regime"] == "T4":

        return t4.T4PairedDataset(

            train,

            DATA,

            size=384,

            seed=seed,

            verify_files=True
        )

    return paired.FallbackPairedDataset(

        train,

        train_bg,

        DATA,

        MASK_RUN,

        POLICY,

        BG,

        regime=config["regime"],

        size=384,

        seed=seed,

        verify_files=True
    )

def build_model(config):

    seed = int(config["seed"])

    wm = weights_df.loc[
        weights_df.backbone == config["backbone"]
    ]

    assert len(wm) == 1

    wm = wm.iloc[0]

    weight_path = (

        ROOT /

        "pretrained_weights/checkpoints" /

        Path(wm["weight_path"]).name
    )

    assert sha(weight_path) == wm["weight_sha256"]

    trainer.set_seed(seed)

    model = trainer.make_model(

        config["backbone"],

        seed,

        weight_path,

        wm["weight_sha256"]

    ).to(DEVICE)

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

        init_scale=1024.0
    )

    return model, optimizer, scheduler, scaler

# ------------------------------------------------------------
# 6. Checkpoint inspection and stopping verification
# ------------------------------------------------------------

def inspect_run(run_dir, config):

    if not (run_dir / "latest.json").exists():

        assert not list(run_dir.glob("*.pth"))

        return None, False, []

    plan, checkpoint = runner.checkpoint_state(

        run_dir,

        retention,

        config
    )

    history = checkpoint["history"]

    assert len(history) == plan["completed_epochs"]

    state = trainer.initial_selection()

    stopped = False

    for i, record in enumerate(history):

        assert not stopped

        assert record["epoch"] == i + 1

        state, actions = runner.update_adapter(

            trainer,

            state,

            i,

            record["clean_nll"],

            record["challenge_nll"],

            api["input_mode"]
        )

        stopped = bool(
            actions[api["stop_key"]]
        )

    finished = (

        stopped

        or plan["completed_epochs"] == config["epochs"]
    )

    del checkpoint

    return plan, finished, history

# ------------------------------------------------------------
# 7. Verified archive restoration
# ------------------------------------------------------------

def restore_archive(

    archive,

    expected_sha,

    run_dir,

    config,

    config_sha
):

    assert sha(archive) == expected_sha

    with zipfile.ZipFile(archive) as z:

        assert len(z.namelist()) == len(
            set(z.namelist())
        )

        m = json.loads(
            z.read("backup_manifest.json")
        )

        assert m["run_id"] == config["run_id"]

        assert m["protocol_sha256"] == PSHA

        assert m["config_sha256"] == config_sha

        assert m["stage03_gate_sha256"] == GATE_SHA

        assert m["stage04_runner_sha256"] == RUNNER_SHA

        assert m["test_data_accessed"] is False

        for name, expected in (

            m["artifact_hashes"].items()
        ):

            rel = Path(name)

            assert not rel.is_absolute()

            assert ".." not in rel.parts

            destination = run_dir / rel

            destination.parent.mkdir(

                parents=True,

                exist_ok=True
            )

            with z.open(f"run/{name}") as source:

                with open(destination, "wb") as target:

                    shutil.copyfileobj(

                        source,

                        target,

                        length=1024 * 1024
                    )

            assert sha(destination) == expected

        assert json.loads(
            (run_dir / "run_config.json").read_text()
        ) == config

    plan, finished, history = inspect_run(

        run_dir,

        config
    )

    assert plan["completed_epochs"] == (
        m["completed_epochs"]
    )

    assert plan["protected"] == (
        m["protected_checkpoints"]
    )

    assert finished == m["training_finished"]

    print(

        "Archive restoration: PASS | Epochs:",

        plan["completed_epochs"]
    )

    return plan, finished, history

# ------------------------------------------------------------
# 8. Permanent backup after every completed epoch
# ------------------------------------------------------------

def backup_epoch(

    run_dir,

    run_out,

    config,

    config_sha,

    plan,

    finished
):

    epoch = plan["completed_epochs"]

    pointer = run_out / "latest_verified.json"

    previous = None

    if pointer.exists():

        previous = json.loads(pointer.read_text())

        assert previous["run_id"] == config["run_id"]

        assert previous["completed_epochs"] < epoch

        assert previous["allocation_sha256"] == (
            ALLOCATION_SHA
        )

        old_archive = Path(previous["archive"])

        assert sha(old_archive) == (
            previous["archive_sha256"]
        )

    files = {}

    for p in sorted(run_dir.rglob("*")):

        if not p.is_file():

            continue

        name = str(p.relative_to(run_dir))

        # Keep only the latest resume checkpoint
        # and both independently selected best checkpoints.

        if (

            p.suffix == ".pth"

            and name not in plan["protected"]
        ):

            continue

        files[name] = p

    hashes = {

        name: sha(p)

        for name, p in files.items()
    }

    for name, expected in plan["protected"].items():

        assert hashes[name] == expected

    manifest = {

        "run_id": config["run_id"],

        "regime": config["regime"],

        "completed_epochs": epoch,

        "training_finished": finished,

        "protocol_sha256": PSHA,

        "config_sha256": config_sha,

        "stage04_runner_sha256": RUNNER_SHA,

        "stage03_gate_sha256": GATE_SHA,

        "allocation_sha256": ALLOCATION_SHA,

        "protected_checkpoints": plan["protected"],

        "artifact_hashes": hashes,

        "runtime": runtime,

        "migration_source": records[
            config["run_id"]
        ].get("archive_sha256"),

        "test_data_accessed": False
    }

    with tempfile.TemporaryDirectory(
        dir="/content"
    ) as temp:

        local_archive = Path(temp) / "checkpoint.zip"

        with zipfile.ZipFile(

            local_archive,

            "x",

            zipfile.ZIP_STORED

        ) as z:

            for name, path in files.items():

                z.write(path, f"run/{name}")

            z.writestr(

                "backup_manifest.json",

                json.dumps(manifest, indent=2)
            )

            z.write(

                ALLOCATION_PATH,

                "recovery/exclusive_allocation_v4.json"
            )

            z.write(

                RUNNER_PATH,

                "recovery/definitive_runner_stage04.py"
            )

            z.write(

                GATE_PATH,

                "recovery/stage03_release_gate.json"
            )

        with zipfile.ZipFile(local_archive) as z:

            assert z.testzip() is None

            for name, expected in hashes.items():

                h = hashlib.sha256()

                with z.open(f"run/{name}") as f:

                    for chunk in iter(

                        lambda: f.read(1024 * 1024),

                        b""
                    ):

                        h.update(chunk)

                assert h.hexdigest() == expected

        archive_sha = sha(local_archive)

        destination = run_out / (

            f"epoch_{epoch:04d}_"

            f"{archive_sha}.zip"
        )

        if destination.exists():

            assert sha(destination) == archive_sha

        else:

            partial = destination.with_suffix(
                ".partial"
            )

            shutil.copyfile(
                local_archive,
                partial
            )

            assert sha(partial) == archive_sha

            os.replace(partial, destination)

        assert sha(destination) == archive_sha

    receipt = {

        "run_id": config["run_id"],

        "completed_epochs": epoch,

        "training_finished": finished,

        "archive": str(destination),

        "archive_sha256": archive_sha,

        "allocation_sha256": ALLOCATION_SHA,

        "protocol_sha256": PSHA,

        "protected_checkpoints": plan["protected"],

        "backup_verified": True,

        "runtime": runtime,

        "test_data_accessed": False
    }

    receipt_path = run_out / (
        f"receipt_epoch_{epoch:04d}.json"
    )

    atomic_json(receipt_path, receipt)

    # Commit the new recovery point only after
    # permanent archive verification succeeds.

    atomic_json(pointer, receipt)

    assert sha(destination) == archive_sha

    # Safe retention of V4 backups only:
    # remove previous V4 archive after new commit.
    # Never remove original Kaggle recovery archives.

    if previous is not None:

        old = Path(previous["archive"])

        assert old.parent == run_out

        assert old != destination

        if old.exists():

            assert sha(old) == (
                previous["archive_sha256"]
            )

            old.unlink()

    # Remove obsolete scratch checkpoints only
    # after successful Drive backup.

    for item in plan["removable"]:

        p = run_dir / item["filename"]

        assert item["filename"] not in plan["protected"]

        if p.exists():

            assert sha(p) == item["sha256"]

            p.unlink()

    print("\nPERMANENT DRIVE CHECKPOINT: VERIFIED")

    print("Completed epoch:", epoch)

    print("Archive SHA256:", archive_sha)

    print("Training finished:", finished)

    return receipt

# ------------------------------------------------------------
# 9. Exclusive writer lock
# ------------------------------------------------------------

LOCK = OUT / ".active_writer"

if LOCK.exists():

    raise RuntimeError(

        "Existing V4 writer lock. "
        "Confirm previous runtime is stopped "
        "before attempting recovery."
    )

with open(LOCK, "x") as f:

    json.dump({

        "pid": os.getpid(),

        "started_utc": utc_now(),

        "allocation_sha256": ALLOCATION_SHA

    }, f)

# ------------------------------------------------------------
# 10. Execute all remaining training sequentially
# ------------------------------------------------------------

SUMMARIES = OUT / "summaries"

SUMMARIES.mkdir(exist_ok=True)

finished_ids = []

try:

    for run_id in QUEUE:

        print("\n" + "=" * 70)

        print("PROCESSING:", run_id)

        print("=" * 70)

        row = registry.loc[
            registry.run_id == run_id
        ]

        assert len(row) == 1

        row = row.iloc[0]

        cfg_path = (

            PROTO /

            "run_configs" /

            f"{run_id}.json"
        )

        assert sha(cfg_path) == row.config_sha256

        config = json.loads(cfg_path.read_text())

        runner.verify_stage04_config(config)

        runner.verify_stage03_release(

            GATE_PATH,

            GATE_SHA,

            config,

            registry
        )

        assert run_id in allocation[
            "colab_remaining_run_ids"
        ]

        assert run_id not in allocation[
            "completed_run_ids"
        ]

        run_out = OUT / "runs" / run_id

        run_out.mkdir(
            parents=True,
            exist_ok=True
        )

        pointer = run_out / "latest_verified.json"

        with tempfile.TemporaryDirectory(
            dir="/content",
            prefix="bi_ede_v4_"
        ) as tmp:

            work = Path(tmp)

            run_dir = (

                work /

                "definitive_runs" /

                run_id
            )

            run_dir.mkdir(

                parents=True,

                exist_ok=True
            )

            plan = None
            finished = False
            history = []

            # Priority 1: latest verified V4 backup.

            if pointer.exists():

                receipt = json.loads(
                    pointer.read_text()
                )

                assert receipt["run_id"] == run_id

                assert receipt["backup_verified"]

                assert receipt["allocation_sha256"] == (
                    ALLOCATION_SHA
                )

                plan, finished, history = restore_archive(

                    Path(receipt["archive"]),

                    receipt["archive_sha256"],

                    run_dir,

                    config,

                    row.config_sha256
                )

                assert plan["completed_epochs"] == (
                    receipt["completed_epochs"]
                )

                assert finished == (
                    receipt["training_finished"]
                )

            # Priority 2: original Kaggle migration archive.

            elif records[run_id]["status"] == (
                "RECOVERABLE_CHECKPOINT"
            ):

                original = records[run_id]

                plan, finished, history = restore_archive(

                    Path(original["permanent_backup"]),

                    original["archive_sha256"],

                    run_dir,

                    config,

                    row.config_sha256
                )

                assert not finished

                assert plan["completed_epochs"] == (
                    original["completed_epochs"]
                )

            # Priority 3: genuinely new run.

            else:

                assert records[run_id]["status"] == (
                    "NO_REMOTE_CHECKPOINT"
                )

                print("Fresh definitive run")

            dataset = None

            if not finished:

                dataset = build_dataset(config)

                assert len(dataset) == 1823

            while not finished:

                assert shutil.disk_usage(
                    "/content"
                ).free > 6 * 1024**3

                prior_epochs = (

                    0 if plan is None

                    else plan["completed_epochs"]
                )

                print(

                    "\nNEXT DEFINITIVE EPOCH:",

                    prior_epochs + 1
                )

                result = runner.run_definitive(

                    root=work,

                    config=config,

                    config_sha=row.config_sha256,

                    registry=registry,

                    trainer=trainer,

                    retention=retention,

                    objective=paired.paired_objective,

                    dataset=dataset,

                    clean_dataset=clean,

                    challenge_dataset=challenge,

                    selection=selection,

                    schedule=schedule,

                    build_model=build_model,

                    weights=weights,

                    selection_api=api,

                    stage03_gate_path=GATE_PATH,

                    stage03_gate_sha=GATE_SHA,

                    max_new_epochs=1
                )

                plan, finished, history = inspect_run(

                    run_dir,

                    config
                )

                assert plan["completed_epochs"] == (
                    prior_epochs + 1
                )

                assert result["completed_epochs"] == (
                    plan["completed_epochs"]
                )

                receipt = backup_epoch(

                    run_dir,

                    run_out,

                    config,

                    row.config_sha256,

                    plan,

                    finished
                )

                atomic_json(

                    OUT / "queue_progress.json",

                    {

                        "active_run_id": run_id,

                        "active_run_completed_epochs":
                            plan["completed_epochs"],

                        "active_run_finished": finished,

                        "completed_before_migration": 22,

                        "completed_queue_runs":
                            finished_ids.copy(),

                        "allocation_sha256": ALLOCATION_SHA,

                        "updated_utc": utc_now(),

                        "test_data_accessed": False
                    }
                )

                gc.collect()

                torch.cuda.empty_cache()

            assert finished

            assert pointer.exists()

            receipt = json.loads(
                pointer.read_text()
            )

            assert receipt["training_finished"] is True

            assert sha(receipt["archive"]) == (
                receipt["archive_sha256"]
            )

            best_challenge = min(

                history,

                key=lambda r: (

                    r["challenge_nll"],

                    r["epoch"]
                )
            )

            best_clean = min(

                history,

                key=lambda r: (

                    r["clean_nll"],

                    r["epoch"]
                )
            )

            summary = {

                "run_id": run_id,

                "regime": config["regime"],

                "backbone": config["backbone"],

                "seed": config["seed"],

                "completed_epochs":
                    plan["completed_epochs"],

                "training_finished": True,

                "best_challenge_epoch":
                    best_challenge["epoch"],

                "best_challenge_nll":
                    best_challenge["challenge_nll"],

                "challenge_macro_f1":
                    best_challenge["challenge_macro_f1"],

                "challenge_accuracy":
                    best_challenge["challenge_accuracy"],

                "best_clean_epoch":
                    best_clean["epoch"],

                "best_clean_nll":
                    best_clean["clean_nll"],

                "total_training_seconds": sum(

                    float(r["seconds"])

                    for r in history
                ),

                "original_kaggle_epochs":
                    records[run_id]["completed_epochs"],

                "final_archive": receipt["archive"],

                "final_archive_sha256":
                    receipt["archive_sha256"],

                "permanent_checkpoint_verified": True,

                "formal_completion_pending": True,

                "test_data_accessed": False
            }

            atomic_json(

                SUMMARIES / f"{run_id}.json",

                summary
            )

            finished_ids.append(run_id)

            print(json.dumps(summary, indent=2))

            print("\nTRAINING COMPLETE:", run_id)

            print(

                "OVERALL PROGRESS:",

                22 + len(finished_ids),

                "/ 30"
            )

            if dataset is not None:

                del dataset

            gc.collect()
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 11. Final automatic queue report
    # --------------------------------------------------------

    assert len(finished_ids) == 8

    all_summaries = [

        json.loads(

            (SUMMARIES / f"{run_id}.json").read_text()

        )

        for run_id in QUEUE
    ]

    for s in all_summaries:

        assert s["training_finished"]

        assert s["permanent_checkpoint_verified"]

        assert sha(s["final_archive"]) == (
            s["final_archive_sha256"]
        )

    pd.DataFrame(
        all_summaries
    ).to_csv(

        OUT / "v4_training_summary.csv",

        index=False
    )

    final_report = {

        "protocol_sha256": PSHA,

        "allocation_sha256": ALLOCATION_SHA,

        "previous_completed_runs": 22,

        "newly_completed_runs": 8,

        "overall_completed_runs": 30,

        "all_training_finished": True,

        "all_final_checkpoints_verified": True,

        "results": all_summaries,

        "formal_stage04_completion_pending": True,

        "fusion_completion_pending": True,

        "test_data_accessed": False,

        "completed_utc": utc_now()
    }

    atomic_json(

        OUT / "v4_final_training_report.json",

        final_report
    )

    print("\n" + "=" * 70)

    print("STATUS: CELL 161C COMPLETE")

    print("DEFINITIVE TRAINING: 30/30")

    print("REMAINING TRAINING: 0")

    print("PERMANENT CHECKPOINTS: VERIFIED")

    print("FORMAL STAGE 04 REVIEW: PENDING")

    print("FINAL TEST DATA: LOCKED")

    print("OUTPUT:", OUT)

    print("=" * 70)

finally:

    if LOCK.exists():

        LOCK.unlink()
