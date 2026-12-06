# ============================================================
# BI-EDE | Cell 116K
# Automated Dual-GPU ConvNeXt Baseline Queue
# Resume-safe | Remote backup | Frozen protocol
# ============================================================

import os
import sys
import json
import time
import hashlib
import subprocess
import shutil
import zipfile
import torch

from pathlib import Path

BASE116 = Path(
    "/kaggle/working/BI-EDE_Definitive_Kaggle"
)

assert BASE116.is_dir()
assert torch.cuda.device_count() == 2
assert os.environ.get("KAGGLE_API_TOKEN")

# Remote backup every maximum 3 epochs.
# Local checkpoint remains saved after every epoch.

CHUNK116 = 3

# Explicit operational retention setting:
# Only obsolete LOCAL definitive checkpoints may
# be removed after verified remote backup.
# Best checkpoints and latest resume are protected.

ENABLE_VERIFIED_LOCAL_RETENTION116 = True

# ------------------------------------------------------------
# 1. Verify Cell 115K evidence
# ------------------------------------------------------------

summary_path116 = BASE116 / "cell115k_summary.json"

assert sha109(summary_path116) == (
    "aeea307776d9322aded117a827a09ee4b"
    "480a936a8a54aca620916de4281c16b"
)

summary116 = json.loads(
    summary_path116.read_text()
)

assert summary116["remote_checkpoints_verified"] == 2
assert summary116["definitive_epochs_completed"] == 2

original_worker116 = (
    BASE116 / "worker.py"
).read_text()

original_assign116 = json.loads(
    (BASE116 / "worker_assignments.json").read_text()
)

expected_archives116 = {
    42: (
        "b5b4dda1ab9eb97f62fe8d4344ac501478"
        "d65c32a5ddcf76d7b528ae73f0c96a"
    ),
    123: (
        "1fb440263b07b446d52dd83ce2941efcf"
        "393b4366979a621833458aee21a0f9d"
    )
}

for item in original_assign116:

    gpu = item["gpu"]
    seed = item["seed"]

    archive = (
        BASE116 / f"gpu_{gpu}"
        / "remote_upload/checkpoint_bundle.bin"
    )

    assert sha109(archive) == expected_archives116[seed]

    with zipfile.ZipFile(archive) as z:

        assert z.read(
            "recovery/worker.py"
        ) == original_worker116.encode()

print("Original worker and remote backup evidence: PASS")

allocation_path116 = (
    BASE116 / "exclusive_platform_allocation.json"
)

assert sha109(allocation_path116) == (
    "0568f6dfc758f20766939978619af8922"
    "235c9db59660c78bcd706f9709e76e5"
)

allocation116 = json.loads(
    allocation_path116.read_text()
)

# ------------------------------------------------------------
# 2. Freeze Kaggle baseline queue
# ------------------------------------------------------------

queue116 = [
    {
        **item,
        "worker_dir": f"gpu_{item['gpu']}"
    }
    for item in original_assign116
]

stamp116 = (
    original_assign116[0]["remote"]
    .split("-s42-")[-1]
)

queue116.append({
    "seed": 2026,
    "run_id": "T1__convnext_tiny__seed2026",
    "worker_dir": "seed_2026",
    "remote": (
        "mdmahamudulhanhv/"
        f"bi-ede-cnext-t1-s2026-{stamp116}"
    )
})

assert len(queue116) == 3

assert {
    x["seed"] for x in queue116
} == {42, 123, 2026}

assert all(
    x["run_id"] in allocation116["kaggle_run_ids"]
    for x in queue116
)

queue_file116 = BASE116 / "queue116.json"

queue_config116 = {
    "assignments": queue116,
    "remote_backup_interval_epochs": CHUNK116,
    "verified_local_retention": (
        ENABLE_VERIFIED_LOCAL_RETENTION116
    ),
    "protocol_sha256": allocation116["protocol_sha256"]
}

if queue_file116.exists():

    assert json.loads(
        queue_file116.read_text()
    ) == queue_config116

else:

    queue_file116.write_text(
        json.dumps(queue_config116, indent=2)
    )

print("Exclusive Kaggle T1 queue: 3/3 PASS")

# ------------------------------------------------------------
# 3. Reuse previously verified worker initialization
# ------------------------------------------------------------

marker116 = "# Actual definitive epoch"

assert original_worker116.count(marker116) == 1

prefix116 = original_worker116.split(
    marker116
)[0]

def replace116(text, old, new):

    assert text.count(old) == 1, old

    return text.replace(old, new, 1)

prefix116 = replace116(
    prefix116,
    "GPU = int(sys.argv[2])",
    """GPU = int(sys.argv[2])
REQUESTED_SEED = int(sys.argv[3])"""
)

prefix116 = replace116(
    prefix116,
    '''ASSIGN = json.loads(
    (BASE / "worker_assignments.json").read_text()
)[GPU]''',
    '''QUEUE = json.loads(
    (BASE / "queue116.json").read_text()
)

ASSIGN = next(
    x for x in QUEUE["assignments"]
    if x["seed"] == REQUESTED_SEED
)'''
)

prefix116 = replace116(
    prefix116,
    'WORKER = BASE / f"gpu_{GPU}"',
    'WORKER = BASE / ASSIGN["worker_dir"]'
)

prefix116 = replace116(
    prefix116,
    "WORKER.mkdir(exist_ok=False)",
    "WORKER.mkdir(exist_ok=True)"
)

prefix116 = replace116(
    prefix116,
    '''write_json(
    WORKER / "runtime.json",
    runtime
)''',
    '''runtime_path = WORKER / "runtime_116.json"

for prior_path in [
    WORKER / "runtime.json",
    runtime_path
]:

    if prior_path.is_file():

        prior = json.loads(prior_path.read_text())

        for key in [
            "platform", "gpu", "python", "torch",
            "torchvision", "numpy", "pillow",
            "cuda", "visible_gpu_count", "run_id"
        ]:

            assert prior[key] == runtime[key], key

write_json(runtime_path, runtime)'''
)

# ------------------------------------------------------------
# 4. Automated training and verified remote retention
# ------------------------------------------------------------

suffix116 = r'''

RUN = WORKER / "definitive_runs" / RUN_ID

RECEIPTS = WORKER / "remote_receipts"
RECEIPTS.mkdir(exist_ok=True)

assert not (
    WORKER / "definitive_runs/.active_writer"
).exists(), "Stale writer lock: review required."

def inspect_run():

    if not (RUN / "latest.json").exists():

        assert not list(RUN.glob("*.pth"))

        return None, False, []

    plan, checkpoint = runner.checkpoint_state(
        RUN, retention, cfg
    )

    history = checkpoint["history"]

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

        stopped = bool(actions[api["stop_key"]])

    finished = (
        stopped
        or plan["completed_epochs"] == cfg["epochs"]
    )

    return plan, finished, history

def get_receipts():

    receipts = []

    for path in sorted(RECEIPTS.glob("epoch_*.json")):

        item = json.loads(path.read_text())

        assert item["run_id"] == RUN_ID
        assert item["remote_dataset"] == HANDLE
        assert item["remote_checkpoint_verified"]

        receipts.append(item)

    # Existing verified Cell 115K remote checkpoint.

    old_report = WORKER / "worker_report.json"

    if old_report.is_file():

        old = json.loads(old_report.read_text())

        assert old["run_id"] == RUN_ID
        assert old["remote_dataset"] == HANDLE
        assert old["remote_checkpoint_verified"]

        receipts.append(old)

    return receipts

def remote_match(expected, attempts):

    for attempt in range(1, attempts + 1):

        with tempfile.TemporaryDirectory(
            dir=WORKER
        ) as tmp:

            try:

                response = subprocess.run(
                    [
                        "kaggle", "datasets", "download",
                        HANDLE,
                        "-p", tmp,
                        "--unzip", "-o", "-q"
                    ],
                    timeout=1800
                )

            except subprocess.TimeoutExpired:

                response = None

            matches = list(
                Path(tmp).rglob(
                    "checkpoint_bundle.bin"
                )
            )

            if (
                response is not None
                and response.returncode == 0
                and len(matches) == 1
                and sha(matches[0]) == expected
            ):

                return True

        print(
            "Remote verification attempt:",
            attempt,
            flush=True
        )

        if attempt < attempts:

            time.sleep(15)

    return False

def verify_and_prune(plan, receipt):

    assert receipt["remote_checkpoint_verified"]

    assert receipt["completed_epochs"] == (
        plan["completed_epochs"]
    )

    assert receipt["protected_checkpoints"] == (
        plan["protected"]
    )

    if not QUEUE["verified_local_retention"]:

        return

    # Recheck current pointer, best refs and file hashes.

    current = retention.retention_plan(
        RUN,
        expected_config=cfg
    )

    assert current["protected"] == plan["protected"]

    assert current["completed_epochs"] == (
        plan["completed_epochs"]
    )

    audit = {
        "run_id": RUN_ID,
        "completed_epochs": current["completed_epochs"],
        "remote_dataset": HANDLE,
        "remote_archive_sha256": (
            receipt["remote_archive_sha256"]
        ),
        "protected": current["protected"],
        "removal_plan": current["removable"]
    }

    audit_path = RECEIPTS / (
        f"retention_{current['completed_epochs']:04d}.json"
    )

    if current["removable"]:

        runner.atomic_json(audit_path, audit)

    removed = 0

    for item in current["removable"]:

        path = RUN / item["filename"]

        assert path.parent == RUN

        assert path.name not in current["protected"]

        assert not path.is_symlink()

        assert sha(path) == item["sha256"]

        path.unlink()

        removed += item["bytes"]

    after = retention.retention_plan(
        RUN,
        expected_config=cfg
    )

    assert after["protected"] == current["protected"]

    assert after["history_sha256"] == (
        current["history_sha256"]
    )

    print(
        "Verified local storage reclaimed MiB:",
        round(removed / 1024**2, 2),
        flush=True
    )

def backup_checkpoint(plan, finished):

    epoch = plan["completed_epochs"]

    receipts = get_receipts()

    remote_epoch = max(
        [r["completed_epochs"] for r in receipts],
        default=0
    )

    assert remote_epoch <= epoch

    if remote_epoch == epoch:

        existing = next(
            r for r in receipts
            if r["completed_epochs"] == epoch
        )

        verify_and_prune(plan, existing)

        return existing

    # Archive only the required three model checkpoints,
    # plus all non-checkpoint artifacts and predictions.

    files = {}

    for path in sorted(RUN.rglob("*")):

        if not path.is_file():

            continue

        relative = str(path.relative_to(RUN))

        if (
            path.suffix == ".pth"
            and relative not in plan["protected"]
        ):

            continue

        files[relative] = path

    artifact_hashes = {
        name: sha(path)
        for name, path in files.items()
    }

    for name, expected in plan["protected"].items():

        assert artifact_hashes[name] == expected

    manifest = {
        "run_id": RUN_ID,
        "completed_epochs": epoch,
        "training_finished": finished,
        "protocol_sha256": S["protocol_sha256"],
        "config_sha256": row.config_sha256,
        "artifact_hashes": artifact_hashes,
        "protected_checkpoints": plan["protected"],
        "obsolete_local_checkpoint_audit": (
            plan["removable"]
        ),
        "runtime": runtime,
        "test_data_accessed": False
    }

    upload = WORKER / f"upload_epoch_{epoch:04d}"
    upload.mkdir(exist_ok=True)

    archive = upload / "checkpoint_bundle.bin"

    metadata = {
        "title": (
            f"BI-EDE ConvNeXt T1 Seed {SEED} Checkpoint"
        ),
        "id": HANDLE,
        "licenses": [{"name": "other"}],
        "description": "Private thesis recovery artifacts."
    }

    write_json(
        upload / "dataset-metadata.json",
        metadata
    )

    was_pending = archive.exists()

    if not was_pending:

        with zipfile.ZipFile(
            archive, "x", zipfile.ZIP_STORED
        ) as z:

            for name, path in files.items():

                z.write(path, f"run/{name}")

            z.writestr(
                "backup_manifest.json",
                json.dumps(manifest, indent=2)
            )

            for name in [
                "worker116.py",
                "worker_settings.json",
                "queue116.json",
                "exclusive_platform_allocation.json"
            ]:

                z.write(
                    BASE / name,
                    f"recovery/{name}"
                )

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        assert json.loads(
            z.read("backup_manifest.json")
        ) == manifest

        for name, expected in artifact_hashes.items():

            h = hashlib.sha256()

            with z.open(f"run/{name}") as f:

                for chunk in iter(
                    lambda: f.read(1024 * 1024), b""
                ):

                    h.update(chunk)

            assert h.hexdigest() == expected

    archive_sha = sha(archive)

    print(
        "\nRemote checkpoint epoch:", epoch,
        flush=True
    )

    print(
        "Backup size MiB:",
        round(archive.stat().st_size / 1024**2, 2),
        flush=True
    )

    already_uploaded = (
        was_pending
        and remote_match(archive_sha, 2)
    )

    if not already_uploaded:

        if remote_epoch == 0:

            args = [
                "kaggle", "datasets", "create",
                "-p", str(upload), "-t"
            ]

        else:

            args = [
                "kaggle", "datasets", "version",
                "-p", str(upload),
                "-m", f"Verified epoch {epoch}",
                "-t"
            ]

        # No public flag or old-version deletion flag.

        response = subprocess.run(
            args,
            timeout=1800
        )

        print(
            "Upload command exit code:",
            response.returncode,
            flush=True
        )

        assert remote_match(archive_sha, 24), (
            "Remote verification failed. "
            "Local checkpoint and archive preserved."
        )

    receipt = {
        "run_id": RUN_ID,
        "completed_epochs": epoch,
        "remote_dataset": HANDLE,
        "remote_archive_sha256": archive_sha,
        "remote_checkpoint_verified": True,
        "protected_checkpoints": plan["protected"],
        "training_finished": finished,
        "runtime": runtime
    }

    runner.atomic_json(
        RECEIPTS / f"epoch_{epoch:04d}.json",
        receipt
    )

    print(
        "REMOTE CHECKPOINT VERIFIED:", epoch,
        flush=True
    )

    verify_and_prune(plan, receipt)

    # Delete only the temporary local upload copy.
    # Remote archive has been downloaded and hash verified.

    archive.unlink()

    return receipt

# ------------------------------------------------------------
# Automated resume loop
# ------------------------------------------------------------

while True:

    plan, finished, history = inspect_run()

    completed = (
        plan["completed_epochs"]
        if plan is not None else 0
    )

    receipts = get_receipts()

    remote_epoch = max(
        [r["completed_epochs"] for r in receipts],
        default=0
    )

    print(
        "\nRUN:", RUN_ID,
        "| Local epochs:", completed,
        "| Remote epochs:", remote_epoch,
        flush=True
    )

    # If a previous backup failed, complete it before
    # performing any additional training.

    if completed > remote_epoch:

        backup_checkpoint(plan, finished)

    if finished:

        break

    assert shutil.disk_usage(
        BASE
    ).free > 6 * 1024**3, (
        "Insufficient shared local storage."
    )

    result = runner.run_definitive(
        root=WORKER,
        config=cfg,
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
        build_model=build,
        weights=weights,
        selection_api=api,
        max_new_epochs=(
            QUEUE["remote_backup_interval_epochs"]
        )
    )

    plan, finished, history = inspect_run()

    assert plan["completed_epochs"] > completed

    assert plan["completed_epochs"] == (
        result["completed_epochs"]
    )

    backup_checkpoint(plan, finished)

# ------------------------------------------------------------
# Finished training summary
# ------------------------------------------------------------

plan, finished, history = inspect_run()

assert finished

best_challenge = min(
    history,
    key=lambda x: (
        x["challenge_nll"], x["epoch"]
    )
)

best_clean = min(
    history,
    key=lambda x: (
        x["clean_nll"], x["epoch"]
    )
)

final_receipts = get_receipts()

latest_receipt = max(
    final_receipts,
    key=lambda x: x["completed_epochs"]
)

assert latest_receipt["completed_epochs"] == (
    plan["completed_epochs"]
)

report = {
    "run_id": RUN_ID,
    "seed": SEED,
    "platform": "Kaggle",
    "gpu": GPU,
    "completed_epochs": plan["completed_epochs"],
    "training_finished": True,
    "best_challenge_epoch": best_challenge["epoch"],
    "best_challenge_nll": best_challenge["challenge_nll"],
    "challenge_macro_f1": best_challenge[
        "challenge_macro_f1"
    ],
    "best_clean_epoch": best_clean["epoch"],
    "best_clean_nll": best_clean["clean_nll"],
    "total_training_seconds": sum(
        x["seconds"] for x in history
    ),
    "remote_dataset": HANDLE,
    "remote_archive_sha256": latest_receipt[
        "remote_archive_sha256"
    ],
    "remote_checkpoint_verified": True,
    "formal_completion_pending": True,
    "test_data_accessed": False
}

runner.atomic_json(
    WORKER / "baseline_summary116.json",
    report
)

print(
    json.dumps(report, indent=2),
    flush=True
)

print("BASELINE TRAINING FINISHED", flush=True)
'''

worker116 = BASE116 / "worker116.py"

source116 = prefix116 + "\n" + suffix116

compile(source116, str(worker116), "exec")

if worker116.exists():

    assert worker116.read_text() == source116

else:

    worker116.write_text(source116)

print("Automated worker syntax: PASS")
print("Local retention:",
      ENABLE_VERIFIED_LOCAL_RETENTION116)

# ------------------------------------------------------------
# 5. Concurrent GPU scheduling
# ------------------------------------------------------------

pending116 = []

for item in queue116:

    report = (
        BASE116 / item["worker_dir"]
        / "baseline_summary116.json"
    )

    if report.exists():

        obj = json.loads(report.read_text())

        assert obj["run_id"] == item["run_id"]
        assert obj["training_finished"]
        assert obj["remote_checkpoint_verified"]

        print("Previously finished:", item["run_id"])

    else:

        pending116.append(item)

gpu_ids116 = os.environ.get(
    "CUDA_VISIBLE_DEVICES", "0,1"
).split(",")

assert len(gpu_ids116) == 2

active116 = {}
failures116 = []

def launch116(gpu, item):

    env = os.environ.copy()

    env["CUDA_VISIBLE_DEVICES"] = (
        gpu_ids116[gpu].strip()
    )

    env["PYTHONUNBUFFERED"] = "1"

    log_path = BASE116 / (
        f"queue116_seed{item['seed']}.log"
    )

    writer = open(log_path, "a")
    reader = open(log_path, "r")

    reader.seek(0, 2)

    process = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(worker116),
            str(BASE116),
            str(gpu),
            str(item["seed"])
        ],
        env=env,
        stdout=writer,
        stderr=subprocess.STDOUT
    )

    active116[gpu] = {
        "item": item,
        "process": process,
        "reader": reader,
        "writer": writer
    }

    print(
        "STARTED GPU", gpu,
        "|", item["run_id"],
        flush=True
    )

try:

    while pending116 or active116:

        # Launch on free GPUs.

        if not failures116:

            for gpu in [0, 1]:

                if gpu not in active116 and pending116:

                    launch116(
                        gpu, pending116.pop(0)
                    )

        # Stream logs and handle finished workers.

        for gpu, entry in list(active116.items()):

            for line in entry["reader"]:

                print(
                    f"[GPU {gpu}] {line.rstrip()}",
                    flush=True
                )

            code = entry["process"].poll()

            if code is not None:

                entry["reader"].close()
                entry["writer"].close()

                run_id = entry["item"]["run_id"]

                if code != 0:

                    failures116.append({
                        "run_id": run_id,
                        "exit_code": code
                    })

                    print(
                        "WORKER FAILED:", run_id,
                        "|", code,
                        flush=True
                    )

                else:

                    print(
                        "WORKER FINISHED:", run_id,
                        flush=True
                    )

                del active116[gpu]

        if failures116 and not active116:

            break

        if active116:

            time.sleep(5)

except KeyboardInterrupt:

    for entry in active116.values():

        if entry["process"].poll() is None:

            entry["process"].terminate()

    for entry in active116.values():

        entry["process"].wait()
        entry["reader"].close()
        entry["writer"].close()

    raise

assert not failures116, failures116

# ------------------------------------------------------------
# 6. Final Kaggle Stage 03 summary
# ------------------------------------------------------------

import pandas as pd

reports116 = []

for item in queue116:

    path = (
        BASE116 / item["worker_dir"]
        / "baseline_summary116.json"
    )

    obj = json.loads(path.read_text())

    assert obj["training_finished"]
    assert obj["remote_checkpoint_verified"]

    reports116.append(obj)

results116 = pd.DataFrame(reports116)

assert len(results116) == 3

summary_csv116 = (
    BASE116 / "kaggle_baseline_summary116.csv"
)

results116.to_csv(
    summary_csv116,
    index=False
)

print("\nKAGGLE BASELINE TRAINING SUMMARY")

print(results116[[
    "seed",
    "completed_epochs",
    "best_challenge_nll",
    "challenge_macro_f1",
    "remote_checkpoint_verified"
]].to_string(index=False))

print(
    "\nTotal Kaggle definitive baseline epochs:",
    results116.completed_epochs.sum()
)

print(
    "Total GPU training compute hours:",
    round(
        results116.total_training_seconds.sum()
        / 3600, 4
    )
)

print("Summary:", summary_csv116)
print("Summary SHA256:", sha109(summary_csv116))

print("\nSTATUS: CELL 116K COMPLETE")
print("KAGGLE BASELINE TRAINING FINISHED: 3/3")
print("REMOTE FINAL CHECKPOINTS: 3/3 VERIFIED")
print("FINAL ARTIFACT REVIEW: PENDING")
print("FUSION PREDICTIONS: PENDING")
print("TEST DATA: LOCKED")
