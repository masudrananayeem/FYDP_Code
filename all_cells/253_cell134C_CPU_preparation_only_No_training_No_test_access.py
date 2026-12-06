# ============================================================
# BI-EDE | Cell 134C
# Stage 04 Dual-GPU Launcher & Transfer Release
# CPU preparation only | No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import ast
import zipfile
import shutil
import torch

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()
assert not torch.cuda.is_available()

WORKER = ROOT / "stage04_kaggle_automation_v1"
RUNNER = ROOT / "definitive_runner_stage04_v1"
OUT134 = ROOT / "stage04_kaggle_launcher_v1"

OUT134.mkdir(exist_ok=True)

PROTOCOL_SHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

WORKER_SHA = (
    "f180e18bd3a4f553a8104dff0a5eae632"
    "eccbfa527363ac0c09bd9f35e17c507"
)

RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

def sha134(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify permanent preparation artifacts
# ------------------------------------------------------------

assert sha134(
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
) == PROTOCOL_SHA

assert sha134(
    WORKER / "worker133.py"
) == WORKER_SHA

assert sha134(
    RUNNER / "definitive_runner_stage04.py"
) == RUNNER_SHA

for folder in [WORKER, RUNNER]:

    integrity = json.loads(
        (folder / "integrity.json").read_text()
    )

    for name, expected in integrity.items():

        assert sha134(folder / name) == expected

    print(folder.name, "| Integrity PASS")

queue134 = json.loads(
    (WORKER / "queue133.json").read_text()
)

assert len(queue134["assignments"]) == 6

assert queue134["stage03_release_required"]
assert queue134["test_data_locked"]

print("Frozen protocol: PASS")
print("Stage 04 runner: PASS")
print("Stage 04 worker: PASS")

# ------------------------------------------------------------
# 2. Recover exact selection cache metadata hashes
# ------------------------------------------------------------

cache_archive134 = ROOT / (
    "BI-EDE_Exact_Validation_Cache_"
    "20261130T210900_430767Z.zip"
)

assert sha134(cache_archive134) == (
    "86e916249ae791455f2034927ab422aab"
    "b37e9e4a84d5d05cf4a08f44ce39d9c"
)

metadata_hashes134 = {}

with zipfile.ZipFile(cache_archive134) as z:

    for name in [
        "selection_clean",
        "selection_challenge"
    ]:

        raw = z.read(f"{name}/metadata.json")

        metadata_hashes134[name] = (
            hashlib.sha256(raw).hexdigest()
        )

print("Original selection cache metadata: 2/2 PASS")

settings134 = json.loads(
    (WORKER / "worker_settings_template.json").read_text()
)

settings134["cache_metadata_sha256"] = (
    metadata_hashes134
)

# Gate path/hash and runner location will be supplied
# by the actual Kaggle launcher after release.

# ------------------------------------------------------------
# 3. Prepare executable dual-GPU launcher
# ------------------------------------------------------------

launcher134 = r'''
# BI-EDE Stage 04 Kaggle dual-GPU launcher

import os
import sys
import json
import csv
import io
import time
import shutil
import hashlib
import argparse
import subprocess
import tempfile
import importlib.util

from pathlib import Path
from collections import deque

parser = argparse.ArgumentParser()

parser.add_argument("--gate", required=True)
parser.add_argument("--gate-sha", required=True)

args = parser.parse_args()

PACKAGE = Path(__file__).resolve().parent

BASE = Path(
    "/kaggle/working/BI-EDE_Stage04_Kaggle"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load_json(path):
    return json.loads(Path(path).read_text())

def atomic_json(path, obj):

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)

# --------------------------------------------------------
# Verify the transferred package
# --------------------------------------------------------

integrity = load_json(
    PACKAGE / "integrity.json"
)

for name, expected in integrity.items():

    assert sha(PACKAGE / name) == expected, name

queue = load_json(PACKAGE / "queue133.json")

allocation = load_json(
    PACKAGE / "exclusive_platform_allocation.json"
)

settings = load_json(
    PACKAGE / "worker_settings_template.json"
)

assignments = queue["assignments"]

assert len(assignments) == 6

run_ids = {x["run_id"] for x in assignments}

assert run_ids == {

    run_id for run_id in allocation["kaggle_run_ids"]

    if run_id.startswith(("T2__", "T3__"))

}

assert not run_ids.intersection(
    allocation["colab_run_ids"]
)

assert len({x["remote"] for x in assignments}) == 6

assert len({
    x["worker_dir"] for x in assignments
}) == 6

# --------------------------------------------------------
# Mandatory Stage 03 release check
# --------------------------------------------------------

gate_path = Path(args.gate).resolve()

assert gate_path.is_file()
assert sha(gate_path) == args.gate_sha

gate = load_json(gate_path)

assert gate["protocol_sha256"] == (
    queue["protocol_sha256"]
)

assert gate["stage03_full_gate_passed"] is True

expected_t1 = {

    run_id

    for run_id in (
        allocation["colab_run_ids"]
        + allocation["kaggle_run_ids"]
    )

    if run_id.startswith("T1__")

}

assert len(expected_t1) == 9

assert set(
    gate["completed_t1_run_ids"]
) == expected_t1

assert gate["test_data_accessed"] is False

print("Stage 03 release gate: PASS", flush=True)

# --------------------------------------------------------
# GPU and runtime preflight
# --------------------------------------------------------

probe = subprocess.run(

    ["nvidia-smi", "--query-gpu=name",
     "--format=csv,noheader"],

    capture_output=True,
    text=True,
    check=True

)

gpu_names = [
    x.strip()
    for x in probe.stdout.splitlines()
    if x.strip()
]

assert len(gpu_names) == 2
assert all("T4" in x for x in gpu_names)

for gpu in [0, 1]:

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    result = subprocess.run(

        [
            sys.executable,
            "-c",
            "import torch, torchvision; "
            "assert torch.cuda.is_available(); "
            "assert torch.cuda.device_count() == 1; "
            "assert torch.__version__ == '2.11.0+cu130'; "
            "assert torchvision.__version__ == "
            "'0.26.0+cu130'; "
            "print(torch.cuda.get_device_name(0))"
        ],

        env=env,
        capture_output=True,
        text=True

    )

    assert result.returncode == 0, result.stderr

    print(
        "GPU", gpu,
        "independent runtime: PASS",
        flush=True
    )

# --------------------------------------------------------
# Final worker settings
# --------------------------------------------------------

settings["stage04_runner_path"] = str(
    PACKAGE / "definitive_runner_stage04.py"
)

settings["stage03_gate_path"] = str(gate_path)

settings["stage03_gate_sha256"] = args.gate_sha

for key in [

    "research_root",
    "protocol_root",
    "data_root",
    "mask_root",
    "policy_root",
    "background_root",
    "cache_root"

]:

    assert Path(settings[key]).is_dir(), key

assert sha(Path(settings["weight_path"])) == (
    settings["weight_sha256"]
)

assert all(

    Path(path).is_file()

    for path in settings["inputs"].values()

)

assert shutil.disk_usage(
    "/kaggle/working"
).free > 8 * 1024**3

# --------------------------------------------------------
# Authenticated remote dataset inventory
# --------------------------------------------------------

if not os.environ.get("KAGGLE_API_TOKEN"):

    from kaggle_secrets import UserSecretsClient

    os.environ["KAGGLE_API_TOKEN"] = (
        UserSecretsClient().get_secret(
            "KAGGLE_API_TOKEN"
        )
    )

owned = set()

previous_pages = set()

for page in range(1, 501):

    response = subprocess.run(

        [
            "kaggle", "datasets", "list",
            "--mine",
            "--csv",
            "--page", str(page)
        ],

        capture_output=True,
        text=True,
        timeout=120

    )

    assert response.returncode == 0, (
        "Remote inventory query failed."
    )

    raw = response.stdout.strip()

    if not raw or raw.lower() == "no datasets found":
        break

    reader = csv.DictReader(io.StringIO(raw))

    assert reader.fieldnames is not None

    assert "ref" in reader.fieldnames, (
        "Unexpected Kaggle inventory format."
    )

    rows = list(reader)

    if not rows:
        break

    refs = frozenset(
        row["ref"].strip()
        for row in rows
    )

    assert refs not in previous_pages, (
        "Inventory pagination repeated."
    )

    previous_pages.add(refs)

    owned.update(refs)

else:

    raise RuntimeError(
        "Remote inventory completeness not verified."
    )

# Known existing private dataset acts as
# an authentication/visibility positive control.

assert (
    "mdmahamudulhanhv/"
    "bi-ede-cnext-t1-s42-20261130-213847"
) in owned

print("Authenticated remote inventory: PASS", flush=True)

# --------------------------------------------------------
# Prevent duplicate training or unsafe remote replacement
# --------------------------------------------------------

for item in assignments:

    worker = BASE / item["worker_dir"]

    receipts = worker / "remote_receipts"

    handle = item["remote"]

    lock = worker / "definitive_runs/.active_writer"

    assert not lock.exists(), (
        "Stale writer lock requires recovery.",
        item["run_id"]
    )

    receipt_files = sorted(
        receipts.glob("epoch_*.json")
    )

    if handle in owned:

        # Existing remote run must match a verified
        # local receipt. Never restart it from scratch.

        assert receipt_files, (
            "Remote run already exists. "
            "Recover it before launching.",
            handle
        )

        latest = max(

            [load_json(p) for p in receipt_files],

            key=lambda r: r["completed_epochs"]

        )

        assert latest["run_id"] == item["run_id"]

        assert latest["remote_dataset"] == handle

        assert latest["remote_checkpoint_verified"]

        run_dir = (
            worker / "definitive_runs"
            / item["run_id"]
        )

        assert (run_dir / "latest.json").is_file()

        with tempfile.TemporaryDirectory(
            dir="/kaggle/working"
        ) as tmp:

            subprocess.run(

                [
                    "kaggle", "datasets", "download",
                    handle,
                    "-p", tmp,
                    "--unzip", "-o", "-q"
                ],

                timeout=1800,
                check=True

            )

            matches = list(
                Path(tmp).rglob(
                    "checkpoint_bundle.bin"
                )
            )

            assert len(matches) == 1

            assert sha(matches[0]) == (
                latest["remote_archive_sha256"]
            )

        print(
            item["run_id"],
            "| Existing remote checkpoint VERIFIED",
            flush=True
        )

    else:

        assert not receipt_files, (
            "Local receipts exist but remote dataset "
            "was not found. Recovery review required."
        )

        print(
            item["run_id"],
            "| No existing remote run",
            flush=True
        )

# --------------------------------------------------------
# Prepare isolated worker directories
# --------------------------------------------------------

BASE.mkdir(exist_ok=True)

for name in [

    "worker133.py",
    "queue133.json",
    "exclusive_platform_allocation.json"

]:

    destination = BASE / name

    if destination.exists():

        assert sha(destination) == sha(
            PACKAGE / name
        )

    else:

        shutil.copy2(
            PACKAGE / name,
            destination
        )

settings_path = BASE / "worker_settings.json"

if settings_path.exists():

    assert load_json(settings_path) == settings

else:

    atomic_json(settings_path, settings)

logs = BASE / "launcher_logs"

logs.mkdir(exist_ok=True)

# --------------------------------------------------------
# Automatic dual-GPU scheduling
# --------------------------------------------------------

pending = deque(assignments)

available = [0, 1]

active = {}

finished = []

failures = []

launcher_lock = BASE / ".launcher_active"

with open(launcher_lock, "x") as f:

    json.dump(
        {"pid": os.getpid()},
        f
    )

try:

    while pending or active:

        while pending and available and not failures:

            item = pending.popleft()

            gpu = available.pop(0)

            env = os.environ.copy()

            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONUNBUFFERED"] = "1"

            log_path = logs / (
                item["run_id"] + ".log"
            )

            log = open(log_path, "a")

            process = subprocess.Popen(

                [
                    sys.executable,
                    "-u",
                    str(BASE / "worker133.py"),
                    str(BASE),
                    str(gpu),
                    item["run_id"]
                ],

                env=env,

                stdout=log,

                stderr=subprocess.STDOUT

            )

            active[gpu] = (
                process, item, log, log_path
            )

            print(
                "STARTED GPU", gpu,
                "|", item["run_id"],
                flush=True
            )

        for gpu in list(active):

            process, item, log, log_path = (
                active[gpu]
            )

            code = process.poll()

            if code is None:
                continue

            log.close()

            del active[gpu]

            available.append(gpu)

            if code != 0:

                failures.append({
                    "run_id": item["run_id"],
                    "exit_code": code,
                    "log": str(log_path)
                })

                print(
                    "WORKER FAILED:",
                    item["run_id"],
                    "|", log_path,
                    flush=True
                )

                continue

            report_path = (

                BASE / item["worker_dir"]
                / "stage04_summary133.json"

            )

            report = load_json(report_path)

            assert report["run_id"] == item["run_id"]

            assert report["training_finished"]

            assert report["remote_checkpoint_verified"]

            assert report["test_data_accessed"] is False

            finished.append(report)

            atomic_json(

                BASE / "launcher_progress.json",

                {
                    "finished": finished,
                    "failures": failures,
                    "pending": list(pending),
                    "active": [
                        value[1]["run_id"]
                        for value in active.values()
                    ]
                }

            )

            print(
                "WORKER FINISHED:",
                item["run_id"],
                flush=True
            )

        if failures and not active:
            break

        if active:

            print(
                "Active:",
                [x[1]["run_id"] for x in active.values()],
                "| Finished:", len(finished),
                "| Pending:", len(pending),
                flush=True
            )

            time.sleep(30)

    assert not failures, failures

    assert len(finished) == 6

    assert {
        x["run_id"] for x in finished
    } == run_ids

    atomic_json(

        BASE / "stage04_kaggle_training_summary.json",

        {
            "finished_runs": 6,
            "remote_checkpoints_verified": 6,
            "formal_completion_pending": True,
            "test_data_accessed": False,
            "runs": finished
        }

    )

    print("KAGGLE STAGE 04 TRAINING: 6/6 FINISHED")
    print("REMOTE FINAL CHECKPOINTS: 6/6 VERIFIED")
    print("FORMAL ARTIFACT REVIEW: PENDING")
    print("TEST DATA: LOCKED")

finally:

    # Do not release the launcher lock if workers
    # remain active after an interruption.

    if not any(
        value[0].poll() is None
        for value in active.values()
    ):

        launcher_lock.unlink(missing_ok=True)
'''

# ------------------------------------------------------------
# 4. Syntax verification only
# ------------------------------------------------------------

ast.parse(launcher134)

compile(
    launcher134,
    "launch_stage04.py",
    "exec"
)

print("Dual-GPU launcher syntax: PASS")

# No launcher execution in this preparation cell.

# ------------------------------------------------------------
# 5. Assemble immutable transfer package
# ------------------------------------------------------------

package134 = {

    "worker133.py":
        (WORKER / "worker133.py").read_bytes(),

    "queue133.json":
        (WORKER / "queue133.json").read_bytes(),

    "exclusive_platform_allocation.json":
        (WORKER / "exclusive_platform_allocation.json")
        .read_bytes(),

    "definitive_runner_stage04.py":
        (RUNNER / "definitive_runner_stage04.py")
        .read_bytes(),

    "worker_settings_template.json":
        json.dumps(settings134, indent=2).encode(),

    "launch_stage04.py":
        launcher134.encode(),

    "runner_preparation_report.json":
        (RUNNER / "preparation_report.json")
        .read_bytes(),

    "worker_preparation_report.json":
        (WORKER / "preparation_report.json")
        .read_bytes()

}

for name, content in package134.items():

    path = OUT134 / name

    if path.exists():

        assert path.read_bytes() == content

    else:

        path.write_bytes(content)

integrity134 = {

    name: sha134(OUT134 / name)

    for name in package134

}

integrity_path134 = OUT134 / "integrity.json"

integrity_bytes134 = json.dumps(
    integrity134,
    indent=2
).encode()

if integrity_path134.exists():

    assert (
        integrity_path134.read_bytes()
        == integrity_bytes134
    )

else:

    integrity_path134.write_bytes(
        integrity_bytes134
    )

# ------------------------------------------------------------
# 6. Permanent transfer archive
# ------------------------------------------------------------

stamp134 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

archive134 = ROOT / (
    f"BI-EDE_Stage04_Kaggle_Launcher_{stamp134}.zip"
)

with zipfile.ZipFile(

    archive134,
    "x",
    zipfile.ZIP_DEFLATED

) as z:

    for name in package134:

        z.write(
            OUT134 / name,
            name
        )

    z.write(
        integrity_path134,
        "integrity.json"
    )

with zipfile.ZipFile(archive134) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == (
        set(integrity134) | {"integrity.json"}
    )

    for name, expected in integrity134.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    assert json.loads(
        z.read("integrity.json")
    ) == integrity134

print("\nTRANSFER PACKAGE")

print("Launcher:", OUT134 / "launch_stage04.py")

print(
    "Launcher SHA256:",
    sha134(OUT134 / "launch_stage04.py")
)

print("Archive:", archive134)
print("Archive SHA256:", sha134(archive134))

print("Verified package artifacts:", len(integrity134))

print("\nSTATUS: CELL 134C COMPLETE")
print("DUAL GPU LAUNCHER: PREPARED")
print("KAGGLE STAGE 04 QUEUE: 6/6")
print("EXACT SELECTION METADATA HASHES: 2/2 PASS")
print("AUTOMATIC GPU SCHEDULING: IMPLEMENTED")
print("DUPLICATE RUN GUARDS: IMPLEMENTED")
print("TRANSFER ARCHIVE: VERIFIED")
print("PERMANENT DRIVE BACKUP: PASS")
print("ACTUAL LAUNCHER EXECUTION: PENDING")
print("ACTUAL GPU INTEGRATION: PENDING")
print("REMOTE INVENTORY CHECK: PENDING")
print("STAGE 03 RELEASE GATE: REQUIRED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
