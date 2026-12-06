# ============================================================
# BI-EDE | Cell 143K
# EfficientNet-B0 Definitive T1 Baseline
# Automated dual-GPU training - 3 seeds
# ============================================================

from pathlib import Path
from kaggle_secrets import UserSecretsClient
from collections import deque

import os, sys, json, hashlib, zipfile
import shutil, subprocess, tempfile
import time, csv, io, ast

import kagglehub

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
)

BASE = Path(
    "/kaggle/working/BI-EDE_EfficientNet_Baseline_V2"
)

BASE.mkdir(exist_ok=True)

TRANSFER_SHA = (
    "ace2dd4f5d731e913d8e2fdbef7317fca"
    "ecbe6c386b546fd8757be2bdda806aa"
)

PROTOCOL_SHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

ALLOCATION_SHA = (
    "a31fc429454842ec3f3a9f92d841a2f00"
    "ec2476549c1a85f7e54b8177cf4c6f5"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def read_json(path):

    return json.loads(Path(path).read_text())

def atomic_json(path, obj):

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(temp, path)

def write_once(path, data):

    if path.exists():

        assert path.read_bytes() == data, path

    else:

        with open(path, "xb") as f:
            f.write(data)

def locate(slug):

    candidates = [

        Path(
            "/kaggle/input/datasets/"
            "mdmahamudulhanhv"
        ) / slug,

        Path("/kaggle/input") / slug

    ]

    for path in candidates:

        if path.is_dir():
            return path

    return Path(
        kagglehub.dataset_download(
            f"mdmahamudulhanhv/{slug}/versions/1"
        )
    )

# ------------------------------------------------------------
# 1. Recover exact EfficientNet automation package
# ------------------------------------------------------------

with tempfile.TemporaryDirectory() as tmp:

    subprocess.run(
        [
            "kaggle", "datasets", "download",
            "mdmahamudulhanhv/"
            "bi-ede-efficientnet-baseline-transfer-v2",
            "-p", tmp, "--unzip", "-o", "-q"
        ],
        check=True,
        timeout=120
    )

    matches = list(
        Path(tmp).rglob("transfer_bundle.bin")
    )

    assert len(matches) == 1

    assert sha(matches[0]) == TRANSFER_SHA

    with zipfile.ZipFile(matches[0]) as z:

        assert z.testzip() is None

        integrity = json.loads(
            z.read("integrity.json")
        )

        assert set(integrity) == {
            "worker116.py",
            "worker_settings.json",
            "queue116.json",
            "exclusive_platform_allocation.json"
        }

        assert set(z.namelist()) == (
            set(integrity) | {"integrity.json"}
        )

        package = {}

        for name, expected in integrity.items():

            raw = z.read(name)

            assert hashlib.sha256(
                raw
            ).hexdigest() == expected

            package[name] = raw

for name in [

    "worker116.py",

    "queue116.json",

    "exclusive_platform_allocation.json"

]:

    write_once(BASE / name, package[name])

ast.parse(
    (BASE / "worker116.py").read_text()
)

assert sha(
    BASE / "exclusive_platform_allocation.json"
) == ALLOCATION_SHA

allocation = read_json(
    BASE / "exclusive_platform_allocation.json"
)

queue = read_json(BASE / "queue116.json")

assignments = queue["assignments"]

assert len(assignments) == 3

assert {
    x["seed"] for x in assignments
} == {42, 123, 2026}

assert {
    x["run_id"] for x in assignments
} == {
    f"T1__efficientnet_b0__seed{s}"
    for s in [42, 123, 2026]
}

for item in assignments:

    assert item["run_id"] in allocation["kaggle_run_ids"]

    assert item["run_id"] not in allocation["colab_run_ids"]

assert allocation["cross_platform_checkpoint_resume"] is False

assert allocation["test_data_locked"] is True

print("EfficientNet transfer archive: EXACT MATCH")
print("Exclusive V2 platform allocation: PASS")
print("EfficientNet baseline queue: 3/3 PASS")

# ------------------------------------------------------------
# 2. Locate development-only datasets
# ------------------------------------------------------------

slugs = [

    "bi-ede-definitive-training-transfer",

    "bi-ede-source-development",

    "bi-ede-stage02-mask-recovery",

    "bi-ede-stage02-development-release",

    "bi-ede-exact-validation-cache"

]

locations = {}

for slug in slugs:

    locations[slug] = locate(slug)

    print(
        slug,
        "| Located",
        flush=True
    )

def remap(old_path):

    old_path = str(old_path)

    for slug, new_root in locations.items():

        prefix = (
            "/kaggle/input/datasets/"
            "mdmahamudulhanhv/" + slug
        )

        if old_path == prefix:

            return str(new_root)

        if old_path.startswith(prefix + "/"):

            relative = old_path[
                len(prefix) + 1:
            ]

            return str(new_root / relative)

    raise RuntimeError(
        f"Unexpected input path: {old_path}"
    )

settings = json.loads(
    package["worker_settings.json"]
)

for key in [

    "research_root",

    "protocol_root",

    "data_root",

    "mask_root",

    "policy_root",

    "background_root",

    "cache_root",

    "weight_path"

]:

    settings[key] = remap(settings[key])

settings["inputs"] = {

    name: remap(path)

    for name, path in settings["inputs"].items()

}

ROOT = Path(settings["research_root"])

PROTO = Path(settings["protocol_root"])

protocol_path = (
    PROTO / "frozen_training_protocol.json"
)

assert sha(protocol_path) == PROTOCOL_SHA

protocol = read_json(protocol_path)

for name, path in settings["inputs"].items():

    assert sha(Path(path)) == (
        protocol["input_artifacts"][name]["sha256"]
    ), name

assert sha(Path(settings["weight_path"])) == (
    settings["weight_sha256"]
)

assert sha(
    ROOT / "definitive_runner_v1"
    / "definitive_runner.py"
) == (
    "34192fec877d7ab82a3b930ae8157df8"
    "d3f72faebe36c0eee7b16283e329ee97"
)

print("Frozen protocol and executable inputs: PASS")
print("Official EfficientNet pretrained weights: PASS")

# ------------------------------------------------------------
# 3. Verify exact selection caches and metadata
# ------------------------------------------------------------

CACHE = Path(settings["cache_root"])

cache_manifest = read_json(
    Path(settings["inputs"]["cache_manifest"])
)

records = cache_manifest["datasets"]

if isinstance(records, dict):

    records = [
        {"name": name, **record}
        for name, record in records.items()
    ]

expected_images = {

    "selection_clean": (
        "a34d08c062abf06b198a06ae8c60d5f8b"
        "7155374ad00b9fb060852712f29b657"
    ),

    "selection_challenge": (
        "5b901a4b75e30bdedca7932cc45e54a2"
        "4231b8f3f2160edf3c60a12664a65618"
    )

}

for name, expected in expected_images.items():

    folder = CACHE / name

    assert sha(folder / "images.npy") == expected

    matched = [
        record for record in records
        if record.get("name") == name
    ]

    assert len(matched) == 1, (
        "Cache manifest record missing", name
    )

    assert sha(folder / "metadata.json") == (
        matched[0]["metadata_sha256"]
    )

    print(name, "| EXACT CACHE MATCH")

settings_path = BASE / "worker_settings.json"

if settings_path.exists():

    assert read_json(settings_path) == settings

else:

    atomic_json(settings_path, settings)

# ------------------------------------------------------------
# 4. Verify independent GPU runtime
# ------------------------------------------------------------

probe = subprocess.run(

    [
        "nvidia-smi",
        "--query-gpu=name",
        "--format=csv,noheader"
    ],

    capture_output=True,
    text=True,
    check=True

)

gpu_names = [
    line.strip()
    for line in probe.stdout.splitlines()
    if line.strip()
]

assert len(gpu_names) == 2
assert all("T4" in name for name in gpu_names)

for gpu in [0, 1]:

    env = os.environ.copy()

    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    result = subprocess.run(

        [

            sys.executable,

            "-c",

            """
import torch, torchvision, numpy, PIL, platform
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
assert torch.__version__ == "2.11.0+cu130"
assert torchvision.__version__ == "0.26.0+cu130"
assert numpy.__version__ == "2.1.3"
assert PIL.__version__ == "13.0.0"
assert platform.python_version() == "3.13.16"
assert torch.version.cuda == "13.0"
assert "T4" in torch.cuda.get_device_name(0)
print("Independent runtime PASS")
"""

        ],

        env=env,
        capture_output=True,
        text=True

    )

    assert result.returncode == 0, result.stderr

    print("GPU", gpu, "| Runtime PASS")

assert shutil.disk_usage(
    BASE
).free > 8 * 1024**3

# ------------------------------------------------------------
# 5. Prevent duplicate remote training
# ------------------------------------------------------------

owned = set()

seen_pages = set()

for page in range(1, 501):

    result = subprocess.run(

        [

            "kaggle", "datasets", "list",

            "--mine", "--csv",

            "--page", str(page)

        ],

        capture_output=True,
        text=True,
        timeout=120

    )

    assert result.returncode == 0, result.stderr

    raw = result.stdout.strip()

    if not raw or raw.lower() == "no datasets found":

        break

    reader = csv.DictReader(
        io.StringIO(raw.lstrip("\ufeff"))
    )

    assert reader.fieldnames is not None

    assert "ref" in reader.fieldnames

    rows = list(reader)

    if not rows:

        break

    refs = frozenset(
        row["ref"].strip()
        for row in rows
    )

    assert refs not in seen_pages, (
        "Remote pagination repeated"
    )

    seen_pages.add(refs)
    owned.update(refs)

else:

    raise RuntimeError(
        "Remote inventory incomplete"
    )

# Positive control: known private baseline dataset.

assert (
    "mdmahamudulhanhv/"
    "bi-ede-cnext-t1-s42-20261130-213847"
) in owned

print("Authenticated remote inventory: PASS")

for item in assignments:

    worker_dir = BASE / item["worker_dir"]

    lock = (
        worker_dir / "definitive_runs/.active_writer"
    )

    assert not lock.exists(), (
        "Stale worker lock", item["run_id"]
    )

    receipts = list(
        (
            worker_dir / "remote_receipts"
        ).glob("epoch_*.json")
    )

    if item["remote"] in owned:

        assert receipts, (
            "Existing remote run requires recovery "
            "before training",
            item["run_id"]
        )

        latest = max(

            [read_json(p) for p in receipts],

            key=lambda x: x["completed_epochs"]

        )

        assert latest["remote_checkpoint_verified"]

        assert latest["run_id"] == item["run_id"]

        assert latest["remote_dataset"] == item["remote"]

        run_dir = (
            worker_dir / "definitive_runs"
            / item["run_id"]
        )

        assert (run_dir / "latest.json").is_file()

        with tempfile.TemporaryDirectory(
            dir=BASE
        ) as tmp:

            subprocess.run(

                [

                    "kaggle", "datasets", "download",

                    item["remote"],

                    "-p", tmp, "--unzip", "-o", "-q"

                ],

                check=True,
                timeout=1800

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
            "| Existing remote checkpoint VERIFIED"
        )

    else:

        assert not receipts

        print(
            item["run_id"],
            "| No existing remote training"
        )

# ------------------------------------------------------------
# 6. Automated dual-GPU execution
# ------------------------------------------------------------

LOGS = BASE / "launcher_logs"

LOGS.mkdir(exist_ok=True)

launcher_lock = BASE / ".launcher_active"

with open(launcher_lock, "x") as f:

    json.dump(
        {"pid": os.getpid()},
        f
    )

pending = deque(assignments)

available = [0, 1]

active = {}

finished = []

failures = []

print("\n" + "=" * 65)
print("STARTING DEFINITIVE EFFICIENTNET TRAINING")
print("=" * 65)

try:

    while pending or active:

        while pending and available and not failures:

            gpu = available.pop(0)

            item = pending.popleft()

            env = os.environ.copy()

            env["CUDA_VISIBLE_DEVICES"] = str(gpu)

            env["PYTHONUNBUFFERED"] = "1"

            log_path = LOGS / (
                item["run_id"] + ".log"
            )

            offset = (
                log_path.stat().st_size
                if log_path.exists() else 0
            )

            log = open(log_path, "a")

            process = subprocess.Popen(

                [

                    sys.executable,

                    "-u",

                    str(BASE / "worker116.py"),

                    str(BASE),

                    str(gpu),

                    str(item["seed"])

                ],

                env=env,

                stdout=log,

                stderr=subprocess.STDOUT

            )

            active[gpu] = {

                "process": process,

                "item": item,

                "log": log,

                "log_path": log_path,

                "offset": offset

            }

            print(
                "STARTED GPU", gpu,
                "|", item["run_id"],
                flush=True
            )

        for gpu in list(active):

            worker = active[gpu]

            process = worker["process"]

            item = worker["item"]

            # Stream newly written training logs.

            with open(
                worker["log_path"], "rb"
            ) as f:

                f.seek(worker["offset"])

                new_output = f.read()

                worker["offset"] = f.tell()

            if new_output:

                print(

                    f"\n[GPU {gpu} | "
                    f"Seed {item['seed']}]\n",

                    new_output.decode(
                        "utf-8", errors="replace"
                    ),

                    flush=True

                )

            code = process.poll()

            if code is None:

                continue

            worker["log"].close()

            del active[gpu]

            available.append(gpu)

            if code != 0:

                failures.append({

                    "run_id": item["run_id"],

                    "exit_code": code,

                    "log": str(worker["log_path"])

                })

                print(
                    "WORKER FAILED:", item["run_id"],
                    flush=True
                )

                continue

            report_path = (

                BASE / item["worker_dir"]

                / "baseline_summary116.json"

            )

            report = read_json(report_path)

            assert report["run_id"] == item["run_id"]

            assert report["training_finished"]

            assert report["remote_checkpoint_verified"]

            assert report["test_data_accessed"] is False

            finished.append(report)

            atomic_json(

                BASE / "launcher_progress.json",

                {

                    "finished_runs": len(finished),

                    "runs": finished,

                    "failures": failures,

                    "pending": list(pending),

                    "test_data_accessed": False

                }

            )

            print(

                "FINISHED:", item["run_id"],

                "| Progress:", len(finished), "/ 3",

                flush=True

            )

        if failures and not active:

            break

        if active:

            time.sleep(20)

    assert not failures, failures

    assert len(finished) == 3

    assert {
        x["run_id"] for x in finished
    } == {
        x["run_id"] for x in assignments
    }

    atomic_json(

        BASE / "efficientnet_baseline_summary.json",

        {

            "finished_runs": 3,

            "remote_checkpoints_verified": 3,

            "formal_completion_pending": True,

            "test_data_accessed": False,

            "runs": finished

        }

    )

    import pandas as pd

    summary = pd.DataFrame(finished)

    summary.to_csv(

        BASE / "efficientnet_baseline_summary.csv",

        index=False

    )

    print("\nEFFICIENTNET BASELINE RESULTS")

    print(

        summary[[

            "seed",

            "completed_epochs",

            "best_challenge_epoch",

            "best_challenge_nll",

            "challenge_macro_f1",

            "remote_checkpoint_verified"

        ]].to_string(index=False)

    )

    print("\nSTATUS: CELL 143K COMPLETE")
    print("EFFICIENTNET BASELINE TRAINING: 3/3 FINISHED")
    print("PERMANENT REMOTE CHECKPOINTS: 3/3 VERIFIED")
    print("FORMAL ARTIFACT REVIEW: PENDING")
    print("TEST DATA: LOCKED")

finally:

    # Keep lock if any worker is still running.

    if not any(

        worker["process"].poll() is None

        for worker in active.values()

    ):

        launcher_lock.unlink(missing_ok=True)
