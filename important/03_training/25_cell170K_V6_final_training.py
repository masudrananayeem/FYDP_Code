# ============================================================
# BI-EDE | Cell 170K
# V6 final dual-GPU automatic training
# 26 completed runs preserved
# 2 checkpoint resumes + 2 fresh runs
# Private verified remote backups
# Final test data remains locked
# ============================================================

from pathlib import Path
from kaggle_secrets import UserSecretsClient
from datetime import datetime, timezone

import os
import sys
import re
import csv
import json
import time
import signal
import shutil
import hashlib
import zipfile
import tempfile
import subprocess

import torch
import pandas as pd
import kagglehub

PREFLIGHT = Path(
    "/kaggle/working/BI-EDE_V6_Preflight"
)

BASE = Path(
    "/kaggle/working/BI-EDE_V6_Training"
)

BASE.mkdir(parents=True, exist_ok=True)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

COMPAT_SHA = (
    "008eda102abde3894ad55812e3f90207"
    "1d819711fc5d985cb3be491048e42b9f"
)

RESTORE_SHA = (
    "70ba28845f963c84535f361dccdf7f923"
    "42631c138c1e24768b59819aea1d68f"
)

ATTACH_SHA = (
    "017eabd0007d60227ac1b23e558689b8e"
    "b6ba49aeb0a6a8361e87d82b7f97e9c"
)

HANDOFF_SHA = (
    "7c512a479331dd67b87dc80fbbe2a1b28"
    "b5aaa00a02913273e1ed3eb51f274f1"
)

MASTER_SHA = (
    "b7adaaff8966ba05b306ccff1bcee0d73"
    "a001901e591031ab0eec999b7c0d66c"
)

V3_WORKER_SHA = (
    "03697727eab92df08f710f042f8b7182d"
    "8b304f805f322d5c408cdd617ed30fc"
)

V3_ALLOC_SHA = (
    "767e190c1f848d5f9555c4e06b0d005d"
    "dc9cb7089af8ee41bf9c2e51ef94dd9e"
)

V5_SHA = (
    "8457583a67d5d69c95184323946a47afd"
    "f98ee67bfae11d1b6fc13fb03a5c321"
)

RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

GATE_SHA = (
    "06f1846e0f6fa1d78a3e84b56c2fc2d4"
    "b22ec70a081c39fb851164a211da7e79"
)

HANDOFF_HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-v6-colab-handoff-ed7e39ff/versions/1"
)

# ------------------------------------------------------------
# 1. Integrity utilities
# ------------------------------------------------------------

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def raw_sha(raw):
    return hashlib.sha256(raw).hexdigest()

def member_sha(z, name):

    h = hashlib.sha256()

    with z.open(name) as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def freeze_bytes(path, raw):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    if path.exists():

        assert path.read_bytes() == raw, (
            f"Frozen artifact differs: {path}"
        )

    else:

        partial = path.with_suffix(".partial")

        partial.write_bytes(raw)

        assert partial.read_bytes() == raw

        os.replace(partial, path)

    assert path.read_bytes() == raw

def freeze_json(path, obj):

    freeze_bytes(
        path,
        json.dumps(obj, indent=2).encode()
    )

def save_json(path, obj):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    partial = path.with_suffix(".partial")

    partial.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(partial, path)

    assert json.loads(path.read_text()) == obj

def unique_file(root, filename):

    matches = list(
        Path(root).rglob(filename)
    )

    assert len(matches) == 1, (
        f"Missing or ambiguous artifact: {filename}"
    )

    return matches[0]

# ------------------------------------------------------------
# 2. Verify completed compatibility evidence
# ------------------------------------------------------------

COMPAT_REPORT = (
    PREFLIGHT / "cell169k_training_compatibility.json"
)

RESTORE_REPORT = (
    PREFLIGHT / "cell168k_restore_verification.json"
)

ATTACH_REPORT = (
    PREFLIGHT / "cell165k_auto_attachment.json"
)

assert sha(COMPAT_REPORT) == COMPAT_SHA
assert sha(RESTORE_REPORT) == RESTORE_SHA
assert sha(ATTACH_REPORT) == ATTACH_SHA

compat = json.loads(
    COMPAT_REPORT.read_text()
)

restore = json.loads(
    RESTORE_REPORT.read_text()
)

attach = json.loads(
    ATTACH_REPORT.read_text()
)

assert compat["training_compatibility_passed"]

assert compat["smoke_cases_passed"] == 4
assert compat["frozen_input_artifacts_verified"] == 12
assert compat["training_images_verified"] == 1823
assert compat["eligible_masks_verified"] == 1594
assert compat["training_backgrounds_verified"] == 192
assert compat["exact_selection_caches_verified"] == 2

assert compat["definitive_optimizer_updates"] == 0
assert compat["test_data_accessed"] is False

assert restore["checkpoint_restore_passed"]
assert restore["restored_checkpoints"] == 2
assert restore["failures"] == []

assert attach["attachment_preflight_passed"]

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

print("Compatibility evidence: PASS")
print("Checkpoint restoration evidence: PASS")

for gpu in range(2):

    assert "T4" in torch.cuda.get_device_name(gpu)

    print(
        "GPU", gpu,
        "|", torch.cuda.get_device_name(gpu)
    )

# ------------------------------------------------------------
# 3. Teammate account authorization
# ------------------------------------------------------------

print("\nUse the research teammate's own Kaggle account.")
print("Do not enter or display the API token here.")

OWNER = input(
    "Teammate Kaggle username: "
).strip().lower()

assert re.fullmatch(
    r"[a-z0-9_-]+", OWNER
)

assert OWNER != "mdmahamudulhanhv", (
    "Enter the destination teammate username."
)

print("\nConfirm that:")
print("1. Supervisor approved V6 Kaggle migration.")
print("2. Both previous Colab GPU workers are stopped.")
print("3. The teammate authorized this account's use.")
print("4. No duplicate training worker is active.")

confirmation = input(
    "Type V6 MIGRATION APPROVED: "
).strip()

assert confirmation == "V6 MIGRATION APPROVED"

secrets = UserSecretsClient()

TOKEN = secrets.get_secret("KAGGLE_API_TOKEN")

assert TOKEN, "Teammate Kaggle API secret unavailable"

ENV = os.environ.copy()

# Avoid accidentally using inherited legacy credentials.

ENV.pop("KAGGLE_USERNAME", None)
ENV.pop("KAGGLE_KEY", None)

ENV["KAGGLE_API_TOKEN"] = TOKEN
ENV["PYTHONUNBUFFERED"] = "1"

del TOKEN

assert shutil.which("kaggle"), (
    "Kaggle CLI unavailable"
)

print("Authentication secret: AVAILABLE")
print("V6 approval: USER CONFIRMED")

# ------------------------------------------------------------
# 4. Resolve frozen source inputs
# ------------------------------------------------------------

paths = {

    key: Path(value)

    for key, value in attach["dataset_paths"].items()
}

ROOT = paths["definitive_transfer"]

PROTO = ROOT / "definitive_protocol_v1"

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = json.loads(
    (PROTO / "frozen_training_protocol.json").read_text()
)

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

SMOKE_SETTINGS = PREFLIGHT / "v6_smoke_settings.json"

assert sha(SMOKE_SETTINGS) == (
    compat["smoke_settings_sha256"]
)

smoke_settings = json.loads(
    SMOKE_SETTINGS.read_text()
)

inputs = {

    key: Path(value)

    for key, value in
    smoke_settings["smoke_inputs"].items()
}

assert set(inputs) == set(
    protocol["input_artifacts"]
)

for key, path in inputs.items():

    assert sha(path) == (
        protocol["input_artifacts"][key]["sha256"]
    ), key

print("Frozen input artifacts: 12/12 PASS")

# ------------------------------------------------------------
# 5. Verify handoff bundle and migration plan
# ------------------------------------------------------------

HANDOFF_ROOT = Path(
    kagglehub.dataset_download(HANDOFF_HANDLE)
)

HANDOFF = unique_file(
    HANDOFF_ROOT,
    "v6_transfer_bundle.bin"
)

assert sha(HANDOFF) == HANDOFF_SHA

with zipfile.ZipFile(HANDOFF) as z:

    handoff = json.loads(
        z.read("v6_transfer_manifest.json")
    )

    assert handoff["protocol_sha256"] == PSHA

    assert handoff["completed_runs"] == 26
    assert handoff["remaining_runs"] == 4

    assert handoff["old_workers_stopped_user_confirmed"]

    assert handoff["test_data_accessed"] is False

    for name, expected in (
        handoff["artifact_hashes"].items()
    ):

        assert member_sha(z, name) == expected

    runner_raw = z.read(
        "code/definitive_runner_stage04.py"
    )

    gate_raw = z.read(
        "evidence/stage03_release_gate.json"
    )

assert raw_sha(runner_raw) == RUNNER_SHA
assert raw_sha(gate_raw) == GATE_SHA

RUNNER_PATH = BASE / "definitive_runner_stage04.py"
GATE_PATH = BASE / "stage03_release_gate.json"

freeze_bytes(RUNNER_PATH, runner_raw)
freeze_bytes(GATE_PATH, gate_raw)

QUEUES = handoff["gpu_queues"]

assert QUEUES == {

    "0": [
        "T3__convnext_tiny__seed123",
        "T3__convnext_tiny__seed2026"
    ],

    "1": [
        "T4__efficientnet_b0__seed123",
        "T4__efficientnet_b0__seed2026"
    ]
}

remaining_ids = QUEUES["0"] + QUEUES["1"]

assert len(set(remaining_ids)) == 4

assert set(remaining_ids).isdisjoint(
    handoff["completed_run_ids"]
)

assert (
    set(remaining_ids)
    | set(handoff["completed_run_ids"])
) == set(registry.run_id)

source_records = {

    item["run_id"]: item

    for item in handoff["checkpoints"]
}

assert set(source_records) == set(remaining_ids)

assert {

    key: item["completed_epochs"]

    for key, item in source_records.items()

} == {

    "T3__convnext_tiny__seed123": 10,
    "T3__convnext_tiny__seed2026": 0,
    "T4__efficientnet_b0__seed123": 5,
    "T4__efficientnet_b0__seed2026": 0
}

print("V6 source handoff: PASS")
print("Remaining experiment allocation: PASS")

# ------------------------------------------------------------
# 6. Freeze exclusive V6 allocation
# ------------------------------------------------------------

allocation = {

    "version": "V6",

    "protocol_sha256": PSHA,

    "supersedes_allocation_sha256": V5_SHA,

    "source_bundle_sha256": HANDOFF_SHA,

    "compatibility_report_sha256": COMPAT_SHA,

    "restore_report_sha256": RESTORE_SHA,

    "completed_run_ids":
        handoff["completed_run_ids"],

    "kaggle_run_ids": remaining_ids,

    "colab_run_ids": [],

    "gpu_queues": QUEUES,

    "destination_owner": OWNER,

    "supervisor_approval_user_reported": True,

    "old_workers_stopped_user_confirmed": True,

    "training_configuration_changed": False,

    "cross_platform_bitwise_equivalence": False,

    "test_data_accessed": False
}

ALLOCATION_PATH = (
    BASE / "exclusive_platform_allocation.json"
)

freeze_json(
    ALLOCATION_PATH,
    allocation
)

ALLOCATION_SHA = sha(ALLOCATION_PATH)

print("V6 exclusive allocation: FROZEN")
print("Allocation SHA256:", ALLOCATION_SHA)

# ------------------------------------------------------------
# 7. Reuse original verified V3 worker code
# ------------------------------------------------------------

MASTER = unique_file(
    paths["master_v3"],
    "master_bundle.bin"
)

assert sha(MASTER) == MASTER_SHA

with zipfile.ZipFile(MASTER) as z:

    candidates = [

        name for name in z.namelist()

        if Path(name).name == "worker133.py"
    ]

    assert len(candidates) == 1

    worker_raw = z.read(candidates[0])

assert raw_sha(worker_raw) == V3_WORKER_SHA

worker_source = worker_raw.decode()

compile(
    worker_source,
    "original_v3_worker",
    "exec"
)

def patch_once(source, old, new):

    assert source.count(old) == 1, (
        f"Unexpected original worker structure: {old[:100]}"
    )

    return source.replace(old, new, 1)

# Replace only the allocation identifier.

worker_source = patch_once(

    worker_source,

    V3_ALLOC_SHA,

    ALLOCATION_SHA
)

# Enforce physical GPU assignment.

anchor = 'ROOT = Path(S["research_root"])'

worker_source = patch_once(

    worker_source,

    anchor,

    'assert GPU == ASSIGN["gpu"]\n\n' + anchor
)

# Include migration provenance in each new archive.

anchor = '        "regime": cfg["regime"],'

worker_source = patch_once(

    worker_source,

    anchor,

    anchor + '\n'
    '        "allocation_sha256": '
    'sha(allocation_path),\n'
    '        "source_archive_sha256": '
    'ASSIGN["source_archive_sha256"],\n'
    '        "source_completed_epochs": '
    'ASSIGN["source_completed_epochs"],\n'
    '        "compatibility_report_sha256": '
    'S["compatibility_report_sha256"],'
)

# Embed the new preflight evidence in every archive.

anchor = '                "queue133.json",'

worker_source = patch_once(

    worker_source,

    anchor,

    anchor + '\n'
    '                "cell169k_training_compatibility.json",\n'
    '                "cell168k_restore_verification.json",\n'
    '                "v6_transfer_manifest.json",'
)

WORKER_PATH = BASE / "worker133.py"

compile(
    worker_source,
    str(WORKER_PATH),
    "exec"
)

freeze_bytes(
    WORKER_PATH,
    worker_source.encode()
)

print("Original V3 worker integrity: PASS")
print("V6 worker syntax: PASS")
print("Training algorithm: UNCHANGED")

# ------------------------------------------------------------
# 8. Build original worker settings
# ------------------------------------------------------------

weight_manifest = pd.read_csv(
    inputs["pretrained_model_manifest"]
)

weights_by_backbone = {}

for backbone in [
    "convnext_tiny",
    "efficientnet_b0"
]:

    rows = weight_manifest.loc[
        weight_manifest.backbone == backbone
    ]

    assert len(rows) == 1

    row = rows.iloc[0]

    weight_path = (

        ROOT /

        "pretrained_weights/checkpoints" /

        Path(row["weight_path"]).name
    )

    assert sha(weight_path) == row["weight_sha256"]

    weights_by_backbone[backbone] = {

        "path": str(weight_path),

        "sha256": row["weight_sha256"]
    }

settings = {

    "research_root": str(ROOT),

    "protocol_root": str(PROTO),

    "data_root": smoke_settings["data_root"],

    "mask_root": smoke_settings["mask_root"],

    "policy_root": smoke_settings["policy_root"],

    "background_root":
        smoke_settings["background_root"],

    "cache_root": str(
        paths["exact_validation_cache"]
    ),

    "protocol_sha256": PSHA,

    "inputs": {

        key: str(path)

        for key, path in inputs.items()
    },

    "stage04_runner_path": str(RUNNER_PATH),

    "stage03_gate_path": str(GATE_PATH),

    "stage03_gate_sha256": GATE_SHA,

    "compatibility_report_sha256": COMPAT_SHA,

    "max_new_epochs": 3,

    "cache_metadata_sha256": {

        "selection_clean":
            "99bfae7cb0cdaec37e4a10a573ff7b5c"
            "99cb7e20ed2f6b9d4e7403770be5f35d",

        "selection_challenge":
            "d9b83947d41168a0eff1906d6e407893"
            "bbc2449296f1e3a4661f36b3125abbd5"
    },

    "weights_by_backbone": weights_by_backbone
}

SETTINGS_PATH = BASE / "worker_settings.json"

freeze_json(
    SETTINGS_PATH,
    settings
)

# ------------------------------------------------------------
# 9. Build four exclusive run assignments
# ------------------------------------------------------------

assignments = []

for gpu, queue in QUEUES.items():

    for run_id in queue:

        rows = registry.loc[
            registry.run_id == run_id
        ]

        assert len(rows) == 1

        row = rows.iloc[0]

        config_path = (
            PROTO / row["config_path"]
        )

        assert sha(config_path) == (
            row["config_sha256"]
        )

        config = json.loads(
            config_path.read_text()
        )

        assert config["run_id"] == run_id

        short = {

            "convnext_tiny": "cnext",

            "efficientnet_b0": "effnet"

        }[config["backbone"]]

        remote_slug = (

            f"bi-ede-v6-{short}-"

            f"{config['regime'].lower()}-"

            f"s{config['seed']}"
        )

        assignment = {

            "run_id": run_id,

            "regime": config["regime"],

            "backbone": config["backbone"],

            "seed": config["seed"],

            "gpu": int(gpu),

            "worker_dir": run_id,

            "remote": f"{OWNER}/{remote_slug}",

            "config_sha256": row["config_sha256"],

            "source_archive_sha256":
                source_records[run_id]["archive_sha256"],

            "source_completed_epochs":
                source_records[run_id]["completed_epochs"]
        }

        assignments.append(assignment)

assert len(assignments) == 4

assert len({
    a["remote"] for a in assignments
}) == 4

queue_config = {

    "version": "V6",

    "assignments": assignments,

    "remote_backup_interval_epochs": 3,

    "verified_local_retention": True,

    "completed_before_migration": 26,

    "test_data_accessed": False
}

QUEUE_PATH = BASE / "queue133.json"

freeze_json(
    QUEUE_PATH,
    queue_config
)

for a in assignments:

    print(
        "GPU", a["gpu"],
        "|", a["run_id"],
        "| Start epoch:", a["source_completed_epochs"] + 1,
        "| Remote:", a["remote"]
    )

# ------------------------------------------------------------
# 10. Preserve permanent release evidence
# ------------------------------------------------------------

freeze_bytes(

    BASE / "cell169k_training_compatibility.json",

    COMPAT_REPORT.read_bytes()
)

freeze_bytes(

    BASE / "cell168k_restore_verification.json",

    RESTORE_REPORT.read_bytes()
)

freeze_bytes(

    BASE / "cell165k_auto_attachment.json",

    ATTACH_REPORT.read_bytes()
)

freeze_json(

    BASE / "v6_transfer_manifest.json",

    handoff
)

release_names = [

    "worker133.py",

    "worker_settings.json",

    "queue133.json",

    "exclusive_platform_allocation.json",

    "definitive_runner_stage04.py",

    "stage03_release_gate.json",

    "cell169k_training_compatibility.json",

    "cell168k_restore_verification.json",

    "cell165k_auto_attachment.json",

    "v6_transfer_manifest.json"
]

release_hashes = {

    name: sha(BASE / name)

    for name in release_names
}

freeze_json(

    BASE / "release_integrity.json",

    release_hashes
)

release_names.append(
    "release_integrity.json"
)

RELEASE_ARCHIVE = BASE / "v6_release_bundle.bin"

if not RELEASE_ARCHIVE.exists():

    partial = RELEASE_ARCHIVE.with_suffix(".partial")

    with zipfile.ZipFile(
        partial,
        "w",
        zipfile.ZIP_STORED
    ) as z:

        for name in release_names:

            # Deterministic ZIP metadata.

            z.writestr(

                zipfile.ZipInfo(name),

                (BASE / name).read_bytes()
            )

    os.replace(partial, RELEASE_ARCHIVE)

with zipfile.ZipFile(RELEASE_ARCHIVE) as z:

    assert set(z.namelist()) == set(release_names)

    for name in release_names:

        assert member_sha(z, name) == sha(BASE / name)

RELEASE_HASH = sha(RELEASE_ARCHIVE)

print("V6 release bundle: VERIFIED")
print("Release SHA256:", RELEASE_HASH)

# ------------------------------------------------------------
# 11. Kaggle remote inventory and backup utilities
# ------------------------------------------------------------

def kaggle(args, timeout=1800):

    return subprocess.run(

        ["kaggle"] + args,

        env=ENV,

        capture_output=True,

        text=True,

        timeout=timeout
    )

def owned_inventory():

    owned = set()

    signatures = set()

    for page in range(1, 201):

        response = kaggle(

            [
                "datasets", "list",
                "--mine", "--csv",
                "-p", str(page)
            ],

            timeout=120
        )

        assert response.returncode == 0, (
            "Authenticated Kaggle inventory failed"
        )

        lines = response.stdout.splitlines()

        header = next(

            (
                i for i, line in enumerate(lines)

                if line.lower().startswith("ref,")
            ),

            None
        )

        if header is None:

            assert (
                "no datasets found"
                in response.stdout.lower()
            ), "Unexpected Kaggle inventory response"

            break

        rows = list(
            csv.DictReader(lines[header:])
        )

        refs = tuple(

            row["ref"].strip()

            for row in rows

            if row.get("ref")
        )

        if not refs:
            break

        assert refs not in signatures

        signatures.add(refs)

        owned.update(refs)

    else:

        raise RuntimeError(
            "Kaggle inventory pagination incomplete"
        )

    assert all(

        ref.split("/")[0].lower() == OWNER

        for ref in owned

    ), "API token owner does not match teammate username"

    return owned

def download_dataset(handle, folder):

    response = kaggle([

        "datasets", "download",

        handle,

        "-p", str(folder),

        "--unzip", "-o", "-q"
    ])

    return response.returncode == 0

def remote_matches(handle, filename, expected):

    with tempfile.TemporaryDirectory(
        dir="/kaggle/working"
    ) as tmp:

        if not download_dataset(handle, tmp):

            return False

        matches = list(
            Path(tmp).rglob(filename)
        )

        assert len(matches) == 1

        assert sha(matches[0]) == expected, (
            f"Remote archive hash conflict: {handle}"
        )

        return True

def upload_immutable(
    handle,
    archive,
    title
):

    expected = sha(archive)

    if remote_matches(

        handle,

        archive.name,

        expected
    ):

        print("Existing verified remote:", handle)

        return

    with tempfile.TemporaryDirectory(
        dir="/kaggle/working"
    ) as tmp:

        folder = Path(tmp)

        shutil.copyfile(
            archive,
            folder / archive.name
        )

        assert sha(
            folder / archive.name
        ) == expected

        metadata = {

            "title": title,

            "id": handle,

            "licenses": [{"name": "other"}],

            "description":
                "Private BI-EDE thesis recovery artifacts."
        }

        (folder / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

        response = kaggle([

            "datasets", "create",

            "-p", str(folder),

            "-t"
        ])

        print(
            "Upload exit code:",
            response.returncode
        )

        print(response.stdout[-1000:])

    verified = False

    for attempt in range(1, 25):

        if remote_matches(

            handle,

            archive.name,

            expected
        ):

            verified = True

            break

        print(
            "Remote verification attempt:",
            attempt
        )

        time.sleep(15)

    assert verified, (
        f"Remote backup verification failed: {handle}"
    )

    print("REMOTE RELEASE VERIFIED:", handle)

owned = owned_inventory()

print("Teammate-owned dataset inventory: PASS")

RELEASE_HANDLE = (

    f"{OWNER}/"

    "bi-ede-v6-training-release-ed7e39ff"
)

upload_immutable(

    RELEASE_HANDLE,

    RELEASE_ARCHIVE,

    "BI-EDE V6 Training Release"
)

# ------------------------------------------------------------
# 12. Restore verified checkpoint archives
# ------------------------------------------------------------

def restore_archive(
    archive,
    assignment,
    source_type,
    expected_sha=None
):

    archive = Path(archive)

    actual_sha = sha(archive)

    if expected_sha is not None:

        assert actual_sha == expected_sha

    run_id = assignment["run_id"]

    worker_dir = BASE / run_id

    run_dir = (

        worker_dir /

        "definitive_runs" /

        run_id
    )

    assert not run_dir.exists(), (
        "Existing local training artifacts need review"
    )

    with zipfile.ZipFile(archive) as z:

        assert len(z.namelist()) == len(
            set(z.namelist())
        )

        m = json.loads(
            z.read("backup_manifest.json")
        )

        assert m["run_id"] == run_id

        assert m["protocol_sha256"] == PSHA

        assert m["config_sha256"] == (
            assignment["config_sha256"]
        )

        assert m["stage04_runner_sha256"] == RUNNER_SHA

        assert m["stage03_gate_sha256"] == GATE_SHA

        assert m["test_data_accessed"] is False

        if source_type == "V5":

            assert m["allocation_sha256"] == V5_SHA

            assert m["completed_epochs"] == (
                assignment["source_completed_epochs"]
            )

            assert m["training_finished"] is False

        else:

            assert m["allocation_sha256"] == (
                ALLOCATION_SHA
            )

            assert m["source_archive_sha256"] == (
                assignment["source_archive_sha256"]
            )

            assert m["source_completed_epochs"] == (
                assignment["source_completed_epochs"]
            )

            assert m["compatibility_report_sha256"] == (
                COMPAT_SHA
            )

            assert m["completed_epochs"] >= (
                assignment["source_completed_epochs"]
            )

            for name in [

                "worker133.py",

                "worker_settings.json",

                "queue133.json",

                "exclusive_platform_allocation.json",

                "cell169k_training_compatibility.json",

                "cell168k_restore_verification.json",

                "v6_transfer_manifest.json"
            ]:

                assert member_sha(

                    z,

                    f"recovery/{name}"

                ) == sha(BASE / name), name

        hashes = m["artifact_hashes"]

        protected = m["protected_checkpoints"]

        assert len(protected) == 3

        for name, expected in protected.items():

            assert hashes[name] == expected

        for name, expected in hashes.items():

            relative = Path(name)

            assert not relative.is_absolute()

            assert ".." not in relative.parts

            assert member_sha(

                z,

                f"run/{name}"

            ) == expected

        assert hashes["run_config.json"] == (
            assignment["config_sha256"]
        )

        run_dir.mkdir(
            parents=True, exist_ok=False
        )

        for name, expected in hashes.items():

            destination = run_dir / name

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            with z.open(f"run/{name}") as source:

                with open(destination, "wb") as target:

                    shutil.copyfileobj(
                        source, target
                    )

            assert sha(destination) == expected

    if source_type == "V6":

        receipt = {

            "run_id": run_id,

            "completed_epochs":
                m["completed_epochs"],

            "remote_dataset": assignment["remote"],

            "remote_archive_sha256": actual_sha,

            "remote_checkpoint_verified": True,

            "protected_checkpoints": protected,

            "training_finished":
                m["training_finished"],

            "runtime": m["runtime"]
        }

        receipt_path = (

            worker_dir /

            "remote_receipts" /

            f"epoch_{m['completed_epochs']:04d}.json"
        )

        save_json(
            receipt_path,
            receipt
        )

    print(

        source_type,

        "RECOVERY: PASS",

        "| Run:", run_id,

        "| Epochs:", m["completed_epochs"]
    )

# ------------------------------------------------------------
# 13. Exclusive launcher lock
# ------------------------------------------------------------

LOCK = BASE / ".master_launcher_active"

assert not LOCK.exists(), (
    "Previous master launcher lock exists. Review required."
)

# Prevent overwriting unresolved local training artifacts.

for run_id in remaining_ids:

    assert not (BASE / run_id).exists(), (
        f"Existing local worker directory: {run_id}. "
        "Preserve it and review before relaunching."
    )

with open(LOCK, "x") as f:

    json.dump({

        "pid": os.getpid(),

        "allocation_sha256": ALLOCATION_SHA,

        "started_utc":
            datetime.now(timezone.utc).isoformat()

    }, f)

processes = {}

LOGS = BASE / "master_logs"

LOGS.mkdir(exist_ok=True)

finished_ids = []

failures = []

# ------------------------------------------------------------
# 14. Prepare latest recovery state for every run
# ------------------------------------------------------------

try:

    for assignment in assignments:

        run_id = assignment["run_id"]

        remote = assignment["remote"]

        if remote in owned:

            # Prefer the newest V6 remote recovery state.

            with tempfile.TemporaryDirectory(
                dir="/kaggle/working"
            ) as tmp:

                assert download_dataset(
                    remote, tmp
                )

                archive = unique_file(
                    tmp,
                    "checkpoint_bundle.bin"
                )

                restore_archive(

                    archive,

                    assignment,

                    "V6"
                )

        elif assignment["source_completed_epochs"] > 0:

            archive = (

                PREFLIGHT /

                "source_checkpoints" /

                f"{run_id}.zip"
            )

            assert sha(archive) == (
                assignment["source_archive_sha256"]
            )

            restore_archive(

                archive,

                assignment,

                "V5",

                assignment["source_archive_sha256"]
            )

        else:

            assert assignment[
                "source_archive_sha256"
            ] is None

            print(
                "FRESH RUN:", run_id
            )

    print("\nALL FOUR RECOVERY STATES: PREPARED")

    # --------------------------------------------------------
    # 15. Launch one independent worker per physical GPU
    # --------------------------------------------------------

    pending_queues = {

        int(gpu): list(queue)

        for gpu, queue in QUEUES.items()
    }

    def launch_next(gpu):

        if not pending_queues[gpu]:
            return

        run_id = pending_queues[gpu].pop(0)

        assert run_id not in finished_ids

        worker_env = ENV.copy()

        worker_env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        log_path = LOGS / f"{run_id}.log"

        writer = open(
            log_path, "a", buffering=1
        )

        reader = open(
            log_path, "r"
        )

        reader.seek(0, os.SEEK_END)

        process = subprocess.Popen(

            [

                sys.executable,

                str(WORKER_PATH),

                str(BASE),

                str(gpu),

                run_id
            ],

            env=worker_env,

            stdout=writer,

            stderr=subprocess.STDOUT,

            start_new_session=True
        )

        processes[gpu] = {

            "process": process,

            "run_id": run_id,

            "writer": writer,

            "reader": reader,

            "log_path": str(log_path)
        }

        print(

            "\nSTARTED GPU", gpu,

            "|", run_id,

            flush=True
        )

    launch_next(0)
    launch_next(1)

    # Monitor both GPU processes.
    # Completed workers automatically receive their next run.

    while processes:

        for gpu, item in list(processes.items()):

            lines = item["reader"].read()

            if lines:

                for line in lines.splitlines():

                    print(

                        f"[GPU {gpu}] {line}",

                        flush=True
                    )

            rc = item["process"].poll()

            if rc is None:
                continue

            # Read final output after process completion.

            remaining_output = item["reader"].read()

            if remaining_output:

                print(
                    remaining_output,
                    flush=True
                )

            item["writer"].close()
            item["reader"].close()

            run_id = item["run_id"]

            del processes[gpu]

            if rc != 0:

                failures.append({

                    "run_id": run_id,

                    "gpu": gpu,

                    "return_code": rc,

                    "log": item["log_path"]
                })

                print(

                    "WORKER FAILED:",

                    run_id,

                    "| Local artifacts preserved"
                )

                # Do not launch another run on the failed GPU.

                continue

            summary_path = (

                BASE /

                run_id /

                "stage04_summary133.json"
            )

            assert summary_path.is_file()

            summary = json.loads(
                summary_path.read_text()
            )

            assert summary["run_id"] == run_id

            assert summary["training_finished"] is True

            assert summary["remote_checkpoint_verified"]

            assert summary["test_data_accessed"] is False

            finished_ids.append(run_id)

            print("\nTRAINING COMPLETE:", run_id)

            print(

                "OVERALL PROGRESS:",

                26 + len(finished_ids),

                "/ 30"
            )

            launch_next(gpu)

        save_json(

            BASE / "master_progress.json",

            {

                "allocation_sha256": ALLOCATION_SHA,

                "completed_before_v6": 26,

                "completed_v6_runs": finished_ids.copy(),

                "overall_completed":
                    26 + len(finished_ids),

                "active_workers": {

                    str(gpu): item["run_id"]

                    for gpu, item in processes.items()
                },

                "pending_queues": {

                    str(gpu): queue

                    for gpu, queue
                    in pending_queues.items()
                },

                "failures": failures,

                "test_data_accessed": False
            }
        )

        if processes:

            time.sleep(5)

    # --------------------------------------------------------
    # 16. Consolidate four V6 completed run summaries
    # --------------------------------------------------------

    assert not failures, (
        "Worker failure detected. Review master_progress.json"
    )

    assert set(finished_ids) == set(remaining_ids)

    summaries = []

    for run_id in remaining_ids:

        path = (

            BASE /

            run_id /

            "stage04_summary133.json"
        )

        summary = json.loads(
            path.read_text()
        )

        assert summary["training_finished"]

        assert summary["remote_checkpoint_verified"]

        assert summary["test_data_accessed"] is False

        # Re-download and verify final permanent checkpoint.

        assert remote_matches(

            summary["remote_dataset"],

            "checkpoint_bundle.bin",

            summary["remote_archive_sha256"]
        )

        summaries.append(summary)

    CSV_PATH = BASE / "v6_final_training_summary.csv"

    pd.DataFrame(summaries).to_csv(
        CSV_PATH,
        index=False
    )

    final_report = {

        "protocol_sha256": PSHA,

        "allocation_sha256": ALLOCATION_SHA,

        "compatibility_report_sha256": COMPAT_SHA,

        "release_sha256": RELEASE_HASH,

        "release_dataset": RELEASE_HANDLE,

        "completed_before_v6": 26,

        "completed_in_v6": 4,

        "overall_completed": 30,

        "all_definitive_training_finished": True,

        "v6_final_checkpoints_remote_verified": True,

        "results": summaries,

        "formal_stage04_audit_pending": True,

        "fusion_completion_pending": True,

        "test_data_accessed": False
    }

    FINAL = BASE / "v6_final_training_report.json"

    freeze_json(
        FINAL,
        final_report
    )

    FINAL_ARCHIVE = BASE / "v6_final_report_bundle.bin"

    final_members = [

        CSV_PATH,

        FINAL,

        ALLOCATION_PATH
    ]

    if not FINAL_ARCHIVE.exists():

        with zipfile.ZipFile(

            FINAL_ARCHIVE,

            "x",

            zipfile.ZIP_STORED

        ) as z:

            for path in final_members:

                z.writestr(

                    zipfile.ZipInfo(path.name),

                    path.read_bytes()
                )

    with zipfile.ZipFile(FINAL_ARCHIVE) as z:

        for path in final_members:

            assert member_sha(
                z, path.name
            ) == sha(path)

    FINAL_HANDLE = (

        f"{OWNER}/"

        "bi-ede-v6-final-training-report"
    )

    upload_immutable(

        FINAL_HANDLE,

        FINAL_ARCHIVE,

        "BI-EDE V6 Final Training Report"
    )

    print("\n" + "=" * 70)

    print("STATUS: CELL 170K COMPLETE")

    print("DEFINITIVE TRAINING: 30/30")

    print("REMAINING TRAINING: 0")

    print("V6 FINAL CHECKPOINTS: REMOTE VERIFIED")

    print("FINAL TRAINING REPORT: REMOTE VERIFIED")

    print("FORMAL STAGE 04 AUDIT: PENDING")

    print("ENSEMBLE FUSION: PENDING")

    print("FINAL TEST DATA: LOCKED")

    print("RELEASE DATASET:", RELEASE_HANDLE)

    print("FINAL REPORT DATASET:", FINAL_HANDLE)

    print("REPORT SHA256:", sha(FINAL))

    print("=" * 70)

finally:

    # Stop child process groups if the launcher exits
    # unexpectedly. Preserve all local recovery artifacts.

    for item in processes.values():

        process = item["process"]

        if process.poll() is None:

            try:

                os.killpg(
                    process.pid,
                    signal.SIGTERM
                )

                process.wait(timeout=30)

            except subprocess.TimeoutExpired:

                os.killpg(
                    process.pid,
                    signal.SIGKILL
                )

                process.wait()

            except ProcessLookupError:
                pass

        item["writer"].close()
        item["reader"].close()

    if LOCK.exists():

        LOCK.unlink()
