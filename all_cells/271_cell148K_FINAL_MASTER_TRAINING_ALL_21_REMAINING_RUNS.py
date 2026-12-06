# ============================================================
# BI-EDE | Cell 148K
# FINAL MASTER TRAINING - ALL 21 REMAINING RUNS
# Kaggle dual GPU | Automatic checkpoint recovery
# ============================================================

from pathlib import Path
from kaggle_secrets import UserSecretsClient

import os, sys, json, hashlib, zipfile
import shutil, subprocess, tempfile, time
import csv, io, re, platform

import pandas as pd
import kagglehub

# ------------------------------------------------------------
# 1. Frozen research identities
# ------------------------------------------------------------

OWNER = "mdmahamudulhanhv"

BASE = Path("/kaggle/working/BI-EDE_Master_V3")
MASTER = BASE / "master"

BASE.mkdir(exist_ok=True)
MASTER.mkdir(exist_ok=True)

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
)

PSHA = "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"

ASHA = "767e190c1f848d5f9555c4e06b0d005ddc9cb7089af8ee41bf9c2e51ef94dd9e"

MSHA = "b7adaaff8966ba05b306ccff1bcee0d73a001901e591031ab0eec999b7c0d66c"

WSHA = "03697727eab92df08f710f042f8b7182d8b304f805f322d5c408cdd617ed30fc"

RSHA = "bfd4fb5e291df9d202e841923bd329103d7c5815eda6206d6e5f0cee8a75ef37"

PREFLIGHT_SHA = "bc14f73958a847bd82fe29c6fabdaa797816259ab53768be2c40d42915ce366d"

RECOVERY_SHA = "e0b1c123a1073c95cb662b1958a5619e2ba367b605128318347913ccac2fded5"

MASTER_HANDLE = (
    f"{OWNER}/bi-ede-stage04-master-transfer-v3"
)

RELEASE_HANDLE = (
    f"{OWNER}/bi-ede-stage03-release-v3"
)

# Supervisor approval reported by the researcher
# in the current conversation.

APPROVAL = {
    "researcher_reported_supervisor_approval": True,
    "approval_date": "2026-12-01",
    "researcher_confirmation": "migration approved",
    "independently_verified": False,
    "approved_change": (
        "All 21 remaining Stage 04 runs on Kaggle"
    ),
    "completed_baselines_retained": True,
    "cross_platform_training_resume": False,
    "mobile_platform_confound_disclosed": True
}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def readj(p):
    return json.loads(Path(p).read_text())

def savej(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, p)

def extract(z, member, destination, expected):

    destination = Path(destination)

    assert not member.startswith("/")
    assert ".." not in Path(member).parts

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    if not destination.exists():

        tmp = destination.with_name(
            destination.name + ".copying"
        )

        with z.open(member) as src:
            with open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)

        assert sha(tmp) == expected

        os.replace(tmp, destination)

    assert sha(destination) == expected, destination

def fetch(handle, filename, destination, expected=None):

    destination = Path(destination)

    if destination.exists():

        if expected is not None:
            assert sha(destination) == expected

        return destination

    for attempt in range(12):

        with tempfile.TemporaryDirectory() as tmp:

            result = subprocess.run(
                [
                    "kaggle", "datasets", "download",
                    handle,
                    "-p", tmp,
                    "--unzip", "-o", "-q"
                ],
                capture_output=True,
                text=True,
                timeout=600
            )

            matches = list(
                Path(tmp).rglob(filename)
            )

            if result.returncode == 0 and len(matches) == 1:

                if expected is not None:
                    assert sha(matches[0]) == expected

                destination.parent.mkdir(
                    parents=True, exist_ok=True
                )

                temp = destination.with_name(
                    destination.name + ".copying"
                )

                shutil.copy2(matches[0], temp)

                assert sha(temp) == sha(matches[0])

                os.replace(temp, destination)

                return destination

        print(
            "Download retry:", handle, attempt + 1,
            flush=True
        )

        time.sleep(15)

    raise RuntimeError(f"Download failed: {handle}")

# ------------------------------------------------------------
# 2. Authenticated remote dataset inventory
# ------------------------------------------------------------

def inventory():

    owned = set()
    seen = set()

    for page in range(1, 501):

        response = subprocess.run(
            [
                "kaggle", "datasets", "list",
                "--mine", "--csv",
                "--page", str(page)
            ],
            capture_output=True,
            text=True,
            timeout=120
        )

        assert response.returncode == 0, response.stderr

        lines = [
            line.strip()
            for line in response.stdout.lstrip(
                "\ufeff"
            ).splitlines()
            if line.strip()
            and not line.lower().startswith("warning:")
        ]

        if not lines:
            break

        if all(
            re.fullmatch(
                r"no datasets found[.!]?",
                line,
                flags=re.IGNORECASE
            )
            for line in lines
        ):
            break

        reader = csv.DictReader(
            io.StringIO("\n".join(lines)),
            skipinitialspace=True
        )

        fields = {
            re.sub(r"[^a-z0-9]", "", x.lower()): x
            for x in (reader.fieldnames or [])
        }

        key = next(
            (
                fields[k]
                for k in ["ref", "datasetref", "reference"]
                if k in fields
            ),
            None
        )

        assert key is not None, lines[:5]

        rows = list(reader)

        if not rows:
            break

        refs = frozenset(
            r[key].strip() for r in rows
        )

        assert all(
            re.fullmatch(
                r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
                ref
            )
            for ref in refs
        )

        assert refs not in seen

        seen.add(refs)
        owned.update(refs)

    else:
        raise RuntimeError("Incomplete remote inventory")

    assert MASTER_HANDLE in owned

    assert (
        f"{OWNER}/bi-ede-effnet-t1-s42-definitive-v2"
        in owned
    )

    return owned

owned = inventory()

print(
    "Authenticated private inventory: PASS",
    len(owned),
    flush=True
)

# ------------------------------------------------------------
# 3. Recover immutable master package
# ------------------------------------------------------------

archive = fetch(
    MASTER_HANDLE,
    "master_bundle.bin",
    BASE / "master_bundle.zip",
    MSHA
)

with zipfile.ZipFile(archive) as z:

    integrity = json.loads(z.read("integrity.json"))

    for name, expected in integrity.items():

        extract(
            z, name, MASTER / name, expected
        )

assert sha(MASTER / "worker133.py") == WSHA

assert sha(
    MASTER / "exclusive_platform_allocation.json"
) == ASHA

assert sha(
    MASTER / "definitive_runner_stage04.py"
) == RSHA

for name in [
    "worker133.py",
    "queue133.json",
    "exclusive_platform_allocation.json",
    "definitive_runner_stage04.py"
]:

    destination = BASE / name

    if not destination.exists():
        shutil.copy2(MASTER / name, destination)

    assert sha(destination) == sha(MASTER / name)

queue = readj(BASE / "queue133.json")
allocation = readj(
    BASE / "exclusive_platform_allocation.json"
)

assignments = queue["assignments"]

assert len(assignments) == 21

assert len({
    a["run_id"] for a in assignments
}) == 21

assert len({
    a["remote"] for a in assignments
}) == 21

assert queue["protocol_sha256"] == PSHA
assert queue["allocation_sha256"] == ASHA

assert all(
    a["run_id"] in allocation["kaggle_run_ids"]
    and a["run_id"] not in allocation["colab_run_ids"]
    for a in assignments
)

print("Master worker and allocation: PASS")

# ------------------------------------------------------------
# 4. Resolve frozen development inputs
# ------------------------------------------------------------

slugs = [
    "bi-ede-definitive-training-transfer",
    "bi-ede-source-development",
    "bi-ede-stage02-mask-recovery",
    "bi-ede-stage02-development-release",
    "bi-ede-exact-validation-cache"
]

roots = {}

for slug in slugs:

    path = Path(
        f"/kaggle/input/datasets/{OWNER}/{slug}"
    )

    if not path.is_dir():

        path = Path(kagglehub.dataset_download(
            f"{OWNER}/{slug}/versions/1"
        ))

    assert path.is_dir()

    roots[slug] = path

def remap(obj):

    if isinstance(obj, dict):
        return {
            k: remap(v) for k, v in obj.items()
        }

    if isinstance(obj, list):
        return [remap(v) for v in obj]

    if isinstance(obj, str):

        for slug, root in roots.items():

            prefix = (
                f"/kaggle/input/datasets/{OWNER}/{slug}"
            )

            if obj == prefix or obj.startswith(prefix + "/"):

                return str(root) + obj[len(prefix):]

    return obj

S = remap(
    readj(MASTER / "worker_settings_template.json")
)

PROTO = Path(S["protocol_root"])

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = readj(
    PROTO / "frozen_training_protocol.json"
)

registry = pd.read_csv(
    PROTO / "run_registry.csv"
)

assert len(registry) == 30

baseline_ids = sorted(
    registry.loc[registry.regime == "T1", "run_id"]
)

assert len(baseline_ids) == 9

assert {
    a["run_id"] for a in assignments
} == set(
    registry.loc[
        registry.regime.isin(["T2", "T3", "T4"]),
        "run_id"
    ]
)

for name, path in S["inputs"].items():

    assert sha(Path(path)) == (
        protocol["input_artifacts"][name]["sha256"]
    ), name

for entry in S["weights_by_backbone"].values():

    assert sha(Path(entry["path"])) == entry["sha256"]

for a in assignments:

    row = registry.loc[
        registry.run_id == a["run_id"]
    ].iloc[0]

    assert sha(
        PROTO / row.config_path
    ) == row.config_sha256

    assert row.config_sha256 == a["config_sha256"]

print("Frozen inputs and all 21 configurations: PASS")

# ------------------------------------------------------------
# 5. Recover preflight evidence
# ------------------------------------------------------------

preflight_path = BASE / "master_preflight_report.json"

if not preflight_path.exists():

    assert RELEASE_HANDLE in owned, (
        "Original Cell 147K report unavailable. "
        "Recover its permanent release evidence."
    )

    fetch(
        RELEASE_HANDLE,
        preflight_path.name,
        preflight_path,
        PREFLIGHT_SHA
    )

assert sha(preflight_path) == PREFLIGHT_SHA

preflight = readj(preflight_path)

assert preflight["gpu_smoke_cases_passed"] == 7
assert preflight["verified_queue_configs"] == 21
assert preflight["matched_t2_t3_inputs"] is True
assert preflight["definitive_training_epochs"] == 0
assert preflight["test_data_accessed"] is False

recovery_path = BASE / "fresh_gpu_recovery_report.json"

fetch(
    f"{OWNER}/bi-ede-stage03-fresh-gpu-recovery-v3",
    recovery_path.name,
    recovery_path,
    RECOVERY_SHA
)

recovery = readj(recovery_path)

assert recovery["verified_runs"] == 6
assert recovery["verified_epochs"] == 66
assert recovery["additional_training_epochs"] == 0
assert recovery["test_data_accessed"] is False

# Verify actual runtime in an isolated process.

probe = subprocess.check_output(
    [
        sys.executable, "-c",
        """
import json, platform
import torch, torchvision, numpy, PIL

print(json.dumps({
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "numpy": numpy.__version__,
    "pillow": PIL.__version__,
    "gpu_count": torch.cuda.device_count(),
    "cuda": torch.version.cuda,
    "gpu_names": [
        torch.cuda.get_device_name(i)
        for i in range(torch.cuda.device_count())
    ]
}))
"""
    ],
    text=True
)

runtime = json.loads(probe.strip().splitlines()[-1])

assert runtime["gpu_count"] == 2

assert all(
    "T4" in name for name in runtime["gpu_names"]
)

for key, expected in preflight["runtime"].items():

    assert runtime[key] == expected, (
        key, runtime[key], expected
    )

print("GPU environment matches preflight: PASS")

# ------------------------------------------------------------
# 6. Revised Stage 03 release
# ------------------------------------------------------------

prep = readj(
    MASTER / "preparation_report.json"
)

assert prep["baseline_runs"] == 9
assert prep["baseline_epochs"] == 94
assert prep["baseline_fusion_predictions"] == 15696
assert prep["baseline_fusion_weight_sets"] == 6
assert prep["master_queue_runs"] == 21
assert prep["test_data_accessed"] is False

science = pd.read_csv(
    MASTER / "baseline_scientific_review.csv"
)

assert len(science) == 9
assert science.epochs.sum() == 94

assert set(science.run_id) == set(baseline_ids)

assert science[
    "early_stopping_verified_previously"
].all()

fusion = readj(MASTER / "T1_fusion_weights.json")

assert len(fusion) == 6

gate = {
    "protocol_sha256": PSHA,
    "allocation_sha256": ASHA,
    "master_transfer_sha256": MSHA,
    "stage03_full_gate_passed": True,
    "gate_scope": (
        "Stage 03 under the revised approved protocol"
    ),
    "completed_t1_run_ids": baseline_ids,
    "completed_t1_runs": 9,
    "baseline_epochs": 94,
    "baseline_fusion_predictions": 15696,
    "baseline_fusion_weight_sets": 6,
    "baseline_artifact_reviews": 9,
    "fresh_gpu_recovery_runs": 9,
    "fresh_gpu_recovery_sha256": RECOVERY_SHA,
    "previous_convnext_recovery_report_sha256": (
        "e2452b5d652c9d913b710d4c0e4b6566b"
        "f8a00372ac1991e3c66f20142618e52"
    ),
    "master_preflight_sha256": PREFLIGHT_SHA,
    "master_gpu_smoke_cases": 7,
    "scientific_review_sha256": sha(
        MASTER / "baseline_scientific_review.csv"
    ),
    "fusion_weights_sha256": sha(
        MASTER / "T1_fusion_weights.json"
    ),
    "scientific_review_completed": True,
    "scientific_review_findings": {
        "all_baselines_overfitting_signal": True,
        "mobile_high_seed_variability": True,
        "mobile_low_disease_recall": True,
        "all_frozen_seeds_retained": True,
        "no_posthoc_baseline_retuning": True,
        "primary_uniform_ensemble_retained": True,
        "secondary_weighted_fusion_only": True
    },
    "platform_migration_approval": APPROVAL,
    "limitations": [
        "MobileNet T1 trained on Colab; T2/T3 on Kaggle.",
        "Runtime difference is a potential confound.",
        "Cross-platform training equivalence not established.",
        "CPU/GPU fusion numerical equivalence not established.",
        "Fresh checkpoint restoration is not next-epoch replay.",
        "Earlier Stage 01/02 limitations remain documented.",
        "Synthetic challenge performance is not field-test evidence."
    ],
    "test_data_accessed": False
}

GATE = BASE / "stage03_release_gate.json"

if GATE.exists():

    assert readj(GATE) == gate

else:

    savej(GATE, gate)

GSHA = sha(GATE)

S["stage04_runner_path"] = str(
    BASE / "definitive_runner_stage04.py"
)

S["stage03_gate_path"] = str(GATE)
S["stage03_gate_sha256"] = GSHA

savej(BASE / "worker_settings.json", S)

print("Revised Stage 03 scientific release: PASS")
print("Stage 03 gate SHA256:", GSHA)

# ------------------------------------------------------------
# 7. Permanent release backup before training
# ------------------------------------------------------------

release_files = [
    GATE,
    preflight_path,
    recovery_path
]

if RELEASE_HANDLE not in owned:

    with tempfile.TemporaryDirectory() as tmp:

        folder = Path(tmp)

        for p in release_files:

            shutil.copy2(p, folder / p.name)

        savej(
            folder / "dataset-metadata.json",
            {
                "title": "BI-EDE Stage03 Release V3",
                "id": RELEASE_HANDLE,
                "licenses": [{"name": "other"}]
            }
        )

        response = subprocess.run(
            [
                "kaggle", "datasets", "create",
                "-p", str(folder)
            ],
            timeout=300
        )

        print(
            "Release upload exit code:",
            response.returncode
        )

with tempfile.TemporaryDirectory() as tmp:

    for p in release_files:

        fetch(
            RELEASE_HANDLE,
            p.name,
            Path(tmp) / p.name,
            sha(p)
        )

print("Permanent Stage 03 release: VERIFIED")

# ------------------------------------------------------------
# 8. Prevent concurrent launchers
# ------------------------------------------------------------

LOCK = BASE / ".master_launcher_active"

assert not LOCK.exists(), (
    "Existing launcher lock. "
    "Do not start a duplicate training session."
)

LOCK.mkdir()

savej(
    LOCK / "owner.json",
    {
        "pid": os.getpid(),
        "gate_sha256": GSHA
    }
)

active = {}

# ------------------------------------------------------------
# 9. Automatic remote checkpoint recovery
# ------------------------------------------------------------

def recover_assignment(a, owned):

    rid = a["run_id"]

    worker = BASE / a["worker_dir"]

    run = worker / "definitive_runs" / rid

    receipts = worker / "remote_receipts"

    worker.mkdir(exist_ok=True)
    receipts.mkdir(exist_ok=True)

    assert not (
        worker / "definitive_runs/.active_writer"
    ).exists(), f"Stale worker lock: {rid}"

    local_receipts = [
        readj(p)
        for p in sorted(receipts.glob("epoch_*.json"))
    ]

    if a["remote"] not in owned:

        assert not local_receipts

        if not (run / "latest.json").exists():

            assert not list(run.glob("*.pth"))
            assert not (run / "history.csv").exists()

        print(
            rid, "| No remote checkpoint",
            flush=True
        )

        return

    with tempfile.TemporaryDirectory() as tmp:

        backup = fetch(
            a["remote"],
            "checkpoint_bundle.bin",
            Path(tmp) / "checkpoint_bundle.bin"
        )

        remote_sha = sha(backup)

        with zipfile.ZipFile(backup) as z:

            assert z.testzip() is None

            m = json.loads(
                z.read("backup_manifest.json")
            )

            assert m["run_id"] == rid
            assert m["protocol_sha256"] == PSHA
            assert m["config_sha256"] == a["config_sha256"]
            assert m["stage03_gate_sha256"] == GSHA
            assert m["stage04_runner_sha256"] == RSHA
            assert m["regime"] == a["regime"]
            assert m["test_data_accessed"] is False

            for name, expected in {
                "worker133.py": WSHA,
                "queue133.json": sha(BASE / "queue133.json"),
                "exclusive_platform_allocation.json": ASHA,
                "definitive_runner_stage04.py": RSHA,
                "stage03_release_gate.json": GSHA
            }.items():

                assert hashlib.sha256(
                    z.read(f"recovery/{name}")
                ).hexdigest() == expected

            epoch = int(m["completed_epochs"])

            assert 1 <= epoch <= 25
            assert len(m["protected_checkpoints"]) == 3

            for name, expected in m[
                "protected_checkpoints"
            ].items():

                assert m["artifact_hashes"][name] == expected

            # Verify the archived bytes independently.

            for name, expected in m[
                "artifact_hashes"
            ].items():

                h = hashlib.sha256()

                with z.open(f"run/{name}") as f:

                    for block in iter(
                        lambda: f.read(1048576), b""
                    ):
                        h.update(block)

                assert h.hexdigest() == expected

            if (run / "latest.json").exists():

                # Keep newer valid local checkpoints.
                # Never replace them silently.

                prior = max(
                    local_receipts,
                    key=lambda x: x["completed_epochs"],
                    default=None
                )

                if prior is not None:

                    assert prior["completed_epochs"] <= epoch

                if (
                    prior is not None
                    and prior["completed_epochs"] == epoch
                ):

                    assert prior[
                        "remote_archive_sha256"
                    ] == remote_sha

                else:

                    # Remote upload may have succeeded
                    # immediately before interruption.

                    pending = (
                        worker
                        / f"upload_epoch_{epoch:04d}"
                        / "checkpoint_bundle.bin"
                    )

                    assert pending.exists(), (
                        "Remote/local receipt conflict", rid
                    )

                    assert sha(pending) == remote_sha

                    for name, expected in m[
                        "protected_checkpoints"
                    ].items():

                        assert sha(run / name) == expected

            else:

                assert not list(run.glob("*.pth"))
                assert not (run / "history.csv").exists()

                # Fresh-session restoration.
                # Restore the remote checkpoint, not epoch 0.

                for name, expected in m[
                    "artifact_hashes"
                ].items():

                    extract(
                        z,
                        f"run/{name}",
                        run / name,
                        expected
                    )

                savej(
                    worker / "runtime_133.json",
                    m["runtime"]
                )

            receipt = {
                "run_id": rid,
                "completed_epochs": epoch,
                "remote_dataset": a["remote"],
                "remote_archive_sha256": remote_sha,
                "remote_checkpoint_verified": True,
                "protected_checkpoints": m[
                    "protected_checkpoints"
                ],
                "training_finished": m["training_finished"],
                "runtime": m["runtime"]
            }

            savej(
                receipts / f"epoch_{epoch:04d}.json",
                receipt
            )

    print(
        rid,
        "| Verified remote recovery:",
        epoch,
        "| Finished:", m["training_finished"],
        flush=True
    )

# ------------------------------------------------------------
# 10. Dual-GPU automatic worker launcher
# ------------------------------------------------------------

LOGS = BASE / "master_logs"
LOGS.mkdir(exist_ok=True)

summaries = []
failed = []

def launch(a, gpu):

    rid = a["run_id"]

    env = os.environ.copy()

    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    log_path = LOGS / f"{rid}.log"

    log = open(log_path, "a", buffering=1)

    offset = log_path.stat().st_size

    process = subprocess.Popen(
        [
            sys.executable, "-u",
            str(BASE / "worker133.py"),
            str(BASE),
            str(gpu),
            rid
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT
    )

    active[gpu] = {
        "assignment": a,
        "process": process,
        "log": log,
        "log_path": log_path,
        "offset": offset
    }

    print(
        "\nSTARTED GPU", gpu, "|", rid,
        flush=True
    )

def stream(gpu, item):

    with open(
        item["log_path"],
        "r",
        errors="replace"
    ) as f:

        f.seek(item["offset"])

        data = f.read()

        item["offset"] = f.tell()

    if data.strip():

        print(
            f"\n[GPU {gpu} | "
            f"{item['assignment']['run_id']}]\n"
            + data,
            flush=True
        )

def progress():

    savej(
        BASE / "master_progress.json",
        {
            "planned_stage04_runs": 21,
            "finished_stage04_runs": len(summaries),
            "finished_total_definitive_runs": (
                9 + len(summaries)
            ),
            "active": {
                str(gpu): item[
                    "assignment"
                ]["run_id"]
                for gpu, item in active.items()
            },
            "failures": failed,
            "completed_runs": summaries,
            "test_data_accessed": False
        }
    )

def execute_group(group):

    pending = list(group)

    while pending or active:

        if not failed:

            for gpu in [0, 1]:

                if gpu not in active and pending:

                    a = pending.pop(0)

                    launch(a, gpu)

        for gpu, item in list(active.items()):

            stream(gpu, item)

            code = item["process"].poll()

            if code is None:
                continue

            stream(gpu, item)

            item["log"].close()

            a = item["assignment"]

            rid = a["run_id"]

            if code != 0:

                failed.append({
                    "run_id": rid,
                    "gpu": gpu,
                    "exit_code": code,
                    "log": str(item["log_path"])
                })

                print(
                    "WORKER FAILED:", rid,
                    flush=True
                )

            else:

                path = (
                    BASE / a["worker_dir"]
                    / "stage04_summary133.json"
                )

                report = readj(path)

                assert report["run_id"] == rid
                assert report["training_finished"] is True
                assert report["remote_checkpoint_verified"] is True
                assert report["test_data_accessed"] is False

                report["backbone"] = a["backbone"]
                report["regime"] = a["regime"]

                summaries.append(report)

                print(
                    "\nFINISHED:", rid,
                    "| Stage 04:",
                    f"{len(summaries)}/21",
                    "| Overall:",
                    f"{9+len(summaries)}/30",
                    flush=True
                )

            del active[gpu]

            progress()

        if failed and not active:

            raise RuntimeError(
                "Worker failure. Existing checkpoints preserved."
            )

        if pending or active:

            progress()
            time.sleep(20)

# ------------------------------------------------------------
# 11. Run all remaining experiments automatically
# ------------------------------------------------------------

try:

    owned = inventory()

    print("\nChecking remote recovery for all 21 runs")

    for a in assignments:

        recover_assignment(a, owned)

    print("\n" + "=" * 65)
    print("STARTING ALL REMAINING DEFINITIVE TRAINING")
    print("T2: 9 runs | T3: 9 runs | T4: 3 runs")
    print("Physical GPUs: 2")
    print("Backup interval: 3 epochs + final epoch")
    print("Test data: LOCKED")
    print("=" * 65)

    for regime in ["T2", "T3", "T4"]:

        group = [
            a for a in assignments
            if a["regime"] == regime
        ]

        expected = 3 if regime == "T4" else 9

        assert len(group) == expected

        print(
            "\nSTARTING REGIME:", regime,
            "| Runs:", expected,
            flush=True
        )

        execute_group(group)

        done = [
            r for r in summaries
            if r["regime"] == regime
        ]

        assert len(done) == expected

        print(
            "REGIME COMPLETE:", regime,
            flush=True
        )

    assert len(summaries) == 21

    assert len({
        r["run_id"] for r in summaries
    }) == 21

    df = pd.DataFrame(summaries)

    df.to_csv(
        BASE / "stage04_final_training_summary.csv",
        index=False
    )

    final = {
        "protocol_sha256": PSHA,
        "allocation_sha256": ASHA,
        "stage03_gate_sha256": GSHA,
        "baseline_runs": 9,
        "stage04_runs": 21,
        "total_definitive_runs": 30,
        "baseline_epochs": 94,
        "stage04_epochs": int(df.completed_epochs.sum()),
        "total_definitive_epochs": (
            94 + int(df.completed_epochs.sum())
        ),
        "permanent_remote_checkpoints_verified": 21,
        "all_training_finished": True,
        "stage04_formal_artifact_review_pending": True,
        "stage04_fusion_inference_pending": True,
        "test_data_accessed": False,
        "runs": summaries
    }

    savej(
        BASE / "stage04_final_training_summary.json",
        final
    )

    # Permanent consolidated training-summary backup.

    summary_handle = (
        f"{OWNER}/bi-ede-stage04-final-training-v3"
    )

    summary_files = [
        BASE / "stage04_final_training_summary.csv",
        BASE / "stage04_final_training_summary.json"
    ]

    if summary_handle not in inventory():

        with tempfile.TemporaryDirectory() as tmp:

            folder = Path(tmp)

            for p in summary_files:

                shutil.copy2(p, folder / p.name)

            savej(
                folder / "dataset-metadata.json",
                {
                    "title": (
                        "BI-EDE Stage04 Final Training V3"
                    ),
                    "id": summary_handle,
                    "licenses": [{"name": "other"}]
                }
            )

            subprocess.run(
                [
                    "kaggle", "datasets", "create",
                    "-p", str(folder)
                ],
                timeout=300
            )

    with tempfile.TemporaryDirectory() as tmp:

        for p in summary_files:

            fetch(
                summary_handle,
                p.name,
                Path(tmp) / p.name,
                sha(p)
            )

    print("\n" + "=" * 65)
    print("ALL DEFINITIVE TRAINING FINISHED")
    print("T1: 9/9")
    print("T2: 9/9")
    print("T3: 9/9")
    print("T4: 3/3")
    print("TOTAL: 30/30")
    print("REMOTE CHECKPOINTS: VERIFIED")
    print("FINAL TRAINING SUMMARY: PERMANENT BACKUP PASS")
    print("STAGE 04 ARTIFACT AND FUSION REVIEW: PENDING")
    print("TEST DATA: LOCKED")
    print("=" * 65)

    print(
        df[[
            "regime",
            "backbone",
            "seed",
            "completed_epochs",
            "best_challenge_nll",
            "challenge_macro_f1"
        ]].to_string(index=False)
    )

    progress()

finally:

    # Never remove the launcher lock while any
    # worker process is still running.

    alive = [
        item for item in active.values()
        if item["process"].poll() is None
    ]

    if not alive:

        for item in active.values():

            if not item["log"].closed:
                item["log"].close()

        if LOCK.exists():
            shutil.rmtree(LOCK)

    else:

        print(
            "Active workers remain. "
            "Launcher lock preserved. "
            "Do not start another launcher."
        )
