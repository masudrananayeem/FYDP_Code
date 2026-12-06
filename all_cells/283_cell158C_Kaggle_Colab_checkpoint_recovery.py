# ============================================================
# BI-EDE | Cell 158C
# Kaggle -> Colab checkpoint recovery
# Read-only remote access
# No training | No protocol modification | No test access
# ============================================================

from google.colab import userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import io
import csv
import json
import time
import shutil
import hashlib
import zipfile
import tempfile
import subprocess

import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

PROTOCOL_DIR = ROOT / "definitive_protocol_v1"

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

ALLOCATION_SHA = (
    "767e190c1f848d5f9555c4e06b0d005d"
    "dc9cb7089af8ee41bf9c2e51ef94dd9e"
)

OWNER = "mdmahamudulhanhv"

OUT = ROOT / "stage04_colab_migration_recovery_v1"
OUT.mkdir(parents=True, exist_ok=True)

ARCHIVES = OUT / "archives"
ARCHIVES.mkdir(exist_ok=True)

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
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

def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()

def zip_member_sha(z, name):

    h = hashlib.sha256()

    with z.open(name) as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def atomic_json(path, obj):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(tmp, path)

assert sha(
    PROTOCOL_DIR / "frozen_training_protocol.json"
) == PSHA

print("Frozen protocol: PASS")

# ------------------------------------------------------------
# 2. Frozen Stage 03 gate
# ------------------------------------------------------------

GATE = (
    ROOT /
    "stage04_fusion_completion_v3" /
    "stage03_release_gate.json"
)

assert GATE.is_file(), "Stage 03 gate missing"

gate = json.loads(GATE.read_text())

assert gate["protocol_sha256"] == PSHA
assert gate["stage03_full_gate_passed"] is True
assert len(gate["completed_t1_run_ids"]) == 9
assert gate["test_data_accessed"] is False

GATE_SHA = sha(GATE)

print("Stage 03 release gate: PASS")

# ------------------------------------------------------------
# 3. Frozen registry
# ------------------------------------------------------------

registry = pd.read_csv(
    PROTOCOL_DIR / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

stage04 = registry[
    registry.regime.isin(["T2", "T3", "T4"])
].copy()

assert len(stage04) == 21

short_names = {
    "mobilenet_v3_small": "mobile",
    "efficientnet_b0": "effnet",
    "convnext_tiny": "cnext"
}

configs = {}
handles = {}

for row in stage04.itertuples(index=False):

    config_path = (
        PROTOCOL_DIR /
        "run_configs" /
        f"{row.run_id}.json"
    )

    assert sha(config_path) == row.config_sha256

    cfg = json.loads(config_path.read_text())

    assert cfg["run_id"] == row.run_id
    assert cfg["protocol_sha256"] == PSHA

    configs[row.run_id] = cfg

    handles[row.run_id] = (
        f"{OWNER}/bi-ede-"
        f"{short_names[row.backbone]}-"
        f"{row.regime.lower()}-"
        f"s{row.seed}-v3"
    )

print("Frozen Stage 04 configurations: 21/21 PASS")

# ------------------------------------------------------------
# 4. Kaggle authentication
# ------------------------------------------------------------

ENV = os.environ.copy()

ENV["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

assert ENV["KAGGLE_API_TOKEN"]

if shutil.which("kaggle") is None:

    subprocess.run(
        ["pip", "-q", "install", "kaggle"],
        check=True
    )

print("Kaggle CLI: READY")

def kaggle_command(args, timeout=1800):

    return subprocess.run(
        ["kaggle"] + args,
        env=ENV,
        capture_output=True,
        text=True,
        timeout=timeout
    )

# ------------------------------------------------------------
# 5. Previously verified final archive hashes
# From the last supplied Kaggle training log
# ------------------------------------------------------------

KNOWN_FINAL = {

    "T2__mobilenet_v3_small__seed42":
    "ada8f4e8221912a41104d4515ed8438fb3accddd0bac76332ff2938b46d75c16",

    "T2__mobilenet_v3_small__seed123":
    "c1e7be868865adaaea1b9565a2b98565ce8a361b5f9b85e3afb2abcf21560ce3",

    "T2__mobilenet_v3_small__seed2026":
    "b7d977a5fb35ee6295ba02d93b0f2cfc921573746800295c0659b619c2e0d2d4",

    "T2__efficientnet_b0__seed42":
    "218b7e2bb9ad3eacb0c21f2d9c50273242d197253fe54d26027bb15fe99fe982",

    "T2__efficientnet_b0__seed123":
    "8149218ed788ecfa8cb9c590f6cbbdba9d28726c3e22965b4965f0d5780ddcca",

    "T2__efficientnet_b0__seed2026":
    "0c1d95bbe33fc0c9b4fc2fd6a4dd635763bf9cf574bd7c7e99983427ee58a2a0",

    "T2__convnext_tiny__seed42":
    "cf473ca4de5758b866184bb8b215793598d5cf75a49a58c9f4808201f6cbe275",

    "T2__convnext_tiny__seed123":
    "55ca08ec3387e1d2736d9cfc55763f619096b7885f91f77ea33cace74e009a18",

    "T2__convnext_tiny__seed2026":
    "80a74db51c783817b304c8e2be215360c4bc50b6eccdd6b05c2ff3cb7a94ea74",

    "T3__mobilenet_v3_small__seed42":
    "a83655ef694b259eb7a4c9ccda29b3bbe4fab5d3708a1eeef0277378af24d214",

    "T3__mobilenet_v3_small__seed123":
    "746505b6179535862f124669ec13cbcd7ac921393d2b2a5f286bada4913acc39",

    "T3__efficientnet_b0__seed42":
    "197d9b4a8e481bbf8f9854945da4b2a7d8665e866d503386509c1b1c3b59ec70"
}

# ------------------------------------------------------------
# 6. Owned remote dataset inventory
# ------------------------------------------------------------

owned = set()
page_signatures = set()

for page in range(1, 201):

    response = kaggle_command(
        [
            "datasets", "list",
            "--mine", "--csv",
            "-p", str(page)
        ],
        timeout=120
    )

    assert response.returncode == 0, (
        f"Kaggle inventory failed at page {page}"
    )

    lines = response.stdout.splitlines()

    header_index = next(
        (
            i for i, line in enumerate(lines)
            if line.lower().startswith("ref,")
        ),
        None
    )

    if header_index is None:

        assert (
            "no datasets found" in
            response.stdout.lower()
        ), "Unexpected Kaggle inventory response"

        break

    rows = list(
        csv.DictReader(lines[header_index:])
    )

    refs = tuple(
        row["ref"].strip()
        for row in rows
        if row.get("ref")
    )

    if not refs:
        break

    assert refs not in page_signatures, (
        "Repeated inventory page"
    )

    page_signatures.add(refs)
    owned.update(refs)

else:

    raise RuntimeError(
        "Inventory pagination incomplete"
    )

assert all(
    handles[run_id] in owned
    for run_id in KNOWN_FINAL
), "Previously verified datasets missing"

print("\nOwned Kaggle datasets:", len(owned))

print(
    "Stage 04 checkpoint datasets:",
    sum(h in owned for h in handles.values())
)

# ------------------------------------------------------------
# 7. Verify a downloaded checkpoint archive
# ------------------------------------------------------------

def inspect_archive(path, run_id, config_sha):

    archive_sha = sha(path)

    if run_id in KNOWN_FINAL:

        assert archive_sha == KNOWN_FINAL[run_id], (
            "Previously verified final SHA mismatch"
        )

    with zipfile.ZipFile(path) as z:

        names = z.namelist()

        assert len(names) == len(set(names))

        for name in names:

            p = Path(name)

            assert not p.is_absolute()
            assert ".." not in p.parts

        m = json.loads(
            z.read("backup_manifest.json")
        )

        assert m["run_id"] == run_id
        assert m["protocol_sha256"] == PSHA
        assert m["config_sha256"] == config_sha

        assert m["stage03_gate_sha256"] == GATE_SHA
        assert m["stage04_runner_sha256"] == RUNNER_SHA

        assert m["test_data_accessed"] is False

        assert m["regime"] == configs[run_id]["regime"]

        assert type(m["training_finished"]) is bool

        epochs = int(m["completed_epochs"])

        assert 1 <= epochs <= 25

        hashes = m["artifact_hashes"]
        protected = m["protected_checkpoints"]

        assert len(protected) == 3

        # Verify every archived training artifact.

        for name, expected in hashes.items():

            assert zip_member_sha(
                z, f"run/{name}"
            ) == expected, name

        for name, expected in protected.items():

            assert hashes[name] == expected

        # Verify embedded frozen code and release artifacts.

        assert zip_member_sha(
            z,
            "recovery/definitive_runner_stage04.py"
        ) == RUNNER_SHA

        assert zip_member_sha(
            z,
            "recovery/exclusive_platform_allocation.json"
        ) == ALLOCATION_SHA

        assert zip_member_sha(
            z,
            "recovery/stage03_release_gate.json"
        ) == GATE_SHA

        # Match the actual run configuration.

        saved_config = json.loads(
            z.read("run/config.json")
        )

        assert saved_config == configs[run_id]

        history = pd.read_csv(
            io.BytesIO(
                z.read("run/history.csv")
            )
        )

        assert len(history) == epochs

        assert history["epoch"].astype(int).tolist() == (
            list(range(1, epochs + 1))
        )

        assert "latest.json" in hashes

        assert z.testzip() is None

        if run_id in KNOWN_FINAL:

            assert m["training_finished"] is True

        return {
            "completed_epochs": epochs,
            "training_finished": m["training_finished"],
            "archive_sha256": archive_sha,
            "protected_checkpoints": protected,
            "verified_artifact_count": len(hashes),
            "known_final_hash_matched": (
                run_id in KNOWN_FINAL
            ),
            "runtime": m["runtime"]
        }

# ------------------------------------------------------------
# 8. Download and permanently preserve all available runs
# ------------------------------------------------------------

results = []
failures = []

for row in stage04.itertuples(index=False):

    run_id = row.run_id
    handle = handles[run_id]

    print("\n" + "-" * 60)
    print("RUN:", run_id)

    if handle not in owned:

        print("NO REMOTE CHECKPOINT")

        results.append({
            "run_id": run_id,
            "regime": row.regime,
            "backbone": row.backbone,
            "seed": int(row.seed),
            "remote_dataset": handle,
            "status": "NO_REMOTE_CHECKPOINT",
            "completed_epochs": 0,
            "training_finished": False,
            "next_epoch": 1
        })

        continue

    try:

        with tempfile.TemporaryDirectory(
            dir="/content"
        ) as tmp:

            archive = None

            for attempt in range(1, 5):

                try:

                    response = kaggle_command(
                        [
                            "datasets", "download",
                            handle,
                            "-p", tmp,
                            "--unzip", "-o", "-q"
                        ]
                    )

                    matches = list(
                        Path(tmp).rglob(
                            "checkpoint_bundle.bin"
                        )
                    )

                    if (
                        response.returncode == 0
                        and len(matches) == 1
                    ):

                        archive = matches[0]
                        break

                except subprocess.TimeoutExpired:
                    pass

                print(
                    "Download retry:", attempt
                )

                time.sleep(10 * attempt)

            assert archive is not None, (
                "Remote checkpoint download failed"
            )

            info = inspect_archive(
                archive,
                run_id,
                row.config_sha256
            )

            # Immutable backup name includes epoch and hash.

            destination = ARCHIVES / (
                f"{run_id}"
                f"__epoch{info['completed_epochs']:03d}"
                f"__{info['archive_sha256']}.zip"
            )

            if destination.exists():

                assert sha(destination) == (
                    info["archive_sha256"]
                )

                print("Existing permanent backup: PASS")

            else:

                partial = destination.with_suffix(
                    ".partial"
                )

                shutil.copyfile(
                    archive, partial
                )

                assert sha(partial) == (
                    info["archive_sha256"]
                )

                os.replace(
                    partial, destination
                )

            assert sha(destination) == (
                info["archive_sha256"]
            )

            finished = info["training_finished"]

            status = (
                "TRAINING_COMPLETE"
                if finished
                else "RECOVERABLE_CHECKPOINT"
            )

            record = {
                "run_id": run_id,
                "regime": row.regime,
                "backbone": row.backbone,
                "seed": int(row.seed),
                "remote_dataset": handle,
                "status": status,
                "next_epoch": (
                    None if finished else
                    info["completed_epochs"] + 1
                ),
                "permanent_backup": str(destination),
                **info
            }

            results.append(record)

            print("Completed epochs:",
                  info["completed_epochs"])

            print("Training finished:", finished)

            print("Checkpoint integrity: PASS")
            print("Google Drive read-back: PASS")

            print("Next epoch:",
                  record["next_epoch"])

            print("Archive SHA256:",
                  info["archive_sha256"])

    except Exception as exc:

        failures.append({
            "run_id": run_id,
            "error": str(exc)
        })

        print("RECOVERY FAILED:", str(exc))

    # Save progress after each processed run.

    atomic_json(
        OUT / f"progress_{STAMP}.json",
        {
            "results": results,
            "failures": failures,
            "additional_training": False,
            "test_data_accessed": False
        }
    )

# ------------------------------------------------------------
# 9. Final recovery report
# ------------------------------------------------------------

df = pd.DataFrame(results)

completed = sum(
    r["status"] == "TRAINING_COMPLETE"
    for r in results
)

recoverable = sum(
    r["status"] == "RECOVERABLE_CHECKPOINT"
    for r in results
)

no_remote = sum(
    r["status"] == "NO_REMOTE_CHECKPOINT"
    for r in results
)

overall_completed = 9 + completed

assert completed + recoverable + no_remote + len(
    failures
) == 21

report = {
    "timestamp": STAMP,
    "protocol_sha256": PSHA,
    "stage03_gate_sha256": GATE_SHA,
    "baseline_completed": 9,
    "stage04_completed": completed,
    "overall_completed": overall_completed,
    "remaining_training_runs": 30 - overall_completed,
    "recoverable_incomplete_runs": recoverable,
    "runs_without_remote_checkpoint": no_remote,
    "failures": failures,
    "results": results,
    "full_optimizer_restore_verified": False,
    "cross_platform_compatibility_verified": False,
    "migration_authorized": False,
    "additional_training": False,
    "protocol_modified": False,
    "test_data_accessed": False
}

REPORT_PATH = OUT / f"recovery_report_{STAMP}.json"

atomic_json(REPORT_PATH, report)

CSV_PATH = OUT / f"recovery_registry_{STAMP}.csv"

df.to_csv(CSV_PATH, index=False)

atomic_json(
    OUT / f"recovery_integrity_{STAMP}.json",
    {
        REPORT_PATH.name: sha(REPORT_PATH),
        CSV_PATH.name: sha(CSV_PATH)
    }
)

print("\nRECOVERED RUN STATUS")

print(
    df[
        [
            "run_id",
            "status",
            "completed_epochs",
            "next_epoch"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 60)

print(
    "STATUS:",
    "CELL 158C COMPLETE"
    if not failures
    else "CELL 158C RECOVERY REVIEW REQUIRED"
)

print("OVERALL COMPLETED:", overall_completed, "/ 30")

print(
    "TRAINING COMPLETION:",
    round(overall_completed / 30 * 100, 2), "%"
)

print("RECOVERABLE RUNS:", recoverable)

print("NO REMOTE CHECKPOINT:", no_remote)

print("RECOVERY FAILURES:", len(failures))

print("ADDITIONAL TRAINING: NONE")
print("PROTOCOL MODIFICATION: NONE")
print("TEST DATA: LOCKED")

print("PERMANENT REPORT:", REPORT_PATH)
print("REPORT SHA256:", sha(REPORT_PATH))

print("=" * 60)
