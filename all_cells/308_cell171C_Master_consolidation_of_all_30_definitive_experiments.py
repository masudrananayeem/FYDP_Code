# ============================================================
# BI-EDE | Cell 171C
# Master consolidation of all 30 definitive experiments
# CPU only | No retraining | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import zipfile
import shutil
import tempfile
import subprocess
import importlib.util

import pandas as pd

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "master_checkpoint_consolidation_v1"
ARCHIVES = OUT / "archives"
EVIDENCE = OUT / "evidence"

for folder in [OUT, ARCHIVES, EVIDENCE]:
    folder.mkdir(parents=True, exist_ok=True)

PSHA = "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"

GATE_SHA = "06f1846e0f6fa1d78a3e84b56c2fc2d4b22ec70a081c39fb851164a211da7e79"

RUNNER_SHA = "bfd4fb5e291df9d202e841923bd329103d7c5815eda6206d6e5f0cee8a75ef37"

V4_SHA = "5f2d114ac807b24cdcaf6f9c99874c6fab7b949fea16e3362d2475050b525e61"

V5_SHA = "8457583a67d5d69c95184323946a47afdf98ee67bfae11d1b6fc13fb03a5c321"

V6_SHA = "738dfa94774d2e0cb240bc89fe32e61298b2ce9347648acad65052923bc3ee34"

V6_RELEASE_SHA = "03921f665fefb6daac41b7f8a10df1d4f9774e6927f202482f58ace50c6ab9df"

V6_REPORT_SHA = "d41cd06af67d9c9a163c0c0ccc330097678786bbc6e6313027822b10b26f30a1"

V5_INVENTORY_SHA = "ed7e39ffa4515861e795ae5618be1323eab2a8df912c5a4e06ba17bc6aaa72ee"

OWNER1 = "mdmahamudulhanhv"
OWNER2 = "adib164"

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

def member_sha(z, name):
    h = hashlib.sha256()
    with z.open(name) as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def save_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(obj, indent=2, default=str)
    )
    os.replace(tmp, path)
    assert json.loads(path.read_text()) == obj

def verified_copy(source, destination, expected):

    source = Path(source)
    destination = Path(destination)

    assert sha(source) == expected

    if destination.exists():
        assert sha(destination) == expected
        return destination

    partial = destination.with_suffix(".partial")

    shutil.copyfile(source, partial)

    assert sha(partial) == expected

    os.replace(partial, destination)

    assert sha(destination) == expected

    return destination

# ------------------------------------------------------------
# 2. Verify frozen research protocol
# ------------------------------------------------------------

PROTO = ROOT / "definitive_protocol_v1"

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

configs = {}

for row in registry.itertuples(index=False):

    path = PROTO / "run_configs" / (
        row.run_id + ".json"
    )

    assert sha(path) == row.config_sha256

    configs[row.run_id] = {
        "config": json.loads(path.read_text()),
        "sha256": row.config_sha256
    }

print("Frozen protocol: PASS")
print("Frozen configurations: 30/30 PASS")

# ------------------------------------------------------------
# 3. Original Kaggle account authentication
# ------------------------------------------------------------

ENV = os.environ.copy()

ENV.pop("KAGGLE_USERNAME", None)
ENV.pop("KAGGLE_KEY", None)

ENV["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

assert ENV["KAGGLE_API_TOKEN"]

if shutil.which("kaggle") is None:
    subprocess.run(
        [
            sys.executable, "-m", "pip",
            "install", "-q", "kaggle"
        ],
        check=True
    )

def download(handle, filename, folder):

    response = subprocess.run(
        [
            "kaggle", "datasets", "download",
            handle,
            "-p", str(folder),
            "--unzip", "-o", "-q"
        ],
        env=ENV,
        capture_output=True,
        text=True,
        timeout=1800
    )

    if response.returncode != 0:
        raise RuntimeError(
            f"Dataset download failed: {handle}\n"
            + response.stderr[-1500:]
        )

    matches = list(
        Path(folder).rglob(filename)
    )

    assert len(matches) == 1, (
        f"Missing or ambiguous payload: {handle}"
    )

    return matches[0]

print("Original Kaggle authentication: READY")

# ------------------------------------------------------------
# 4. Recover permanent V6 release and final report
# ------------------------------------------------------------

with tempfile.TemporaryDirectory(
    dir="/content"
) as tmp:

    release = download(
        f"{OWNER2}/bi-ede-v6-training-release-ed7e39ff",
        "v6_release_bundle.bin",
        tmp
    )

    assert sha(release) == V6_RELEASE_SHA

    verified_copy(
        release,
        EVIDENCE / "v6_release_bundle.bin",
        V6_RELEASE_SHA
    )

with tempfile.TemporaryDirectory(
    dir="/content"
) as tmp:

    report_bundle = download(
        f"{OWNER2}/bi-ede-v6-final-training-report",
        "v6_final_report_bundle.bin",
        tmp
    )

    with zipfile.ZipFile(report_bundle) as z:

        assert member_sha(
            z, "v6_final_training_report.json"
        ) == V6_REPORT_SHA

        assert member_sha(
            z, "exclusive_platform_allocation.json"
        ) == V6_SHA

        final_v6 = json.loads(
            z.read("v6_final_training_report.json")
        )

        assert final_v6["protocol_sha256"] == PSHA
        assert final_v6["allocation_sha256"] == V6_SHA
        assert final_v6["release_sha256"] == V6_RELEASE_SHA

        assert final_v6["overall_completed"] == 30
        assert final_v6["completed_in_v6"] == 4

        assert final_v6[
            "all_definitive_training_finished"
        ] is True

        assert final_v6["test_data_accessed"] is False

        for name in [
            "v6_final_training_report.json",
            "v6_final_training_summary.csv",
            "exclusive_platform_allocation.json"
        ]:

            raw = z.read(name)

            destination = EVIDENCE / name

            if destination.exists():
                assert destination.read_bytes() == raw
            else:
                destination.write_bytes(raw)

            assert destination.read_bytes() == raw

    verified_copy(
        report_bundle,
        EVIDENCE / "v6_final_report_bundle.bin",
        sha(report_bundle)
    )

assert len(final_v6["results"]) == 4

print("V6 release access: PASS")
print("V6 final report access: PASS")
print("Permanent Drive report backup: PASS")

# ------------------------------------------------------------
# 5. Stage 04 archive integrity inspection
# ------------------------------------------------------------

def inspect_archive(
    path,
    run_id,
    epochs,
    expected_sha,
    allocation_sha=None
):

    path = Path(path)

    assert sha(path) == expected_sha

    with zipfile.ZipFile(path) as z:

        assert len(z.namelist()) == len(
            set(z.namelist())
        )

        manifest = json.loads(
            z.read("backup_manifest.json")
        )

        assert manifest["run_id"] == run_id
        assert manifest["protocol_sha256"] == PSHA

        assert manifest["config_sha256"] == (
            configs[run_id]["sha256"]
        )

        assert manifest["stage04_runner_sha256"] == (
            RUNNER_SHA
        )

        assert manifest["stage03_gate_sha256"] == (
            GATE_SHA
        )

        assert manifest["completed_epochs"] == epochs
        assert manifest["training_finished"] is True
        assert manifest["test_data_accessed"] is False

        if allocation_sha is not None:
            assert manifest["allocation_sha256"] == (
                allocation_sha
            )

        hashes = manifest["artifact_hashes"]

        protected = manifest["protected_checkpoints"]

        assert len(protected) == 3

        for name, expected in protected.items():

            assert hashes[name] == expected

        for name, expected in hashes.items():

            relative = Path(name)

            assert not relative.is_absolute()
            assert ".." not in relative.parts

            assert member_sha(
                z, f"run/{name}"
            ) == expected, name

        assert json.loads(
            z.read("run/run_config.json")
        ) == configs[run_id]["config"]

        assert member_sha(
            z, "recovery/definitive_runner_stage04.py"
        ) == RUNNER_SHA

        assert member_sha(
            z, "recovery/stage03_release_gate.json"
        ) == GATE_SHA

        import io

        history = pd.read_csv(
            io.BytesIO(z.read("run/history.csv"))
        )

        assert len(history) == epochs

        assert history.epoch.astype(int).tolist() == (
            list(range(1, epochs + 1))
        )

    return {
        "artifact_count": len(hashes),
        "protected_checkpoints": protected,
        "archive_sha256": expected_sha,
        "runtime": manifest.get("runtime")
    }

records = []
failures = []

def record_failure(run_id, exc):

    failures.append({
        "run_id": run_id,
        "error": repr(exc)
    })

    print("FAILED:", run_id, repr(exc))

# ------------------------------------------------------------
# 6. Recover four new V6 checkpoints
# ------------------------------------------------------------

expected_v6 = {

    "T3__convnext_tiny__seed123": (
        12,
        "94f3ebb1b751243e2670f80bfeb4cd3d7fcb2f6b2c4104b04f3dabbca6011a49"
    ),

    "T3__convnext_tiny__seed2026": (
        11,
        "50472522e82a82e69de809ddb17a31efc87ac85b475ef8b888208f748f36cd00"
    ),

    "T4__efficientnet_b0__seed123": (
        11,
        "f6af89b802453faa4a5696091fc15ba9bf7f46f81f853b62de21fafaa0c1f763"
    ),

    "T4__efficientnet_b0__seed2026": (
        9,
        "c4a6cffbb679490ac6768fc5fd3b297498fa9b26651a4e2f7a2c1ff914004b43"
    )
}

assert {
    r["run_id"] for r in final_v6["results"]
} == set(expected_v6)

for row in final_v6["results"]:

    run_id = row["run_id"]

    try:

        epochs, expected = expected_v6[run_id]

        assert row["completed_epochs"] == epochs
        assert row["remote_archive_sha256"] == expected
        assert row["remote_checkpoint_verified"]
        assert row["training_finished"]

        handle = row["remote_dataset"]

        assert handle.startswith(OWNER2 + "/")

        destination = ARCHIVES / (
            run_id + ".zip"
        )

        if not destination.exists():

            with tempfile.TemporaryDirectory(
                dir="/content"
            ) as tmp:

                path = download(
                    handle,
                    "checkpoint_bundle.bin",
                    tmp
                )

                verified_copy(
                    path,
                    destination,
                    expected
                )

        detail = inspect_archive(
            destination,
            run_id,
            epochs,
            expected,
            V6_SHA
        )

        records.append({
            "run_id": run_id,
            "source": "Kaggle V6",
            "completed_epochs": epochs,
            "archive": str(destination),
            "remote_dataset": handle,
            "integrity_verified": True,
            **detail
        })

        print("V6 PASS:", run_id, "| Epochs:", epochs)

    except Exception as exc:
        record_failure(run_id, exc)

# ------------------------------------------------------------
# 7. Find and reuse existing Kaggle V3 recovery archives
# ------------------------------------------------------------

V3_ROOT = ROOT / (
    "stage04_colab_migration_recovery_v1"
)

V3_ARCHIVE_INDEX = {}

if V3_ROOT.exists():

    for path in V3_ROOT.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix not in {".zip", ".bin"}:
            continue

        try:

            with zipfile.ZipFile(path) as z:

                if "backup_manifest.json" not in z.namelist():
                    continue

                m = json.loads(
                    z.read("backup_manifest.json")
                )

                if m.get("training_finished") is True:

                    V3_ARCHIVE_INDEX.setdefault(
                        m["run_id"], []
                    ).append(path)

        except (zipfile.BadZipFile, KeyError):
            continue

# Exact previously verified V3 archive hashes.

v3_specs = [
    ("T2", "mobilenet_v3_small", 42, 18,
     "ada8f4e8221912a41104d4515ed8438fb3accddd0bac76332ff2938b46d75c16"),

    ("T2", "mobilenet_v3_small", 123, 16,
     "c1e7be868865adaaea1b9565a2b98565ce8a361b5f9b85e3afb2abcf21560ce3"),

    ("T2", "mobilenet_v3_small", 2026, 13,
     "b7d977a5fb35ee6295ba02d93b0f2cfc921573746800295c0659b619c2e0d2d4"),

    ("T2", "efficientnet_b0", 42, 9,
     "218b7e2bb9ad3eacb0c21f2d9c50273242d197253fe54d26027bb15fe99fe982"),

    ("T2", "efficientnet_b0", 123, 11,
     "8149218ed788ecfa8cb9c590f6cbbdba9d28726c3e22965b4965f0d5780ddcca"),

    ("T2", "efficientnet_b0", 2026, 9,
     "0c1d95bbe33fc0c9b4fc2fd6a4dd635763bf9cf574bd7c7e99983427ee58a2a0"),

    ("T2", "convnext_tiny", 42, 9,
     "cf473ca4de5758b866184bb8b215793598d5cf75a49a58c9f4808201f6cbe275"),

    ("T2", "convnext_tiny", 123, 9,
     "55ca08ec3387e1d2736d9cfc55763f619096b7885f91f77ea33cace74e009a18"),

    ("T2", "convnext_tiny", 2026, 11,
     "80a74db51c783817b304c8e2be215360c4bc50b6eccdd6b05c2ff3cb7a94ea74"),

    ("T3", "mobilenet_v3_small", 42, 18,
     "a83655ef694b259eb7a4c9ccda29b3bbe4fab5d3708a1eeef0277378af24d214"),

    ("T3", "mobilenet_v3_small", 123, 16,
     "746505b6179535862f124669ec13cbcd7ac921393d2b2a5f286bada4913acc39"),

    ("T3", "mobilenet_v3_small", 2026, 13,
     "d066c1ece40c4b48f61bf2fe5a0aee26daa08fbfb91e67e4f6062524b23433bb"),

    ("T3", "efficientnet_b0", 42, 9,
     "197d9b4a8e481bbf8f9854945da4b2a7d8665e866d503386509c1b1c3b59ec70")
]

short_names = {
    "mobilenet_v3_small": "mobile",
    "efficientnet_b0": "effnet",
    "convnext_tiny": "cnext"
}

for regime, backbone, seed, epochs, expected in v3_specs:

    run_id = f"{regime}__{backbone}__seed{seed}"

    try:

        handle = (
            f"{OWNER1}/bi-ede-{short_names[backbone]}"
            f"-{regime.lower()}-s{seed}-v3"
        )

        path = None

        destination = ARCHIVES / (
            run_id + ".zip"
        )

        if destination.exists():

            assert sha(destination) == expected
            path = destination

        else:

            for candidate in V3_ARCHIVE_INDEX.get(
                run_id, []
            ):

                if sha(candidate) == expected:
                    path = candidate
                    break

        if path is None:

            with tempfile.TemporaryDirectory(
                dir="/content"
            ) as tmp:

                downloaded = download(
                    handle,
                    "checkpoint_bundle.bin",
                    tmp
                )

                path = verified_copy(
                    downloaded,
                    destination,
                    expected
                )

        detail = inspect_archive(
            path,
            run_id,
            epochs,
            expected
        )

        records.append({
            "run_id": run_id,
            "source": "Kaggle V3",
            "completed_epochs": epochs,
            "archive": str(path),
            "remote_dataset": handle,
            "integrity_verified": True,
            **detail
        })

        print("V3 PASS:", run_id, "| Epochs:", epochs)

    except Exception as exc:
        record_failure(run_id, exc)

# ------------------------------------------------------------
# 8. Recover two completed V4 experiments
# ------------------------------------------------------------

V4 = ROOT / "stage04_colab_training_v4"

assert sha(
    V4 / "exclusive_allocation_v4.json"
) == V4_SHA

v4_expected = {
    "T3__efficientnet_b0__seed123": 11,
    "T3__efficientnet_b0__seed2026": 10
}

for run_id, epochs in v4_expected.items():

    try:

        matches = []

        for pointer in V4.rglob(
            "latest_verified.json"
        ):

            receipt = json.loads(
                pointer.read_text()
            )

            if receipt.get("run_id") == run_id:
                matches.append(receipt)

        assert len(matches) == 1, (
            "V4 final receipt missing or ambiguous"
        )

        receipt = matches[0]

        assert receipt["allocation_sha256"] == V4_SHA
        assert receipt["protocol_sha256"] == PSHA

        assert receipt["backup_verified"] is True
        assert receipt["training_finished"] is True
        assert receipt["completed_epochs"] == epochs

        path = Path(receipt["archive"])

        expected = receipt["archive_sha256"]

        assert path.resolve().is_relative_to(
            V4.resolve()
        )

        detail = inspect_archive(
            path,
            run_id,
            epochs,
            expected,
            V4_SHA
        )

        records.append({
            "run_id": run_id,
            "source": "Colab V4",
            "completed_epochs": epochs,
            "archive": str(path),
            "remote_dataset": None,
            "integrity_verified": True,
            **detail
        })

        print("V4 PASS:", run_id, "| Epochs:", epochs)

    except Exception as exc:
        record_failure(run_id, exc)

# ------------------------------------------------------------
# 9. Recover two completed V5 experiments
# ------------------------------------------------------------

V5_REPORT = (
    ROOT / "stage04_kaggle_migration_v6" /
    "checkpoint_inventory_20261201T202156_182541Z.json"
)

assert sha(V5_REPORT) == V5_INVENTORY_SHA

v5_inventory = json.loads(
    V5_REPORT.read_text()
)

assert v5_inventory["inventory_complete"]
assert v5_inventory["test_data_accessed"] is False

v5_completed = [
    r for r in v5_inventory["checkpoint_inventory"]
    if r["training_finished"]
]

assert len(v5_completed) == 2

for row in v5_completed:

    run_id = row["run_id"]

    try:

        path = Path(row["archive"])

        epochs = row["completed_epochs"]

        detail = inspect_archive(
            path,
            run_id,
            epochs,
            row["archive_sha256"],
            V5_SHA
        )

        records.append({
            "run_id": run_id,
            "source": "Colab V5",
            "completed_epochs": epochs,
            "archive": str(path),
            "remote_dataset": None,
            "integrity_verified": True,
            **detail
        })

        print("V5 PASS:", run_id, "| Epochs:", epochs)

    except Exception as exc:
        record_failure(run_id, exc)

# ------------------------------------------------------------
# 10. Reuse nine completed T1 baseline experiments
# ------------------------------------------------------------

RETENTION_PATH = (
    ROOT / "checkpoint_retention_v1" /
    "checkpoint_retention.py"
)

spec = importlib.util.spec_from_file_location(
    "master_retention",
    RETENTION_PATH
)

retention = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = retention
spec.loader.exec_module(retention)

mobile_epochs = {
    42: 11,
    123: 10,
    2026: 17
}

for seed, epochs in mobile_epochs.items():

    run_id = f"T1__mobilenet_v3_small__seed{seed}"

    try:

        run_dir = ROOT / "definitive_runs" / run_id

        plan = retention.retention_plan(
            run_dir,
            expected_config=configs[run_id]["config"]
        )

        assert plan["completed_epochs"] == epochs
        assert len(plan["protected"]) == 3

        for name, expected in plan["protected"].items():
            assert sha(run_dir / name) == expected

        records.append({
            "run_id": run_id,
            "source": "Colab T1",
            "completed_epochs": epochs,
            "run_directory": str(run_dir),
            "archive": None,
            "protected_checkpoints": plan["protected"],
            "integrity_verified": True
        })

        print("T1 PASS:", run_id, "| Epochs:", epochs)

    except Exception as exc:
        record_failure(run_id, exc)

baseline_specs = [

    ("efficientnet_b0", 42, 11,
     "ac54ba6a0a7b2b8d718ddae3883b836abd591c55c97f9fa9f9af69e1456ba93e"),

    ("efficientnet_b0", 123, 8,
     "6867fad727ee9ebb6670d69b24a7ec479db70dcfdb50f9ca078b288c1889b14d"),

    ("efficientnet_b0", 2026, 9,
     "ae3c14cdafb0915e5c4f3f8ef1244fa14389632f88c1c1203eaec25434372aa6"),

    ("convnext_tiny", 42, 10,
     "2b48d4389fbe6369013221b7c965721bb861ef51a3d6d9a89d1aa08f32022d7a"),

    ("convnext_tiny", 123, 10,
     "2504c9d055dd6ab7f13c08435dae0229e21a6fd7b41f3c75c36a4a6757d4f8a3"),

    ("convnext_tiny", 2026, 8,
     "cfd0c3dc6d763eb3bc7642a39bb57b531de8740b5f6f60099fc71704f7de7e42")
]

for backbone, seed, epochs, expected in baseline_specs:

    run_id = f"T1__{backbone}__seed{seed}"

    try:

        folder = (
            "efficientnet_baseline_recovery_v2"
            if backbone == "efficientnet_b0"
            else "kaggle_baseline_recovery_v1"
        )

        path = ROOT / folder / (
            run_id + ".zip"
        )

        assert sha(path) == expected

        records.append({
            "run_id": run_id,
            "source": "Kaggle T1",
            "completed_epochs": epochs,
            "archive": str(path),
            "archive_sha256": expected,
            "integrity_verified": True
        })

        print("T1 PASS:", run_id, "| Epochs:", epochs)

    except Exception as exc:
        record_failure(run_id, exc)

# ------------------------------------------------------------
# 11. Consolidated master inventory
# ------------------------------------------------------------

frame = pd.DataFrame(records)

assert frame.run_id.is_unique

expected_ids = set(registry.run_id)
actual_ids = set(frame.run_id)

missing = sorted(expected_ids - actual_ids)

assert actual_ids.issubset(expected_ids)

total_epochs = int(
    frame.completed_epochs.sum()
)

complete = (
    len(records) == 30
    and not failures
    and not missing
    and total_epochs == 346
)

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

report = {
    "timestamp": STAMP,
    "protocol_sha256": PSHA,
    "stage03_gate_sha256": GATE_SHA,
    "v6_final_report_sha256": V6_REPORT_SHA,
    "v6_release_sha256": V6_RELEASE_SHA,
    "training_completion_previously_reported": 30,
    "verified_inventory_runs": len(records),
    "expected_runs": 30,
    "verified_completed_epochs": total_epochs,
    "expected_completed_epochs": 346,
    "records": records,
    "failures": failures,
    "missing_runs": missing,
    "master_inventory_complete": complete,
    "formal_stage04_audit_complete": False,
    "ensemble_fusion_complete": False,
    "additional_training": False,
    "original_checkpoints_modified": False,
    "test_data_accessed": False
}

REPORT = OUT / (
    f"master_inventory_{STAMP}.json"
)

save_json(REPORT, report)

CSV_PATH = OUT / (
    f"master_inventory_{STAMP}.csv"
)

frame.to_csv(CSV_PATH, index=False)

assert len(pd.read_csv(CSV_PATH)) == len(records)

print("\n" + "=" * 70)

print("MASTER CHECKPOINT INVENTORY")

print(
    frame[
        ["run_id", "source", "completed_epochs"]
    ].to_string(index=False)
)

print("\nSOURCE SUMMARY")

print(
    frame.groupby("source")
    .size()
    .to_string()
)

print("\nSTATUS:",
      "CELL 171C COMPLETE"
      if complete
      else "CELL 171C REVIEW REQUIRED")

print("VERIFIED INVENTORY:", len(records), "/ 30")

print("TOTAL COMPLETED EPOCHS:", total_epochs)

print("VERIFICATION FAILURES:", len(failures))

print("MISSING RUNS:", missing)

print("ADDITIONAL TRAINING: NONE")

print("ORIGINAL CHECKPOINTS: PRESERVED")

print("FORMAL SCIENTIFIC AUDIT: PENDING")

print("TEST DATA: LOCKED")

print("REPORT:", REPORT)

print("REPORT SHA256:", sha(REPORT))

print("CSV:", CSV_PATH)

print("CSV SHA256:", sha(CSV_PATH))

print("=" * 70)
