# ============================================================
# BI-EDE | Cell 102
# Safe Checkpoint Retention Preflight
# Stage 03 | No definitive training / No test access
# ============================================================

import json
import hashlib
import shutil
import tempfile
import zipfile
import re
import torch
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

PROTOCOL102 = ROOT / "definitive_protocol_v1"
OUT102 = ROOT / "checkpoint_retention_v1"

PILOT102 = (
    ROOT / "hyperparameter_pilot_v1"
    / "HP02_T2_LAMBDA_0"
)

assert ROOT.is_dir()
assert PROTOCOL102.is_dir()
assert PILOT102.is_dir()
assert not OUT102.exists()

def sha102(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify frozen protocol
# ------------------------------------------------------------

assert sha102(
    PROTOCOL102 / "frozen_training_protocol.json"
) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"
)

integrity102 = json.loads(
    (PROTOCOL102 / "protocol_integrity.json").read_text()
)

for name, expected in integrity102.items():

    assert sha102(
        PROTOCOL102 / name
    ) == expected, name

reg102 = pd.read_csv(
    PROTOCOL102 / "run_registry.csv"
)

assert len(reg102) == 30
assert reg102.run_id.is_unique
assert (reg102.status == "PENDING").all()

print("Frozen protocol integrity: PASS")
print("Experiment registry integrity: PASS")

# ------------------------------------------------------------
# 2. Check runtime and storage
# ------------------------------------------------------------

assert torch.cuda.is_available()

print("\nGPU:", torch.cuda.get_device_name(0))

print(
    "GPU VRAM GiB:",
    round(
        torch.cuda.get_device_properties(0)
        .total_memory / 1024**3, 3
    )
)

print(
    "Drive free GiB:",
    round(
        shutil.disk_usage(ROOT).free / 1024**3, 2
    )
)

# ------------------------------------------------------------
# 3. Retention module
# ------------------------------------------------------------

retention_source102 = r'''
import re
import json
import hashlib
import torch
import pandas as pd

from pathlib import Path

def file_sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def reference_pairs(obj, pattern):

    found = set()

    if isinstance(obj, dict):

        strings = [
            v for v in obj.values()
            if isinstance(v, str)
        ]

        names = [
            Path(v).name for v in strings
            if re.fullmatch(pattern, Path(v).name)
        ]

        hashes = [
            v.lower() for v in strings
            if re.fullmatch(
                r"[a-fA-F0-9]{64}", v
            )
        ]

        if len(names) == 1 and len(hashes) == 1:

            found.add((names[0], hashes[0]))

        for value in obj.values():

            found.update(
                reference_pairs(value, pattern)
            )

    elif isinstance(obj, (list, tuple)):

        for value in obj:

            found.update(
                reference_pairs(value, pattern)
            )

    return found

def verify_reference(folder, reference):

    name, expected = reference

    path = folder / name

    assert path.is_file(), path
    assert not path.is_symlink(), path
    assert file_sha(path) == expected, name

    return path

def retention_plan(folder, expected_config=None):

    folder = Path(folder)

    pointer = json.loads(
        (folder / "latest.json").read_text()
    )

    latest_refs = reference_pairs(
        pointer,
        r"resume_epoch_\d+\.pth"
    )

    assert len(latest_refs) == 1, (
        "Unrecognized latest pointer schema",
        pointer
    )

    latest_ref = next(iter(latest_refs))

    latest_path = verify_reference(
        folder, latest_ref
    )

    # Only load trusted, internally generated checkpoints.
    ckpt = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=False
    )

    required = {
        "epoch",
        "config",
        "best_refs",
        "history"
    }

    assert required.issubset(ckpt), (
        "Unexpected checkpoint schema",
        list(ckpt.keys())
    )

    if expected_config is not None:

        assert ckpt["config"] == expected_config

    epoch = int(ckpt["epoch"])

    latest_epoch = int(
        re.search(
            r"(\d+)\.pth$", latest_path.name
        ).group(1)
    )

    assert epoch == latest_epoch

    clean_refs = reference_pairs(
        ckpt["best_refs"],
        r"best_clean_epoch_\d+\.pth"
    )

    challenge_refs = reference_pairs(
        ckpt["best_refs"],
        r"best_challenge_epoch_\d+\.pth"
    )

    assert len(clean_refs) == 1, (
        "Unexpected clean reference schema",
        ckpt["best_refs"]
    )

    assert len(challenge_refs) == 1, (
        "Unexpected challenge reference schema",
        ckpt["best_refs"]
    )

    clean_ref = next(iter(clean_refs))
    challenge_ref = next(iter(challenge_refs))

    verify_reference(folder, clean_ref)
    verify_reference(folder, challenge_ref)

    history_path = folder / "history.csv"

    assert history_path.is_file()

    history = pd.read_csv(history_path)

    assert len(history) == epoch + 1
    assert len(ckpt["history"]) == epoch + 1

    protected = {
        latest_ref[0]: latest_ref[1],
        clean_ref[0]: clean_ref[1],
        challenge_ref[0]: challenge_ref[1]
    }

    assert len(protected) == 3

    removable = []

    for path in sorted(folder.glob("*.pth")):

        if path.name in protected:
            continue

        match = re.fullmatch(
            r"(resume|best_clean|best_challenge)"
            r"_epoch_(\d+)\.pth",
            path.name
        )

        # Never remove unknown file types.
        if match is None:
            continue

        # Never remove files from the current
        # or any future epoch.
        if int(match.group(2)) >= epoch:
            continue

        assert not path.is_symlink()

        removable.append({
            "filename": path.name,
            "sha256": file_sha(path),
            "bytes": path.stat().st_size
        })

    return {
        "latest_epoch_zero_indexed": epoch,
        "completed_epochs": epoch + 1,
        "protected": protected,
        "history_sha256": file_sha(history_path),
        "removable": removable,
        "reclaimable_bytes": sum(
            row["bytes"] for row in removable
        )
    }
'''

# ------------------------------------------------------------
# 4. Load candidate module in temporary directory
# ------------------------------------------------------------

import importlib.util

with tempfile.TemporaryDirectory(
    prefix="BI_EDE_Cell102_",
    dir="/content"
) as tmp:

    TEMP102 = Path(tmp)

    module_path102 = (
        TEMP102 / "checkpoint_retention.py"
    )

    module_path102.write_text(
        retention_source102,
        encoding="utf-8"
    )

    spec102 = importlib.util.spec_from_file_location(
        "checkpoint_retention102",
        module_path102
    )

    retention102 = (
        importlib.util.module_from_spec(spec102)
    )

    spec102.loader.exec_module(retention102)

    # --------------------------------------------------------
    # 5. Read-only inspection of real pilot checkpoint
    # --------------------------------------------------------

    original_plan102 = (
        retention102.retention_plan(PILOT102)
    )

    assert original_plan102["completed_epochs"] == 5

    assert len(
        original_plan102["removable"]
    ) > 0, "No obsolete pilot checkpoints to test."

    print("\nREAL PILOT CHECKPOINT INSPECTION")

    print(
        "Completed epochs:",
        original_plan102["completed_epochs"]
    )

    print("\nProtected checkpoints:")

    for name in original_plan102["protected"]:
        print("KEEP:", name)

    print("\nObsolete checkpoint candidates:")

    for row in original_plan102["removable"]:

        print(
            row["filename"],
            "| MiB:",
            round(row["bytes"] / 1024**2, 2)
        )

    print(
        "\nPotential reclaimable MiB:",
        round(
            original_plan102["reclaimable_bytes"]
            / 1024**2, 2
        )
    )

    # Snapshot original checkpoint hashes.

    original_hashes102 = {
        p.name: sha102(p)
        for p in PILOT102.glob("*.pth")
    }

    for name in ["latest.json", "history.csv"]:

        original_hashes102[name] = sha102(
            PILOT102 / name
        )

    # --------------------------------------------------------
    # 6. Copy checkpoint files to local sandbox
    # --------------------------------------------------------

    SANDBOX102 = TEMP102 / "retention_sandbox"
    SANDBOX102.mkdir()

    for name, expected in original_hashes102.items():

        shutil.copy2(
            PILOT102 / name,
            SANDBOX102 / name
        )

        assert sha102(
            SANDBOX102 / name
        ) == expected

    print("\nSandbox copy integrity: PASS")

    sandbox_plan102 = (
        retention102.retention_plan(SANDBOX102)
    )

    assert sandbox_plan102 == original_plan102

    print("Sandbox retention plan: PASS")

    # --------------------------------------------------------
    # 7. Negative test: corrupted protected checkpoint
    # --------------------------------------------------------

    protected_name102 = next(
        iter(sandbox_plan102["protected"])
    )

    protected_path102 = (
        SANDBOX102 / protected_name102
    )

    with open(protected_path102, "ab") as f:
        f.write(b"RETENTION_CORRUPTION_TEST")

    corruption_blocked102 = False

    try:

        retention102.retention_plan(SANDBOX102)

    except AssertionError:

        corruption_blocked102 = True

    assert corruption_blocked102

    shutil.copy2(
        PILOT102 / protected_name102,
        protected_path102
    )

    assert sha102(protected_path102) == (
        original_hashes102[protected_name102]
    )

    print("Corrupted protected checkpoint blocked: PASS")

    # --------------------------------------------------------
    # 8. Remove obsolete copies from sandbox ONLY
    # --------------------------------------------------------

    assert SANDBOX102.resolve().is_relative_to(
        TEMP102.resolve()
    )

    assert SANDBOX102.resolve() != PILOT102.resolve()

    confirmed_plan102 = (
        retention102.retention_plan(SANDBOX102)
    )

    assert confirmed_plan102 == original_plan102

    # Write deletion audit before deleting any copy.

    audit102 = (
        SANDBOX102 / "retention_audit.json"
    )

    audit102.write_text(
        json.dumps(
            confirmed_plan102,
            indent=2
        )
    )

    removed102 = []

    for row in confirmed_plan102["removable"]:

        path = SANDBOX102 / row["filename"]

        assert path.parent == SANDBOX102

        assert path.name not in (
            confirmed_plan102["protected"]
        )

        assert sha102(path) == row["sha256"]

        path.unlink()

        removed102.append(row["filename"])

    after102 = (
        retention102.retention_plan(SANDBOX102)
    )

    assert after102["protected"] == (
        confirmed_plan102["protected"]
    )

    assert after102["history_sha256"] == (
        confirmed_plan102["history_sha256"]
    )

    assert after102["completed_epochs"] == 5
    assert len(after102["removable"]) == 0

    print("Sandbox checkpoint retention: PASS")
    print("Obsolete sandbox copies removed:", len(removed102))
    print("Required checkpoints retained: 3/3")
    print("Complete epoch history retained: PASS")

    # --------------------------------------------------------
    # 9. Verify all original pilot files remain unchanged
    # --------------------------------------------------------

    for name, expected in original_hashes102.items():

        assert sha102(
            PILOT102 / name
        ) == expected, name

    print("Original pilot checkpoints unchanged: PASS")

# Temporary sandbox is cleaned automatically.

# ------------------------------------------------------------
# 10. Permanent module and preflight evidence
# ------------------------------------------------------------

OUT102.mkdir()

(OUT102 / "checkpoint_retention.py").write_text(
    retention_source102,
    encoding="utf-8"
)

report102 = {
    "cell": 102,
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_integrity": "PASS",
    "registry_integrity": "PASS",

    "pilot_checkpoint_inspection": "PASS",
    "sandbox_copy_integrity": "PASS",

    "corrupted_checkpoint_blocked": (
        corruption_blocked102
    ),

    "sandbox_retention": "PASS",
    "original_pilot_checkpoints_unchanged": True,

    "protected_checkpoints": (
        original_plan102["protected"]
    ),

    "sandbox_files_removed": removed102,

    "sandbox_reclaimable_bytes": (
        original_plan102["reclaimable_bytes"]
    ),

    "original_files_deleted": 0,
    "definitive_runs": 0,
    "test_data_accessed": False,

    "real_run_pruning_enabled": False,
    "full_trainer_resume_preflight_pending": True
}

(OUT102 / "retention_preflight_report.json").write_text(
    json.dumps(report102, indent=2)
)

integrity_out102 = {
    p.name: sha102(p)
    for p in sorted(OUT102.iterdir())
    if p.is_file()
}

(OUT102 / "integrity.json").write_text(
    json.dumps(integrity_out102, indent=2)
)

backup102 = ROOT / (
    "BI-EDE_Cell102_Retention_"
    + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    + ".zip"
)

with zipfile.ZipFile(
    backup102,
    "x",
    zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT102.iterdir()):

        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup102) as z:

    assert z.testzip() is None

    for name in z.namelist():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == sha102(OUT102 / name)

print("\nPermanent backup:", backup102)
print("Backup SHA256:", sha102(backup102))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 102 COMPLETE")
print("CHECKPOINT RETENTION SANDBOX: PASS")
print("ORIGINAL CHECKPOINTS DELETED: 0")
print("CORRUPTION PROTECTION: PASS")
print("REAL RUN PRUNING: NOT ENABLED")
print("FULL RUNNER PREFLIGHT: PENDING")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
