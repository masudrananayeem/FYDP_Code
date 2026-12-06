# ============================================================
# BI-EDE | Cell 132C
# Stage 04 Automated Queue Source Recovery
# Read-only | CPU only | No training | No test access
# ============================================================

from pathlib import Path
import hashlib
import json
import zipfile
import ast
import torch

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()
assert not torch.cuda.is_available()

def sha132(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify new Stage 04 runner
# ------------------------------------------------------------

runner132 = (
    ROOT / "definitive_runner_stage04_v1"
    / "definitive_runner_stage04.py"
)

assert sha132(runner132) == (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

print("Stage 04 runner: PASS")

# ------------------------------------------------------------
# 2. Recover original successful Kaggle worker
# ------------------------------------------------------------

archive132 = (
    ROOT / "kaggle_baseline_recovery_v1"
    / "T1__convnext_tiny__seed42.zip"
)

assert sha132(archive132) == (
    "2b48d4389fbe6369013221b7c965721bb"
    "861ef51a3d6d9a89d1aa08f32022d7a"
)

print("Original Kaggle checkpoint archive: PASS")

recovered132 = {}

with zipfile.ZipFile(archive132) as z:

    for filename in [
        "worker116.py",
        "worker_settings.json",
        "queue116.json",
        "exclusive_platform_allocation.json"
    ]:

        matches = [
            name for name in z.namelist()
            if Path(name).name == filename
        ]

        assert len(matches) == 1, (
            filename, matches
        )

        recovered132[filename] = z.read(
            matches[0]
        ).decode("utf-8")

        print(filename, "| RECOVERED")

worker132 = recovered132["worker116.py"]

ast.parse(worker132)

print("Original automated worker syntax: PASS")

print(
    "Original worker SHA256:",
    hashlib.sha256(
        worker132.encode("utf-8")
    ).hexdigest()
)

# ------------------------------------------------------------
# 3. Verify original platform allocation
# ------------------------------------------------------------

allocation132 = json.loads(
    recovered132[
        "exclusive_platform_allocation.json"
    ]
)

assert allocation132["duplicate_run_ids"] == 0

assert allocation132[
    "cross_platform_checkpoint_resume"
] is False

assert allocation132["test_data_locked"] is True

print("Original worker allocation: PASS")

# ------------------------------------------------------------
# 4. Display executable worker source
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("ORIGINAL AUTOMATED KAGGLE WORKER")
print("=" * 65)

print(worker132)

# ------------------------------------------------------------
# 5. Inspect worker settings structure
# ------------------------------------------------------------

settings132 = json.loads(
    recovered132["worker_settings.json"]
)

queue132 = json.loads(
    recovered132["queue116.json"]
)

# Never display actual credentials.

def redact132(obj):

    if isinstance(obj, dict):

        return {
            key: (
                "[REDACTED]"
                if any(
                    term in key.lower()
                    for term in [
                        "token", "password",
                        "secret", "api_key",
                        "credential"
                    ]
                )
                else redact132(value)
            )
            for key, value in obj.items()
        }

    if isinstance(obj, list):

        return [
            redact132(value)
            for value in obj
        ]

    return obj

print("\n" + "=" * 65)
print("ORIGINAL WORKER SETTINGS")
print("=" * 65)

print(
    json.dumps(
        redact132(settings132),
        indent=2
    )
)

print("\n" + "=" * 65)
print("ORIGINAL AUTOMATED QUEUE")
print("=" * 65)

print(
    json.dumps(
        redact132(queue132),
        indent=2
    )
)

# ------------------------------------------------------------
# 6. Inspect frozen trainer and paired objective
# ------------------------------------------------------------

protocol_path132 = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

assert sha132(protocol_path132) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol132 = json.loads(
    protocol_path132.read_text()
)

def show_function132(artifact, function):

    entry = protocol132[
        "input_artifacts"
    ][artifact]

    path = Path(entry["path"])

    assert sha132(path) == entry["sha256"]

    source = path.read_text()
    tree = ast.parse(source)

    matches = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == function
    ]

    assert len(matches) == 1

    print("\n" + "=" * 65)
    print(function)
    print("=" * 65)

    print(
        ast.get_source_segment(
            source, matches[0]
        )
    )

show_function132(
    "trainer",
    "train_epoch"
)

show_function132(
    "paired_pipeline",
    "paired_objective"
)

print("\nSTATUS: CELL 132C COMPLETE")
print("ORIGINAL AUTOMATED WORKER: RECOVERED")
print("WORKER SETTINGS: RECOVERED")
print("FROZEN TRAINER SOURCE: VERIFIED")
print("PAIRED OBJECTIVE SOURCE: VERIFIED")
print("STAGE 04 RUNNER: VERIFIED")
print("NO FILES MODIFIED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
