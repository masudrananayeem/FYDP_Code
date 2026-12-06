# ============================================================
# BI-EDE | Cell 117C
# Colab Runtime Recovery Audit
# Read-only | No training | No deletion
# ============================================================

from google.colab import drive
from pathlib import Path

import json
import hashlib
import pandas as pd
import torch
import torchvision
import numpy as np
import PIL
import platform

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
RUNS = ROOT / "definitive_runs"
PROTO = ROOT / "definitive_protocol_v1"

assert ROOT.is_dir()
assert RUNS.is_dir()

def sha117(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

print("=" * 65)
print("RUNTIME ENVIRONMENT")
print("=" * 65)

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)
print("Pillow:", PIL.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)

else:

    print("GPU UNAVAILABLE")

# Verify frozen protocol.

assert sha117(
    PROTO / "frozen_training_protocol.json"
) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

print("\nFrozen protocol: PASS")

# Verify exclusive allocation.

allocation = (
    ROOT / "definitive_queue_v1"
    / "exclusive_platform_allocation.json"
)

assert sha117(allocation) == (
    "0568f6dfc758f20766939978619af8922"
    "235c9db59660c78bcd706f9709e76e5"
)

print("Exclusive allocation: PASS")

# Inspect live registry.

registry = pd.read_csv(
    RUNS / "run_registry_live.csv"
)

print("\n" + "=" * 65)
print("COLAB BASELINE REGISTRY")
print("=" * 65)

print(
    registry.loc[
        (registry.stage == 3)
        & (registry.backbone != "convnext_tiny"),
        [
            "run_id",
            "status",
            "completed_epochs"
        ]
    ].to_string(index=False)
)

# Inspect writer lock.
# Do not remove it yet.

lock = RUNS / ".active_writer"

print("\nWRITER LOCK:")

if lock.exists():

    print("LOCK EXISTS")
    print(lock.read_text())

else:

    print("No writer lock found")

# Inspect actual checkpoint pointers.

print("\n" + "=" * 65)
print("PERMANENT CHECKPOINT POINTERS")
print("=" * 65)

for row in registry.loc[
    (registry.stage == 3)
    & (registry.backbone != "convnext_tiny")
].itertuples(index=False):

    folder = RUNS / row.run_id
    latest = folder / "latest.json"

    print("\nRun:", row.run_id)

    if latest.is_file():

        print("Latest checkpoint pointer:")
        print(latest.read_text())

        history = folder / "history.csv"

        if history.is_file():

            df = pd.read_csv(history)

            print("History rows:", len(df))

            print(
                df[[
                    "epoch",
                    "clean_nll",
                    "challenge_nll",
                    "challenge_macro_f1"
                ]].tail(2).to_string(index=False)
            )

        print(
            "Checkpoint files:",
            len(list(folder.glob("*.pth")))
        )

    else:

        print("No latest checkpoint pointer")

        if list(folder.glob("*.pth")):

            print("WARNING: Uncommitted checkpoint files")

print("\nSTATUS: CELL 117C AUDIT COMPLETE")
print("TRAINING NOT STARTED")
print("NO CHECKPOINTS DELETED")
print("NO LOCK REMOVED")
print("TEST DATA: LOCKED")
