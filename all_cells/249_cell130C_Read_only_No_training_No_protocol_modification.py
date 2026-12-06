# ============================================================
# BI-EDE | Cell 130C
# Stage 04 Runner Source Inspection
# Read-only | No training | No protocol modification
# ============================================================

from pathlib import Path
import hashlib
import json
import ast

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

runner_path = (
    ROOT / "definitive_runner_v1"
    / "definitive_runner.py"
)

protocol_path = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

assert hashlib.sha256(
    protocol_path.read_bytes()
).hexdigest() == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

source130 = runner_path.read_text()

ast.parse(source130)

print("Frozen protocol: PASS")

print(
    "Runner SHA256:",
    hashlib.sha256(
        runner_path.read_bytes()
    ).hexdigest()
)

print("\n========== ORIGINAL RUNNER SOURCE ==========\n")

print(source130)

print("\n========== PLATFORM ALLOCATION ==========\n")

print(
    (
        ROOT / "definitive_queue_v1"
        / "exclusive_platform_allocation.json"
    ).read_text()
)

print("\nSTATUS: CELL 130C COMPLETE")
print("NO FILES MODIFIED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
