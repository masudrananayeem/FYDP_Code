# ============================================================
# BI-EDE | Cell 169K-R
# Recover missing frozen evidence
# Re-run complete compatibility preflight
# ============================================================

from pathlib import Path

import os
import hashlib
import json
import shutil
import kagglehub

OUT = Path("/kaggle/working/BI-EDE_V6_Preflight")

ROOT = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-definitive-training-transfer"
)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-v6-frozen-hp-evidence/versions/1"
)

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# 1. Verify frozen protocol.

assert sha(PROTO) == PSHA

protocol = json.loads(PROTO.read_text())

EXPECTED_SHA = protocol["input_artifacts"][
    "hyperparameter_search_plan"
]["sha256"]

print("Frozen protocol: PASS")

# 2. Automatically attach missing evidence.

EVIDENCE_ROOT = Path(
    kagglehub.dataset_download(HANDLE)
)

matches = list(
    EVIDENCE_ROOT.rglob("frozen_search_plan.bin")
)

assert len(matches) == 1

assert sha(matches[0]) == EXPECTED_SHA

print("Missing evidence attachment: PASS")
print("Original evidence SHA256: PASS")

# 3. Recover verified JSON file locally.

EVIDENCE_DIR = OUT / "recovered_frozen_evidence"

EVIDENCE_DIR.mkdir(
    parents=True, exist_ok=True
)

HP_PLAN_PATH = EVIDENCE_DIR / "frozen_search_plan.json"

if HP_PLAN_PATH.exists():

    assert sha(HP_PLAN_PATH) == EXPECTED_SHA

else:

    partial = HP_PLAN_PATH.with_suffix(".partial")

    shutil.copyfile(matches[0], partial)

    assert sha(partial) == EXPECTED_SHA

    os.replace(partial, HP_PLAN_PATH)

assert sha(HP_PLAN_PATH) == EXPECTED_SHA

json.loads(HP_PLAN_PATH.read_text())

print("Missing frozen file: RECOVERED")
print("Evidence SHA256:", sha(HP_PLAN_PATH))

# 4. Recover original Cell 169K.

candidates = [

    cell for cell in In[:-1]

    if "# BI-EDE | Cell 169K\n" in cell

    and "def checked_file(" in cell

    and "v6_training_smoke_worker.py" in cell
]

assert candidates, (
    "Original Cell 169K not found in notebook history."
)

source = candidates[-1]

old = (
    'ROOT / "hyperparameter_pilot_v1/'
    'frozen_search_plan.json"'
)

new = 'Path(HP_PLAN_PATH)'

assert source.count(old) == 1

corrected = source.replace(old, new, 1)

compile(corrected, "Cell_169K_R", "exec")

SCRIPT = OUT / "cell169k_corrected.py"

if SCRIPT.exists():

    assert SCRIPT.read_text() == corrected

else:

    SCRIPT.write_text(corrected)

assert SCRIPT.read_text() == corrected

print("Original Cell 169K: RECOVERED")
print("Missing file path: CORRECTED")
print("All original integrity checks: RETAINED")
print("Code syntax: PASS")
print("Corrected script SHA256:", sha(SCRIPT))

# 5. Re-run the full original compatibility test.

print("\nSTARTING COMPLETE COMPATIBILITY PREFLIGHT\n")

exec(
    compile(
        corrected,
        str(SCRIPT),
        "exec"
    ),
    globals()
)
