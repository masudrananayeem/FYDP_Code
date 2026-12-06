# ============================================================
# BI-EDE | Cell 169K-R2
# Automatic missing artifact recovery and preflight restart
# ============================================================

from pathlib import Path
import hashlib
import json
import kagglehub
import re

OUT = Path("/kaggle/working/BI-EDE_V6_Preflight")

EXPECTED_SHA = (
    "1fdbde8b555648b38794025c8d75cb6ba"
    "d2d0eb6981995b3ffa1dc06b59a6f8a"
)

# 1. Automatically connect the new evidence dataset.

HP_ROOT = Path(
    kagglehub.dataset_download(
        "mdmahamudulhanhv/"
        "bi-ede-v6-frozen-hp-evidence/versions/1"
    )
)

matches = list(
    HP_ROOT.rglob("frozen_search_plan.bin")
)

assert len(matches) == 1

HP_PLAN_PATH = matches[0]

assert hashlib.sha256(
    HP_PLAN_PATH.read_bytes()
).hexdigest() == EXPECTED_SHA

json.loads(HP_PLAN_PATH.read_text())

print("New private dataset: CONNECTED")
print("Frozen hyperparameter evidence: PASS")
print("Verified file:", HP_PLAN_PATH)

# 2. Recover original Cell 169K.

candidates = [
    cell for cell in In[:-1]
    if "# BI-EDE | Cell 169K\n" in cell
    and "def checked_file(" in cell
    and "v6_training_smoke_worker.py" in cell
]

assert candidates, "Original Cell 169K not found"

source = candidates[-1]

# 3. Replace the incorrect path automatically.

pattern = (
    r'ROOT\s*/\s*'
    r'"hyperparameter_pilot_v1/frozen_search_plan\.json"'
)

corrected, count = re.subn(
    pattern,
    "Path(" + repr(str(HP_PLAN_PATH)) + ")",
    source
)

assert count == 1, (
    f"Expected one path correction, found {count}"
)

assert corrected != source

compile(corrected, "Cell_169K_R2", "exec")

print("Original Cell 169K: RECOVERED")
print("Incorrect path: FIXED")
print("All integrity checks: RETAINED")
print("Code syntax: PASS")

# 4. Preserve corrected executable code.

SCRIPT = OUT / "cell169k_corrected_r2.py"

if SCRIPT.exists():
    assert SCRIPT.read_text() == corrected
else:
    SCRIPT.write_text(corrected)

assert SCRIPT.read_text() == corrected

print("Corrected script: SAVED")

# 5. Automatically run corrected preflight.

print("\nSTARTING CORRECTED PREFLIGHT\n")

exec(
    compile(corrected, str(SCRIPT), "exec"),
    globals()
)
