# ============================================================
# BI-EDE | Cell 158C-R
# Correct recovery configuration filename
# Preserve all original integrity checks
# ============================================================

from pathlib import Path
import hashlib

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

RUNNER = (
    ROOT /
    "definitive_runner_stage04_v1" /
    "definitive_runner_stage04.py"
)

EXPECTED_RUNNER_SHA = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

assert RUNNER.is_file()

assert hashlib.sha256(
    RUNNER.read_bytes()
).hexdigest() == EXPECTED_RUNNER_SHA

runner_source = RUNNER.read_text()

assert "run_config.json" in runner_source, (
    "Configuration filename needs further review"
)

print("Original frozen runner: PASS")
print("Correct configuration filename: VERIFIED")

# Recover original Cell 158C.

candidates = [
    cell for cell in In[:-1]
    if "# BI-EDE | Cell 158C\n" in cell
    and "def inspect_archive(" in cell
    and 'z.read("run/config.json")' in cell
]

assert candidates, (
    "Original Cell 158C not found in notebook history"
)

original_source = candidates[-1]

old = 'z.read("run/config.json")'

new = 'z.read("run/run_config.json")'

assert original_source.count(old) == 1

corrected_source = original_source.replace(
    old, new, 1
)

# Require the corrected configuration file to be
# included in the verified artifact manifest.

anchor = 'saved_config = json.loads('

assert corrected_source.count(anchor) == 1

corrected_source = corrected_source.replace(
    anchor,
    'assert "run_config.json" in hashes\n'
    '        saved_config = json.loads(',
    1
)

# Verify the corrected code's syntax.

compile(
    corrected_source,
    "Cell_158C_R",
    "exec"
)

print("Original recovery cell: RECOVERED")
print("Filename correction: PASS")
print("Configuration integrity check: RETAINED")
print("Code syntax: PASS")

# Preserve corrected recovery code permanently.

OUT = ROOT / "stage04_colab_migration_recovery_v1"

OUT.mkdir(parents=True, exist_ok=True)

SCRIPT = OUT / "cell158c_corrected.py"

if SCRIPT.exists():

    assert SCRIPT.read_text() == corrected_source

else:

    SCRIPT.write_text(corrected_source)

assert SCRIPT.read_text() == corrected_source

print("Corrected recovery code: SAVED")

print(
    "SHA256:",
    hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
)

print("\nSTARTING CORRECTED CHECKPOINT RECOVERY\n")

exec(
    compile(
        corrected_source,
        str(SCRIPT),
        "exec"
    ),
    globals()
)
