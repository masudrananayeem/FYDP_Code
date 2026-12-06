# ============================================================
# BI-EDE | Cell 166C-R
# Correct missing archive metadata for unstarted runs
# No training | No checkpoint modification | No test access
# ============================================================

from pathlib import Path
import hashlib
import json

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

V5 = ROOT / "stage04_colab_parallel_v5"
V6 = ROOT / "stage04_kaggle_migration_v6"

OLD_REPORT = V6 / (
    "checkpoint_inventory_20261201T202028_808677Z.json"
)

EXPECTED_REPORT_SHA = (
    "0a1982d3d293238c34a3834219c66d265"
    "ab4dc7775b5e59a01c85291d090baf2"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify previous inventory evidence
# ------------------------------------------------------------

assert sha(OLD_REPORT) == EXPECTED_REPORT_SHA

old_report = json.loads(
    OLD_REPORT.read_text()
)

assert old_report["overall_completed"] == 26
assert len(old_report["failures"]) == 2
assert old_report["test_data_accessed"] is False

expected_failed = {

    "T3__convnext_tiny__seed2026",
    "T4__efficientnet_b0__seed2026"
}

assert {
    r["run_id"]
    for r in old_report["failures"]
} == expected_failed

assert all(

    "KeyError" in r["error"]

    and "archive_sha256" in r["error"]

    for r in old_report["failures"]
)

print("Previous inventory report: VERIFIED")
print("Failure cause: Missing archive metadata")

# ------------------------------------------------------------
# 2. Verify frozen V5 allocation
# ------------------------------------------------------------

ALLOCATION = V5 / "exclusive_allocation_v5.json"

assert sha(ALLOCATION) == (
    "8457583a67d5d69c95184323946a47afd"
    "f98ee67bfae11d1b6fc13fb03a5c321"
)

allocation = json.loads(
    ALLOCATION.read_text()
)

for worker in ["A", "B"]:

    for run_id in allocation["worker_queues"][worker]:

        if run_id not in expected_failed:
            continue

        run_out = (
            V5 / "workers" / worker /
            "runs" / run_id
        )

        pointer = run_out / "latest_verified.json"

        if pointer.exists():

            print(
                run_id,
                "| New checkpoint detected; full audit required"
            )

            continue

        prior = allocation[
            "source_checkpoint_inventory"
        ][run_id]

        assert prior["archive"] is None
        assert prior["completed_epochs"] == 0
        assert prior["training_finished"] is False

        if run_out.exists():

            assert not list(
                run_out.rglob("*.zip")
            ), "Unreviewed checkpoint archive detected"

            assert not list(
                run_out.rglob("*.partial")
            ), "Incomplete checkpoint backup detected"

            assert not list(
                run_out.rglob("receipt_epoch_*.json")
            ), "Unreviewed checkpoint receipt detected"

        print(
            run_id,
            "| NOT STARTED: VERIFIED"
        )

# ------------------------------------------------------------
# 3. Recover original Cell 166C source
# ------------------------------------------------------------

candidates = [

    cell for cell in In[:-1]

    if "# BI-EDE | Cell 166C\n" in cell

    and "def verify_archive(" in cell

    and 'archive_hash = prior["archive_sha256"]'
        in cell
]

assert candidates, (
    "Original Cell 166C missing from notebook history"
)

source = candidates[-1]

old = 'archive_hash = prior["archive_sha256"]'

new = (
    'archive_hash = '
    '(prior["archive_sha256"] '
    'if archive is not None else None)'
)

assert source.count(old) == 1

corrected = source.replace(
    old,
    new,
    1
)

compile(
    corrected,
    "Cell_166C_R",
    "exec"
)

print("Original inventory code: RECOVERED")
print("Missing metadata handling: CORRECTED")
print("Original integrity checks: RETAINED")
print("Code syntax: PASS")

# ------------------------------------------------------------
# 4. Preserve corrected code
# ------------------------------------------------------------

SCRIPT = V6 / "cell166c_corrected.py"

if SCRIPT.exists():

    assert SCRIPT.read_text() == corrected

else:

    SCRIPT.write_text(corrected)

assert SCRIPT.read_text() == corrected

print("Corrected script: SAVED")
print("Script SHA256:", sha(SCRIPT))

# ------------------------------------------------------------
# 5. Re-run complete checkpoint inventory
# ------------------------------------------------------------

print("\nSTARTING CORRECTED INVENTORY\n")

exec(
    compile(
        corrected,
        str(SCRIPT),
        "exec"
    ),
    globals()
)
