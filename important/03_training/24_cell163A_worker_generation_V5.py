# ============================================================
# BI-EDE | Cell 163A
# Freeze V5 parallel allocation and generate workers
# No training | No checkpoint modification | No test access
# ============================================================

from pathlib import Path
import hashlib
import json
import os
import textwrap

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

V4 = ROOT / "stage04_colab_training_v4"
V5 = ROOT / "stage04_colab_parallel_v5"

V5.mkdir(parents=True, exist_ok=True)

PREP_REPORT = V5 / (
    "migration_preparation_20261201T174505_878895Z.json"
)

PREP_SHA = (
    "c2127c5d7f606e9627e1e2109e4f5d8f"
    "9de72e7ea1fc2264cf7a2ee5738f4414"
)

V4_SHA = (
    "5f2d114ac807b24cdcaf6f9c99874c6fab"
    "7b949fea16e3362d2475050b525e61"
)

LAUNCHER_SHA = (
    "1b7a798a9f506000bd5e87896c01188a5"
    "37b63c4d37dc153a55ce55903a7596f"
)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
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

def freeze_text(path, content):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    if path.exists():

        assert path.read_text() == content, (
            f"Existing frozen artifact differs: {path}"
        )

    else:

        tmp = path.with_suffix(".partial")

        tmp.write_text(content)

        assert tmp.read_text() == content

        os.replace(tmp, path)

    assert path.read_text() == content

def freeze_json(path, obj):

    freeze_text(
        path,
        json.dumps(obj, indent=2)
    )

# ------------------------------------------------------------
# 2. Verify V4 and migration evidence
# ------------------------------------------------------------

assert sha(PREP_REPORT) == PREP_SHA

prep = json.loads(
    PREP_REPORT.read_text()
)

assert prep["overall_completed"] == 24
assert prep["protocol_sha256"] == PSHA
assert prep["test_data_accessed"] is False

assert prep["original_v4_allocation_sha256"] == V4_SHA

assert prep["original_launcher_sha256"] == LAUNCHER_SHA

v4_path = V4 / "exclusive_allocation_v4.json"

assert sha(v4_path) == V4_SHA

v4 = json.loads(
    v4_path.read_text()
)

assert v4["protocol_sha256"] == PSHA
assert v4["test_data_accessed"] is False

assert not (V4 / ".active_writer").exists()

for worker in ["A", "B"]:

    assert not (
        V5 / "workers" / worker / ".active_writer"
    ).exists()

original = V5 / "original_v4_launcher.py"

assert sha(original) == LAUNCHER_SHA

assert (
    V4 / "frozen_environment_preparation.py"
).is_file()

print("Original V4 allocation: PASS")
print("Original launcher integrity: PASS")
print("Previous writer lock: CLEAR")
print("Migration preparation report: PASS")

# ------------------------------------------------------------
# 3. Confirm all eight V4 run states
# ------------------------------------------------------------

inventory = {

    r["run_id"]: r

    for r in prep["checkpoint_inventory"]
}

assert len(inventory) == 8

assert set(inventory) == set(
    v4["colab_remaining_run_ids"]
)

for run_id, record in inventory.items():

    pointer = (
        V4 / "runs" / run_id /
        "latest_verified.json"
    )

    if record["archive"] is not None:

        assert pointer.is_file()

        receipt = json.loads(
            pointer.read_text()
        )

        assert receipt["backup_verified"] is True
        assert receipt["run_id"] == run_id
        assert receipt["allocation_sha256"] == V4_SHA

        assert receipt["archive"] == record["archive"]

        assert receipt["archive_sha256"] == (
            record["archive_sha256"]
        )

        assert receipt["completed_epochs"] == (
            record["completed_epochs"]
        )

        assert receipt["training_finished"] == (
            record["training_finished"]
        )

        assert sha(Path(record["archive"])) == (
            record["archive_sha256"]
        )

    else:

        assert not pointer.exists()
        assert record["completed_epochs"] == 0

    print(
        run_id,
        "| Epoch:", record["completed_epochs"],
        "| Finished:", record["training_finished"]
    )

# ------------------------------------------------------------
# 4. Freeze exclusive worker assignments
# ------------------------------------------------------------

A = [
    "T3__convnext_tiny__seed42",
    "T3__convnext_tiny__seed123",
    "T3__convnext_tiny__seed2026"
]

B = [
    "T4__efficientnet_b0__seed42",
    "T4__efficientnet_b0__seed123",
    "T4__efficientnet_b0__seed2026"
]

assert A == prep["worker_a_candidate_queue"]
assert B == prep["worker_b_candidate_queue"]

assert set(A).isdisjoint(B)

completed_ids = sorted(

    v4["completed_run_ids"]

    + [

        run_id

        for run_id, record in inventory.items()

        if record["training_finished"]
    ]
)

assert len(completed_ids) == 24
assert len(set(completed_ids)) == 24

assert set(completed_ids).isdisjoint(A + B)

assert len(
    set(completed_ids) | set(A) | set(B)
) == 30

assert inventory[A[0]]["completed_epochs"] == 5

allocation = {

    "version": "V5",

    "protocol_sha256": PSHA,

    "supersedes_allocation_sha256": V4_SHA,

    "migration_preparation_sha256": PREP_SHA,

    "original_launcher_sha256": LAUNCHER_SHA,

    "completed_run_ids": completed_ids,

    "colab_remaining_run_ids": A + B,

    "kaggle_remaining_run_ids": [],

    "worker_queues": {
        "A": A,
        "B": B
    },

    "source_checkpoint_inventory": inventory,

    "runtime": v4["runtime"],

    "backup_interval_epochs": 1,

    "training_configuration_changed": False,

    "old_v4_writer_stopped": True,

    "separate_worker_locks": True,

    "supervisor_migration_approval_user_reported": True,

    "test_data_accessed": False
}

ALLOCATION = V5 / "exclusive_allocation_v5.json"

freeze_json(
    ALLOCATION,
    allocation
)

ALLOCATION_SHA = sha(ALLOCATION)

print("\nV5 allocation: FROZEN")
print("Completed runs preserved: 24")
print("Worker A assigned: 3")
print("Worker B assigned: 3")
print("Duplicate assignments: NONE")
print("Allocation SHA256:", ALLOCATION_SHA)

# ------------------------------------------------------------
# 5. Generate V5 workers from the verified V4 launcher
# ------------------------------------------------------------

source = original.read_text()

compile(
    source,
    "original_v4_launcher",
    "exec"
)

start_marker = "# 4. Freeze V4 migration allocation"

end_marker = "# 5. Rebuild frozen dataset interfaces"

assert source.count(start_marker) == 1
assert source.count(end_marker) == 1

start = source.index(start_marker)
end = source.index(end_marker)

assert start < end

# Remove only the original V4 allocation block.
# Retain original preparation, training and backup functions.

prefix = source[:start]
suffix = source[end:]

injection = '''
# 4. Load exclusive V5 worker allocation
# ------------------------------------------------------------

WORKER_ID = "__WORKER_ID__"

V4_OUT = ROOT / "stage04_colab_training_v4"
V5 = ROOT / "stage04_colab_parallel_v5"

assert not (V4_OUT / ".active_writer").exists()

assert sha(
    V4_OUT / "exclusive_allocation_v4.json"
) == "__V4_SHA__"

ALLOCATION_PATH = V5 / "exclusive_allocation_v5.json"

assert sha(ALLOCATION_PATH) == "__V5_SHA__"

ALLOCATION_SHA = sha(ALLOCATION_PATH)

allocation = json.loads(
    ALLOCATION_PATH.read_text()
)

assert allocation["version"] == "V5"
assert allocation["protocol_sha256"] == PSHA
assert allocation["test_data_accessed"] is False

assert allocation["training_configuration_changed"] is False

assert runtime == allocation["runtime"], (
    "Worker runtime differs from approved environment"
)

QUEUE = allocation["worker_queues"][WORKER_ID]

assert len(QUEUE) == 3

assert set(
    allocation["worker_queues"]["A"]
).isdisjoint(
    allocation["worker_queues"]["B"]
)

completed_ids = allocation["completed_run_ids"]

assert len(completed_ids) == 24

assert set(QUEUE).isdisjoint(completed_ids)

assert set(
    allocation["colab_remaining_run_ids"]
) | set(completed_ids) == set(registry.run_id)

v4_inventory = allocation["source_checkpoint_inventory"]

records = {
    r["run_id"]: r
    for r in recovery["results"]
}

OUT = V5 / "workers" / WORKER_ID

OUT.mkdir(parents=True, exist_ok=True)

print("V5 exclusive allocation: PASS")
print("Worker:", WORKER_ID)
print("Worker output:", OUT)
print("Assigned queue:", QUEUE)
print("Original frozen protocol: UNCHANGED")
print("Test data: LOCKED")

# ------------------------------------------------------------
'''

# Exact replacement helper:
# Abort if the original code differs from expectations.

def patch_once(text, old, new):

    assert text.count(old) == 1, (
        f"Unexpected launcher structure: {old[:80]}"
    )

    return text.replace(old, new, 1)

# ------------------------------------------------------------
# 6. Add V4 checkpoint recovery to V5 workers
# ------------------------------------------------------------

anchor = (
    '            elif records[run_id]["status"] == ('
)

new_branch = textwrap.indent(

    textwrap.dedent('''
        # Restore the frozen V4 migration checkpoint.

        elif v4_inventory[run_id]["archive"] is not None:

            prior = v4_inventory[run_id]

            assert not prior["training_finished"]

            plan, finished, history = restore_archive(

                Path(prior["archive"]),

                prior["archive_sha256"],

                run_dir,

                config,

                row.config_sha256
            )

            assert plan["completed_epochs"] == (
                prior["completed_epochs"]
            )

            assert not finished

            print(
                "V4 -> V5 recovery: PASS",
                "| Next epoch:",
                plan["completed_epochs"] + 1
            )

    ''').strip("\n"),

    "            "

) + "\n\n" + anchor

suffix = patch_once(
    suffix,
    anchor,
    new_branch
)

# Verify the allocation embedded in restored archives.

anchor = (
    '        assert m["run_id"] == config["run_id"]'
)

new_check = anchor + '''

        prior_sha = v4_inventory[
            config["run_id"]
        ].get("archive_sha256")

        expected_allocation = (

            allocation["supersedes_allocation_sha256"]

            if expected_sha == prior_sha

            else ALLOCATION_SHA
        )

        assert m["allocation_sha256"] == (
            expected_allocation
        )
'''

suffix = patch_once(
    suffix,
    anchor,
    new_check
)

# Add migration provenance to new backup manifests.

anchor = (
    '        "migration_source": records['
)

suffix = patch_once(

    suffix,

    anchor,

    '''        "migration_v4_source": v4_inventory[
            config["run_id"]
        ].get("archive_sha256"),

        "worker_id": WORKER_ID,

''' + anchor
)

# Embed the V5 allocation instead of V4.

suffix = patch_once(

    suffix,

    '"recovery/exclusive_allocation_v4.json"',

    '"recovery/exclusive_allocation_v5.json"'
)

# ------------------------------------------------------------
# 7. Correct worker-level reporting
# ------------------------------------------------------------

replacements = [

    (
        '"completed_before_migration": 22,',
        '"completed_before_migration": 24,'
    ),

    (
        '"OVERALL PROGRESS:"',
        '"WORKER PROGRESS:"'
    ),

    (
        '22 + len(finished_ids)',
        'len(finished_ids)'
    ),

    (
        '"/ 30"',
        'f"/ {len(QUEUE)}"'
    ),

    (
        'assert len(finished_ids) == 8',
        'assert len(finished_ids) == len(QUEUE)'
    ),

    (
        '"previous_completed_runs": 22,',
        '"worker_id": WORKER_ID,\n'
        '        "previous_completed_runs": 24,'
    ),

    (
        '"newly_completed_runs": 8,',
        '"newly_completed_runs": len(finished_ids),'
    ),

    (
        '"overall_completed_runs": 30,',
        '"worker_completed_runs": len(finished_ids),'
    ),

    (
        '"all_training_finished": True,',
        '"worker_training_finished": True,'
    ),

    (
        '"all_final_checkpoints_verified": True,',
        '"worker_final_checkpoints_verified": True,'
    ),

    (
        '"v4_training_summary.csv"',
        '"v5_worker_training_summary.csv"'
    ),

    (
        '"v4_final_training_report.json"',
        '"v5_worker_final_training_report.json"'
    ),

    (
        'print("STATUS: CELL 161C COMPLETE")',
        'print("STATUS: V5 WORKER COMPLETE", WORKER_ID)'
    ),

    (
        'print("DEFINITIVE TRAINING: 30/30")',
        'print("WORKER TRAINING:", len(finished_ids), "/", len(QUEUE))'
    ),

    (
        'print("REMAINING TRAINING: 0")',
        'print("WORKER REMAINING TRAINING: 0")'
    )
]

for old, new in replacements:

    suffix = patch_once(
        suffix,
        old,
        new
    )

# ------------------------------------------------------------
# 8. Freeze two separate executable worker scripts
# ------------------------------------------------------------

worker_files = {}

for worker_id in ["A", "B"]:

    block = injection.replace(
        "__WORKER_ID__",
        worker_id
    )

    block = block.replace(
        "__V4_SHA__",
        V4_SHA
    )

    block = block.replace(
        "__V5_SHA__",
        ALLOCATION_SHA
    )

    worker_source = (
        prefix + block + suffix
    )

    assert "__WORKER_ID__" not in worker_source
    assert "__V4_SHA__" not in worker_source
    assert "__V5_SHA__" not in worker_source

    assert worker_source.count(
        "runner.run_definitive("
    ) == 1

    assert worker_source.count(
        "max_new_epochs=1"
    ) == 1

    # Syntax verification without executing training.

    compile(

        worker_source,

        f"V5_worker_{worker_id}",

        "exec"
    )

    path = V5 / (
        f"worker_{worker_id}_v5.py"
    )

    freeze_text(
        path,
        worker_source
    )

    worker_files[worker_id] = {

        "path": str(path),

        "sha256": sha(path),

        "assigned_runs":
            allocation["worker_queues"][worker_id],

        "output_directory": str(
            V5 / "workers" / worker_id
        ),

        "syntax_verified": True
    }

    print("\nWorker", worker_id)
    print("Code syntax: PASS")
    print("Script:", path)
    print("SHA256:", sha(path))

# ------------------------------------------------------------
# 9. Save permanent preparation evidence
# ------------------------------------------------------------

release = {

    "version": "V5",

    "protocol_sha256": PSHA,

    "allocation_sha256": ALLOCATION_SHA,

    "original_launcher_sha256": LAUNCHER_SHA,

    "preparation_report_sha256": PREP_SHA,

    "completed_runs": 24,

    "remaining_runs": 6,

    "worker_files": worker_files,

    "duplicate_assignments": False,

    "worker_code_execution_verified": False,

    "additional_training": False,

    "original_checkpoints_modified": False,

    "test_data_accessed": False
}

RELEASE = V5 / "parallel_worker_release.json"

freeze_json(
    RELEASE,
    release
)

print("\n" + "=" * 65)

print("STATUS: CELL 163A COMPLETE")

print("V5 EXCLUSIVE ALLOCATION: FROZEN")

print("WORKER A SCRIPT: VERIFIED")
print("WORKER B SCRIPT: VERIFIED")

print("COMPLETED EXPERIMENTS: 24/30")

print("COLAB A ASSIGNMENTS: 3")
print("COLAB B ASSIGNMENTS: 3")

print("DUPLICATE ASSIGNMENTS: NONE")

print("BACKUP INTERVAL: EVERY EPOCH")

print("ADDITIONAL TRAINING: NONE")

print("ORIGINAL CHECKPOINTS: PRESERVED")

print("TEST DATA: LOCKED")

print("RELEASE:", RELEASE)
print("RELEASE SHA256:", sha(RELEASE))

print("=" * 65)
