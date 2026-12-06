# ============================================================
# BI-EDE | Cell 133C
# Stage 04 Automated Kaggle Worker Preparation
# T2 + T3 | ConvNeXt-Tiny | Six independent runs
# CPU only | No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import ast
import json
import hashlib
import zipfile
import difflib
import pandas as pd
import torch

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()
assert not torch.cuda.is_available()

PROTO133 = ROOT / "definitive_protocol_v1"

OUT133 = ROOT / "stage04_kaggle_automation_v1"

PROTOCOL_SHA133 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

OLD_WORKER_SHA133 = (
    "c89668988e5badd9817053505d2384837"
    "f0a2b0dac5062b3c1f7db7205fca182"
)

RUNNER_SHA133 = (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

ALLOCATION_SHA133 = (
    "0568f6dfc758f20766939978619af892"
    "2235c9db59660c78bcd706f9709e76e5"
)

def sha133(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def write_once133(path, content):

    if path.exists():

        assert path.read_text() == content, path

    else:

        with open(path, "x") as f:
            f.write(content)

# ------------------------------------------------------------
# 1. Verify frozen research artifacts
# ------------------------------------------------------------

protocol_path133 = (
    PROTO133 / "frozen_training_protocol.json"
)

assert sha133(protocol_path133) == PROTOCOL_SHA133

allocation_path133 = (
    ROOT / "definitive_queue_v1"
    / "exclusive_platform_allocation.json"
)

assert sha133(
    allocation_path133
) == ALLOCATION_SHA133

allocation133 = json.loads(
    allocation_path133.read_text()
)

runner_path133 = (
    ROOT / "definitive_runner_stage04_v1"
    / "definitive_runner_stage04.py"
)

assert sha133(runner_path133) == RUNNER_SHA133

registry133 = pd.read_csv(
    PROTO133 / "run_registry.csv"
)

assert len(registry133) == 30

print("Frozen protocol: PASS")
print("Exclusive allocation: PASS")
print("Stage 04 runner: PASS")

# ------------------------------------------------------------
# 2. Recover verified original Kaggle worker
# ------------------------------------------------------------

archive_old133 = (
    ROOT / "kaggle_baseline_recovery_v1"
    / "T1__convnext_tiny__seed42.zip"
)

assert sha133(archive_old133) == (
    "2b48d4389fbe6369013221b7c965721bb"
    "861ef51a3d6d9a89d1aa08f32022d7a"
)

with zipfile.ZipFile(archive_old133) as z:

    recovered133 = {}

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

        assert len(matches) == 1

        recovered133[filename] = z.read(
            matches[0]
        ).decode("utf-8")

original133 = recovered133["worker116.py"]

assert hashlib.sha256(
    original133.encode("utf-8")
).hexdigest() == OLD_WORKER_SHA133

ast.parse(original133)

print("Original automated worker: EXACT MATCH")

# ------------------------------------------------------------
# 3. Construct exclusive Stage 04 Kaggle queue
# ------------------------------------------------------------

assignments133 = []

for regime in ["T2", "T3"]:

    for seed in [42, 123, 2026]:

        run_id = (
            f"{regime}__convnext_tiny__seed{seed}"
        )

        assert run_id in allocation133[
            "kaggle_run_ids"
        ]

        assert run_id not in allocation133[
            "colab_run_ids"
        ]

        row = registry133.loc[
            registry133.run_id == run_id
        ]

        assert len(row) == 1

        row = row.iloc[0]

        config_path = (
            PROTO133 / row.config_path
        )

        assert sha133(config_path) == (
            row.config_sha256
        )

        config = json.loads(
            config_path.read_text()
        )

        assert config["stage"] == 4

        assert config["regime"] == regime
        assert config["seed"] == seed

        assert config["backbone"] == (
            "convnext_tiny"
        )

        assert config["lambda_js"] == (
            0.1 if regime == "T3" else 0.0
        )

        assignments133.append({

            "run_id": run_id,

            "regime": regime,

            "seed": seed,

            "worker_dir": run_id,

            "remote": (
                "mdmahamudulhanhv/"
                f"bi-ede-cnext-{regime.lower()}"
                f"-s{seed}-definitive-v1"
            ),

            "config_sha256": str(
                row.config_sha256
            )

        })

assert len(assignments133) == 6

for key in ["run_id", "worker_dir", "remote"]:

    assert len({
        x[key] for x in assignments133
    }) == 6

expected_ids133 = {

    run_id

    for run_id in allocation133[
        "kaggle_run_ids"
    ]

    if run_id.startswith(("T2__", "T3__"))

}

assert {
    x["run_id"] for x in assignments133
} == expected_ids133

queue133 = {

    "assignments": assignments133,

    "remote_backup_interval_epochs": 3,

    "verified_local_retention": True,

    "protocol_sha256": PROTOCOL_SHA133,

    "allocation_sha256": ALLOCATION_SHA133,

    "stage03_release_required": True,

    "cross_platform_resume_allowed": False,

    "test_data_locked": True

}

print("Stage 04 Kaggle queue: 6/6 PASS")
print("Duplicate run directories: 0")
print("Duplicate remote datasets: 0")

# ------------------------------------------------------------
# 4. Extend original worker without modifying the original
# ------------------------------------------------------------

updated133 = original133

def replace133(old, new):

    global updated133

    assert updated133.count(old) == 1, (
        "Expected worker pattern not unique",
        old[:100]
    )

    updated133 = updated133.replace(
        old, new, 1
    )

# Select by full run ID instead of seed.
# This prevents T2/T3 run identity collisions.

replace133(

    "REQUESTED_SEED = int(sys.argv[3])",

    "REQUESTED_RUN_ID = str(sys.argv[3])"

)

replace133(

    '    if x["seed"] == REQUESTED_SEED',

    '    if x["run_id"] == REQUESTED_RUN_ID'

)

replace133(

    '(BASE / "queue116.json").read_text()',

    '(BASE / "queue133.json").read_text()'

)

replace133(

    'assert cfg["regime"] == "T1"',

    '''assert cfg["regime"] in {"T2", "T3"}
assert cfg["regime"] == ASSIGN["regime"]
assert cfg["stage"] == 4
assert row.config_sha256 == ASSIGN["config_sha256"]
assert cfg["lambda_js"] == (
    0.1 if cfg["regime"] == "T3" else 0.0
)'''

)

# ------------------------------------------------------------
# 5. Connect new Stage 04 runner
# ------------------------------------------------------------

old_runner133 = '''runner = load(
    "runner_worker",
    ROOT / "definitive_runner_v1"
    / "definitive_runner.py"
)'''

new_runner133 = '''stage04_runner_path = Path(
    S["stage04_runner_path"]
)

assert sha(stage04_runner_path) == (
    "bfd4fb5e291df9d202e841923bd329103"
    "d7c5815eda6206d6e5f0cee8a75ef37"
)

runner = load(
    "runner_worker_stage04",
    stage04_runner_path
)

gate_path = Path(S["stage03_gate_path"])
gate_sha = S["stage03_gate_sha256"]

runner.verify_stage04_config(cfg)

runner.verify_stage03_release(
    gate_path,
    gate_sha,
    cfg,
    registry
)

allocation_path = (
    BASE / "exclusive_platform_allocation.json"
)

assert sha(allocation_path) == (
    "0568f6dfc758f20766939978619af892"
    "2235c9db59660c78bcd706f9709e76e5"
)

allocation = json.loads(
    allocation_path.read_text()
)

assert RUN_ID in allocation["kaggle_run_ids"]
assert RUN_ID not in allocation["colab_run_ids"]

print("Stage 03 release gate: PASS", flush=True)
print("Exclusive Stage 04 allocation: PASS", flush=True)'''

replace133(
    old_runner133,
    new_runner133
)

# ------------------------------------------------------------
# 6. Connect regime-specific paired dataset
# ------------------------------------------------------------

replace133(

    '    regime="T1",',

    '    regime=cfg["regime"],'

)

# Verify common selection image arrays before use.

cache_guard133 = '''for cache_name, expected_sha in {

    "selection_clean": (
        "a34d08c062abf06b198a06ae8c60d5f8b"
        "7155374ad00b9fb060852712f29b657"
    ),

    "selection_challenge": (
        "5b901a4b75e30bdedca7932cc45e54a2"
        "4231b8f3f2160edf3c60a12664a65618"
    )

}.items():

    cache_folder = Path(S["cache_root"]) / cache_name

    assert sha(
        cache_folder / "images.npy"
    ) == expected_sha

    assert sha(
        cache_folder / "metadata.json"
    ) == S["cache_metadata_sha256"][cache_name]

print("Exact selection caches: 2/2 PASS", flush=True)

'''

replace133(

    "clean = cachelib.FixedEvaluationCache(",

    cache_guard133
    + "clean = cachelib.FixedEvaluationCache("

)

# ------------------------------------------------------------
# 7. Pass mandatory release evidence into runner
# ------------------------------------------------------------

replace133(

    "        selection_api=api,\n",

    """        selection_api=api,
        stage03_gate_path=gate_path,
        stage03_gate_sha=gate_sha,
"""

)

# ------------------------------------------------------------
# 8. Stage 04-specific recovery metadata
# ------------------------------------------------------------

replace133(

    'WORKER / "runtime_116.json"',

    'WORKER / "runtime_133.json"'

)

replace133(

    'f"BI-EDE ConvNeXt T1 Seed {SEED} Checkpoint"',

    'f"BI-EDE ConvNeXt {cfg[\'regime\']} Seed {SEED} Checkpoint"'

)

replace133(

    '''                "worker116.py",
                "worker_settings.json",
                "queue116.json",
                "exclusive_platform_allocation.json"''',

    '''                "worker133.py",
                "worker_settings.json",
                "queue133.json",
                "exclusive_platform_allocation.json"'''

)

# Include the exact Stage 04 runner and gate evidence
# in every remote checkpoint recovery archive.

replace133(

    '    with zipfile.ZipFile(archive) as z:',

    '''    with zipfile.ZipFile(archive) as z:'''

)

anchor133 = '''                z.write(
                    BASE / name,
                    f"recovery/{name}"
                )'''

replace133(

    anchor133,

    anchor133 + '''

            z.write(
                stage04_runner_path,
                "recovery/definitive_runner_stage04.py"
            )

            z.write(
                gate_path,
                "recovery/stage03_release_gate.json"
            )'''

)

replace133(

    'WORKER / "baseline_summary116.json"',

    'WORKER / "stage04_summary133.json"'

)

replace133(

    'print("BASELINE TRAINING FINISHED", flush=True)',

    'print("STAGE 04 TRAINING FINISHED", flush=True)'

)

# Add regime and release linkage to backup manifest.

replace133(

    '''        "protocol_sha256": S["protocol_sha256"],
        "config_sha256": row.config_sha256,''',

    '''        "protocol_sha256": S["protocol_sha256"],
        "config_sha256": row.config_sha256,
        "regime": cfg["regime"],
        "stage04_runner_sha256": sha(stage04_runner_path),
        "stage03_gate_sha256": gate_sha,'''

)

# ------------------------------------------------------------
# 9. Verify syntax and preserved critical functions
# ------------------------------------------------------------

old_ast133 = ast.parse(original133)
new_ast133 = ast.parse(updated133)

compile(

    updated133,

    "worker133.py",

    "exec"

)

old_functions133 = {

    node.name: node

    for node in old_ast133.body

    if isinstance(node, ast.FunctionDef)

}

new_functions133 = {

    node.name: node

    for node in new_ast133.body

    if isinstance(node, ast.FunctionDef)

}

preserved133 = [

    "sha",

    "load",

    "write_json",

    "build",

    "inspect_run",

    "get_receipts",

    "remote_match",

    "verify_and_prune"

]

for name in preserved133:

    assert ast.dump(

        old_functions133[name],

        include_attributes=False

    ) == ast.dump(

        new_functions133[name],

        include_attributes=False

    ), name

    print(
        "Original function preserved:",
        name,
        "| PASS"
    )

assert 'regime=cfg["regime"]' in updated133

assert "stage03_gate_path=gate_path" in updated133

assert "stage03_gate_sha=gate_sha" in updated133

assert "REQUESTED_SEED" not in updated133

assert 'regime="T1"' not in updated133

print("Updated worker syntax: PASS")
print("Regime-specific training dataset: PASS")
print("Mandatory Stage 03 gate linkage: PASS")

# ------------------------------------------------------------
# 10. Save worker and queue
# ------------------------------------------------------------

OUT133.mkdir(exist_ok=True)

worker_path133 = OUT133 / "worker133.py"

write_once133(
    worker_path133,
    updated133
)

write_once133(

    OUT133 / "queue133.json",

    json.dumps(queue133, indent=2)

)

write_once133(

    OUT133 / "exclusive_platform_allocation.json",

    allocation_path133.read_text()

)

assert sha133(

    OUT133 / "exclusive_platform_allocation.json"

) == ALLOCATION_SHA133

# Preserve original settings as a TEMPLATE only.
# Actual gate path/hash and cache metadata hashes
# must be supplied by a later verified launcher.

settings133 = json.loads(

    recovered133["worker_settings.json"]

)

settings133.update({

    "stage04_runner_path": None,

    "stage03_gate_path": None,

    "stage03_gate_sha256": None,

    "cache_metadata_sha256": None

})

write_once133(

    OUT133 / "worker_settings_template.json",

    json.dumps(settings133, indent=2)

)

diff133 = "".join(

    difflib.unified_diff(

        original133.splitlines(keepends=True),

        updated133.splitlines(keepends=True),

        fromfile="worker116.py",

        tofile="worker133.py"

    )

)

write_once133(

    OUT133 / "worker_changes.diff",

    diff133

)

print("\nVersioned Kaggle worker: SAVED")
print("Worker SHA256:", sha133(worker_path133))

# ------------------------------------------------------------
# 11. Preparation report
# ------------------------------------------------------------

report133 = {

    "protocol_sha256": PROTOCOL_SHA133,

    "allocation_sha256": ALLOCATION_SHA133,

    "original_worker_sha256": OLD_WORKER_SHA133,

    "new_worker_sha256": sha133(worker_path133),

    "stage04_runner_sha256": RUNNER_SHA133,

    "original_worker_modified": False,

    "stage04_kaggle_runs": 6,

    "T2_runs": 3,

    "T3_runs": 3,

    "unique_worker_directories": 6,

    "unique_remote_datasets": 6,

    "remote_backup_interval_epochs": 3,

    "verified_local_retention": True,

    "preserved_functions": preserved133,

    "worker_syntax_passed": True,

    "stage03_release_required": True,

    "worker_settings_finalized": False,

    "dual_gpu_launcher_prepared": False,

    "fresh_remote_inventory_checked": False,

    "actual_gpu_integration_tested": False,

    "training_started": False,

    "test_data_accessed": False

}

write_once133(

    OUT133 / "preparation_report.json",

    json.dumps(report133, indent=2)

)

# ------------------------------------------------------------
# 12. Permanent archive
# ------------------------------------------------------------

files133 = [

    worker_path133,

    OUT133 / "queue133.json",

    OUT133 / "exclusive_platform_allocation.json",

    OUT133 / "worker_settings_template.json",

    OUT133 / "worker_changes.diff",

    OUT133 / "preparation_report.json"

]

integrity133 = {

    path.name: sha133(path)

    for path in files133

}

integrity_path133 = OUT133 / "integrity.json"

write_once133(

    integrity_path133,

    json.dumps(integrity133, indent=2)

)

stamp133 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

archive133 = ROOT / (
    f"BI-EDE_Cell133C_Kaggle_Stage04_{stamp133}.zip"
)

with zipfile.ZipFile(

    archive133,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for path in files133 + [integrity_path133]:

        z.write(path, path.name)

with zipfile.ZipFile(archive133) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == (
        set(integrity133) | {"integrity.json"}
    )

    for name, expected in integrity133.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    assert json.loads(
        z.read("integrity.json")
    ) == integrity133

# ------------------------------------------------------------
# 13. Final status
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 04 KAGGLE QUEUE PREPARATION")
print("=" * 65)

print(

    pd.DataFrame(assignments133)[[
        "regime",
        "seed",
        "run_id",
        "remote"
    ]].to_string(index=False)

)

print("\nWorker:", worker_path133)

print("Worker SHA256:", sha133(worker_path133))

print("Permanent archive:", archive133)

print("Archive SHA256:", sha133(archive133))

print("\nSTATUS: CELL 133C COMPLETE")
print("STAGE 04 KAGGLE WORKER: PREPARED")
print("KAGGLE RUN QUEUE: 6/6 PASS")
print("UNIQUE WORKER DIRECTORIES: 6/6")
print("ORIGINAL WORKER FUNCTIONS: PRESERVED")
print("REMOTE BACKUP INTERVAL: 3 EPOCHS")
print("VERIFIED CHECKPOINT RETENTION: ENABLED")
print("PERMANENT BACKUP: PASS")
print("FINAL WORKER SETTINGS: PENDING")
print("DUAL GPU LAUNCHER: PENDING")
print("ACTUAL GPU INTEGRATION: PENDING")
print("STAGE 03 RELEASE GATE: REQUIRED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
