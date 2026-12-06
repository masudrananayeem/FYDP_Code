# ============================================================
# BI-EDE | Cell 131C
# Stage 04 Definitive Runner Preparation
# Versioned extension of verified Stage 03 runner
# CPU only | No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import ast
import math
import shutil
import zipfile
import difflib
import pandas as pd
import torch

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()
assert not torch.cuda.is_available()

PROTO131 = ROOT / "definitive_protocol_v1"

OLD131 = ROOT / "definitive_runner_v1"

NEW131 = ROOT / "definitive_runner_stage04_v1"

PROTOCOL_SHA131 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

RUNNER_SHA131 = (
    "34192fec877d7ab82a3b930ae8157df8"
    "d3f72faebe36c0eee7b16283e329ee97"
)

ALLOCATION_SHA131 = (
    "0568f6dfc758f20766939978619af892"
    "2235c9db59660c78bcd706f9709e76e5"
)

def sha131(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def write_once131(path, content):

    if path.exists():

        assert path.read_text() == content, (
            "Existing release differs",
            str(path)
        )

    else:

        with open(path, "x") as f:
            f.write(content)

# ------------------------------------------------------------
# 1. Verify original frozen artifacts
# ------------------------------------------------------------

protocol_path131 = (
    PROTO131 / "frozen_training_protocol.json"
)

assert sha131(protocol_path131) == PROTOCOL_SHA131

protocol131 = json.loads(
    protocol_path131.read_text()
)

original_path131 = OLD131 / "definitive_runner.py"

assert sha131(original_path131) == RUNNER_SHA131

allocation_path131 = (
    ROOT
    / "definitive_queue_v1"
    / "exclusive_platform_allocation.json"
)

assert sha131(
    allocation_path131
) == ALLOCATION_SHA131

allocation131 = json.loads(
    allocation_path131.read_text()
)

assert allocation131[
    "protocol_sha256"
] == PROTOCOL_SHA131

assert allocation131["duplicate_run_ids"] == 0

assert allocation131[
    "cross_platform_checkpoint_resume"
] is False

assert allocation131["test_data_locked"] is True

print("Frozen training protocol: PASS")
print("Original definitive runner: PASS")
print("Exclusive platform allocation: PASS")

# ------------------------------------------------------------
# 2. Verify all 30 frozen configurations
# ------------------------------------------------------------

registry131 = pd.read_csv(
    PROTO131 / "run_registry.csv"
)

assert len(registry131) == 30
assert registry131.run_id.is_unique

stage3_131 = registry131[
    registry131.regime == "T1"
].copy()

stage4_131 = registry131[
    registry131.regime.isin(["T2", "T3", "T4"])
].copy()

assert len(stage3_131) == 9
assert len(stage4_131) == 21

assert stage4_131.regime.value_counts().to_dict() == {
    "T2": 9,
    "T3": 9,
    "T4": 3
}

colab131 = set(
    allocation131["colab_run_ids"]
)

kaggle131 = set(
    allocation131["kaggle_run_ids"]
)

assert len(colab131) == 21
assert len(kaggle131) == 9

assert not (colab131 & kaggle131)

assert (
    colab131 | kaggle131
) == set(registry131.run_id)

stage4_colab131 = stage4_131[
    stage4_131.run_id.isin(colab131)
]

stage4_kaggle131 = stage4_131[
    stage4_131.run_id.isin(kaggle131)
]

assert len(stage4_colab131) == 15
assert len(stage4_kaggle131) == 6

configs131 = {}

for row in registry131.itertuples(index=False):

    path = PROTO131 / row.config_path

    assert sha131(path) == row.config_sha256

    cfg = json.loads(path.read_text())

    assert cfg["run_id"] == row.run_id
    assert cfg["regime"] == row.regime
    assert cfg["backbone"] == row.backbone
    assert cfg["seed"] == int(row.seed)

    assert cfg["seed"] in [42, 123, 2026]

    assert cfg["resolution"] == 384
    assert cfg["batch_size"] == 16
    assert cfg["epochs"] == 25

    assert cfg["backbone_lr"] == 1e-4
    assert cfg["head_lr"] == 1e-3
    assert cfg["weight_decay"] == 1e-4

    assert cfg["definitive_experiment"] is True

    assert cfg["protocol_sha256"] == (
        PROTOCOL_SHA131
    )

    expected_stage = (
        3 if cfg["regime"] == "T1" else 4
    )

    assert cfg["stage"] == expected_stage

    expected_lambda = (
        0.1 if cfg["regime"] == "T3" else 0.0
    )

    assert math.isclose(
        cfg["lambda_js"],
        expected_lambda,
        rel_tol=0,
        abs_tol=1e-12
    )

    if cfg["regime"] == "T4":

        assert cfg["backbone"] == "efficientnet_b0"

    configs131[row.run_id] = cfg

print("Frozen run configurations: 30/30 PASS")
print("Stage 04 configurations: 21/21 PASS")
print("Stage 04 Colab allocation: 15")
print("Stage 04 Kaggle allocation: 6")

# ------------------------------------------------------------
# 3. Verify revised training mask policy
# ------------------------------------------------------------

mask_entry131 = protocol131[
    "input_artifacts"
]["revised_mask_manifest"]

mask_path131 = Path(
    mask_entry131["path"]
)

assert sha131(mask_path131) == (
    mask_entry131["sha256"]
)

manifest131 = pd.read_csv(mask_path131)

train131 = manifest131[
    manifest131.proposed_split == "train"
].copy()

assert len(train131) == 1823
assert train131.file_id.is_unique

eligible_status131 = (
    train131.background_randomization_eligible
    .astype(str)
    .str.lower()
)

assert eligible_status131.isin(
    ["true", "false", "1", "0"]
).all()

eligible131 = eligible_status131.isin(
    ["true", "1"]
)

randomized_count131 = int(
    eligible131.sum()
)

fallback_count131 = int(
    (~eligible131).sum()
)

assert randomized_count131 == 1594
assert fallback_count131 == 229

print("\nREVISED TRAINING POPULATION")
print("Original images:", len(train131))
print("Randomization eligible:", randomized_count131)
print("Standard-view fallback:", fallback_count131)
print("Revised mask policy: PASS")

# ------------------------------------------------------------
# 4. Read original verified runner
# ------------------------------------------------------------

source131 = original_path131.read_text()

original_ast131 = ast.parse(source131)

updated131 = source131

def replace_once131(old, new):

    global updated131

    assert updated131.count(old) == 1, (
        "Expected source pattern not unique",
        old[:100]
    )

    updated131 = updated131.replace(
        old, new, 1
    )

# ------------------------------------------------------------
# 5. Add Stage 04 configuration and gate validation
# ------------------------------------------------------------

helpers131 = '''
def verify_stage04_config(config):

    assert config["definitive_experiment"] is True
    assert config["stage"] == 4

    regime = config["regime"]
    backbone = config["backbone"]

    assert regime in {"T2", "T3", "T4"}

    assert backbone in {
        "mobilenet_v3_small",
        "efficientnet_b0",
        "convnext_tiny"
    }

    assert int(config["seed"]) in {42, 123, 2026}

    assert config["run_id"] == (
        f"{regime}__{backbone}__seed{config['seed']}"
    )

    assert config["resolution"] == 384
    assert config["batch_size"] == 16
    assert config["epochs"] == 25

    assert config["backbone_lr"] == 1e-4
    assert config["head_lr"] == 1e-3
    assert config["weight_decay"] == 1e-4

    expected_lambda = 0.1 if regime == "T3" else 0.0

    assert math.isclose(
        float(config["lambda_js"]),
        expected_lambda,
        rel_tol=0,
        abs_tol=1e-12
    )

    if regime == "T4":
        assert backbone == "efficientnet_b0"

def verify_stage03_release(
    gate_path, gate_sha, config, registry
):

    import hashlib

    gate_path = Path(gate_path)

    assert gate_path.is_file(), (
        "Stage 03 release evidence is missing."
    )

    assert hashlib.sha256(
        gate_path.read_bytes()
    ).hexdigest() == gate_sha

    gate = json.loads(gate_path.read_text())

    assert gate["protocol_sha256"] == (
        config["protocol_sha256"]
    )

    assert gate["stage03_full_gate_passed"] is True

    expected_ids = set(
        registry.loc[
            registry.regime == "T1",
            "run_id"
        ]
    )

    assert len(expected_ids) == 9

    assert set(
        gate["completed_t1_run_ids"]
    ) == expected_ids

    assert gate["test_data_accessed"] is False

def verify_stage04_epoch_metrics(
    config, train_metrics, loader_length
):

    verify_stage04_config(config)

    assert train_metrics["images_seen"] == 1823

    regime = config["regime"]

    expected_randomized = (
        1594 if regime in {"T2", "T3"} else 0
    )

    assert train_metrics["randomized_images"] == (
        expected_randomized
    ), (
        "Randomization exposure mismatch",
        regime,
        train_metrics["randomized_images"],
        expected_randomized
    )

    consistency = float(
        train_metrics["consistency_loss"]
    )

    assert math.isfinite(consistency)

    if regime in {"T2", "T4"}:

        assert abs(consistency) < 1e-8

    else:

        assert consistency >= -1e-7

    assert math.isfinite(
        train_metrics["mean_batch_loss"]
    )

    assert math.isfinite(
        train_metrics["mean_batch_classification"]
    )

    updates = int(
        train_metrics["optimizer_updates"]
    )

    skipped = int(
        train_metrics["amp_skipped_updates"]
    )

    assert updates > 0
    assert skipped >= 0
    assert loader_length == 114
    assert updates + skipped == loader_length

    return updates, skipped

'''

replace_once131(
    "def run_definitive(",
    helpers131 + "def run_definitive("
)

# ------------------------------------------------------------
# 6. Add mandatory Stage 03 gate arguments
# ------------------------------------------------------------

replace_once131(

    """    selection_api,
    max_new_epochs=1""",

    """    selection_api,
    stage03_gate_path,
    stage03_gate_sha,
    max_new_epochs=1"""

)

# ------------------------------------------------------------
# 7. Replace T1-only configuration restrictions
# ------------------------------------------------------------

replace_once131(

    """    assert config["definitive_experiment"] is True
    assert config["stage"] == 3
    assert config["regime"] == "T1" """.rstrip(),

    """    verify_stage04_config(config)

    verify_stage03_release(
        stage03_gate_path,
        stage03_gate_sha,
        config,
        registry
    )"""

)

# ------------------------------------------------------------
# 8. Replace T1-only epoch metric restrictions
# ------------------------------------------------------------

old_metrics131 = '''            assert train_metrics["images_seen"] == 1823
            assert train_metrics["randomized_images"] == 0

            assert abs(
                train_metrics["consistency_loss"]
            ) < 1e-8

            assert math.isfinite(
                train_metrics["mean_batch_loss"]
            )

            updates = int(
                train_metrics["optimizer_updates"]
            )

            skipped = int(
                train_metrics["amp_skipped_updates"]
            )

            assert updates > 0
            assert updates + skipped == len(loader)'''

new_metrics131 = '''            updates, skipped = verify_stage04_epoch_metrics(
                config,
                train_metrics,
                len(loader)
            )'''

replace_once131(
    old_metrics131,
    new_metrics131
)

updated_ast131 = ast.parse(updated131)

compile(
    updated131,
    "definitive_runner_stage04.py",
    "exec"
)

print("\nStage 04 runner modification: PASS")
print("Python syntax validation: PASS")

# ------------------------------------------------------------
# 9. Verify unchanged original helper functions
# ------------------------------------------------------------

original_functions131 = {

    node.name: node

    for node in original_ast131.body

    if isinstance(node, ast.FunctionDef)
}

updated_functions131 = {

    node.name: node

    for node in updated_ast131.body

    if isinstance(node, ast.FunctionDef)
}

unchanged131 = []

for name, original_node in original_functions131.items():

    if name == "run_definitive":
        continue

    assert ast.dump(
        original_node,
        include_attributes=False
    ) == ast.dump(
        updated_functions131[name],
        include_attributes=False
    ), name

    unchanged131.append(name)

print("Original helper functions preserved:")

for name in unchanged131:
    print("  ", name, "| PASS")

# ------------------------------------------------------------
# 10. CPU-only validation of new regime guards
# ------------------------------------------------------------

# Load only the new validation helper functions.
# Do not execute the training runner.

namespace131 = {
    "math": math,
    "json": json,
    "Path": Path
}

exec(
    compile(
        helpers131,
        "stage04_validation_helpers",
        "exec"
    ),
    namespace131
)

check_config131 = namespace131[
    "verify_stage04_config"
]

check_metrics131 = namespace131[
    "verify_stage04_epoch_metrics"
]

synthetic_results131 = []

for row in stage4_131.itertuples(index=False):

    cfg = configs131[row.run_id]

    check_config131(cfg)

    regime = cfg["regime"]

    metrics = {

        "images_seen": 1823,

        "randomized_images": (
            1594 if regime in {"T2", "T3"} else 0
        ),

        "consistency_loss": (
            0.01 if regime == "T3" else 0.0
        ),

        "mean_batch_loss": 0.8,

        "mean_batch_classification": 0.799
        if regime == "T3" else 0.8,

        "optimizer_updates": 114,

        "amp_skipped_updates": 0
    }

    assert check_metrics131(
        cfg,
        metrics,
        114
    ) == (114, 0)

    synthetic_results131.append({
        "run_id": row.run_id,
        "regime": regime,
        "configuration_guard": "PASS",
        "synthetic_metric_guard": "PASS"
    })

print("\nStage 04 configuration guards: 21/21 PASS")
print("Synthetic epoch metric guards: 21/21 PASS")

# ------------------------------------------------------------
# 11. Verify invalid configurations are rejected
# ------------------------------------------------------------

def must_reject131(function, *args):

    try:

        function(*args)

    except AssertionError:

        return True

    raise RuntimeError(
        "Invalid input was unexpectedly accepted."
    )

t2_cfg131 = configs131[
    "T2__efficientnet_b0__seed42"
]

t3_cfg131 = configs131[
    "T3__efficientnet_b0__seed42"
]

t4_cfg131 = configs131[
    "T4__efficientnet_b0__seed42"
]

t1_cfg131 = configs131[
    "T1__efficientnet_b0__seed42"
]

negative_checks131 = {

    "reject_T1": must_reject131(
        check_config131,
        t1_cfg131
    ),

    "reject_wrong_T2_lambda": must_reject131(
        check_config131,
        {**t2_cfg131, "lambda_js": 0.1}
    ),

    "reject_wrong_T3_lambda": must_reject131(
        check_config131,
        {**t3_cfg131, "lambda_js": 0.5}
    ),

    "reject_wrong_T4_backbone": must_reject131(
        check_config131,
        {
            **t4_cfg131,
            "backbone": "convnext_tiny",
            "run_id": "T4__convnext_tiny__seed42"
        }
    ),

    "reject_wrong_resolution": must_reject131(
        check_config131,
        {**t3_cfg131, "resolution": 320}
    )
}

valid_metrics131 = {

    "images_seen": 1823,
    "randomized_images": 1594,
    "consistency_loss": 0.01,
    "mean_batch_loss": 0.8,
    "mean_batch_classification": 0.799,
    "optimizer_updates": 114,
    "amp_skipped_updates": 0
}

negative_checks131[
    "reject_wrong_randomization_count"
] = must_reject131(
    check_metrics131,
    t3_cfg131,
    {
        **valid_metrics131,
        "randomized_images": 1593
    },
    114
)

negative_checks131[
    "reject_nonfinite_consistency"
] = must_reject131(
    check_metrics131,
    t3_cfg131,
    {
        **valid_metrics131,
        "consistency_loss": float("nan")
    },
    114
)

negative_checks131[
    "reject_T2_active_consistency"
] = must_reject131(
    check_metrics131,
    t2_cfg131,
    valid_metrics131,
    114
)

negative_checks131[
    "reject_wrong_optimizer_update_count"
] = must_reject131(
    check_metrics131,
    t3_cfg131,
    {
        **valid_metrics131,
        "optimizer_updates": 113
    },
    114
)

# Missing Stage 03 release evidence must block execution.

missing_gate131 = ROOT / (
    "__missing_stage03_gate_test_131__.json"
)

assert not missing_gate131.exists()

negative_checks131[
    "reject_missing_stage03_release"
] = must_reject131(
    namespace131["verify_stage03_release"],
    missing_gate131,
    "0" * 64,
    t3_cfg131,
    registry131
)

assert all(negative_checks131.values())

print(
    "Invalid configuration/metric rejection:",
    len(negative_checks131),
    "/",
    len(negative_checks131),
    "PASS"
)

for name in negative_checks131:
    print("  ", name, "| PASS")

# ------------------------------------------------------------
# 12. Save versioned Stage 04 runner
# ------------------------------------------------------------

NEW131.mkdir(exist_ok=True)

new_path131 = NEW131 / "definitive_runner_stage04.py"

write_once131(
    new_path131,
    updated131
)

assert new_path131.read_text() == updated131

new_sha131 = sha131(new_path131)

selection_api131 = OLD131 / "selection_api.json"

api131 = json.loads(
    selection_api131.read_text()
)

assert api131["input_mode"] == "float"
assert api131["stop_key"] == "early_stop"

write_once131(
    NEW131 / "selection_api.json",
    selection_api131.read_text()
)

diff131 = "".join(

    difflib.unified_diff(

        source131.splitlines(keepends=True),

        updated131.splitlines(keepends=True),

        fromfile="definitive_runner_v1.py",

        tofile="definitive_runner_stage04_v1.py"

    )

)

write_once131(
    NEW131 / "runner_changes.diff",
    diff131
)

guard_results131 = pd.DataFrame(
    synthetic_results131
)

write_once131(
    NEW131 / "synthetic_guard_results.csv",
    guard_results131.to_csv(index=False)
)

print("\nVersioned Stage 04 runner: SAVED")
print("Runner SHA256:", new_sha131)

# ------------------------------------------------------------
# 13. Save preparation report
# ------------------------------------------------------------

report131 = {

    "protocol_sha256": PROTOCOL_SHA131,

    "allocation_sha256": ALLOCATION_SHA131,

    "original_runner_sha256": RUNNER_SHA131,

    "stage04_runner_sha256": new_sha131,

    "original_runner_modified": False,

    "frozen_protocol_modified": False,

    "run_registry_modified": False,

    "stage04_runs": 21,

    "colab_stage04_runs": 15,

    "kaggle_stage04_runs": 6,

    "train_original_images": 1823,

    "paired_views_per_epoch": 3646,

    "T2_T3_randomized_images_per_epoch": 1594,

    "T2_T3_fallback_images_per_epoch": 229,

    "T4_randomized_images_per_epoch": 0,

    "lambda_js": {
        "T2": 0.0,
        "T3": 0.1,
        "T4": 0.0
    },

    "preserved_original_helpers": unchanged131,

    "syntax_validation_passed": True,

    "synthetic_guard_tests": 21,

    "negative_guard_tests": negative_checks131,

    "stage03_release_required": True,

    "required_stage03_release_fields": [

        "protocol_sha256",

        "stage03_full_gate_passed",

        "completed_t1_run_ids",

        "test_data_accessed"

    ],

    "stage04_gpu_integration_tested": False,

    "actual_epoch_execution_tested": False,

    "stage04_automatic_queue_prepared": False,

    "training_started": False,

    "test_data_accessed": False

}

report_path131 = NEW131 / "preparation_report.json"

write_once131(

    report_path131,

    json.dumps(report131, indent=2)

)

# Confirm the original runner and protocol
# remain byte-for-byte unchanged.

assert sha131(original_path131) == RUNNER_SHA131

assert sha131(protocol_path131) == PROTOCOL_SHA131

assert sha131(
    allocation_path131
) == ALLOCATION_SHA131

print("Original runner unchanged: PASS")
print("Frozen protocol unchanged: PASS")
print("Platform allocation unchanged: PASS")

# ------------------------------------------------------------
# 14. Permanent versioned backup archive
# ------------------------------------------------------------

files131 = [

    new_path131,

    NEW131 / "selection_api.json",

    NEW131 / "runner_changes.diff",

    NEW131 / "synthetic_guard_results.csv",

    report_path131

]

integrity131 = {

    p.name: sha131(p)

    for p in files131

}

integrity_path131 = NEW131 / "integrity.json"

write_once131(

    integrity_path131,

    json.dumps(integrity131, indent=2)

)

stamp131 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

archive131 = ROOT / (
    f"BI-EDE_Cell131C_Stage04_Runner_{stamp131}.zip"
)

with zipfile.ZipFile(

    archive131,
    "x",
    zipfile.ZIP_DEFLATED

) as z:

    for path in files131 + [integrity_path131]:

        z.write(path, path.name)

with zipfile.ZipFile(archive131) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == (
        set(integrity131) | {"integrity.json"}
    )

    for name, expected in integrity131.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    assert json.loads(
        z.read("integrity.json")
    ) == integrity131

# ------------------------------------------------------------
# 15. Final output
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 04 RUNNER PREPARATION SUMMARY")
print("=" * 65)

print(
    stage4_131.groupby(
        ["regime", "backbone"]
    ).size().to_string()
)

print("\nNew runner:", new_path131)

print("Runner SHA256:", new_sha131)

print("Preparation report:", report_path131)

print("Report SHA256:", sha131(report_path131))

print("Permanent archive:", archive131)

print("Archive SHA256:", sha131(archive131))

print("\nSTATUS: CELL 131C COMPLETE")
print("STAGE 04 RUNNER: PREPARED")
print("ORIGINAL RUNNER: UNCHANGED")
print("FROZEN PROTOCOL: UNCHANGED")
print("STAGE 04 CONFIGURATIONS: 21/21 PASS")
print("SYNTHETIC METRIC GUARDS: 21/21 PASS")
print("NEGATIVE GUARD TESTS: PASS")
print("PERMANENT BACKUP: PASS")
print("ACTUAL GPU INTEGRATION: PENDING")
print("AUTOMATED TRAINING QUEUE: PENDING")
print("STAGE 03 FULL GATE: REQUIRED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
