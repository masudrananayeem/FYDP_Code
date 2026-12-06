# ============================================================
# BI-EDE | Cell 172C-D
# Diagnose original validation metric definition
# CPU only | Read-only checkpoint access
# ============================================================

from pathlib import Path

import ast
import io
import json
import inspect
import hashlib
import zipfile

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    accuracy_score
)

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

MASTER = (
    ROOT / "master_checkpoint_consolidation_v1"
    / "master_inventory_corrected_v1.json"
)

TRAINER = (
    ROOT / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "trainer_core.py"
)

FAILED_REPORT = (
    ROOT / "formal_training_audit_v1"
    / "20261202T034705_368035Z"
    / "scientific_audit_report.json"
)

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

assert sha(MASTER) == (
    "54860cac2320117cd92534a093e938cf"
    "1447f6bbd97f6c290ea6ec7d86b8f639"
)

assert sha(FAILED_REPORT) == (
    "98f59b3918a7b875cfb6bac3bb1caf0"
    "ecf23e57a33cc25193ed0cfdbd0419fdf"
)

assert sha(PROTO) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol = json.loads(PROTO.read_text())

assert sha(TRAINER) == (
    protocol["input_artifacts"]
    ["trainer"]["sha256"]
)

print("Master inventory: PASS")
print("Failed audit evidence: PRESERVED")
print("Original trainer integrity: PASS")

# ------------------------------------------------------------
# 1. Recover exact original metric implementation
# ------------------------------------------------------------

source = TRAINER.read_text()

tree = ast.parse(source)

functions = {

    node.name: node

    for node in tree.body

    if isinstance(node, ast.FunctionDef)
}

assert "evaluate" in functions

visited = set()

def print_function(name):

    if name in visited:
        return

    if name not in functions:
        return

    visited.add(name)

    node = functions[name]

    print("\n" + "=" * 65)
    print("ORIGINAL FUNCTION:", name)
    print("=" * 65)

    print(
        ast.get_source_segment(
            source, node
        )
    )

    for item in ast.walk(node):

        if isinstance(item, ast.Call):

            if isinstance(item.func, ast.Name):

                helper = item.func.id

                if helper in functions:

                    print_function(helper)

print_function("evaluate")

print_function("initial_selection")
print_function("update_selection")

# ------------------------------------------------------------
# 2. Read first failed experiment
# ------------------------------------------------------------

master = json.loads(MASTER.read_text())

RUN_ID = "T1__convnext_tiny__seed123"

matches = [

    row for row in master["records"]

    if row["run_id"] == RUN_ID
]

assert len(matches) == 1

record = matches[0]

archive = Path(record["archive"])

assert sha(archive) == (
    record["archive_sha256"]
)

with zipfile.ZipFile(archive) as z:

    history_members = [

        name for name in z.namelist()

        if Path(name).name == "history.csv"
    ]

    assert len(history_members) == 1

    history_member = history_members[0]

    prefix = history_member[
        :-len("history.csv")
    ]

    history = pd.read_csv(
        io.BytesIO(z.read(history_member))
    )

    clean = pd.read_csv(

        io.BytesIO(

            z.read(
                prefix
                + "selection_predictions/"
                + "epoch_0000_clean.csv"
            )
        )
    )

    challenge = pd.read_csv(

        io.BytesIO(

            z.read(
                prefix
                + "selection_predictions/"
                + "epoch_0000_challenge.csv"
            )
        )
    )

assert len(clean) == 445
assert len(challenge) == 1179

print("\nCheckpoint archive: PASS")

# ------------------------------------------------------------
# 3. Diagnostic metric comparison
# ------------------------------------------------------------

columns = ["p_0", "p_1", "p_2"]

def metrics(frame):

    y = frame.label.to_numpy(dtype=int)

    p = frame[columns].to_numpy(dtype=float)

    assert np.isfinite(p).all()

    predicted = p.argmax(axis=1)

    return {

        "rows": len(frame),

        "macro_f1": float(

            f1_score(

                y,

                predicted,

                labels=[0, 1, 2],

                average="macro",

                zero_division=0
            )
        ),

        "accuracy": float(

            accuracy_score(y, predicted)
        ),

        "mean_saved_nll": float(
            frame.nll.mean()
        ),

        "nll_from_probabilities": float(

            -np.log(

                np.clip(

                    p[np.arange(len(y)), y],

                    1e-30,

                    1.0
                )

            ).mean()
        )
    }

assert challenge.groupby(
    "file_id"
).label.nunique().eq(1).all()

aggregated = (

    challenge.groupby(
        "file_id",
        as_index=False
    )

    .agg({

        "label": "first",

        "p_0": "mean",

        "p_1": "mean",

        "p_2": "mean",

        "nll": "mean"
    })
)

h = history.iloc[0]

comparison = [

    {

        "method": "Original clean history",

        "rows": 445,

        "macro_f1": h["clean_macro_f1"],

        "accuracy": h["clean_accuracy"],

        "mean_saved_nll": h["clean_nll"]
    },

    {

        "method": "Clean predictions",

        **metrics(clean)
    },

    {

        "method": "Original challenge history",

        "rows": 1179,

        "macro_f1": h["challenge_macro_f1"],

        "accuracy": h["challenge_accuracy"],

        "mean_saved_nll": h["challenge_nll"]
    },

    {

        "method": "Challenge variant-level",

        **metrics(challenge)
    },

    {

        "method": "Challenge image-level mean",

        **metrics(aggregated)
    }
]

comparison_df = pd.DataFrame(comparison)

print("\n" + "=" * 65)
print("METRIC DEFINITION DIAGNOSTICS")
print("=" * 65)

print("Run:", RUN_ID)
print("Epoch: 1")

print(
    "Clean unique images:",
    clean.file_id.nunique()
)

print(
    "Challenge unique images:",
    challenge.file_id.nunique()
)

print(
    "Challenge variants:",
    len(challenge)
)

print("\nMetric comparison:")

print(
    comparison_df.to_string(
        index=False
    )
)

print("\nChallenge variants per image:")

print(

    challenge.groupby("file_id")

    .size()

    .value_counts()

    .sort_index()
)

print("\nClean prediction columns:")
print(clean.columns.tolist())

print("\nChallenge prediction columns:")
print(challenge.columns.tolist())

# ------------------------------------------------------------
# 4. Save diagnostic evidence
# ------------------------------------------------------------

OUT = (
    ROOT / "formal_training_audit_v1"
    / "metric_definition_diagnostics"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

comparison_df.to_csv(

    OUT / "metric_comparison.csv",

    index=False
)

evidence = {

    "trainer_sha256": sha(TRAINER),

    "master_inventory_sha256": sha(MASTER),

    "failed_audit_sha256": sha(FAILED_REPORT),

    "run_id": RUN_ID,

    "epoch": 1,

    "comparison": comparison,

    "original_functions": {

        name: ast.get_source_segment(

            source,

            functions[name]
        )

        for name in sorted(visited)
    },

    "audit_passed": False,

    "additional_training": False,

    "test_data_accessed": False
}

REPORT = OUT / "metric_diagnostic_report.json"

REPORT.write_text(

    json.dumps(
        evidence,
        indent=2,
        default=str
    )
)

print("\n" + "=" * 65)
print("STATUS: CELL 172C-D COMPLETE")
print("METRIC DIAGNOSTIC EVIDENCE: SAVED")
print("ORIGINAL TRAINER: UNCHANGED")
print("ORIGINAL CHECKPOINTS: PRESERVED")
print("ADDITIONAL TRAINING: NONE")
print("FORMAL AUDIT: STILL PENDING")
print("TEST DATA: LOCKED")
print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))
print("=" * 65)
