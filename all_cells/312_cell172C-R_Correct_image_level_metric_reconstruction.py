# ============================================================
# BI-EDE | Cell 172C-R
# Correct image-level metric reconstruction
# Replay complete original scientific audit
# No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import ast
import json
import hashlib
import os

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "formal_training_audit_v1"

DIAG = (
    OUT / "metric_definition_diagnostics"
    / "metric_diagnostic_report.json"
)

FAILED = (
    OUT / "20261202T034705_368035Z"
    / "scientific_audit_report.json"
)

MASTER = (
    ROOT / "master_checkpoint_consolidation_v1"
    / "master_inventory_corrected_v1.json"
)

TRAINER = (
    ROOT / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "trainer_core.py"
)

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

DIAG_SHA = (
    "dd9233e4cf58909ce0a3dd9721b9cf88"
    "e0043a85aeca19a20f49386d7cc1511d"
)

FAILED_SHA = (
    "98f59b3918a7b875cfb6bac3bb1caf0"
    "ecf23e57a33cc25193ed0cfdbd0419fdf"
)

MASTER_SHA = (
    "54860cac2320117cd92534a093e938cf"
    "1447f6bbd97f6c290ea6ec7d86b8f639"
)

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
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
# 1. Verify original diagnostic evidence
# ------------------------------------------------------------

assert sha(DIAG) == DIAG_SHA
assert sha(FAILED) == FAILED_SHA
assert sha(MASTER) == MASTER_SHA
assert sha(PROTO) == PSHA

diagnostic = json.loads(DIAG.read_text())

protocol = json.loads(PROTO.read_text())

assert sha(TRAINER) == (
    protocol["input_artifacts"]
    ["trainer"]["sha256"]
)

assert diagnostic["trainer_sha256"] == sha(TRAINER)

assert diagnostic["failed_audit_sha256"] == FAILED_SHA

assert diagnostic["master_inventory_sha256"] == MASTER_SHA

comparison = {

    item["method"]: item

    for item in diagnostic["comparison"]
}

for key in [

    "macro_f1",

    "accuracy",

    "mean_saved_nll"
]:

    assert abs(

        comparison["Original clean history"][key]

        - comparison["Clean predictions"][key]

    ) < 1e-6

    assert abs(

        comparison["Original challenge history"][key]

        - comparison["Challenge image-level mean"][key]

    ) < 1e-6

assert comparison[
    "Challenge image-level mean"
]["rows"] == 393

assert comparison[
    "Challenge variant-level"
]["rows"] == 1179

print("Original diagnostic evidence: PASS")

print("Image-level metric definition: CONFIRMED")

print("Original failed audit: PRESERVED")

# ------------------------------------------------------------
# 2. Recover exact original evaluator from verified trainer
# ------------------------------------------------------------

trainer_source = TRAINER.read_text()

trainer_tree = ast.parse(trainer_source)

trainer_functions = {

    node.name: ast.get_source_segment(
        trainer_source, node
    )

    for node in trainer_tree.body

    if isinstance(node, ast.FunctionDef)
}

for name in [

    "evaluate",

    "initial_selection",

    "update_selection"
]:

    assert trainer_functions[name] == (
        diagnostic["original_functions"][name]
    )

print("Original metric implementation: VERIFIED")

print("Original checkpoint selection rule: VERIFIED")

# ------------------------------------------------------------
# 3. Recover original Cell 172C
# ------------------------------------------------------------

history_cells = get_ipython().user_ns.get(
    "In", []
)

candidates = [

    cell for cell in history_cells

    if "# BI-EDE | Cell 172C\n" in cell

    and "def audit_predictions(pred, history, prefix):" in cell

    and "def recover_run(record, destination):" in cell

    and "FORMAL SCIENTIFIC AUDIT - CPU COMPONENT" in cell
]

assert candidates, (
    "Original Cell 172C not found in notebook history"
)

original = candidates[-1]

tree = ast.parse(original)

matches = [

    node for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name == "audit_predictions"
]

assert len(matches) == 1

old_function = ast.get_source_segment(
    original, matches[0]
)

assert original.count(old_function) == 1

print("Original Cell 172C: RECOVERED")

# ------------------------------------------------------------
# 4. Correct only metric reconstruction
# ------------------------------------------------------------

new_function = '''
def audit_predictions(pred, history, prefix):

    assert prefix in {"clean", "challenge"}

    labels = pred.label.to_numpy(dtype=int)

    probs = pred[
        ["p_0", "p_1", "p_2"]
    ].to_numpy(dtype=float)

    nll = pred.nll.to_numpy(dtype=float)

    # Original row-level numerical integrity checks.

    assert np.isfinite(probs).all()
    assert np.isfinite(nll).all()

    assert (probs >= 0).all()
    assert (probs <= 1).all()

    assert (nll >= -1e-7).all()

    assert np.max(
        np.abs(probs.sum(axis=1) - 1)
    ) < 1e-5

    assert set(labels) == {0, 1, 2}

    assert pred.groupby(
        "file_id"
    ).label.nunique().eq(1).all()

    if prefix == "challenge":

        assert len(pred) == 1179

        assert pred.variant_id.is_unique

        assert pred.groupby(
            "file_id"
        ).size().eq(3).all()

        expected_images = 393

    else:

        assert len(pred) == 445
        assert pred.file_id.is_unique

        expected_images = 445

    # Preserve the original probability/NLL cross-check
    # at individual variant level.

    true_prob = probs[
        np.arange(len(labels)), labels
    ]

    safe = true_prob > 1e-7

    if safe.any():

        difference = np.abs(

            -np.log(true_prob[safe])

            - nll[safe]
        )

        assert difference.max() < 1e-3, (
            "Prediction probability/NLL mismatch"
        )

    # Exact original trainer aggregation rule.

    grouped = pred.groupby("file_id").agg({

        "label": "first",

        "nll": "mean",

        "p_0": "mean",

        "p_1": "mean",

        "p_2": "mean"
    })

    assert len(grouped) == expected_images

    y = grouped.label.to_numpy(dtype=int)

    predicted = grouped[

        ["p_0", "p_1", "p_2"]

    ].to_numpy().argmax(axis=1)

    assert set(y) == {0, 1, 2}

    cm = np.zeros((3, 3), dtype=int)

    np.add.at(cm, (y, predicted), 1)

    tp = np.diag(cm)

    recall = tp / cm.sum(1)

    precision = np.divide(

        tp,

        cm.sum(0),

        out=np.zeros(3, dtype=float),

        where=cm.sum(0) > 0
    )

    f1 = np.divide(

        2 * precision * recall,

        precision + recall,

        out=np.zeros(3),

        where=(precision + recall) > 0
    )

    macro_f1 = float(f1.mean())

    accuracy = float(
        np.mean(y == predicted)
    )

    grouped_nll = float(
        grouped["nll"].mean()
    )

    # Original numerical tolerances retained.

    close(
        macro_f1,
        history[f"{prefix}_macro_f1"]
    )

    close(
        accuracy,
        history[f"{prefix}_accuracy"]
    )

    close(
        grouped_nll,
        history[f"{prefix}_nll"],
        tolerance=1e-5
    )

    # Independent sklearn metric cross-check.

    close(

        macro_f1,

        f1_score(

            y,

            predicted,

            labels=[0, 1, 2],

            average="macro",

            zero_division=0
        )
    )

    close(
        accuracy,
        accuracy_score(y, predicted)
    )

    # Additional class recall verification.

    recorded_recall = np.asarray(

        history[f"{prefix}_class_recall"],

        dtype=float
    )

    assert recorded_recall.shape == (3,)

    np.testing.assert_allclose(

        recall,

        recorded_recall,

        rtol=0,

        atol=1e-6
    )

    return len(pred)
'''.strip()

corrected = original.replace(

    old_function,

    new_function,

    1
)

print("Metric reconstruction: CORRECTED")

print("Original numerical tolerances: RETAINED")

print("Class recall audit: ADDED")

# ------------------------------------------------------------
# 5. Strengthen exact checkpoint selection audit
# ------------------------------------------------------------

old_anchor = (
    '            assert stopped or epochs == cfg["epochs"]'
)

assert corrected.count(old_anchor) == 1

extra = '''

            # Exact original selection-state replay.
            # Best checkpoints use strict NLL improvement.

            for policy in ["clean", "challenge"]:

                expected_epoch = int(
                    state[f"best_{policy}_epoch"]
                ) + 1

                assert selected_epochs[policy] == (
                    expected_epoch
                ), (
                    f"Best checkpoint epoch mismatch: {policy}"
                )

                close(

                    state[f"best_{policy}_nll"],

                    history[expected_epoch - 1][
                        f"{policy}_nll"
                    ],

                    tolerance=1e-8
                )
'''

corrected = corrected.replace(

    old_anchor,

    old_anchor + "\n" + extra,

    1
)

print("Exact best checkpoint replay: ADDED")

# ------------------------------------------------------------
# 6. Add correction provenance to final audit report
# ------------------------------------------------------------

report_anchor = (
    '    "cpu_scientific_audit_passed": audit_passed,'
)

assert corrected.count(report_anchor) == 1

provenance = {

    "audit_revision": "172C-R",

    "metric_diagnostic_sha256": DIAG_SHA,

    "superseded_failed_audit_sha256": FAILED_SHA,

    "metric_definition": (
        "Original-image aggregation of probabilities "
        "and individual variant NLL values."
    ),

    "training_metric_definition_changed": False,

    "numerical_tolerances_relaxed": False,

    "exact_best_checkpoint_epoch_replay": True
}

extra_fields = "\n".join(

    "    " + repr(key) + ": " + repr(value) + ","

    for key, value in provenance.items()
)

corrected = corrected.replace(

    report_anchor,

    report_anchor + "\n" + extra_fields,

    1
)

corrected = corrected.replace(

    '"CELL 172C COMPLETE"',

    '"CELL 172C-R COMPLETE"'
)

corrected = corrected.replace(

    '"CELL 172C REVIEW REQUIRED"',

    '"CELL 172C-R REVIEW REQUIRED"'
)

corrected = corrected.replace(

    "BI-EDE_Cell172C_Audit_",

    "BI-EDE_Cell172CR_Audit_"
)

# ------------------------------------------------------------
# 7. Verify and preserve corrected code
# ------------------------------------------------------------

compile(
    corrected,
    "cell172c_corrected",
    "exec"
)

CODE = OUT / "cell172c_corrected_v1.py"

ORIGINAL_CODE = OUT / "cell172c_original_v1.py"

for path, source in [

    (ORIGINAL_CODE, original),

    (CODE, corrected)
]:

    if path.exists():

        assert path.read_text() == source

    else:

        with open(path, "x") as f:

            f.write(source)

    assert path.read_text() == source

RECEIPT = OUT / "cell172c_correction_receipt.json"

receipt = {

    "original_code_sha256": sha(ORIGINAL_CODE),

    "corrected_code_sha256": sha(CODE),

    "metric_diagnostic_sha256": DIAG_SHA,

    "original_failed_audit_sha256": FAILED_SHA,

    "master_inventory_sha256": MASTER_SHA,

    "metric_reconstruction_corrected": True,

    "exact_best_checkpoint_replay_added": True,

    "training_algorithm_changed": False,

    "numerical_tolerances_relaxed": False,

    "test_data_accessed": False
}

if RECEIPT.exists():

    assert json.loads(
        RECEIPT.read_text()
    ) == receipt

else:

    with open(RECEIPT, "x") as f:

        json.dump(
            receipt, f, indent=2
        )

assert sha(FAILED) == FAILED_SHA
assert sha(DIAG) == DIAG_SHA

print("Corrected audit syntax: PASS")

print("Original audit code: PRESERVED")

print("Corrected code: SAVED")

print("Corrected code SHA256:", sha(CODE))

print("Correction receipt SHA256:", sha(RECEIPT))

# ------------------------------------------------------------
# 8. Execute corrected full audit
# ------------------------------------------------------------

print("\n" + "=" * 70)

print("STARTING CORRECTED FULL SCIENTIFIC AUDIT")

print("=" * 70)

exec(

    compile(
        corrected,
        str(CODE),
        "exec"
    ),

    globals()
)
