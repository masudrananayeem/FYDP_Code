# ============================================================
# BI-EDE | Cell 152C-R
# Numerical probability correction
# Preserve original predictions and evaluation artifacts
# CPU only | No training | No test access
# ============================================================

from pathlib import Path
import hashlib
import json
import warnings
import importlib.util
import numpy as np

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

MODULE = ROOT / "evaluation_preparation_v1"

OLD = MODULE / "evaluation_metrics.py"
NEW = MODULE / "evaluation_metrics_v2.py"

OLD_SHA = (
    "8d903211dcd8114bb03b17fdb2184c30d"
    "772a32553859ac7b2785c37558b407b"
)

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()

assert sha(OLD) == OLD_SHA

source = OLD.read_text()

old_block = """
    y, probs = validate(y, probs)

    pred = probs.argmax(axis=1)
"""

new_block = """
    y, probs = validate(y, probs)

    row_sums = probs.sum(axis=1)

    deviation = float(
        np.max(np.abs(row_sums - 1.0))
    )

    assert deviation <= 1e-6
    assert (row_sums > 0).all()

    normalized = probs / row_sums[:, None]

    assert np.max(
        np.abs(normalized.sum(axis=1) - 1.0)
    ) <= 1e-12

    pred = probs.argmax(axis=1)

    assert np.array_equal(
        pred, normalized.argmax(axis=1)
    )

    NORMALIZATION_AUDIT.append({
        "rows": len(y),
        "maximum_original_deviation": deviation,
        "maximum_normalized_deviation": float(
            np.max(
                np.abs(
                    normalized.sum(axis=1) - 1.0
                )
            )
        ),
        "predicted_classes_unchanged": True
    })
"""

assert source.count(old_block) == 1

source = source.replace(
    old_block,
    new_block,
    1
)

old_nll = "y, probs, labels=LABELS"
new_nll = "y, normalized, labels=LABELS"

assert source.count(old_nll) == 1

source = source.replace(
    old_nll,
    new_nll,
    1
)

source += "\n\nNORMALIZATION_AUDIT = []\n"

compile(source, str(NEW), "exec")

if NEW.exists():

    assert NEW.read_text() == source

else:

    NEW.write_text(source)

NEW_SHA = sha(NEW)

assert sha(OLD) == OLD_SHA

print("Original evaluation module preserved: PASS")
print("Corrected evaluation module: READY")

# ------------------------------------------------------------
# Synthetic normalization checks
# ------------------------------------------------------------

spec = importlib.util.spec_from_file_location(
    "evaluation_correction",
    NEW
)

corrected = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corrected)

y = np.tile([0, 1, 2], 10)

p = np.full((len(y), 3), 0.1)

p[np.arange(len(y)), y] = 0.8

# Simulate small floating-point deviation.

p *= 1.0000002

with warnings.catch_warnings():

    warnings.filterwarnings(
        "error",
        message="The y_pred values do not sum to one.*",
        category=UserWarning
    )

    result = corrected.classification_metrics(
        y, p
    )

assert result["accuracy"] == 1.0
assert result["macro_f1"] == 1.0
assert np.isfinite(result["nll"])

print("Synthetic probability correction: PASS")

# ------------------------------------------------------------
# Recover exact previous Cell 152C
# ------------------------------------------------------------

original = next(
    (
        s for s in reversed(In[:-1])
        if "# BI-EDE | Cell 152C\n" in s
        and "Predeclared weight search" in s
        and "Core ensemble analysis" in s
    ),
    None
)

assert original is not None, (
    "Original Cell 152C not found in notebook history"
)

assert original.count(
    '"evaluation_metrics.py"'
) == 1

patched = original.replace(
    '"evaluation_metrics.py"',
    '"evaluation_metrics_v2.py"',
    1
)

old_parts = [
    "8d903211dcd8114bb03b17fdb2184c30d",
    "772a32553859ac7b2785c37558b407b"
]

new_parts = [
    NEW_SHA[:32],
    NEW_SHA[32:]
]

for old, new in zip(old_parts, new_parts):

    assert patched.count(old) == 1

    patched = patched.replace(old, new, 1)

# Insert numerical audit before permanent backup.

marker = "# 8. Permanent backup and read-back verification"

assert patched.count(marker) == 1

audit_block = """
# Probability normalization audit

normalization_audit = ev.NORMALIZATION_AUDIT

assert len(normalization_audit) > 0

normalization_report = {
    "metric_calls": len(normalization_audit),
    "maximum_original_deviation": max(
        r["maximum_original_deviation"]
        for r in normalization_audit
    ),
    "maximum_normalized_deviation": max(
        r["maximum_normalized_deviation"]
        for r in normalization_audit
    ),
    "all_predicted_classes_unchanged": all(
        r["predicted_classes_unchanged"]
        for r in normalization_audit
    ),
    "correction_scope": "scikit-learn log_loss input only",
    "original_predictions_modified": False,
    "frozen_weight_search_modified": False,
    "test_data_accessed": False
}

assert normalization_report[
    "all_predicted_classes_unchanged"
]

savej(
    OUT / "probability_normalization_audit.json",
    normalization_report
)

print("\\nPROBABILITY NORMALIZATION AUDIT")

print(json.dumps(
    normalization_report,
    indent=2
))

"""

patched = patched.replace(
    marker,
    audit_block + "\n" + marker,
    1
)

compile(
    patched,
    "Cell152C_corrected",
    "exec"
)

print("Original Cell 152C: RECOVERED")
print("Starting corrected ensemble analysis...")

# The specific warning is treated as an error,
# rather than hidden.

with warnings.catch_warnings():

    warnings.filterwarnings(
        "error",
        message="The y_pred values do not sum to one.*",
        category=UserWarning
    )

    exec(
        compile(
            patched,
            "Cell152C_corrected",
            "exec"
        )
    )

print("\nSTATUS: CELL 152C-R COMPLETE")
print("PROBABILITY NORMALIZATION: PASS")
print("ORIGINAL MODEL PREDICTIONS: PRESERVED")
print("FROZEN ENSEMBLE WEIGHT SEARCH: UNCHANGED")
print("CORRECTED MODULE SHA256:", NEW_SHA)
print("TEST DATA: LOCKED")
