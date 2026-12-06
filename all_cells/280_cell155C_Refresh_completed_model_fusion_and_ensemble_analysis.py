# ============================================================
# BI-EDE | Cell 155C
# Refresh completed-model fusion and ensemble analysis
# Automatic CPU/GPU selection
# No training | No test access
# ============================================================

from pathlib import Path
import torch

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()

history = list(In[:-1])

fusion_source = next(
    (
        s for s in reversed(history)
        if "# BI-EDE | Cell 150C\n" in s
        and "Automatic completed-model inference queue" in s
    ),
    None
)

ensemble_source = next(
    (
        s for s in reversed(history)
        if "# BI-EDE | Cell 152C-R\n" in s
        and "Numerical probability correction" in s
    ),
    None
)

assert fusion_source is not None, (
    "Original Cell 150C not found"
)

assert ensemble_source is not None, (
    "Original Cell 152C-R not found"
)

print("Original inference cell: RECOVERED")
print("Corrected ensemble cell: RECOVERED")

# ------------------------------------------------------------
# Select available inference hardware.
# Preserve original predictions and checkpoints.
# ------------------------------------------------------------

if torch.cuda.is_available():

    device_name = torch.cuda.get_device_name(0)

    print("Inference device:", device_name)

else:

    replacements = {
        'assert torch.cuda.is_available()':
            'assert True  # CPU inference permitted',

        'DEVICE = torch.device("cuda:0")':
            'DEVICE = torch.device("cpu")',

        'torch.cuda.get_device_name(0)':
            '"CPU"',

        'torch.cuda.empty_cache()':
            'None'
    }

    for old, new in replacements.items():

        assert old in fusion_source, old

        fusion_source = fusion_source.replace(
            old, new
        )

    print("Inference device: CPU")

# ------------------------------------------------------------
# 1. Refresh completed-model fusion predictions
# ------------------------------------------------------------

print("\nSTARTING FUSION REFRESH\n")

fusion_namespace = {
    "__name__": "__main__",
    "In": list(In)
}

exec(
    compile(
        fusion_source,
        "Cell155C_Fusion",
        "exec"
    ),
    fusion_namespace
)

fusion_report = fusion_namespace["report"]

assert fusion_report["test_data_accessed"] is False

assert fusion_report["additional_training"] is False

assert not fusion_report["failures"], (
    "Fusion failures require review before continuing"
)

# ------------------------------------------------------------
# 2. Refresh corrected ensemble analysis
# ------------------------------------------------------------

print("\nSTARTING ENSEMBLE REFRESH\n")

ensemble_namespace = {
    "__name__": "__main__",
    "In": list(In)
}

exec(
    compile(
        ensemble_source,
        "Cell155C_Ensemble",
        "exec"
    ),
    ensemble_namespace
)

ensemble_report = ensemble_namespace["report"]

assert ensemble_report["test_data_accessed"] is False

assert ensemble_report["additional_training"] is False

print("\n" + "=" * 60)
print("STATUS: CELL 155C COMPLETE")
print(
    "TOTAL AVAILABLE MODELS:",
    ensemble_report["available_run_count"],
    "/ 30"
)
print(
    "ENSEMBLE WEIGHT SETS:",
    ensemble_report["ensemble_weight_sets"],
    "/ 18"
)
print(
    "PENDING ENSEMBLE GROUPS:",
    ensemble_report["pending_ensemble_groups"]
)
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("=" * 60)
