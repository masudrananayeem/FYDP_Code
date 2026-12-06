# BI-EDE | Cell 144C-R
# Drive recovery and automatic execution

from google.colab import drive
from pathlib import Path
import torch
import ast

assert not torch.cuda.is_available(), (
    "Use CPU Colab, not GPU Colab."
)

drive.mount("/content/drive", force_remount=True)

ROOT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

assert ROOT.is_dir(), (
    "Research folder missing. "
    "Check the connected Google account "
    "and shared Drive shortcut."
)

print("Google Drive mount: PASS")
print("Research folder: PASS")

assert (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
).is_file()

assert (
    ROOT / "cell138_recovery_v1"
    / "cell138_corrected.py"
).is_file()

print("Required research artifacts: FOUND")

matches144R = [
    source
    for source in get_ipython().user_ns["In"]
    if isinstance(source, str)
    and "# BI-EDE | Cell 144C\n" in source[:500]
    and "expected144 = {" in source
    and "loop144 = source144[" in source
]

assert matches144R, (
    "Original Cell 144C not found. "
    "Run original Cell 144C after mounting Drive."
)

source144R = matches144R[-1]

ast.parse(source144R)

print("Original Cell 144C: RECOVERED")
print("CPU runtime: PASS")
print("\nSTARTING CELL 144C\n")

exec(
    compile(
        source144R,
        "cell144_recovered.py",
        "exec"
    ),
    globals()
)
