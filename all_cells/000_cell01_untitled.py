
# ============================================================
# BI-EDE RESEARCH PROJECT
# Stage 01: Research Protocol & Dataset Engineering
# Task S1.04 | Cell 01: Environment and Input Verification
# ============================================================

import os
import sys
import platform
import shutil
import json
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

# 1. Research configuration
PROJECT_NAME = "BI-EDE"
ARCHITECTURE_VERSION = "2.1"

INPUT_DIR = Path("/kaggle/input")
WORKING_DIR = Path("/kaggle/working")
PROJECT_DIR = WORKING_DIR / "BI-EDE_Research"

# 2. Confirm Kaggle environment
if not INPUT_DIR.is_dir() or not WORKING_DIR.is_dir():
    raise RuntimeError("Run this cell inside Kaggle Notebook.")

# 3. Create research output directories
folders = [
    "configs",
    "manifests",
    "src",
    "results",
    "figures",
    "tables",
    "manuscript"
]

for folder in folders:
    (PROJECT_DIR / folder).mkdir(
        parents=True, exist_ok=True
    )

# 4. Software environment
packages = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "Pillow",
    "scikit-learn",
    "opencv-python",
    "matplotlib"
]

package_versions = {}

for package in packages:
    try:
        package_versions[package] = version(package)
    except PackageNotFoundError:
        package_versions[package] = "Not found"

# 5. CPU and GPU status
import torch

# 6. Available storage
disk = shutil.disk_usage(WORKING_DIR)

# 7. Attached input directories
attached_inputs = sorted(
    str(p) for p in INPUT_DIR.iterdir()
)

# 8. Environment report
report = {
    "project": PROJECT_NAME,
    "architecture_version": ARCHITECTURE_VERSION,
    "task": "S1.04",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "python": platform.python_version(),
    "platform": platform.platform(),
    "cpu_count": os.cpu_count(),
    "cuda_available": torch.cuda.is_available(),
    "cuda_build_version": torch.version.cuda,
    "free_disk_gib": round(disk.free / (1024**3), 2),
    "packages": package_versions,
    "attached_inputs": attached_inputs
}

print("=" * 60)
print("BI-EDE | ENVIRONMENT VERIFICATION")
print("=" * 60)

print(json.dumps(report, indent=4))

# 9. Preview directory structure only
print("\n" + "=" * 60)
print("DATASET DIRECTORY STRUCTURE")
print("=" * 60)

shown = 0

for root, dirs, files in os.walk(INPUT_DIR):

    depth = len(Path(root).relative_to(INPUT_DIR).parts)

    dirs.sort()
    files.sort()

    print(
        "  " * depth
        + Path(root).name
        + f" | Files here: {len(files)}"
    )

    shown += 1

    if depth >= 5:
        dirs[:] = []

    if shown >= 100:
        print("Directory preview limited to 100 folders.")
        break

# 10. Save environment evidence
report_path = (
    PROJECT_DIR / "configs" / "environment_report.json"
)

with open(report_path, "w") as f:
    json.dump(report, f, indent=4)

print("\nReport saved:", report_path)

if not attached_inputs:
    print("STATUS: BLOCKED - No dataset attached.")
elif report["cuda_available"]:
    print("STATUS: REVIEW - GPU enabled. CPU preferred.")
else:
    print("STATUS: READY FOR OUTPUT REVIEW")

print("S1.04 quality gate: Pending verification.")
