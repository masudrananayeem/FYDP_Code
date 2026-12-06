# ============================================================
# BI-EDE | Cell 164A
# Automatic V5 Worker A
# ConvNeXt T3 - All remaining seeds
# ============================================================

from google.colab import drive
from pathlib import Path
import hashlib
import json
import torch

drive.mount("/content/drive")

V5 = Path(
    "/content/drive/MyDrive/BI-EDE_Research/"
    "stage04_colab_parallel_v5"
)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

RELEASE = V5 / "parallel_worker_release.json"

assert sha(RELEASE) == (
    "a77f9bc63cbc20744ec1dbde4949cd255"
    "60ca2413e3557df7c7eabece88f2628"
)

release = json.loads(RELEASE.read_text())

ALLOCATION = V5 / "exclusive_allocation_v5.json"

assert sha(ALLOCATION) == (
    "8457583a67d5d69c95184323946a47afd"
    "f98ee67bfae11d1b6fc13fb03a5c321"
)

WORKER = V5 / "worker_A_v5.py"

assert sha(WORKER) == (
    "00040f6f87921d383fccc1453c456e5d0"
    "3718d39a89936c64adae8e1be5b7ebd"
)

assert sha(WORKER) == (
    release["worker_files"]["A"]["sha256"]
)

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

assert not (
    V5 / "workers/A/.active_writer"
).exists()

print("Worker A integrity: PASS")
print("GPU:", torch.cuda.get_device_name(0))
print("STARTING CONVNEXT T3 TRAINING")

exec(
    compile(
        WORKER.read_text(),
        str(WORKER),
        "exec"
    ),
    globals()
)
