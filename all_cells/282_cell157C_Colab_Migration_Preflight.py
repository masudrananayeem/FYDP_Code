# ============================================================
# BI-EDE | Cell 157C
# Colab Migration Preflight
# No training | No test access | Read-only verification
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
import hashlib
import shutil
import sys
import torch
import torchvision
import numpy as np
import PIL

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

print("=" * 60)
print("COLAB ENVIRONMENT")
print("=" * 60)

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)
print("Pillow:", PIL.__version__)
print("CUDA:", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

assert torch.cuda.is_available(), "GPU unavailable"

for i in range(torch.cuda.device_count()):
    gpu = torch.cuda.get_device_properties(i)
    print("GPU:", gpu.name)
    print("VRAM GiB:", round(gpu.total_memory / 1024**3, 3))

print("\nLocal free disk GiB:",
      round(shutil.disk_usage("/content").free / 1024**3, 2))

assert ROOT.is_dir(), "Research folder missing"

print("\nResearch Drive folder: PASS")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

PROTOCOL = ROOT / (
    "definitive_protocol_v1/frozen_training_protocol.json"
)

EXPECTED = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

assert PROTOCOL.is_file()
assert sha256_file(PROTOCOL) == EXPECTED

print("Frozen training protocol: PASS")

try:
    token = userdata.get("KAGGLE_API_TOKEN")
    assert token
    print("Kaggle authentication secret: AVAILABLE")
    del token
except Exception:
    print("Kaggle authentication secret: UNAVAILABLE")

print("\n" + "=" * 60)
print("STATUS: CELL 157C COMPLETE")
print("ADDITIONAL TRAINING: NONE")
print("CHECKPOINT MODIFICATION: NONE")
print("PROTOCOL MODIFICATION: NONE")
print("TEST DATA: LOCKED")
print("=" * 60)
