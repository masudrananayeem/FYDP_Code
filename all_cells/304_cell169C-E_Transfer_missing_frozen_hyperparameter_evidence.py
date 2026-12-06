# ============================================================
# BI-EDE | Cell 169C-E
# Transfer missing frozen hyperparameter evidence
# CPU only | No training | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path

import os
import sys
import json
import time
import shutil
import hashlib
import tempfile
import subprocess

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

SOURCE = (
    ROOT / "hyperparameter_pilot_v1"
    / "frozen_search_plan.json"
)

HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-v6-frozen-hp-evidence"
)

OUT = ROOT / "stage04_kaggle_migration_v6"
OUT.mkdir(parents=True, exist_ok=True)

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# 1. Verify original frozen evidence.

assert sha(PROTO) == PSHA

protocol = json.loads(PROTO.read_text())

EXPECTED_SHA = protocol["input_artifacts"][
    "hyperparameter_search_plan"
]["sha256"]

assert SOURCE.is_file(), str(SOURCE)
assert sha(SOURCE) == EXPECTED_SHA

print("Frozen protocol: PASS")
print("Original hyperparameter plan: PASS")
print("Evidence SHA256:", EXPECTED_SHA)
print("Evidence bytes:", SOURCE.stat().st_size)

# 2. Configure original Kaggle authentication.

ENV = os.environ.copy()

ENV["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

assert ENV["KAGGLE_API_TOKEN"]

if shutil.which("kaggle") is None:

    subprocess.run(
        [sys.executable, "-m", "pip",
         "install", "-q", "kaggle"],
        check=True
    )

def kaggle(args):

    return subprocess.run(
        ["kaggle"] + args,
        env=ENV,
        capture_output=True,
        text=True,
        timeout=300
    )

# 3. Verify an existing remote copy, if present.

def remote_matches():

    with tempfile.TemporaryDirectory() as tmp:

        response = kaggle([
            "datasets", "download",
            HANDLE,
            "-p", tmp,
            "--unzip", "-o", "-q"
        ])

        if response.returncode != 0:
            return False

        matches = list(
            Path(tmp).rglob("frozen_search_plan.bin")
        )

        assert len(matches) == 1

        assert sha(matches[0]) == EXPECTED_SHA, (
            "Remote evidence hash conflict."
        )

        return True

# 4. Upload private dataset without overwriting.

verified = remote_matches()

if not verified:

    with tempfile.TemporaryDirectory() as tmp:

        folder = Path(tmp)

        payload = folder / "frozen_search_plan.bin"

        shutil.copyfile(SOURCE, payload)

        assert sha(payload) == EXPECTED_SHA

        metadata = {
            "title": "BI-EDE V6 Frozen HP Evidence",
            "id": HANDLE,
            "licenses": [{"name": "other"}],
            "description": (
                "Original frozen hyperparameter search "
                "plan for private research collaboration."
            )
        }

        (folder / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

        response = kaggle([
            "datasets", "create",
            "-p", str(folder),
            "-t"
        ])

        print("Upload exit code:", response.returncode)
        print(response.stdout[-2000:])

        if response.returncode != 0:
            print(response.stderr[-2000:])

    for attempt in range(1, 13):

        print("Remote verification attempt:", attempt)

        if remote_matches():
            verified = True
            break

        if attempt < 12:
            time.sleep(10)

assert verified, (
    "Remote evidence verification incomplete."
)

# 5. Permanent transfer receipt.

receipt = {
    "protocol_sha256": PSHA,
    "artifact": "hyperparameter_search_plan",
    "artifact_sha256": EXPECTED_SHA,
    "original_path": str(SOURCE),
    "remote_dataset": HANDLE,
    "remote_verified": True,
    "additional_training": False,
    "test_data_accessed": False
}

REPORT = OUT / "v6_hp_evidence_receipt.json"

raw = json.dumps(receipt, indent=2)

if REPORT.exists():
    assert REPORT.read_text() == raw
else:
    REPORT.write_text(raw)

assert REPORT.read_text() == raw

print("\n" + "=" * 60)
print("STATUS: CELL 169C-E COMPLETE")
print("ORIGINAL EVIDENCE: VERIFIED")
print("REMOTE PRIVATE BACKUP: VERIFIED")
print("DATASET:", HANDLE)
print("EVIDENCE SHA256:", EXPECTED_SHA)
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("RECEIPT:", REPORT)
print("RECEIPT SHA256:", sha(REPORT))
print("=" * 60)
