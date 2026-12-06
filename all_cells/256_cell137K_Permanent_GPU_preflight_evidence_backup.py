# BI-EDE | Cell 137K
# Permanent GPU preflight evidence backup

from pathlib import Path
from kaggle_secrets import UserSecretsClient
import os, json, hashlib, zipfile
import subprocess, time, shutil
import kagglehub

BASE = Path("/kaggle/working/BI-EDE_Stage04_Preflight")

report = json.loads(
    (BASE / "combined_preflight.json").read_text()
)

assert report["identical_paired_inputs_verified"]
assert not report["definitive_training_started"]
assert not report["test_data_accessed"]

for regime in ["T2", "T3"]:
    assert report[regime]["smoke_test_passed"]
    assert report[regime]["metrics"]["optimizer_updates"] == 1

files = [
    "preflight136.py",
    "settings.json",
    "T2.log",
    "T3.log",
    "T2_preflight.json",
    "T3_preflight.json",
    "combined_preflight.json"
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

integrity = {
    name: sha(BASE / name)
    for name in files
}

UPLOAD = Path("/kaggle/working/BI-EDE_Preflight_Upload")
UPLOAD.mkdir(exist_ok=True)

archive = UPLOAD / "preflight_bundle.bin"

if not archive.exists():
    with zipfile.ZipFile(
        archive, "x", zipfile.ZIP_DEFLATED
    ) as z:
        for name in files:
            z.write(BASE / name, name)

        z.writestr(
            "integrity.json",
            json.dumps(integrity, indent=2)
        )

with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert json.loads(z.read("integrity.json")) == integrity

    for name, expected in integrity.items():
        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

archive_sha = sha(archive)

HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-stage04-gpu-preflight"
)

(UPLOAD / "dataset-metadata.json").write_text(
    json.dumps({
        "title": "BI-EDE Stage04 GPU Preflight",
        "id": HANDLE,
        "licenses": [{"name": "other"}]
    }, indent=2)
)

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
)

result = subprocess.run(
    ["kaggle", "datasets", "create", "-p", str(UPLOAD)],
    capture_output=True,
    text=True,
    timeout=180
)

print(result.stdout)
print(result.stderr)

verified = False

for attempt in range(12):

    try:
        remote = Path(
            kagglehub.dataset_download(
                HANDLE + "/versions/1",
                force_download=True
            )
        )

        matches = list(
            remote.rglob("preflight_bundle.bin")
        )

        if len(matches) == 1:
            assert sha(matches[0]) == archive_sha
            verified = True
            break

    except AssertionError:
        raise

    except Exception as exc:
        print("Retry:", type(exc).__name__)

    if attempt < 11:
        time.sleep(10)

assert verified, "Remote verification failed"

print("\nSTATUS: CELL 137K COMPLETE")
print("GPU PREFLIGHT EVIDENCE: 7/7 VERIFIED")
print("PERMANENT REMOTE BACKUP: PASS")
print("ARCHIVE SHA256:", archive_sha)
print("DATASET:", HANDLE)
print("DEFINITIVE TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
print("GPU SESSION CAN BE STOPPED")
