# BI-EDE | Cell 137K-R
# Fast backup recovery - no training

from pathlib import Path
import hashlib
import json
import zipfile
import subprocess
import tempfile
import shutil
import base64

from IPython.display import display, FileLink

ARCHIVE = Path(
    "/kaggle/working/BI-EDE_Preflight_Upload"
    "/preflight_bundle.bin"
)

HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-stage04-gpu-preflight"
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert ARCHIVE.is_file()

with zipfile.ZipFile(ARCHIVE) as z:

    assert z.testzip() is None

    integrity = json.loads(z.read("integrity.json"))

    assert len(integrity) == 7

    for name, expected in integrity.items():
        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

expected_sha = sha(ARCHIVE)

print("Local evidence: 7/7 PASS")
print("Archive SHA256:", expected_sha)

# Preserve a downloadable copy immediately.

BACKUP = Path(
    "/kaggle/working/BI-EDE_Stage04_Preflight_Backup.zip"
)

if not BACKUP.exists():
    shutil.copy2(ARCHIVE, BACKUP)

assert sha(BACKUP) == expected_sha

verified = False

with tempfile.TemporaryDirectory(
    dir="/kaggle/working"
) as tmp:

    try:
        result = subprocess.run(
            [
                "kaggle", "datasets", "download",
                HANDLE,
                "-p", tmp,
                "--unzip", "-o"
            ],
            capture_output=True,
            text=True,
            timeout=60
        )

        print("Download exit code:", result.returncode)

        matches = list(
            Path(tmp).rglob("preflight_bundle.bin")
        )

        if result.returncode == 0 and len(matches) == 1:

            assert sha(matches[0]) == expected_sha, (
                "Remote archive mismatch"
            )

            verified = True

        else:
            print(result.stdout)
            print(result.stderr)

    except subprocess.TimeoutExpired:
        print("Remote download timed out.")

if verified:

    print("\nSTATUS: CELL 137K-R COMPLETE")
    print("REMOTE BACKUP: EXACT SHA256 MATCH")
    print("GPU SESSION CAN BE STOPPED")

else:

    print("\nREMOTE BACKUP: NOT VERIFIED")
    print("LOCAL EVIDENCE: VERIFIED")
    print("LOCAL BACKUP:", BACKUP)

    display(FileLink(
        "BI-EDE_Stage04_Preflight_Backup.zip"
    ))

    print("\nBASE64_BACKUP_START")
    print(base64.b64encode(
        BACKUP.read_bytes()
    ).decode())
    print("BASE64_BACKUP_END")

    print("TRANSFER BACKUP BEFORE STOPPING SESSION")

print("ARCHIVE SHA256:", expected_sha)
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
