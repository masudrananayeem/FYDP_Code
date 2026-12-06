
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture Version: 2.1
# Day 02 | Stage 01
# Restore Cell 01: Research Artifact Recovery & Verification
# ============================================================

import hashlib
import json
import zipfile

from pathlib import Path, PurePosixPath
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORKING_DIR = Path("/kaggle/working")
INPUT_DIR = Path("/kaggle/input")

PROJECT_DIR = WORKING_DIR / "BI-EDE_Research"

BACKUP_NAME = (
    "BI-EDE_Stage01_Cell05_Backup.zip"
)

EXPECTED_BACKUP_SHA256 = (
    "5dd4450d5b39100bd2fdcf739319c6837"
    "a746935cfca745f637d287d342e90c5"
)

EXPECTED_INVENTORY_SHA256 = (
    "ba9936aead024fa096c6f3af9dbf83df26"
    "695e1873d707e744d01f07dd4a10ce"
)

EXPECTED_HASH_INVENTORY_SHA256 = (
    "ea056306f1ca65e3eb11d7544f30e24090"
    "f2d1fe3ddd945860ec5dca5dbb54da"
)

EXPECTED_BACKUP_FILES = 29

print("=" * 65)
print("BI-EDE | DAY 02 RESEARCH RECOVERY")
print("=" * 65)

# ------------------------------------------------------------
# 2. SHA-256 verification function
# ------------------------------------------------------------

def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

# ------------------------------------------------------------
# 3. Locate previous backup
# ------------------------------------------------------------

backup_candidates = []

working_backup = WORKING_DIR / BACKUP_NAME

if working_backup.is_file():
    backup_candidates.append(working_backup)

backup_candidates.extend(
    p for p in INPUT_DIR.rglob(BACKUP_NAME)
    if p.is_file()
)

print("\nBackup candidates found:",
      len(backup_candidates))

BACKUP_PATH = None

for candidate in backup_candidates:

    current_sha = sha256_file(candidate)

    print("\nCandidate:", candidate)
    print("SHA-256:", current_sha)

    if current_sha == EXPECTED_BACKUP_SHA256:

        BACKUP_PATH = candidate
        break

if BACKUP_PATH is None:

    print("\nSTATUS: BLOCKED")
    print("Verified backup ZIP not found.")
    print("Attach the Day 01 backup as a private input.")
    print("Do not rerun Cells 1-5.")

    raise RuntimeError(
        "Previous verified backup is unavailable."
    )

print("\nBackup checksum: PASS")
print("Verified backup:", BACKUP_PATH)

# ------------------------------------------------------------
# 4. Verify ZIP structure and integrity
# ------------------------------------------------------------

restored_count = 0
already_present_count = 0

with zipfile.ZipFile(BACKUP_PATH, "r") as z:

    assert z.testzip() is None, (
        "ZIP integrity check failed."
    )

    archive_files = [
        item for item in z.infolist()
        if not item.is_dir()
    ]

    assert len(archive_files) == EXPECTED_BACKUP_FILES, (
        "Unexpected backup file count."
    )

    archive_names = [
        item.filename for item in archive_files
    ]

    assert len(archive_names) == len(set(archive_names))

    print("ZIP integrity: PASS")
    print("Archive file count:", len(archive_files))

    # Validate paths and existing files before restoring.

    restore_plan = []

    for item in archive_files:

        relative_path = PurePosixPath(item.filename)

        assert not relative_path.is_absolute()
        assert ".." not in relative_path.parts

        assert relative_path.parts[0] == (
            "BI-EDE_Research"
        )

        destination = WORKING_DIR.joinpath(
            *relative_path.parts
        )

        assert destination.resolve().is_relative_to(
            PROJECT_DIR.resolve()
        )

        archived_content = z.read(item)

        archived_hash = hashlib.sha256(
            archived_content
        ).hexdigest()

        if destination.exists():

            assert destination.is_file()

            existing_hash = sha256_file(destination)

            assert existing_hash == archived_hash, (
                f"Existing artifact differs: {destination}"
            )

            already_present_count += 1

        else:

            restore_plan.append(
                (destination, archived_content)
            )

    # Restore missing files only.
    # Existing verified files are not overwritten.

    for destination, content in restore_plan:

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        destination.write_bytes(content)

        restored_count += 1

    # Verify restored artifacts against the archive.

    for item in archive_files:

        destination = WORKING_DIR / item.filename

        assert destination.is_file()

        assert sha256_file(destination) == (
            hashlib.sha256(z.read(item)).hexdigest()
        )

print("\nARTIFACT RECOVERY SUMMARY")
print("Already present:", already_present_count)
print("Restored files:", restored_count)
print("Archived file verification: PASS")

# ------------------------------------------------------------
# 5. Verify important research manifests
# ------------------------------------------------------------

MANIFEST_DIR = PROJECT_DIR / "manifests"

inventory_path = (
    MANIFEST_DIR / "archive_inventory.csv"
)

hash_inventory_path = (
    MANIFEST_DIR
    / "duplicate_audit"
    / "source_image_hashes.csv"
)

hash_summary_path = (
    MANIFEST_DIR
    / "duplicate_audit"
    / "hashing_summary.json"
)

assert sha256_file(inventory_path) == (
    EXPECTED_INVENTORY_SHA256
)

assert sha256_file(hash_inventory_path) == (
    EXPECTED_HASH_INVENTORY_SHA256
)

print("\nOriginal inventory checksum: PASS")
print("Cell 5 hash inventory checksum: PASS")

with open(hash_summary_path) as file:

    hash_summary = json.load(file)

assert hash_summary["total_images"] == 3415
assert hash_summary["successfully_hashed"] == 3415
assert hash_summary["hashing_errors"] == 0
assert hash_summary["unique_pixel_hashes"] == 3281

print("Cell 5 execution evidence: PASS")

# ------------------------------------------------------------
# 6. Verify source dataset availability
# ------------------------------------------------------------

import pandas as pd

with open(
    MANIFEST_DIR / "inventory_summary.json"
) as file:

    inventory_summary = json.load(file)

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

assert SOURCE_DIR.is_dir(), (
    "Original source mount missing. "
    "Reconnect the same source dataset version."
)

inventory_df = pd.read_csv(inventory_path)

assert len(inventory_df) == 3415

expected_paths = set(
    inventory_df["relative_path"]
)

current_paths = {
    p.relative_to(SOURCE_DIR).as_posix()
    for p in SOURCE_DIR.rglob("*")
    if p.is_file()
}

missing_paths = expected_paths - current_paths
unexpected_paths = current_paths - expected_paths

print("\nSOURCE DATASET ACCESS")
print("Source directory:", SOURCE_DIR)
print("Expected files:", len(expected_paths))
print("Mounted files:", len(current_paths))
print("Missing files:", len(missing_paths))
print("Unexpected files:", len(unexpected_paths))

assert not missing_paths
assert not unexpected_paths

print("Source path inventory: PASS")

# ------------------------------------------------------------
# 7. Save recovery evidence
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "session": "Day 02",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "backup_sha256": EXPECTED_BACKUP_SHA256,
    "backup_integrity": "PASS",
    "archived_files_verified": len(archive_files),
    "already_present_files": already_present_count,
    "restored_files": restored_count,
    "source_inventory_verified": True,
    "hash_inventory_verified": True,
    "source_paths_verified": True,
    "source_image_content_rehashed_today": False,
    "last_completed_cell": "05",
    "next_scientific_cell": "06",
    "stage_01_quality_gate": "PENDING",
    "restore_verification": "PASS"
}

report_path = (
    PROJECT_DIR
    / "configs"
    / "day02_restore_report.json"
)

with open(report_path, "w") as file:

    json.dump(report, file, indent=4)

print("\n" + "=" * 65)
print("FINAL RESTORE VERIFICATION")
print("=" * 65)

print(json.dumps(report, indent=4))

print("\nReport saved:", report_path)
print("STATUS: RESEARCH RECOVERY SUCCESSFUL")
print("NEXT TASK: S1.09 | Cell 06")
