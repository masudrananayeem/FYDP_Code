
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Day 02 | Stage 01
# Restore Cell 01 - Extracted Backup Recovery
# ============================================================

import hashlib
import json
import shutil
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

INPUT_DIR = Path("/kaggle/input")
WORKING_DIR = Path("/kaggle/working")

BACKUP_DIR = Path(
    "/kaggle/input/datasets/"
    "mdmahamudulhanhv/"
    "bi-ede-stage01-day01-backup/"
    "BI-EDE_Research"
)

PROJECT_DIR = WORKING_DIR / "BI-EDE_Research"

EXPECTED_FILE_COUNT = 29

EXPECTED_INVENTORY_HASH = (
    "ba9936aead024fa096c6f3af9dbf83df26"
    "695e1873d707e744d01f07dd4a10ce"
)

EXPECTED_HASH_INVENTORY_HASH = (
    "ea056306f1ca65e3eb11d7544f30e24090"
    "f2d1fe3ddd945860ec5dca5dbb54da"
)

print("=" * 65)
print("BI-EDE | EXTRACTED BACKUP RECOVERY")
print("=" * 65)

assert BACKUP_DIR.is_dir(), (
    "Extracted backup directory not found."
)

print("Backup directory:", BACKUP_DIR)

# ------------------------------------------------------------
# 2. Hash verification function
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
# 3. Verify extracted backup file count
# ------------------------------------------------------------

backup_files = sorted(
    p for p in BACKUP_DIR.rglob("*")
    if p.is_file()
)

print("\nBackup files found:", len(backup_files))

assert len(backup_files) == EXPECTED_FILE_COUNT, (
    "Unexpected backup file count. Review required."
)

print("Backup file count: PASS")

# ------------------------------------------------------------
# 4. Verify critical manifests against Day 01 hashes
# ------------------------------------------------------------

inventory_path = (
    BACKUP_DIR
    / "manifests"
    / "archive_inventory.csv"
)

hash_inventory_path = (
    BACKUP_DIR
    / "manifests"
    / "duplicate_audit"
    / "source_image_hashes.csv"
)

assert sha256_file(inventory_path) == (
    EXPECTED_INVENTORY_HASH
), "Original inventory checksum mismatch."

assert sha256_file(hash_inventory_path) == (
    EXPECTED_HASH_INVENTORY_HASH
), "Hash inventory checksum mismatch."

print("Original inventory checksum: PASS")
print("Cell 5 hash inventory checksum: PASS")

# ------------------------------------------------------------
# 5. Verify previous hashing results
# ------------------------------------------------------------

hash_summary_path = (
    BACKUP_DIR
    / "manifests"
    / "duplicate_audit"
    / "hashing_summary.json"
)

with open(hash_summary_path) as file:
    hash_summary = json.load(file)

assert hash_summary["total_images"] == 3415
assert hash_summary["successfully_hashed"] == 3415
assert hash_summary["hashing_errors"] == 0
assert hash_summary["unique_pixel_hashes"] == 3281
assert hash_summary["pixel_duplicate_groups"] == 134
assert hash_summary["cross_class_pixel_duplicate_groups"] == 48

assert hash_summary["hash_inventory_sha256"] == (
    EXPECTED_HASH_INVENTORY_HASH
)

print("Cell 5 execution evidence: PASS")

# ------------------------------------------------------------
# 6. Verify source dataset connection
# ------------------------------------------------------------

with open(
    BACKUP_DIR / "manifests" / "inventory_summary.json"
) as file:

    inventory_summary = json.load(file)

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

assert SOURCE_DIR.is_dir(), (
    "Original source dataset is not connected."
)

inventory_df = pd.read_csv(inventory_path)

assert len(inventory_df) == 3415
assert inventory_df["relative_path"].is_unique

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

print("\nSOURCE DATASET VERIFICATION")

print("Expected images:", len(expected_paths))
print("Mounted files:", len(current_paths))
print("Missing files:", len(missing_paths))
print("Unexpected files:", len(unexpected_paths))

assert not missing_paths
assert not unexpected_paths

print("Source path inventory: PASS")

# ------------------------------------------------------------
# 7. Prepare safe recovery plan
# ------------------------------------------------------------

restore_plan = []
already_present = 0

for source_file in backup_files:

    relative_path = source_file.relative_to(
        BACKUP_DIR
    )

    destination = PROJECT_DIR / relative_path

    assert destination.resolve().is_relative_to(
        PROJECT_DIR.resolve()
    )

    if destination.exists():

        assert destination.is_file()

        assert sha256_file(destination) == (
            sha256_file(source_file)
        ), f"Existing artifact differs: {destination}"

        already_present += 1

    else:

        restore_plan.append(
            (source_file, destination)
        )

# ------------------------------------------------------------
# 8. Restore missing research files
# ------------------------------------------------------------

restored = 0

for source_file, destination in restore_plan:

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        source_file,
        destination
    )

    restored += 1

# ------------------------------------------------------------
# 9. Verify every restored file
# ------------------------------------------------------------

verified = 0

for source_file in backup_files:

    relative_path = source_file.relative_to(
        BACKUP_DIR
    )

    destination = PROJECT_DIR / relative_path

    assert destination.is_file()

    assert sha256_file(source_file) == (
        sha256_file(destination)
    ), f"Restored file mismatch: {relative_path}"

    verified += 1

assert verified == EXPECTED_FILE_COUNT

print("\nARTIFACT RECOVERY SUMMARY")

print("Already present:", already_present)
print("Newly restored:", restored)
print("Total verified:", verified)
print("Restored file integrity: PASS")

# ------------------------------------------------------------
# 10. Save recovery evidence
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "session": "Day 02",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "restore_method": "extracted_backup_copy",
    "backup_directory": str(BACKUP_DIR),
    "expected_backup_files": EXPECTED_FILE_COUNT,
    "verified_files": verified,
    "restored_files": restored,
    "already_present_files": already_present,
    "inventory_checksum": "PASS",
    "hash_inventory_checksum": "PASS",
    "source_paths_verified": True,
    "source_image_content_rehashed_today": False,
    "original_zip_checksum": (
        "not_reverified_zip_extracted_by_kaggle"
    ),
    "last_completed_cell": "05",
    "next_scientific_cell": "06",
    "stage_01_quality_gate": "PENDING",
    "restore_verification": (
        "PASS_WITH_EXTRACTED_BACKUP"
    )
}

report_path = (
    PROJECT_DIR
    / "configs"
    / "day02_restore_report.json"
)

report_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(report_path, "w") as file:
    json.dump(report, file, indent=4)

print("\n" + "=" * 65)
print("FINAL RESTORE VERIFICATION")
print("=" * 65)

print(json.dumps(report, indent=4))

print("\nReport saved:", report_path)

print("\nSTATUS: RESEARCH RECOVERY SUCCESSFUL")
print("NEXT TASK: S1.09 | Cell 06")
