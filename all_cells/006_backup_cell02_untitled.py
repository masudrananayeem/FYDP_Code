
# ============================================================
# BI-EDE RESEARCH PROJECT
# Backup Cell 02
# Stage 01 | Day 01 | Cell 01-05 Checkpoint
# ============================================================

from pathlib import Path
import shutil
import hashlib
import zipfile
import json

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

BACKUP_PATH = Path(
    "/kaggle/working/BI-EDE_Stage01_Cell05_Backup.zip"
)

HASH_DIR = (
    PROJECT_DIR / "manifests" / "duplicate_audit"
)

# 1. Verify Cell 5 outputs

required_files = [
    "additional_pixel_duplicates.csv",
    "augmentation_parent_phash.csv",
    "hashing_config.json",
    "hashing_errors.csv",
    "hashing_summary.json",
    "pixel_duplicate_groups.csv",
    "pixel_label_conflicts.csv",
    "source_image_hashes.csv"
]

for filename in required_files:
    assert (HASH_DIR / filename).is_file(), (
        f"Missing Cell 5 artifact: {filename}"
    )

with open(HASH_DIR / "hashing_summary.json") as f:
    report = json.load(f)

actual_hash = hashlib.sha256(
    (HASH_DIR / "source_image_hashes.csv").read_bytes()
).hexdigest()

assert actual_hash == report["hash_inventory_sha256"]
assert report["hashing_errors"] == 0
assert (
    report["successfully_hashed"] == report["total_images"]
)

print("Cell 5 artifact verification: PASS")

# 2. Collect all research files

files = sorted(
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
)

print("Total research files:", len(files))

# 3. Create backup ZIP

archive_path = shutil.make_archive(
    base_name=str(BACKUP_PATH.with_suffix("")),
    format="zip",
    root_dir=PROJECT_DIR.parent,
    base_dir=PROJECT_DIR.name
)

# 4. Verify archive integrity and contents

with zipfile.ZipFile(archive_path, "r") as z:

    assert z.testzip() is None

    archived_files = {
        item.filename
        for item in z.infolist()
        if not item.is_dir()
    }

    expected_files = {
        p.relative_to(PROJECT_DIR.parent).as_posix()
        for p in files
    }

    assert archived_files == expected_files

    for path in files:
        relative_path = path.relative_to(
            PROJECT_DIR.parent
        ).as_posix()

        assert hashlib.sha256(
            z.read(relative_path)
        ).digest() == hashlib.sha256(
            path.read_bytes()
        ).digest()

# 5. Generate archive checksum

checksum = hashlib.sha256(
    BACKUP_PATH.read_bytes()
).hexdigest()

checksum_path = BACKUP_PATH.with_suffix(
    ".zip.sha256"
)

checksum_path.write_text(
    f"{checksum}  {BACKUP_PATH.name}\n"
)

# 6. Final backup report

print("\n" + "=" * 65)
print("BI-EDE | DAY 01 FINAL BACKUP")
print("=" * 65)

print("Architecture: V2.1")
print("Stage: 01")
print("Last scientific cell: 05")
print("Files backed up:", len(archived_files))
print("ZIP integrity: PASS")
print("Archived file verification: PASS")
print("Backup:", BACKUP_PATH)
print(
    "Backup size (MiB):",
    round(BACKUP_PATH.stat().st_size / 1024**2, 3)
)
print("SHA-256:", checksum)
print("Checksum file:", checksum_path)

print("\nNext scientific cell: 06")
print("Stage 01 quality gate: PENDING")
print("STATUS: DAY 01 BACKUP SUCCESSFUL")
