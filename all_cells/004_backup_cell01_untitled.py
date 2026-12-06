
# ============================================================
# BI-EDE RESEARCH PROJECT
# Backup Cell 01
# Stage 01 | Cell 01-04 Research Artifacts Backup
# ============================================================

from pathlib import Path
import shutil
import hashlib
import zipfile

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

BACKUP_PATH = Path(
    "/kaggle/working/BI-EDE_Stage01_Cell04_Backup.zip"
)

# Verify project directory

assert PROJECT_DIR.is_dir(), "Research folder not found."

required_files = [
    "configs/environment_report.json",
    "manifests/archive_inventory.csv",
    "manifests/inventory_summary.json",
    "manifests/metadata_audit_summary.json",
    "manifests/source_preliminary_review.csv",
    "manifests/expert_review/conflict_investigation_report.json"
]

for relative_path in required_files:
    assert (PROJECT_DIR / relative_path).is_file(), (
        f"Missing required file: {relative_path}"
    )

# Collect generated research files

files = [
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
]

assert files, "No research files found."

print("=" * 60)
print("BI-EDE | RESEARCH BACKUP")
print("=" * 60)

print("\nTotal research files:", len(files))

# Create ZIP backup

archive_path = shutil.make_archive(
    base_name=str(BACKUP_PATH.with_suffix("")),
    format="zip",
    root_dir=PROJECT_DIR.parent,
    base_dir=PROJECT_DIR.name
)

# Verify ZIP integrity

with zipfile.ZipFile(archive_path, "r") as z:

    bad_file = z.testzip()

    assert bad_file is None, (
        f"ZIP integrity failure: {bad_file}"
    )

    archived_files = [
        item for item in z.infolist()
        if not item.is_dir()
    ]

    assert len(archived_files) == len(files)

    print("\nArchived files:")

    for item in archived_files:
        print(" -", item.filename)

# Generate SHA-256 checksum

sha = hashlib.sha256()

with open(archive_path, "rb") as f:

    for chunk in iter(
        lambda: f.read(1024 * 1024), b""
    ):
        sha.update(chunk)

checksum = sha.hexdigest()

checksum_path = BACKUP_PATH.with_suffix(
    ".zip.sha256"
)

checksum_path.write_text(
    f"{checksum}  {BACKUP_PATH.name}\n"
)

print("\n" + "=" * 60)
print("BACKUP VERIFICATION")
print("=" * 60)

print("Files backed up:", len(archived_files))
print("ZIP integrity: PASS")
print("Backup location:", archive_path)

print(
    "Backup size (MB):",
    round(
        BACKUP_PATH.stat().st_size / (1024**2),
        3
    )
)

print("SHA-256:", checksum)
print("Checksum file:", checksum_path)

print("\nSTATUS: BACKUP SUCCESSFUL")
