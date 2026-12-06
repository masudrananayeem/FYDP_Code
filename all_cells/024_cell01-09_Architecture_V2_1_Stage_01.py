
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01
# Day 02 Backup Cell
# Scientific progress: Cell 01-09
# ============================================================

import hashlib
import json
import zipfile

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"

assert PROJECT_DIR.is_dir()

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

BACKUP_PATH = WORK_DIR / (
    f"BI-EDE_Stage01_Day02_Cell09_{RUN_ID}.zip"
)

CHECKSUM_PATH = Path(
    str(BACKUP_PATH) + ".sha256"
)

assert not BACKUP_PATH.exists()
assert not CHECKSUM_PATH.exists()

def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

print("=" * 65)
print("BI-EDE | DAY 02 RESEARCH BACKUP")
print("=" * 65)

# ------------------------------------------------------------
# 2. Verify critical research artifacts
# ------------------------------------------------------------

HASH_DIR = (
    PROJECT_DIR / "manifests/duplicate_audit"
)

GEOMETRIC_DIR = (
    HASH_DIR
    / "geometric_matching"
    / "20261129T103816_524550Z"
)

ALIGNMENT_DIR = (
    HASH_DIR
    / "alignment_review"
    / "20261129T104427_499241Z"
)

required_files = {
    PROJECT_DIR / "manifests/archive_inventory.csv":
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce",

    HASH_DIR / "source_image_hashes.csv":
        "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da",

    GEOMETRIC_DIR / "geometric_matching_results.csv":
        "dc64c2270628b2137767bb916aa6c62960fe23befc3a7b91c37f8a55cf838c62"
}

for path, expected_hash in required_files.items():

    assert path.is_file(), f"Missing: {path}"

    assert sha256_file(path) == expected_hash, (
        f"Checksum mismatch: {path.name}"
    )

    print("Verified:", path.name)

with open(
    ALIGNMENT_DIR / "alignment_review_report.json"
) as f:
    alignment_report = json.load(f)

assert alignment_report["cell"] == "09"
assert alignment_report["first_batch_pairs_processed"] == 22
assert alignment_report["human_review_queue"] == 450

assert sha256_file(
    ALIGNMENT_DIR / "alignment_evidence.csv"
) == alignment_report["alignment_evidence_sha256"]

assert sha256_file(
    ALIGNMENT_DIR / "human_review_worksheet.csv"
) == alignment_report["human_worksheet_sha256"]

assert len(list(
    (ALIGNMENT_DIR / "alignment_sheets")
    .glob("*_alignment.jpg")
)) == 22

print("\nCritical artifact verification: PASS")

# ------------------------------------------------------------
# 3. Build per-file integrity manifest
# ------------------------------------------------------------

files = sorted(
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
)

assert len(files) > 0

file_records = []

for path in files:

    file_records.append({
        "relative_path": str(
            path.relative_to(WORK_DIR)
        ),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path)
    })

manifest = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "research_day": "02",
    "latest_scientific_cell": "09",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "geometric_matching_run": GEOMETRIC_DIR.name,
    "alignment_review_run": ALIGNMENT_DIR.name,
    "total_research_files": len(files),
    "quality_gate": "pending_human_adjudication",
    "source_images_included": False,
    "files": file_records
}

print("Research files to back up:", len(files))

# ------------------------------------------------------------
# 4. Create ZIP archive
# ------------------------------------------------------------

with zipfile.ZipFile(
    BACKUP_PATH,
    mode="x",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as archive:

    for path in files:

        archive.write(
            path,
            arcname=str(
                path.relative_to(WORK_DIR)
            )
        )

    archive.writestr(
        "backup_manifest.json",
        json.dumps(manifest, indent=4)
    )

print("\nZIP archive created.")

# ------------------------------------------------------------
# 5. Verify complete archive integrity
# ------------------------------------------------------------

with zipfile.ZipFile(
    BACKUP_PATH, "r"
) as archive:

    assert archive.testzip() is None

    stored_manifest = json.loads(
        archive.read("backup_manifest.json")
    )

    assert stored_manifest == manifest

    expected_names = {
        item["relative_path"]
        for item in file_records
    } | {"backup_manifest.json"}

    assert set(archive.namelist()) == expected_names
    assert len(archive.namelist()) == len(files) + 1

    for item in file_records:

        content = archive.read(
            item["relative_path"]
        )

        assert len(content) == item["size_bytes"]

        actual_hash = hashlib.sha256(
            content
        ).hexdigest()

        assert actual_hash == item["sha256"], (
            f"Backup mismatch: {item['relative_path']}"
        )

print("ZIP integrity verification: PASS")
print("Per-file SHA-256 verification: PASS")

# ------------------------------------------------------------
# 6. Save archive checksum
# ------------------------------------------------------------

archive_hash = sha256_file(BACKUP_PATH)

CHECKSUM_PATH.write_text(
    f"{archive_hash}  {BACKUP_PATH.name}\n",
    encoding="utf-8"
)

# ------------------------------------------------------------
# 7. Final backup summary
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL DAY 02 BACKUP REPORT")
print("=" * 65)

print("Architecture: V2.1")
print("Stage: 01")
print("Latest scientific cell: 09")
print("Research files backed up:", len(files))
print("Internal integrity manifest: INCLUDED")

print(
    "Archive size (MiB):",
    round(
        BACKUP_PATH.stat().st_size / 1024**2,
        3
    )
)

print("Archive SHA-256:", archive_hash)

print("\nBackup file:")
print(BACKUP_PATH)

print("\nChecksum file:")
print(CHECKSUM_PATH)

print("\nSource images included: NO")
print("Original research files modified: NO")
print("Stage 01 quality gate: PENDING")

print("\nSTATUS: DAY 02 BACKUP VERIFICATION PASS")
