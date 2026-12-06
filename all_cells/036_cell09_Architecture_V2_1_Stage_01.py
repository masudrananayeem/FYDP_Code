
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01
# Day 02 Restore Cell
# Verified Recovery Through Scientific Cell 09
# ============================================================

import json
import hashlib
import zipfile
import shutil
import tempfile

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

INPUT_DIR = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"

BACKUP_NAME = (
    "BI-EDE_Stage01_Day02_Cell09_"
    "20261129T110719_055031Z.zip"
)

EXPECTED_ARCHIVE_HASH = (
    "1849076f5f99bf725b0041ddf43f16c2d"
    "989967f48b4a1b452aa67caa476daec"
)

EXPECTED_FILE_COUNT = 102

def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

print("=" * 70)
print("BI-EDE | DAY 02 VERIFIED RESTORE")
print("=" * 70)

# Never overwrite existing research files.

assert not PROJECT_DIR.exists(), (
    "Project directory already exists. "
    "Do not overwrite existing research files."
)

# ------------------------------------------------------------
# 2. Discover attached backup
# ------------------------------------------------------------

archives = list(
    INPUT_DIR.rglob(BACKUP_NAME)
)

manifest_candidates = list(
    INPUT_DIR.rglob("backup_manifest.json")
)

archive = None

if archives:

    assert len(archives) == 1, (
        "Multiple matching backup archives found."
    )

    backup_path = archives[0]

    print("\nBackup ZIP found:", backup_path)

    assert sha256_file(backup_path) == (
        EXPECTED_ARCHIVE_HASH
    ), "Original ZIP checksum mismatch."

    archive = zipfile.ZipFile(
        backup_path, "r"
    )

    assert archive.testzip() is None

    manifest = json.loads(
        archive.read("backup_manifest.json")
    )

    backup_mode = "original_zip"

    archive_verification = "PASS"

else:

    # Kaggle may automatically extract uploaded ZIP files.

    matching_manifests = []

    for path in manifest_candidates:

        with open(path, encoding="utf-8") as f:
            candidate = json.load(f)

        if (
            candidate.get("project") == "BI-EDE"
            and candidate.get("research_day") == "02"
            and candidate.get(
                "latest_scientific_cell"
            ) == "09"
            and candidate.get(
                "total_research_files"
            ) == EXPECTED_FILE_COUNT
        ):
            matching_manifests.append(
                (path, candidate)
            )

    assert len(matching_manifests) == 1, (
        "Exactly one Day 02 backup manifest required. "
        f"Found: {len(matching_manifests)}"
    )

    manifest_path, manifest = (
        matching_manifests[0]
    )

    backup_path = manifest_path.parent

    backup_mode = "kaggle_extracted_backup"

    archive_verification = (
        "not_applicable_original_zip_unavailable"
    )

    print("\nKaggle extracted backup detected.")
    print("Backup location:", backup_path)

# ------------------------------------------------------------
# 3. Validate backup manifest
# ------------------------------------------------------------

assert manifest["project"] == "BI-EDE"
assert manifest["architecture_version"] == "2.1"
assert manifest["stage"] == "01"
assert manifest["research_day"] == "02"
assert manifest["latest_scientific_cell"] == "09"

assert manifest["total_research_files"] == (
    EXPECTED_FILE_COUNT
)

file_records = manifest["files"]

assert len(file_records) == EXPECTED_FILE_COUNT

relative_paths = [
    item["relative_path"]
    for item in file_records
]

assert len(set(relative_paths)) == (
    EXPECTED_FILE_COUNT
)

for relative_path in relative_paths:

    path = Path(relative_path)

    assert not path.is_absolute()
    assert ".." not in path.parts
    assert path.parts[0] == "BI-EDE_Research"

print("\nBackup manifest validation: PASS")
print("Backup mode:", backup_mode)
print("Expected research files:", len(file_records))

# ------------------------------------------------------------
# 4. Verify and restore into temporary directory
# ------------------------------------------------------------

restored_count = 0

try:

    with tempfile.TemporaryDirectory(
        prefix="bi_ede_restore_",
        dir=WORK_DIR
    ) as temp_dir:

        staging_dir = Path(temp_dir)

        for item in file_records:

            relative_path = item["relative_path"]

            if archive is not None:

                content = archive.read(relative_path)

            else:

                source_file = (
                    backup_path / relative_path
                )

                assert source_file.is_file(), (
                    f"Missing backup file: {relative_path}"
                )

                content = source_file.read_bytes()

            assert len(content) == item["size_bytes"], (
                f"Size mismatch: {relative_path}"
            )

            actual_hash = hashlib.sha256(
                content
            ).hexdigest()

            assert actual_hash == item["sha256"], (
                f"Checksum mismatch: {relative_path}"
            )

            destination = (
                staging_dir / relative_path
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            destination.write_bytes(content)

            assert sha256_file(destination) == (
                item["sha256"]
            )

            restored_count += 1

            if restored_count % 20 == 0:
                print(
                    "Verified files:",
                    restored_count,
                    "/",
                    EXPECTED_FILE_COUNT
                )

        assert restored_count == EXPECTED_FILE_COUNT

        # ----------------------------------------------------
        # 5. Verify independently recorded critical hashes
        # ----------------------------------------------------

        staged_project = (
            staging_dir / "BI-EDE_Research"
        )

        critical_hashes = {

            "manifests/archive_inventory.csv":
                "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce",

            "manifests/duplicate_audit/source_image_hashes.csv":
                "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da",

            "manifests/duplicate_audit/geometric_matching/"
            "20261129T103816_524550Z/"
            "geometric_matching_results.csv":
                "dc64c2270628b2137767bb916aa6c62960fe23befc3a7b91c37f8a55cf838c62"
        }

        for relative_path, expected in (
            critical_hashes.items()
        ):

            path = staged_project / relative_path

            assert path.is_file()

            assert sha256_file(path) == expected

            print("Critical artifact verified:", path.name)

        # Verify Cell 09 alignment artifacts.

        alignment_dir = (
            staged_project
            / "manifests/duplicate_audit"
            / "alignment_review"
            / manifest["alignment_review_run"]
        )

        with open(
            alignment_dir / "alignment_review_report.json"
        ) as f:
            alignment_report = json.load(f)

        assert alignment_report["cell"] == "09"

        assert sha256_file(
            alignment_dir / "alignment_evidence.csv"
        ) == alignment_report[
            "alignment_evidence_sha256"
        ]

        assert sha256_file(
            alignment_dir / "human_review_worksheet.csv"
        ) == alignment_report[
            "human_worksheet_sha256"
        ]

        assert len(list(
            (alignment_dir / "alignment_sheets")
            .glob("*_alignment.jpg")
        )) == 22

        print("Cell 09 alignment artifacts: PASS")

        # Verify source dataset is still mounted.

        with open(
            staged_project
            / "manifests/inventory_summary.json"
        ) as f:
            inventory_report = json.load(f)

        source_dir = Path(
            inventory_report["source_path"]
        )

        assert source_dir.is_dir(), (
            "Original source dataset is not mounted."
        )

        print("Original source dataset path: FOUND")

        # Commit only after successful verification.

        assert not PROJECT_DIR.exists()

        staged_project.rename(PROJECT_DIR)

finally:

    if archive is not None:
        archive.close()

# ------------------------------------------------------------
# 6. Verify restored working directory
# ------------------------------------------------------------

restored_files = [
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
]

assert len(restored_files) == EXPECTED_FILE_COUNT

for item in file_records:

    restored_path = (
        WORK_DIR / item["relative_path"]
    )

    assert sha256_file(restored_path) == (
        item["sha256"]
    )

print("\nAll 102 restored file checksums: PASS")
print("Critical artifact integrity: PASS")

# ------------------------------------------------------------
# 7. Save recovery report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",

    "architecture_version": "2.1",

    "stage": "01",

    "operation": "day02_restore",

    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "backup_mode": backup_mode,

    "backup_location": str(backup_path),

    "archive_sha256_verification":
        archive_verification,

    "backup_manifest_verification": "PASS",

    "research_files_restored": restored_count,

    "per_file_sha256_verification": "PASS",

    "critical_artifact_verification": "PASS",

    "restored_scientific_checkpoint": "09",

    "source_dataset_path_available": True,

    "cell10_recovery": "pending",

    "cell12_recovery": "pending",

    "human_decisions_available_in_conversation": 21,

    "original_images_modified": 0,

    "original_images_deleted": 0,

    "labels_changed": 0,

    "quality_gate": "pending_human_adjudication"
}

report_path = (
    PROJECT_DIR
    / "configs"
    / "day02_checkpoint_restore_report.json"
)

assert not report_path.exists()

with open(
    report_path, "x", encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

# ------------------------------------------------------------
# 8. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL DAY 02 RESTORE REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nProject directory:", PROJECT_DIR)

print("Recovery report:", report_path)

print(
    "Total files including new recovery report:",
    len([
        p for p in PROJECT_DIR.rglob("*")
        if p.is_file()
    ])
)

print("\nSTATUS: DAY 02 RESTORE VERIFICATION PASS")
print("RESTORED CHECKPOINT: SCIENTIFIC CELL 09")
print("NEXT TASK: RECOVER CELL 10 ARTIFACTS")
