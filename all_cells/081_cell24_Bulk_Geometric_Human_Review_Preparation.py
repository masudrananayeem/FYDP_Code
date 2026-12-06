
# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | S1.09 | Scientific Cell 24
# Bulk Geometric Human Review Preparation
# ============================================================

import json
import hashlib
import zipfile
import time
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache
from PIL import Image, ImageOps, ImageDraw, ImageFont

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

CELL23_DIR = (
    HASH_DIR
    / "supplementary_geometry_audit"
    / "20261129T164231_217288Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"

QUEUE_PATH = (
    CELL23_DIR / "targeted_human_review_queue.csv"
)

PAIRS_PER_SHEET = 5
PREVIEW_SIZE = 700

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR
    / "supplementary_bulk_review"
    / RUN_ID
)

SHEET_DIR = (
    WORK_DIR
    / "BI-EDE_Geometric_Bulk_Review"
    / RUN_ID
)

def sha256_file(path):
    sha = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

print("=" * 70)
print("BI-EDE | BULK GEOMETRIC REVIEW PREPARATION")
print("=" * 70)

# ------------------------------------------------------------
# 2. Previous artifact integrity verification
# ------------------------------------------------------------

report23 = read_json(
    CELL23_DIR / "geometry_verification_report.json"
)

assert report23["cell"] == "23"
assert report23["domain"] == "source_only"

expected_hashes = {
    INVENTORY_PATH:
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce"
}

for name, digest in report23["artifacts"].items():

    expected_hashes[CELL23_DIR / name] = digest

for path, digest in expected_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == digest, (
        f"Checksum mismatch: {path}"
    )

assert sha256_file(QUEUE_PATH) == (
    "f001f983542ab488d7817e7c22cc69a317063db440dc4bfc31d1da35aa176ac0"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load review queue
# ------------------------------------------------------------

inventory = pd.read_csv(INVENTORY_PATH)
queue = pd.read_csv(QUEUE_PATH)

scope = pd.read_csv(
    CELL23_DIR / "complete_candidate_geometry_scope.csv"
)

reserve_sample = pd.read_csv(
    CELL23_DIR / "reserve_sample_manifest.csv"
)

controls = pd.read_csv(
    CELL23_DIR / "control_geometry_results.csv"
)

assert len(inventory) == 3415
assert len(queue) == 670
assert len(scope) == 32185
assert len(reserve_sample) == 200
assert len(controls) == 84

assert queue["geometry_review_id"].is_unique
assert queue["candidate_id"].is_unique

assert not queue.duplicated(
    ["file_id_a", "file_id_b"]
).any()

assert queue["human_relationship"].eq(
    "pending"
).all()

assert queue["review_recommended"].all()

assert queue["geometry_evaluated"].all()

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

assert set(queue["file_id_a"]).issubset(lookup.index)
assert set(queue["file_id_b"]).issubset(lookup.index)

for role in ["a", "b"]:

    assert queue[f"file_id_{role}"].map(
        lookup["relative_path"]
    ).eq(queue[f"relative_path_{role}"]).all()

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

SOURCE_DIR = Path(
    inventory_report["source_path"]
)

assert SOURCE_DIR.is_dir()

print("Review queue identity verification: PASS")
print("Review candidates:", len(queue))

# ------------------------------------------------------------
# 4. Reserve sample quality-control summary
# ------------------------------------------------------------

reserve_audit = reserve_sample[
    ["candidate_id", "rank_band"]
].merge(
    scope[
        [
            "candidate_id",
            "cross_class_candidate",
            "geometry_evaluated",
            "screening_category",
            "review_recommended"
        ]
    ],
    on="candidate_id",
    validate="one_to_one"
)

assert len(reserve_audit) == 200
assert reserve_audit["geometry_evaluated"].all()

reserve_summary = (
    reserve_audit.groupby(
        ["rank_band", "cross_class_candidate"],
        as_index=False
    ).agg(
        sampled_pairs=("candidate_id", "count"),
        review_triggers=("review_recommended", "sum")
    )
)

reserve_summary["trigger_rate"] = (
    reserve_summary["review_triggers"]
    / reserve_summary["sampled_pairs"]
)

print("\nRESERVE SAMPLE QUALITY-CONTROL SUMMARY")
print(reserve_summary.to_string(index=False))

flagged_controls = controls.loc[
    controls["control_type"].eq(
        "human_reported_unrelated"
    )
    & controls["review_trigger"]
].copy()

assert len(flagged_controls) == 12

print(
    "\nPreviously unrelated controls requiring QC:",
    len(flagged_controls)
)

# ------------------------------------------------------------
# 5. Create review sheet mapping
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True, exist_ok=False
)

SHEET_DIR.mkdir(
    parents=True, exist_ok=False
)

queue = queue.reset_index(drop=True)

queue["sheet_number"] = (
    queue.index // PAIRS_PER_SHEET + 1
)

queue["position_on_sheet"] = (
    queue.index % PAIRS_PER_SHEET + 1
)

queue["sheet_filename"] = queue[
    "sheet_number"
].map(
    lambda n: f"review_sheet_{n:03d}.jpg"
)

queue["review_submission_status"] = "pending"

total_sheets = int(
    queue["sheet_number"].max()
)

assert total_sheets == 134

mapping = queue[
    [
        "geometry_review_id",
        "candidate_id",
        "file_id_a",
        "file_id_b",
        "sheet_number",
        "position_on_sheet",
        "sheet_filename"
    ]
].copy()

print("\nSheet mapping verification: PASS")
print("Total review sheets:", total_sheets)

# ------------------------------------------------------------
# 6. Verified image preview loader
# ------------------------------------------------------------

@lru_cache(maxsize=128)
def load_preview(file_id):

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == record["sha256"], (
        f"Source integrity failure: {file_id}"
    )

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        image.thumbnail(
            (PREVIEW_SIZE, PREVIEW_SIZE),
            Image.Resampling.LANCZOS
        )

        return image.copy()

# ------------------------------------------------------------
# 7. Comparison sheet generation
# ------------------------------------------------------------

try:

    font = ImageFont.truetype(
        "DejaVuSans.ttf", 24
    )

    header_font = ImageFont.truetype(
        "DejaVuSans.ttf", 30
    )

except OSError:

    font = ImageFont.load_default()
    header_font = font

PANEL_WIDTH = PREVIEW_SIZE + 60
PANEL_HEIGHT = PREVIEW_SIZE + 95

sheet_records = []

for sheet_number, batch in queue.groupby(
    "sheet_number",
    sort=True
):

    width = PANEL_WIDTH * 2

    height = (
        70 + PANEL_HEIGHT * len(batch)
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (20, 15),
        f"BI-EDE | Sheet {sheet_number:03d}"
        f" / {total_sheets:03d}",
        fill="black",
        font=header_font
    )

    for row_number, row in enumerate(
        batch.itertuples(index=False)
    ):

        y = 70 + row_number * PANEL_HEIGHT

        for column, role, file_id in [
            (0, "A", row.file_id_a),
            (1, "B", row.file_id_b)
        ]:

            x = column * PANEL_WIDTH

            draw.text(
                (x + 20, y + 10),
                f"{row.geometry_review_id} | "
                f"{role} | {file_id}",
                fill="black",
                font=font
            )

            preview = load_preview(file_id)

            image_x = (
                x + (PANEL_WIDTH - preview.width) // 2
            )

            image_y = (
                y + 60
                + (PREVIEW_SIZE - preview.height) // 2
            )

            canvas.paste(
                preview,
                (image_x, image_y)
            )

        draw.line(
            [
                (0, y + PANEL_HEIGHT - 1),
                (width, y + PANEL_HEIGHT - 1)
            ],
            fill=(170, 170, 170),
            width=2
        )

    sheet_path = (
        SHEET_DIR
        / f"review_sheet_{sheet_number:03d}.jpg"
    )

    canvas.save(
        sheet_path,
        quality=92,
        subsampling=0
    )

    with Image.open(sheet_path) as saved:
        saved.verify()

    sheet_records.append({
        "sheet_number": int(sheet_number),
        "filename": sheet_path.name,
        "pair_count": len(batch),
        "first_review_id":
            batch.iloc[0]["geometry_review_id"],
        "last_review_id":
            batch.iloc[-1]["geometry_review_id"],
        "size_bytes": sheet_path.stat().st_size,
        "sha256": sha256_file(sheet_path)
    })

    canvas.close()

    if (
        sheet_number % 10 == 0
        or sheet_number == total_sheets
    ):

        print(
            f"Review sheets prepared: "
            f"{sheet_number}/{total_sheets}"
        )

sheet_manifest = pd.DataFrame(
    sheet_records
)

assert len(sheet_manifest) == 134

assert sheet_manifest["pair_count"].sum() == 670

assert len(
    list(SHEET_DIR.glob("review_sheet_*.jpg"))
) == 134

load_preview.cache_clear()

print("\nComparison sheet generation: PASS")

# ------------------------------------------------------------
# 8. Save review manifests
# ------------------------------------------------------------

tables = {
    "supplementary_review_worksheet.csv":
        queue,

    "review_sheet_pair_mapping.csv":
        mapping,

    "comparison_sheet_manifest.csv":
        sheet_manifest,

    "reserve_sample_qc_summary.csv":
        reserve_summary,

    "flagged_unrelated_controls.csv":
        flagged_controls
}

artifact_checksums = {}

for filename, table in tables.items():

    path = OUTPUT_DIR / filename

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    assert len(pd.read_csv(path)) == len(table)

    artifact_checksums[filename] = {
        "rows": len(table),
        "sha256": sha256_file(path)
    }

template_path = (
    OUTPUT_DIR / "decision_template.txt"
)

template_path.write_text(
    "\n".join(
        f"{rid} |  | "
        for rid in queue["geometry_review_id"]
    ),
    encoding="utf-8"
)

artifact_checksums[template_path.name] = {
    "rows": len(queue),
    "sha256": sha256_file(template_path)
}

# Verify generated sheet checksums.

for row in sheet_manifest.itertuples(index=False):

    path = SHEET_DIR / row.filename

    assert sha256_file(path) == row.sha256

# Previous artifacts must remain unchanged.

for path, digest in expected_hashes.items():

    assert sha256_file(path) == digest

print("Saved artifact verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 9. Scientific execution report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "24",
    "run_id": RUN_ID,

    "domain": "source_only",

    "total_supplementary_candidates": len(scope),

    "review_candidates": len(queue),

    "cross_class_review_candidates":
        int(queue["cross_class_candidate"].sum()),

    "comparison_sheets": total_sheets,
    "pairs_per_sheet": PAIRS_PER_SHEET,

    "preview_max_side": PREVIEW_SIZE,

    "disease_labels_displayed_on_sheets": False,

    "reserve_sample_pairs": len(reserve_audit),

    "reserve_sample_review_triggers":
        int(reserve_audit["review_recommended"].sum()),

    "flagged_unrelated_controls":
        len(flagged_controls),

    "previous_initial_reviews": 450,

    "new_human_decisions": 0,

    "supplementary_reviews_pending": len(queue),

    "tested_without_review_recommendation": 2591,

    "untested_reserve_pairs": 28924,

    "comparison_sheet_directory": str(SHEET_DIR),

    "comparison_sheets_in_checkpoint": False,

    "target_images_accessed": 0,

    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "runtime_minutes_before_backup":
        round(
            (time.perf_counter() - START_TIME) / 60,
            3
        ),

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_supplementary_human_review_and_qc"
}

REPORT_PATH = (
    OUTPUT_DIR / "bulk_review_preparation_report.json"
)

save_json(REPORT_PATH, report)

assert read_json(REPORT_PATH) == report

print("\n" + "=" * 70)
print("FINAL BULK REVIEW PREPARATION REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nReview manifest directory:", OUTPUT_DIR)
print("Comparison sheet directory:", SHEET_DIR)

# ============================================================
# 10. Verified checkpoint backup
# ============================================================

BACKUP_PATH = WORK_DIR / (
    f"BI-EDE_Stage01_Cell24_{RUN_ID}.zip"
)

CHECKSUM_PATH = Path(
    str(BACKUP_PATH) + ".sha256"
)

files = sorted(
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
)

records = [
    {
        "relative_path": str(
            p.relative_to(WORK_DIR)
        ),
        "size_bytes": p.stat().st_size,
        "sha256": sha256_file(p)
    }
    for p in files
]

backup_manifest = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "latest_scientific_cell": "24",
    "run_id": RUN_ID,
    "total_research_files": len(files),
    "initial_human_decisions": 450,
    "supplementary_reviews_pending": 670,
    "source_images_included": False,
    "comparison_sheets_included": False,
    "files": records
}

with zipfile.ZipFile(
    BACKUP_PATH,
    mode="x",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=4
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
        json.dumps(backup_manifest, indent=4)
    )

with zipfile.ZipFile(BACKUP_PATH) as archive:

    assert archive.testzip() is None

    assert json.loads(
        archive.read("backup_manifest.json")
    ) == backup_manifest

    assert set(archive.namelist()) == (
        {
            r["relative_path"]
            for r in records
        } | {"backup_manifest.json"}
    )

    for record in records:

        digest = hashlib.sha256()
        size = 0

        with archive.open(
            record["relative_path"]
        ) as f:

            for chunk in iter(
                lambda: f.read(1024 * 1024), b""
            ):

                digest.update(chunk)
                size += len(chunk)

        assert size == record["size_bytes"]
        assert digest.hexdigest() == record["sha256"]

archive_hash = sha256_file(BACKUP_PATH)

with open(
    CHECKSUM_PATH,
    "x",
    encoding="utf-8"
) as f:

    f.write(
        f"{archive_hash}  {BACKUP_PATH.name}\n"
    )

print("\n" + "=" * 70)
print("CELL 24 CHECKPOINT BACKUP")
print("=" * 70)

print("ZIP integrity verification: PASS")
print("Per-file SHA-256 verification: PASS")
print("Research files backed up:", len(files))

print(
    "Archive size (MiB):",
    round(
        BACKUP_PATH.stat().st_size / 1024**2,
        3
    )
)

print("Archive SHA-256:", archive_hash)
print("Backup file:", BACKUP_PATH)
print("Checksum file:", CHECKSUM_PATH)

print("\nSTATUS: BULK REVIEW MATERIALS READY")
print("STATUS: CELL 24 CHECKPOINT BACKUP PASS")
print("QUALITY GATE: Supplementary human review pending.")
