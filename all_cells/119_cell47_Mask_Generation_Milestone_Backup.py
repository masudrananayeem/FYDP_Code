
# BI-EDE | Stage 02 | Scientific Cell 47
# Mask Generation Milestone Backup

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

MASK_RUN = ROOT / (
    "development_masks/"
    "20261129T223231_435063Z"
)

PILOT = ROOT / (
    "mask_pilot/"
    "20261129T222909_909467Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()

# 1. Verify existing artifacts

report_path = MASK_RUN / "mask_generation_report.json"

report = json.loads(report_path.read_text())

quality_path = MASK_RUN / "mask_quality_report.csv"

queue_path = MASK_RUN / "mask_visual_review_queue.csv"

assert sha(quality_path) == report[
    "mask_quality_report_sha256"
]

assert sha(queue_path) == report[
    "visual_review_queue_sha256"
]

quality = pd.read_csv(quality_path)

queue = pd.read_csv(queue_path)

assert len(quality) == 2504
assert len(queue) == 1327

assert quality["file_id"].is_unique
assert queue["file_id"].is_unique

assert quality["flagged"].sum() == 1274
assert quality["random_qa_sample"].sum() == 90

assert len(
    list(
        (MASK_RUN / "foreground_masks").glob("*.png")
    )
) == 2504

print("Quality report integrity: PASS")
print("Visual review queue integrity: PASS")

# 2. Verify all mask checksums

for r in quality.itertuples(index=False):

    path = MASK_RUN / r.mask_path

    assert path.is_file(), path

    assert sha(path) == r.mask_sha256, path

print("Mask checksum verification: 2504/2504 PASS")

# 3. Organize review priorities

queue["flags"] = queue["flags"].fillna("")

def review_priority(flags):

    reasons = set(
        x for x in flags.split("|") if x
    )

    if reasons.intersection({
        "empty_mask",
        "full_mask",
        "possible_small_remnants",
        "multiple_components",
        "solidity_outlier",
        "foreground_fraction_outlier",
        "internal_hole_count_outlier",
        "pilot_boundary_concern"
    }):

        return "P1_focused_quality_review"

    if reasons == {"border_contact"}:

        return "P2_border_contact_review"

    if not reasons:

        return "P3_random_sample_review"

    return "P1_focused_quality_review"

queue["review_priority"] = queue[
    "flags"
].apply(review_priority)

queue = queue.sort_values(
    ["review_priority", "class_id", "file_id"]
).reset_index(drop=True)

queue["review_order"] = range(
    1, len(queue) + 1
)

priority_path = MASK_RUN / "prioritized_review_queue.csv"

queue.to_csv(priority_path, index=False)

assert len(pd.read_csv(priority_path)) == 1327

priority_counts = {
    k: int(v)
    for k, v in queue[
        "review_priority"
    ].value_counts().items()
}

print("\nVISUAL REVIEW PRIORITIES")

for key in sorted(priority_counts):

    print(key, ":", priority_counts[key])

# 4. Save research checkpoint

checkpoint = {

    "cell": 47,
    "stage": "02",
    "run_id": RUN,

    "protocol_version": "2.2",
    "approved_amendments": 9,

    "stage01_status":
        "CONDITIONAL_TECHNICAL_RELEASE",

    "last_completed_task":
        "Full development mask generation",

    "next_task":
        "Stratified and flagged mask visual QA",

    "development_images": 2504,
    "masks_generated": 2504,
    "mask_checksums_verified": 2504,

    "flagged_images": 1274,
    "random_qa_samples": 90,
    "visual_review_queue_size": 1327,

    "review_priorities": priority_counts,

    "full_queue_review_completed": False,

    "mask_algorithm_frozen": False,
    "stage02_quality_gate_passed": False,

    "definitive_training_authorized": False,

    "internal_test_access_authorized": False,
    "external_test_access_authorized": False,

    "mask_generation_report_sha256":
        sha(report_path),

    "quality_report_sha256":
        sha(quality_path),

    "original_review_queue_sha256":
        sha(queue_path),

    "prioritized_review_queue_sha256":
        sha(priority_path)
}

checkpoint_path = ROOT / "stage02_checkpoint_cell47.json"

checkpoint_path.write_text(
    json.dumps(checkpoint, indent=4)
)

# 5. Create complete Stage 02 backup

BACKUP = Path(
    f"/kaggle/working/"
    f"BI-EDE_Stage02_Cell47_{RUN}.zip"
)

source_files = sorted(
    p for p in ROOT.rglob("*")
    if p.is_file()
)

with zipfile.ZipFile(
    BACKUP,
    "x",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=3,
    allowZip64=True
) as z:

    for i, path in enumerate(
        source_files, start=1
    ):

        z.write(
            path,
            path.relative_to(ROOT)
        )

        if i % 500 == 0:

            print(
                f"Backed up: {i}/{len(source_files)}",
                flush=True
            )

# 6. Verify archive integrity

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    archive_files = [
        n for n in z.namelist()
        if not n.endswith("/")
    ]

    assert len(archive_files) == len(source_files)

    archived_masks = [
        n for n in archive_files
        if "/foreground_masks/" in n
        and n.endswith(".png")
    ]

    assert len(archived_masks) == 2504

backup_sha = sha(BACKUP)

checksum_path = Path(
    str(BACKUP) + ".sha256"
)

checksum_path.write_text(
    f"{backup_sha}  {BACKUP.name}\n"
)

print("\nSTAGE 02 MILESTONE BACKUP")

print("Archive:", BACKUP)

print("Files:", len(archive_files))

print("Archived development masks:", len(archived_masks))

print(
    "Archive size MiB:",
    round(BACKUP.stat().st_size / 2**20, 2)
)

print("SHA256:", backup_sha)
print("Checksum file:", checksum_path)
print("ZIP integrity: PASS")

print("\nSTATUS: CELL 47 COMPLETE")
print("STATUS: MILESTONE BACKUP VERIFIED")
print("NEXT: MASK VISUAL QA")
print("TEST DATA: LOCKED")
