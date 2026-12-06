
# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | S1.09 | Scientific Cell 19
# Supplementary Foreground Candidate Retrieval
# Includes Verified Checkpoint Backup
# ============================================================

import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"
HASH_DIR = PROJECT_DIR / "manifests/duplicate_audit"

CELL17_DIR = (
    HASH_DIR
    / "consolidated_evidence_audit"
    / "20261129T144104_688912Z"
)

CELL18_DIR = (
    HASH_DIR
    / "foreground_similarity_calibration"
    / "20261129T150053_611932Z"
)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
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
        json.dump(data, f, indent=4)

print("=" * 70)
print("BI-EDE | SUPPLEMENTARY FOREGROUND RETRIEVAL")
print("=" * 70)

# ------------------------------------------------------------
# 2. Previous artifact integrity verification
# ------------------------------------------------------------

report17 = read_json(
    CELL17_DIR / "consolidated_evidence_report.json"
)

report18 = read_json(
    CELL18_DIR / "foreground_calibration_report.json"
)

assert report17["cell"] == "17"
assert report18["cell"] == "18"

assert report18["domain"] == "source_only"

expected_hashes = {}

for name, metadata in report17["artifacts"].items():

    path = CELL17_DIR / name

    expected_hashes[path] = metadata["sha256"]

    assert sha256_file(path) == metadata["sha256"]

    assert len(pd.read_csv(path)) == metadata["rows"]

for name, digest in report18["artifacts"].items():

    path = CELL18_DIR / name

    expected_hashes[path] = digest

    assert sha256_file(path) == digest

assert sha256_file(
    CELL18_DIR / "foreground_hash_bank.npy"
) == (
    "e4c5becd7bb6dd16f80f9af68d12adc682058d45e359b0f3f7c8e57ddf5458db"
)

assert sha256_file(
    CELL17_DIR / "consolidated_human_review.csv"
) == (
    "adbccf50a0d4bb8fe8a66a90dd5fca001321f7ea5503f8330f6ad1f7b2066d44"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load previous research records
# ------------------------------------------------------------

bank = np.load(
    CELL18_DIR / "foreground_hash_bank.npy",
    allow_pickle=False
)

features = pd.read_csv(
    CELL18_DIR / "foreground_feature_manifest.csv"
)

representatives = pd.read_csv(
    CELL18_DIR / "pixel_representatives.csv"
)

human = pd.read_csv(
    CELL17_DIR / "consolidated_human_review.csv"
)

membership = pd.read_csv(
    CELL17_DIR / "provisional_group_membership.csv"
)

assert bank.shape == (3281, 2, 8)

assert bank.dtype == np.uint64

assert len(features) == 3281
assert len(representatives) == 3281
assert len(human) == 450
assert len(membership) == 3415

assert features["file_id"].is_unique
assert representatives["file_id"].is_unique
assert human["review_id"].is_unique
assert membership["file_id"].is_unique

assert features["file_id"].tolist() == (
    representatives["file_id"].tolist()
)

file_ids = features["file_id"].tolist()

label_lookup = representatives.set_index(
    "file_id"
)["original_label"].to_dict()

group_lookup = membership.set_index(
    "file_id"
)["provisional_duplicate_group"].to_dict()

path_lookup = representatives.set_index(
    "file_id"
)["relative_path"].to_dict()

print("Feature bank identity verification: PASS")
print("Pixel representatives:", len(file_ids))

# ------------------------------------------------------------
# 4. Index previously reviewed image pairs
# ------------------------------------------------------------

def pair_key(a, b):
    return tuple(sorted([a, b]))

previous_reviews = {}

for row in human.itertuples(index=False):

    key = pair_key(
        row.file_id_a,
        row.file_id_b
    )

    previous_reviews.setdefault(
        key, []
    ).append({
        "review_id": row.review_id,
        "relationship": row.human_relationship
    })

# ------------------------------------------------------------
# 5. Build zero-distance hash index
# ------------------------------------------------------------

# Any identical hash across either view and any D4
# orientation corresponds to minimum distance zero.

hash_index = defaultdict(set)

for i, image_hashes in enumerate(bank):

    for value in np.unique(image_hashes):

        hash_index[int(value)].add(i)

candidate_indices = set()

collision_buckets = 0

for members in hash_index.values():

    if len(members) < 2:
        continue

    collision_buckets += 1

    for a, b in combinations(
        sorted(members), 2
    ):

        candidate_indices.add((a, b))

print("\nFOREGROUND HASH INDEX")

print("Unique hash values:", len(hash_index))
print("Collision buckets:", collision_buckets)

print(
    "Zero-distance candidate pairs:",
    len(candidate_indices)
)

# ------------------------------------------------------------
# 6. Classify candidate evidence status
# ------------------------------------------------------------

records = []

for a, b in sorted(candidate_indices):

    id_a = file_ids[a]
    id_b = file_ids[b]

    key = pair_key(id_a, id_b)

    previous = previous_reviews.get(key, [])

    same_group = (
        group_lookup[id_a]
        == group_lookup[id_b]
    )

    prior_relationships = sorted({
        x["relationship"]
        for x in previous
    })

    # Do not automatically overturn human reviews.

    if previous and "unrelated" in prior_relationships:

        status = "previously_reviewed_unrelated"

    elif same_group:

        status = "already_linked_provisional_group"

    elif previous:

        status = "previously_reviewed_other"

    else:

        status = "new_candidate_pending_review"

    shared = np.intersect1d(
        bank[a].ravel(),
        bank[b].ravel()
    )

    assert len(shared) > 0

    records.append({
        "file_id_a": id_a,
        "file_id_b": id_b,

        "relative_path_a": path_lookup[id_a],
        "relative_path_b": path_lookup[id_b],

        "label_a": label_lookup[id_a],
        "label_b": label_lookup[id_b],

        "group_a": group_lookup[id_a],
        "group_b": group_lookup[id_b],

        "minimum_foreground_d4_distance": 0,

        "shared_unique_hashes": len(shared),

        "cross_class_candidate":
            label_lookup[id_a] != label_lookup[id_b],

        "same_provisional_group": same_group,

        "previous_review_ids": " | ".join(
            x["review_id"] for x in previous
        ),

        "previous_human_relationships":
            " | ".join(prior_relationships),

        "candidate_status": status,

        "final_duplicate_decision": "pending"
    })

columns = [
    "file_id_a", "file_id_b",
    "relative_path_a", "relative_path_b",
    "label_a", "label_b",
    "group_a", "group_b",
    "minimum_foreground_d4_distance",
    "shared_unique_hashes",
    "cross_class_candidate",
    "same_provisional_group",
    "previous_review_ids",
    "previous_human_relationships",
    "candidate_status",
    "final_duplicate_decision"
]

candidates = pd.DataFrame(
    records, columns=columns
)

assert not candidates.duplicated(
    ["file_id_a", "file_id_b"]
).any()

new_candidates = candidates.loc[
    candidates["candidate_status"].eq(
        "new_candidate_pending_review"
    )
].copy()

previous_unrelated = candidates.loc[
    candidates["candidate_status"].eq(
        "previously_reviewed_unrelated"
    )
].copy()

already_linked = candidates.loc[
    candidates["candidate_status"].eq(
        "already_linked_provisional_group"
    )
].copy()

# ------------------------------------------------------------
# 7. Summarize supplementary retrieval
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SUPPLEMENTARY CANDIDATE SUMMARY")
print("=" * 70)

print(
    candidates["candidate_status"]
    .value_counts()
    .to_string()
)

print("\nTotal zero-distance pairs:", len(candidates))

print("Already linked pairs:", len(already_linked))

print(
    "Previously reviewed unrelated pairs:",
    len(previous_unrelated)
)

print("New candidate pairs:", len(new_candidates))

print(
    "New cross-class candidates:",
    int(new_candidates["cross_class_candidate"].sum())
)

print("New candidate identification: PASS")

# ------------------------------------------------------------
# 8. Save scientific artifacts
# ------------------------------------------------------------

OUTPUT_DIR = (
    HASH_DIR
    / "supplementary_foreground_retrieval"
    / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

tables = {
    "all_zero_distance_candidates.csv":
        candidates,

    "new_foreground_candidates.csv":
        new_candidates,

    "previous_unrelated_hash_collisions.csv":
        previous_unrelated,

    "already_linked_foreground_candidates.csv":
        already_linked
}

artifact_checksums = {}

for name, table in tables.items():

    path = OUTPUT_DIR / name

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    assert len(pd.read_csv(path)) == len(table)

    artifact_checksums[name] = {
        "rows": len(table),
        "sha256": sha256_file(path)
    }

for path, digest in expected_hashes.items():

    assert sha256_file(path) == digest

print("\nSaved artifact verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 9. Save scientific execution report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "19",
    "run_id": RUN_ID,

    "domain": "source_only",

    "pixel_representatives": len(features),

    "retrieval_rule":
        "minimum_foreground_d4_hamming_distance_zero",

    "retrieval_scope":
        "restricted_exact_perceptual_hash_collision_search",

    "unique_hash_values": len(hash_index),

    "collision_buckets": collision_buckets,

    "total_zero_distance_pairs": len(candidates),

    "candidate_status_distribution":
        candidates["candidate_status"]
        .value_counts().to_dict(),

    "already_linked_pairs": len(already_linked),

    "previously_reviewed_unrelated_pairs":
        len(previous_unrelated),

    "new_candidate_pairs": len(new_candidates),

    "new_cross_class_candidates":
        int(new_candidates["cross_class_candidate"].sum()),

    "new_confirmed_duplicate_links": 0,

    "local_feature_retrieval_required": True,

    "supplementary_duplicate_search_completed": False,

    "target_images_accessed": 0,

    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_local_feature_search_and_adjudication"
}

save_json(
    OUTPUT_DIR / "foreground_retrieval_report.json",
    report
)

print("\nFINAL FOREGROUND RETRIEVAL REPORT")
print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

# ============================================================
# 10. Verified checkpoint backup
# ============================================================

print("\n" + "=" * 70)
print("BI-EDE | CELL 19 CHECKPOINT BACKUP")
print("=" * 70)

BACKUP_PATH = WORK_DIR / (
    f"BI-EDE_Stage01_Cell19_{RUN_ID}.zip"
)

CHECKSUM_PATH = Path(
    str(BACKUP_PATH) + ".sha256"
)

files = sorted(
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
)

file_records = [
    {
        "relative_path": str(
            path.relative_to(WORK_DIR)
        ),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path)
    }
    for path in files
]

backup_manifest = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",

    "latest_scientific_cell": "19",

    "timestamp_utc":
        datetime.now(timezone.utc).isoformat(),

    "cell17_run": report17["run_id"],
    "cell18_run": report18["run_id"],
    "cell19_run": RUN_ID,

    "human_decisions_recorded": 450,

    "total_research_files": len(files),

    "source_images_included": False,

    "quality_gate":
        "pending_local_feature_search_and_adjudication",

    "files": file_records
}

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
        json.dumps(
            backup_manifest,
            indent=4
        )
    )

# ------------------------------------------------------------
# 11. Verify complete checkpoint
# ------------------------------------------------------------

with zipfile.ZipFile(BACKUP_PATH) as archive:

    assert archive.testzip() is None

    assert json.loads(
        archive.read("backup_manifest.json")
    ) == backup_manifest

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

        assert hashlib.sha256(
            content
        ).hexdigest() == item["sha256"]

archive_hash = sha256_file(BACKUP_PATH)

with open(
    CHECKSUM_PATH,
    "x",
    encoding="utf-8"
) as f:

    f.write(
        f"{archive_hash}  {BACKUP_PATH.name}\n"
    )

print("ZIP integrity verification: PASS")
print("Per-file SHA-256 verification: PASS")

print("\nResearch files backed up:", len(files))

print(
    "Archive size (MiB):",
    round(
        BACKUP_PATH.stat().st_size / 1024**2,
        3
    )
)

print("Archive SHA-256:", archive_hash)

print("\nBackup file:", BACKUP_PATH)
print("Checksum file:", CHECKSUM_PATH)

print("\nSTATUS: CELL 19 CHECKPOINT BACKUP PASS")
print("QUALITY GATE: Local feature search pending.")
