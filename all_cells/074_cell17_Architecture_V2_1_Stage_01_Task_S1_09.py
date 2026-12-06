
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Cell 17: Consolidated Duplicate Evidence Audit
# ============================================================

import json
import hashlib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"
HASH_PATH = HASH_DIR / "source_image_hashes.csv"

QUEUE_PATH = (
    HASH_DIR / "expanded_review/manual_review_template.csv"
)

FIRST_BATCH_PATH = (
    HASH_DIR
    / "human_adjudication"
    / "20261129T132822_282926Z"
    / "first_batch_complete_human_review.csv"
)

BATCH_ROOT = HASH_DIR / "batch_human_review"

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

print("=" * 70)
print("BI-EDE | CONSOLIDATED DUPLICATE EVIDENCE AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous research artifacts
# ------------------------------------------------------------

expected_hashes = {
    INVENTORY_PATH:
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce",

    HASH_PATH:
        "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da",

    QUEUE_PATH:
        "04a333070b63eb8063458d56bcbf1ad1a2231bc28c38ed8421ce21c67abde478",

    FIRST_BATCH_PATH:
        "cccb6805738e6b65386de12ee646fe13d7b88dcfffd036f9d2e5df248e1c99ec"
}

batch_hashes = {
    "20261129T134659_400131Z":
        "cda13508f0728266a8f0a781ab7d9becfe69737954c6a6f7d60e901e16a22933",

    "20261129T135611_713310Z":
        "5c3ce9f40d8d5d248ef70a17ff46e57c6ae7b560656be3680ab4b7437fbc3f7d",

    "20261129T143330_506741Z":
        "8c48b84299d521cd5db138dbe53444aa3fbf2bec4279579a1a0e55ee2cf62428"
}

for run_id, expected in batch_hashes.items():
    path = BATCH_ROOT / run_id / "batch_decisions.csv"
    expected_hashes[path] = expected

for path, expected in expected_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == expected, (
        f"Checksum mismatch: {path}"
    )

print("Previous artifact integrity: PASS")
print("Verified research CSV files:", len(expected_hashes))

# ------------------------------------------------------------
# 3. Load inventory, hashes and review queue
# ------------------------------------------------------------

inventory = pd.read_csv(INVENTORY_PATH)
hashes = pd.read_csv(HASH_PATH)
queue = pd.read_csv(QUEUE_PATH)

assert len(inventory) == 3415
assert len(hashes) == 3415
assert len(queue) == 450

assert inventory["file_id"].is_unique
assert hashes["file_id"].is_unique
assert queue["review_id"].is_unique

assert set(inventory["file_id"]) == set(hashes["file_id"])

assert hashes[
    ["file_sha256", "pixel_hash"]
].notna().all().all()

identity = inventory[
    ["file_id", "relative_path", "original_label", "sha256"]
].merge(
    hashes[
        [
            "file_id",
            "relative_path",
            "original_label",
            "file_sha256"
        ]
    ],
    on="file_id",
    suffixes=("_inventory", "_hash"),
    validate="one_to_one"
)

assert len(identity) == 3415

assert identity["sha256"].eq(
    identity["file_sha256"]
).all()

assert identity["relative_path_inventory"].eq(
    identity["relative_path_hash"]
).all()

assert identity["original_label_inventory"].eq(
    identity["original_label_hash"]
).all()

valid_ids = set(inventory["file_id"])

assert set(queue["file_id_a"]).issubset(valid_ids)
assert set(queue["file_id_b"]).issubset(valid_ids)

assert queue["file_id_a"].ne(queue["file_id_b"]).all()

print("Source inventory identity verification: PASS")

# ------------------------------------------------------------
# 4. Consolidate all human review records
# ------------------------------------------------------------

review_frames = []

first_batch = pd.read_csv(FIRST_BATCH_PATH)
first_batch["decision_artifact"] = str(
    FIRST_BATCH_PATH.relative_to(PROJECT_DIR)
)

assert len(first_batch) == 22

review_frames.append(first_batch)

for run_id, expected in batch_hashes.items():

    folder = BATCH_ROOT / run_id

    batch_path = folder / "batch_decisions.csv"

    report = read_json(
        folder / "batch_review_report.json"
    )

    assert report["batch_csv_sha256"] == expected

    batch = pd.read_csv(batch_path)

    assert len(batch) == report["new_decisions"]

    batch["decision_artifact"] = str(
        batch_path.relative_to(PROJECT_DIR)
    )

    review_frames.append(batch)

human = pd.concat(
    review_frames,
    ignore_index=True
).sort_values(
    "review_id"
).reset_index(drop=True)

assert len(human) == 450
assert human["review_id"].is_unique

keys = ["review_id", "file_id_a", "file_id_b"]

assert len(
    human[keys].merge(
        queue[keys],
        on=keys,
        validate="one_to_one"
    )
) == 450

assert set(human["review_id"]) == set(queue["review_id"])

distribution = (
    human["human_relationship"]
    .value_counts()
    .to_dict()
)

assert distribution == {
    "same_image_or_derivative": 24,
    "unrelated": 426
}

assert human[
    "final_duplicate_decision"
].eq("pending").all()

assert human[
    "final_exclusion_decision"
].eq("pending").all()

print("\nHUMAN REVIEW DISTRIBUTION")

print(
    human["human_relationship"]
    .value_counts()
    .to_string()
)

print("\nHuman review consolidation: PASS")

# ------------------------------------------------------------
# 5. Initialize union-find graph
# ------------------------------------------------------------

file_ids = sorted(valid_ids)

parent = {
    file_id: file_id
    for file_id in file_ids
}

def find(file_id):

    while parent[file_id] != file_id:

        parent[file_id] = parent[parent[file_id]]

        file_id = parent[file_id]

    return file_id

def union(a, b):

    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:

        root = min(root_a, root_b)
        other = max(root_a, root_b)

        parent[other] = root

edges = []

def add_edge(a, b, evidence_type, evidence_id):

    assert a in valid_ids
    assert b in valid_ids
    assert a != b

    a, b = sorted([a, b])

    union(a, b)

    edges.append({
        "file_id_a": a,
        "file_id_b": b,
        "evidence_type": evidence_type,
        "evidence_id": evidence_id,
        "grouping_status": "provisional"
    })

label_lookup = inventory.set_index(
    "file_id"
)["original_label"].to_dict()

# ------------------------------------------------------------
# 6. Add exact byte duplicate evidence
# ------------------------------------------------------------

exact_group_count = 0
exact_cross_class_count = 0

for digest, group in hashes.groupby("file_sha256"):

    members = sorted(group["file_id"].tolist())

    if len(members) < 2:
        continue

    exact_group_count += 1

    if group["original_label"].nunique() > 1:
        exact_cross_class_count += 1

    for member in members[1:]:

        add_edge(
            members[0],
            member,
            "exact_byte_sha256",
            str(digest)
        )

assert exact_group_count == 134
assert exact_cross_class_count == 48

print("\nEXACT BYTE DUPLICATE AUDIT")
print("Exact duplicate groups:", exact_group_count)
print("Cross-class exact groups:", exact_cross_class_count)

# ------------------------------------------------------------
# 7. Add decoded-pixel duplicate evidence
# ------------------------------------------------------------

pixel_group_count = 0

for digest, group in hashes.groupby("pixel_hash"):

    members = sorted(group["file_id"].tolist())

    if len(members) < 2:
        continue

    pixel_group_count += 1

    for member in members[1:]:

        add_edge(
            members[0],
            member,
            "decoded_pixel_sha256",
            str(digest)
        )

assert pixel_group_count == 134

print("Decoded-pixel duplicate groups:", pixel_group_count)

# ------------------------------------------------------------
# 8. Add human-reported duplicate links
# ------------------------------------------------------------

duplicate_reviews = human[
    human["human_relationship"].eq(
        "same_image_or_derivative"
    )
].copy()

assert len(duplicate_reviews) == 24

for row in duplicate_reviews.itertuples(index=False):

    add_edge(
        row.file_id_a,
        row.file_id_b,
        "human_reported_same_image_derivative",
        row.review_id
    )

print("Human-reported duplicate links:", len(duplicate_reviews))

# ------------------------------------------------------------
# 9. Preserve unresolved human-review pairs
# ------------------------------------------------------------

holds = human[
    human["proposed_grouping"].eq("conservative_hold")
].copy()

assert set(holds["review_id"]) == {
    "REV_00005",
    "REV_00012"
}

hold_ids = (
    set(holds["file_id_a"])
    | set(holds["file_id_b"])
)

# Hold pairs are not treated as confirmed duplicate links.

# ------------------------------------------------------------
# 10. Generate provisional duplicate groups
# ------------------------------------------------------------

components = {}

for file_id in file_ids:

    root = find(file_id)

    components.setdefault(
        root, []
    ).append(file_id)

membership = []
group_records = []

for members in sorted(
    components.values(),
    key=lambda ids: min(ids)
):

    members = sorted(members)

    group_id = f"PDG_{members[0]}"

    labels = sorted({
        label_lookup[file_id]
        for file_id in members
    })

    group_size = len(members)

    cross_class = len(labels) > 1

    contains_hold = bool(
        set(members) & hold_ids
    )

    group_records.append({
        "provisional_duplicate_group": group_id,
        "group_size": group_size,
        "number_of_labels": len(labels),
        "original_labels": " | ".join(labels),
        "cross_class_conflict": cross_class,
        "contains_unresolved_pair_member": contains_hold,
        "group_type":
            "multi_image" if group_size > 1 else "singleton",
        "final_grouping_status": "pending"
    })

    for file_id in members:

        membership.append({
            "file_id": file_id,
            "provisional_duplicate_group": group_id,
            "group_size": group_size,
            "cross_class_conflict": cross_class,
            "contains_unresolved_pair_member": contains_hold,
            "final_eligibility": "pending",
            "final_split": "unassigned"
        })

groups = pd.DataFrame(group_records)
membership = pd.DataFrame(membership)

assert len(membership) == 3415
assert membership["file_id"].is_unique
assert groups["group_size"].sum() == 3415

assert set(membership["file_id"]) == valid_ids

duplicate_groups = groups[
    groups["group_size"].gt(1)
].copy()

conflict_groups = groups[
    groups["cross_class_conflict"]
].copy()

singleton_groups = groups[
    groups["group_size"].eq(1)
].copy()

# ------------------------------------------------------------
# 11. Detect inconsistent relationships
# ------------------------------------------------------------

root_lookup = {
    file_id: find(file_id)
    for file_id in file_ids
}

human["same_provisional_component"] = (
    human["file_id_a"].map(root_lookup)
    == human["file_id_b"].map(root_lookup)
)

assert human.loc[
    human["human_relationship"].eq(
        "same_image_or_derivative"
    ),
    "same_provisional_component"
].all()

inconsistent_pairs = human[
    human["human_relationship"].eq("unrelated")
    & human["same_provisional_component"]
].copy()

print("\nGROUP CONSISTENCY AUDIT")

print(
    "Unrelated reviews inside same provisional group:",
    len(inconsistent_pairs)
)

# ------------------------------------------------------------
# 12. Prepare provisional source manifest
# ------------------------------------------------------------

manifest = inventory.merge(
    membership,
    on="file_id",
    validate="one_to_one"
)

assert len(manifest) == 3415

conflict_images = manifest[
    manifest["cross_class_conflict"]
].copy()

hold_images = manifest[
    manifest["contains_unresolved_pair_member"]
].copy()

edge_df = pd.DataFrame(edges)

edge_df["label_a"] = edge_df["file_id_a"].map(
    label_lookup
)

edge_df["label_b"] = edge_df["file_id_b"].map(
    label_lookup
)

edge_df["cross_class_edge"] = (
    edge_df["label_a"] != edge_df["label_b"]
)

unique_edges = edge_df[
    ["file_id_a", "file_id_b"]
].drop_duplicates()

# ------------------------------------------------------------
# 13. Print actual consolidated results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("PROVISIONAL DUPLICATE GROUP SUMMARY")
print("=" * 70)

print("Original source images:", len(manifest))
print("Exact byte duplicate groups:", exact_group_count)
print("Decoded-pixel duplicate groups:", pixel_group_count)
print("Human-reported duplicate links:", len(duplicate_reviews))

print("Evidence edge records:", len(edge_df))
print("Unique linked image pairs:", len(unique_edges))

print("Total provisional components:", len(groups))
print("Multi-image duplicate groups:", len(duplicate_groups))
print("Singleton groups:", len(singleton_groups))

print(
    "Images in multi-image groups:",
    int(duplicate_groups["group_size"].sum())
)

print(
    "Largest provisional group:",
    int(groups["group_size"].max())
)

print("Cross-class conflict groups:", len(conflict_groups))
print("Images in conflict groups:", len(conflict_images))

print("Unresolved review pairs:", len(holds))
print("Images in components affected by holds:", len(hold_images))

print(
    "Inconsistent human relationships:",
    len(inconsistent_pairs)
)

print("\nGROUP SIZE DISTRIBUTION")

print(
    groups["group_size"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nCROSS-CLASS CONFLICT DISTRIBUTION")

print(
    conflict_groups["original_labels"]
    .value_counts()
    .to_string()
)

# ------------------------------------------------------------
# 14. Save scientific audit artifacts
# ------------------------------------------------------------

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUTPUT_DIR = (
    HASH_DIR
    / "consolidated_evidence_audit"
    / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

artifacts = {
    "consolidated_human_review.csv": human,
    "duplicate_evidence_edges.csv": edge_df,
    "unique_duplicate_links.csv": unique_edges,
    "provisional_group_membership.csv": membership,
    "provisional_group_summary.csv": groups,
    "multi_image_duplicate_groups.csv": duplicate_groups,
    "cross_class_conflict_groups.csv": conflict_groups,
    "cross_class_conflict_images.csv": conflict_images,
    "unresolved_review_pairs.csv": holds,
    "unresolved_affected_images.csv": hold_images,
    "inconsistent_relationships.csv": inconsistent_pairs,
    "source_provisional_manifest.csv": manifest
}

artifact_checksums = {}

for filename, frame in artifacts.items():

    path = OUTPUT_DIR / filename

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    saved = pd.read_csv(path)

    assert len(saved) == len(frame)

    artifact_checksums[filename] = {
        "rows": len(frame),
        "sha256": sha256_file(path)
    }

# Ensure previous artifacts remain unchanged.

for path, expected in expected_hashes.items():

    assert sha256_file(path) == expected

print("\nSaved artifact verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 15. Save final execution report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "17",
    "run_id": RUN_ID,

    "timestamp_utc":
        datetime.now(timezone.utc).isoformat(),

    "source_images": len(manifest),

    "human_reviews_recorded": len(human),

    "human_review_distribution": distribution,

    "exact_byte_duplicate_groups": exact_group_count,

    "exact_cross_class_groups": exact_cross_class_count,

    "decoded_pixel_duplicate_groups": pixel_group_count,

    "human_reported_duplicate_links": len(duplicate_reviews),

    "evidence_edge_records": len(edge_df),

    "unique_linked_image_pairs": len(unique_edges),

    "total_provisional_components": len(groups),

    "multi_image_duplicate_groups": len(duplicate_groups),

    "singleton_groups": len(singleton_groups),

    "images_in_multi_image_groups":
        int(duplicate_groups["group_size"].sum()),

    "largest_group_size":
        int(groups["group_size"].max()),

    "cross_class_conflict_groups": len(conflict_groups),

    "cross_class_conflict_images": len(conflict_images),

    "unresolved_review_pairs": len(holds),

    "unresolved_review_ids":
        holds["review_id"].tolist(),

    "inconsistent_human_relationships":
        len(inconsistent_pairs),

    "confirmed_plant_grouping": False,

    "supplementary_duplicate_search_completed": False,

    "cross_domain_audit_completed": False,

    "final_duplicate_exclusions": 0,

    "original_images_modified": 0,

    "original_images_deleted": 0,

    "labels_changed": 0,

    "previous_artifacts_unchanged": True,

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_supplementary_audit_and_adjudication"
}

report_path = OUTPUT_DIR / "consolidated_evidence_report.json"

with open(report_path, "x", encoding="utf-8") as f:

    json.dump(
        report,
        f,
        indent=4,
        ensure_ascii=False
    )

assert read_json(report_path) == report

print("\n" + "=" * 70)
print("FINAL CONSOLIDATED EVIDENCE REPORT")
print("=" * 70)

print(
    json.dumps(
        report,
        indent=4,
        ensure_ascii=False
    )
)

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTATUS: CONSOLIDATED EVIDENCE AUDIT COMPLETE")
print("QUALITY GATE: Final adjudication pending.")
