
# BI-EDE | Stage 01 | Scientific Cell 30
# Conservative Target Grouping and Provisional Cleaning

import pandas as pd
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

WORK = Path("/kaggle/working")

C28 = (
    WORK / "BI-EDE_Target_Audit"
    / "20261129T184648_510539Z"
)

C29 = (
    WORK / "BI-EDE_Target_Local_Audit"
    / "20261129T191834_340600Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = WORK / "BI-EDE_Target_Grouping" / RUN

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify previous artifacts

for folder, filename in [
    (C28, "target_audit_report.json"),
    (C29, "local_leakage_audit_report.json")
]:

    report = json.loads(
        (folder / filename).read_text()
    )

    for name, meta in report["artifacts"].items():
        assert sha(folder / name) == meta["sha256"], name

target = pd.read_csv(
    C28 / "target_valid_images.csv"
)

hash_pairs = pd.read_csv(
    C28 / "target_internal_hash_candidates.csv"
)

queue = pd.read_csv(
    C29 / "targeted_leakage_review_queue.csv"
)

reserve = pd.read_csv(
    C29 / "untested_local_reserve.csv"
)

assert len(target) == 1570
assert len(hash_pairs) == 3
assert len(queue) == 641
assert len(reserve) == 5754

assert queue["domain"].eq(
    "target_internal"
).all()

assert target["file_id"].is_unique

print("Previous artifact integrity: PASS")

# 2. Proposed broad class mapping

class_map = {
    "Healthy": ("Healthy", 0),
    "Fungal": ("Fungal", 1),
    "Mosaic_Virus": ("Mosaic Virus", 2)
}

assert set(target["original_label"]) == set(class_map)

target["canonical_label"] = (
    target["original_label"].map(
        {k: v[0] for k, v in class_map.items()}
    )
)

target["class_id"] = (
    target["original_label"].map(
        {k: v[1] for k, v in class_map.items()}
    )
)

target["plant_id"] = "unknown"
target["leaf_id"] = "unknown"
target["subtype"] = "unknown"
target["domain"] = "target"

labels = target.set_index(
    "file_id"
)["original_label"].to_dict()

paths = target.set_index(
    "file_id"
)["relative_path"].to_dict()

# 3. Conservative statistical grouping

parent = {
    fid: fid for fid in target["file_id"]
}

def find(x):

    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]

    return x

edges = []

def union(a, b, reason):

    assert a in parent and b in parent

    ra, rb = find(a), find(b)

    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

    edges.append({
        "file_id_a": a,
        "file_id_b": b,
        "reason": reason
    })

# Verified exact pixel groups

for _, group in target.groupby("pixel_hash_common"):

    ids = sorted(group["file_id"])

    for fid in ids[1:]:

        union(
            ids[0], fid,
            "exact_pixel_match"
        )

# Potential relationships only.
# Do not treat geometry candidates as confirmed duplicates.

for r in queue.itertuples(index=False):

    union(
        r.file_id_a,
        r.file_id_b,
        "unadjudicated_local_similarity"
    )

for r in hash_pairs.itertuples(index=False):

    union(
        r.target_id_a,
        r.target_id_b,
        "hash_similarity_candidate"
    )

target["conservative_statistical_group"] = (
    target["file_id"].map(find)
)

group_sizes = target.groupby(
    "conservative_statistical_group"
).size()

group_labels = target.groupby(
    "conservative_statistical_group"
)["original_label"].nunique()

mixed_groups = set(
    group_labels[group_labels > 1].index
)

target["mixed_label_group"] = (
    target["conservative_statistical_group"]
    .isin(mixed_groups)
)

# 4. Exact duplicate handling

target["exact_duplicate_exclusion"] = False

for _, group in target.groupby("pixel_hash_common"):

    # Never automatically choose a label
    # if exact copies disagree in class.

    if group["original_label"].nunique() > 1:
        continue

    ids = sorted(group["file_id"])

    target.loc[
        target["file_id"].isin(ids[1:]),
        "exact_duplicate_exclusion"
    ] = True

assert int(
    target["exact_duplicate_exclusion"].sum()
) == 1

target["proposed_exclusion_reason"] = ""

target.loc[
    target["exact_duplicate_exclusion"],
    "proposed_exclusion_reason"
] = "exact_pixel_duplicate"

target["eligibility_review_status"] = (
    "pending_protocol_and_pathology"
)

target.loc[
    target["mixed_label_group"],
    "eligibility_review_status"
] = "pending_mixed_label_group_review"

target.loc[
    target["exact_duplicate_exclusion"],
    "eligibility_review_status"
] = "proposed_exact_duplicate_exclusion"

target["final_eligibility"] = "pending"
target["split"] = "unassigned_external_only"

# Candidate cohort after exact deduplication

candidate_cohort = target.loc[
    ~target["exact_duplicate_exclusion"]
].copy()

# Conservative alternative:
# temporarily hold mixed-label components.

provisional_cohort = candidate_cohort.loc[
    ~candidate_cohort["mixed_label_group"]
].copy()

assert len(candidate_cohort) == 1569
assert candidate_cohort["pixel_hash_common"].is_unique

# 5. Prepare focused review queue

queue["label_a"] = (
    queue["file_id_a"].map(labels)
)

queue["label_b"] = (
    queue["file_id_b"].map(labels)
)

queue["cross_class_candidate"] = (
    queue["label_a"] != queue["label_b"]
)

focused = {}

def add_review(a, b, reason):

    a, b = sorted((a, b))

    focused.setdefault(
        (a, b), set()
    ).add(reason)

# Review cross-class candidates

for r in queue.loc[
    queue["cross_class_candidate"]
].itertuples(index=False):

    add_review(
        r.file_id_a,
        r.file_id_b,
        "cross_class_local_candidate"
    )

# Review non-exact hash candidates

for r in hash_pairs.itertuples(index=False):

    if not bool(r.exact_pixel_match):

        add_review(
            r.target_id_a,
            r.target_id_b,
            "nonexact_hash_candidate"
        )

review_rows = []

for i, ((a, b), reasons) in enumerate(
    sorted(focused.items()), start=1
):

    review_rows.append({
        "review_id": f"TQC_{i:05d}",
        "file_id_a": a,
        "file_id_b": b,
        "relative_path_a": paths[a],
        "relative_path_b": paths[b],
        "label_a": labels[a],
        "label_b": labels[b],
        "review_reason": " | ".join(sorted(reasons)),
        "human_decision": "pending"
    })

review_columns = [
    "review_id",
    "file_id_a", "file_id_b",
    "relative_path_a", "relative_path_b",
    "label_a", "label_b",
    "review_reason", "human_decision"
]

focused_review = pd.DataFrame(
    review_rows, columns=review_columns
)

# 6. Class-wise impact

summary = target.groupby(
    "canonical_label"
).agg(
    original_images=("file_id", "count"),
    exact_duplicate_exclusions=(
        "exact_duplicate_exclusion", "sum"
    ),
    mixed_group_images=(
        "mixed_label_group", "sum"
    )
)

summary["after_exact_dedup"] = (
    candidate_cohort.groupby("canonical_label")
    .size()
    .reindex(summary.index, fill_value=0)
)

summary["after_conservative_hold"] = (
    provisional_cohort.groupby("canonical_label")
    .size()
    .reindex(summary.index, fill_value=0)
)

summary["candidate_statistical_groups"] = (
    candidate_cohort.groupby("canonical_label")[
        "conservative_statistical_group"
    ].nunique()
    .reindex(summary.index, fill_value=0)
)

print("\nTARGET CLEANING IMPACT")
print(summary.to_string())

print("\nTARGET GROUPING SUMMARY")

print("Original target images:", len(target))

print(
    "After exact deduplication:",
    len(candidate_cohort)
)

print(
    "Conservative statistical groups:",
    target["conservative_statistical_group"].nunique()
)

print(
    "Largest statistical group:",
    int(group_sizes.max())
)

print(
    "Multi-image statistical groups:",
    int(group_sizes.gt(1).sum())
)

print("Mixed-label groups:", len(mixed_groups))

print(
    "Cross-class local candidates:",
    int(queue["cross_class_candidate"].sum())
)

print(
    "Images after temporary mixed-group hold:",
    len(provisional_cohort)
)

print(
    "Focused manual review pairs:",
    len(focused_review)
)

print("\nUNTESTED LOCAL RESERVE")

print(
    reserve["domain"]
    .value_counts().to_string()
)

# 7. Record user-reported information and amendment

protocol_record = {

    "recorded_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "source_leaf_spot_fungal_compatibility":
        "user_confirmed",

    "source_target_mosaic_compatibility":
        "user_confirmed",

    "target_fungal_subtypes":
        "not_classified",

    "multiple_photos_same_plant_or_leaf":
        True,

    "plant_leaf_identifiers_available":
        False,

    "plant_level_independence_established":
        False,

    "proposed_primary_endpoint":
        "broad_three_class_external_macro_f1",

    "original_label_matched_primary_policy_changed":
        True,

    "possible_fungal_subtype_shift":
        True,

    "supervisor_amendment_approval":
        "pending",

    "written_expert_confirmation":
        "pending",

    "collection_metadata":
        "pending",

    "ambiguous_and_coinfection_eligibility":
        "pending",

    "target_model_tuning_allowed":
        False,

    "mpo_frame_policy":
        "first_frame_only",

    "statistical_grouping_policy":
        "conservative_unadjudicated_similarity_groups"
}

# 8. Save separate private target artifacts

OUT.mkdir(
    parents=True, exist_ok=False
)

tables = {

    "target_provisional_grouping_manifest.csv":
        target,

    "target_candidate_cohort.csv":
        candidate_cohort,

    "target_conservative_hold_scenario.csv":
        provisional_cohort,

    "target_grouping_edges.csv":
        pd.DataFrame(edges),

    "target_focused_review_queue.csv":
        focused_review,

    "target_class_summary.csv":
        summary.reset_index()
}

artifacts = {}

for name, frame in tables.items():

    path = OUT / name

    frame.to_csv(path, index=False)

    assert len(pd.read_csv(path)) == len(frame)

    artifacts[name] = {
        "rows": len(frame),
        "sha256": sha(path)
    }

protocol_path = (
    OUT / "proposed_protocol_amendment.json"
)

protocol_path.write_text(
    json.dumps(protocol_record, indent=4)
)

artifacts[protocol_path.name] = {
    "sha256": sha(protocol_path)
}

report = {

    "cell": "30",
    "stage": "01",
    "run_id": RUN,

    "target_original_images": len(target),

    "target_after_exact_dedup":
        len(candidate_cohort),

    "exact_duplicate_proposed_exclusions":
        int(target["exact_duplicate_exclusion"].sum()),

    "conservative_statistical_groups":
        len(group_sizes),

    "largest_statistical_group":
        int(group_sizes.max()),

    "mixed_label_groups":
        len(mixed_groups),

    "target_after_temporary_mixed_group_hold":
        len(provisional_cohort),

    "focused_review_pairs":
        len(focused_review),

    "unadjudicated_local_similarity_pairs":
        len(queue),

    "untested_ranked_reserve_pairs":
        len(reserve),

    "cross_domain_matches_detected":
        0,

    "plant_level_independence_verified":
        False,

    "final_target_eligibility_approved":
        False,

    "final_leakage_gate_passed":
        False,

    "target_used_for_training":
        False,

    "original_images_deleted":
        0,

    "artifacts": artifacts,

    "quality_gate":
        "pending_remaining_stage01_requirements"
}

(OUT / "target_grouping_report.json").write_text(
    json.dumps(report, indent=4)
)

print("\nSaved artifact verification: PASS")
print("Output directory:", OUT)

print("\nSTATUS: CELL 30 COMPLETE")
print("STATUS: PROVISIONAL TARGET GROUPING SAVED")
print("QUALITY GATE: Stage 01 still pending")
