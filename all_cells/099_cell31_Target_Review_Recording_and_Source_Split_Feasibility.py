
# BI-EDE | Stage 01 | Scientific Cell 31
# Target Review Recording and Source Split Feasibility

import pandas as pd
import numpy as np
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Research"

C27 = (
    ROOT / "manifests/duplicate_audit"
    / "source_conservative_resolution"
    / "20261129T183914_671891Z"
)

C30 = (
    WORK / "BI-EDE_Target_Grouping"
    / "20261129T201008_453052Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = WORK / "BI-EDE_Eligibility_Audit" / RUN

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify previous artifacts

for folder, filename in [
    (C27, "conservative_resolution_report.json"),
    (C30, "target_grouping_report.json")
]:

    report = json.loads(
        (folder / filename).read_text()
    )

    for name, meta in report["artifacts"].items():

        assert sha(folder / name) == meta["sha256"], name

source = pd.read_csv(
    C27 / "source_provisionally_eligible.csv"
)

target = pd.read_csv(
    C30 / "target_provisional_grouping_manifest.csv"
)

queue = pd.read_csv(
    C30 / "target_focused_review_queue.csv"
)

assert len(source) == 2947
assert len(target) == 1570
assert len(queue) == 2

assert source["file_id"].is_unique
assert target["file_id"].is_unique

print("Previous artifact integrity: PASS")

# 2. Record target human decisions

answers = {
    "TQC_00001": "B",
    "TQC_00002": "A"
}

assert set(answers) == set(queue["review_id"])

queue["decision_code"] = queue["review_id"].map(
    answers
)

queue["human_decision"] = queue["decision_code"].map({
    "A": "same_image_or_derivative",
    "B": "same_leaf_different_photo"
})

queue["reviewer_id"] = "researcher_01"

queue["recorded_utc"] = datetime.now(
    timezone.utc
).isoformat()

queue["independently_verified"] = False

print("\nTARGET HUMAN REVIEW")

print(
    queue[
        ["review_id", "human_decision"]
    ].to_string(index=False)
)

# 3. Target duplicate representative handling

parent = {
    fid: fid for fid in target["file_id"]
}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)

    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

# Exact pixel duplicate groups

for _, g in target.groupby("pixel_hash_common"):

    ids = sorted(g["file_id"])

    for fid in ids[1:]:
        union(ids[0], fid)

# Human-reviewed same image only.
# B relationships retain both photographs.

lookup = target.set_index("file_id")

for r in queue.itertuples(index=False):

    assert (
        lookup.loc[r.file_id_a, "class_id"]
        == lookup.loc[r.file_id_b, "class_id"]
    )

    assert (
        lookup.loc[
            r.file_id_a,
            "conservative_statistical_group"
        ]
        == lookup.loc[
            r.file_id_b,
            "conservative_statistical_group"
        ]
    )

    if r.decision_code == "A":
        union(r.file_id_a, r.file_id_b)

target["provisional_duplicate_component"] = (
    target["file_id"].map(find)
)

target["proposed_exclusion_reason"] = ""

for _, g in target.groupby(
    "provisional_duplicate_component"
):

    assert g["class_id"].nunique() == 1

    # Preserve the existing exact-deduplicated
    # representative whenever possible.

    available = sorted(
        g.loc[
            ~g["exact_duplicate_exclusion"],
            "file_id"
        ]
    )

    assert available

    keep = available[0]

    for fid in g["file_id"]:

        if fid == keep:
            continue

        exact = bool(
            lookup.loc[
                fid, "exact_duplicate_exclusion"
            ]
        )

        target.loc[
            target["file_id"].eq(fid),
            "proposed_exclusion_reason"
        ] = (
            "exact_pixel_duplicate"
            if exact else
            "researcher_reviewed_derivative"
        )

target["provisional_target_eligible"] = (
    target["proposed_exclusion_reason"].eq("")
)

target["final_eligibility"] = "pending"
target["split"] = "unassigned_external_only"

candidate_target = target.loc[
    target["provisional_target_eligible"]
].copy()

assert candidate_target[
    "pixel_hash_common"
].is_unique

print("\nTARGET PROVISIONAL COHORT")

print(
    candidate_target.groupby("canonical_label")
    .agg(
        images=("file_id", "count"),
        groups=(
            "conservative_statistical_group",
            "nunique"
        )
    ).to_string()
)

print("Target images retained:", len(candidate_target))

print(
    "Proposed duplicate exclusions:",
    len(target) - len(candidate_target)
)

# 4. Source broad class mapping

class_map = {
    "Healthy Leaf": 0,
    "Leaf Spot Disease": 1,
    "Mosaic Virus Disease": 2
}

source["class_id"] = (
    source["original_label"].map(class_map)
)

assert source["class_id"].notna().all()

assert source.groupby(
    "conservative_split_group"
)["class_id"].nunique().max() == 1

# 5. Group-aware split feasibility
# Only calculate possible allocation counts.
# Do not freeze or export image-level splits.

SEED = 42
rng = np.random.default_rng(SEED)

ratios = {
    "selection": 0.15,
    "fusion": 0.08,
    "internal_test": 0.15
}

results = []

for class_id, frame in source.groupby("class_id"):

    sizes = frame.groupby(
        "conservative_split_group"
    ).size().sort_index()

    groups = list(sizes.index)

    rng.shuffle(groups)

    n = len(frame)

    goals = {
        "selection": max(
            60, round(n * ratios["selection"])
        ),
        "fusion": max(
            30, round(n * ratios["fusion"])
        ),
        "internal_test": round(
            n * ratios["internal_test"]
        )
    }

    allocation = {}

    for split_name, goal in goals.items():

        selected = []
        count = 0

        while count < goal and groups:

            gid = groups.pop()

            selected.append(gid)

            count += int(sizes[gid])

        allocation[split_name] = selected

    allocation["train"] = groups

    assigned = [
        gid
        for group_list in allocation.values()
        for gid in group_list
    ]

    assert len(assigned) == len(set(assigned))
    assert set(assigned) == set(sizes.index)

    for split_name, group_list in allocation.items():

        count = int(
            sizes.reindex(group_list).sum()
        )

        results.append({
            "class_id": int(class_id),
            "partition": split_name,
            "image_count": count,
            "group_count": len(group_list)
        })

feasibility = pd.DataFrame(results)

class_names = {
    0: "Healthy",
    1: "Fungal",
    2: "Mosaic Virus"
}

feasibility["class"] = (
    feasibility["class_id"].map(class_names)
)

pivot = feasibility.pivot(
    index="class",
    columns="partition",
    values="image_count"
).reindex(columns=[
    "train",
    "selection",
    "fusion",
    "internal_test"
])

pivot["total"] = pivot.sum(axis=1)

selection_pass = bool(
    pivot["selection"].ge(60).all()
)

fusion_pass = bool(
    pivot["fusion"].ge(30).all()
)

coverage_pass = bool(
    pivot.drop(columns="total").gt(0).all().all()
)

assert int(pivot["total"].sum()) == 2947

print("\nSOURCE SPLIT FEASIBILITY")

print(pivot.to_string())

print("\nPARTITION TOTALS")

print(
    pivot.sum(axis=0).to_string()
)

print(
    "\nSelection minimum 60/class:",
    "PASS" if selection_pass else "FAIL"
)

print(
    "Fusion minimum 30/class:",
    "PASS" if fusion_pass else "FAIL"
)

print(
    "Class coverage:",
    "PASS" if coverage_pass else "FAIL"
)

print("Actual split frozen: False")

# 6. Save artifacts

OUT.mkdir(parents=True, exist_ok=False)

tables = {

    "target_focused_human_decisions.csv":
        queue,

    "target_updated_provisional_manifest.csv":
        target,

    "target_updated_candidate_cohort.csv":
        candidate_target,

    "source_split_feasibility.csv":
        feasibility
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

report = {

    "cell": "31",
    "stage": "01",
    "run_id": RUN,

    "source_provisional_images": len(source),

    "target_provisional_images": len(candidate_target),

    "target_review_decisions": 2,

    "target_proposed_duplicate_exclusions":
        len(target) - len(candidate_target),

    "target_statistical_groups": int(
        candidate_target[
            "conservative_statistical_group"
        ].nunique()
    ),

    "proposed_split_ratios": {
        "train": 0.62,
        "selection": 0.15,
        "fusion": 0.08,
        "internal_test": 0.15
    },

    "selection_minimum_pass": selection_pass,
    "fusion_minimum_pass": fusion_pass,
    "class_coverage_pass": coverage_pass,

    "split_seed": SEED,

    "actual_split_frozen": False,
    "image_level_split_exported": False,

    "target_plant_ids_available": False,
    "target_fungal_subtypes_known": False,

    "source_final_eligibility_approved": False,
    "target_final_eligibility_approved": False,

    "target_used_for_training": False,
    "original_images_deleted": 0,

    "artifacts": artifacts,

    "quality_gate":
        "pending_protocol_and_remaining_stage01_checks"
}

(OUT / "eligibility_feasibility_report.json").write_text(
    json.dumps(report, indent=4)
)

print("\nSaved artifact verification: PASS")
print("Output directory:", OUT)

print("\nSTATUS: CELL 31 COMPLETE")
print("QUALITY GATE: Stage 01 still pending")
