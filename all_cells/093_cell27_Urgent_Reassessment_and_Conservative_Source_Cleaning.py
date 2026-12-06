
# BI-EDE | Stage 01 | Scientific Cell 27
# Urgent Reassessment and Conservative Source Cleaning

import pandas as pd
import hashlib
import json

from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Research")
M = ROOT / "manifests"
D = M / "duplicate_audit"

C17 = D / "consolidated_evidence_audit/20261129T144104_688912Z"
C25 = D / "supplementary_human_adjudication/20261129T180942_190916Z"
C26 = D / "targeted_alignment_audit/20261129T181948_849200Z"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = D / "source_conservative_resolution" / RUN

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Verify previous artifacts

for folder, filename in [
    (C17, "consolidated_evidence_report.json"),
    (C25, "supplementary_adjudication_report.json"),
    (C26, "targeted_alignment_report.json")
]:
    report = json.loads(
        (folder / filename).read_text()
    )

    for name, meta in report["artifacts"].items():
        expected = (
            meta["sha256"]
            if isinstance(meta, dict)
            else meta
        )

        assert sha(folder / name) == expected, name

assert sha(M / "archive_inventory.csv") == (
    "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce"
)

assert sha(D / "source_image_hashes.csv") == (
    "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da"
)

print("Previous artifact integrity: PASS")

inv = pd.read_csv(M / "archive_inventory.csv")
hashes = pd.read_csv(D / "source_image_hashes.csv")

membership = pd.read_csv(
    C17 / "provisional_group_membership.csv"
)

decisions = pd.read_csv(
    C25 / "supplementary_human_decisions.csv"
)

qc25 = pd.read_csv(
    C25 / "targeted_qc_queue.csv"
)

controls = pd.read_csv(
    C25 / "flagged_control_qc_queue.csv"
)

urgent = pd.read_csv(
    C26 / "urgent_reassessment_queue.csv"
)

mapping = pd.read_csv(
    C26 / "alignment_evidence_mapping.csv"
)

conflicted = pd.read_csv(
    C26 / "contradicted_component_context.csv"
)

reserve = pd.read_csv(
    C25 / "reserve_sample_human_outcomes.csv"
)

aug = pd.read_csv(
    D / "augmentation_parent_phash.csv"
)

assert len(inv) == len(hashes) == len(membership) == 3415
assert len(decisions) == 670
assert len(qc25) == 222
assert len(controls) == 12
assert len(urgent) == 9
assert len(aug) == 20
assert len(reserve) == 200

# 2. Record urgent human reassessment

answers = {
    "QC_00001": "C",
    "QC_00002": "C",
    "QC_00003": "A",
    "QC_00004": "A",
    "QC_00005": "C",
    "QC_00006": "A",
    "QC_00007": "A",
    "QC_00008": "A",
    "QC_00009": "C"
}

assert set(answers) == set(urgent["qc_id"])

urgent["reassessment_code"] = (
    urgent["qc_id"].map(answers)
)

urgent["human_reassessment"] = (
    urgent["reassessment_code"].map({
        "A": "same_image_or_derivative",
        "C": "unrelated"
    })
)

urgent["reviewer_id"] = "researcher_01"

urgent["recorded_timestamp_utc"] = (
    datetime.now(timezone.utc).isoformat()
)

urgent["independent_verification"] = False
urgent["final_duplicate_decision"] = "pending"

print("\nURGENT REASSESSMENT RECORDED")

print(
    urgent["human_reassessment"]
    .value_counts().to_string()
)

# 3. Pixel-equivalent representative mapping

pixel_reps = (
    hashes.sort_values("file_id")
    .drop_duplicates("pixel_hash")
    .set_index("pixel_hash")["file_id"]
    .to_dict()
)

rep = {
    r.file_id: pixel_reps[r.pixel_hash]
    for r in hashes.itertuples(index=False)
}

assert len(rep) == 3415
assert len(set(rep.values())) == 3281

def key(a, b):
    return tuple(sorted((rep[a], rep[b])))

urgent_lookup = {
    key(r.file_id_a, r.file_id_b):
    r.reassessment_code
    for r in urgent.itertuples(index=False)
}

# 4. Update latest review records without
# overwriting previous submissions

latest = decisions.copy()

latest["latest_decision_code"] = [
    urgent_lookup.get(
        key(r.file_id_a, r.file_id_b),
        r.decision_code
    )
    for r in latest.itertuples(index=False)
]

latest["latest_relationship"] = (
    latest["latest_decision_code"].map({
        "A": "same_image_or_derivative",
        "C": "unrelated"
    })
)

latest["reassessment_changed_decision"] = (
    latest["latest_decision_code"]
    != latest["decision_code"]
)

# 5. Conservative leakage-group construction
# These are split groups, not confirmed
# duplicate or plant identities.

parent = {
    fid: fid for fid in inv["file_id"]
}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

edges = []

def link(a, b, reason):
    ra, rb = find(a), find(b)

    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

    edges.append({
        "file_id_a": a,
        "file_id_b": b,
        "link_reason": reason
    })

# Preserve existing provisional components

for _, group in membership.groupby(
    "provisional_duplicate_group"
):
    ids = sorted(group["file_id"])

    for fid in ids[1:]:
        link(
            ids[0], fid,
            "existing_provisional_component"
        )

# Latest researcher-positive pairs

for r in latest.itertuples(index=False):
    if r.latest_decision_code == "A":
        link(
            r.file_id_a,
            r.file_id_b,
            "researcher_positive_cosplit"
        )

# Urgent positive reassessments, including
# previously unrelated controls

for r in urgent.itertuples(index=False):
    if r.reassessment_code == "A":
        link(
            r.file_id_a,
            r.file_id_b,
            "urgent_positive_cosplit"
        )

# Unresolved flagged pairs:
# group conservatively, without declaring duplicates.

for frame, reason in [
    (qc25, "unresolved_targeted_qc_cosplit"),
    (controls, "unresolved_control_cosplit")
]:
    for r in frame.itertuples(index=False):

        latest_code = urgent_lookup.get(
            key(r.file_id_a, r.file_id_b)
        )

        if latest_code == "C":
            continue

        link(
            r.file_id_a,
            r.file_id_b,
            reason
        )

# Suspected offline augmentation-parent links

for r in aug.itertuples(index=False):
    link(
        r.child_id,
        r.parent_id,
        "suspected_augmentation_parent"
    )

roots = {
    fid: find(fid)
    for fid in inv["file_id"]
}

source = inv.copy()

source["conservative_split_group"] = (
    source["file_id"].map(roots)
)

source["pixel_hash"] = (
    source["file_id"].map(
        hashes.set_index("file_id")["pixel_hash"]
    )
)

assert source["pixel_hash"].notna().all()

# 6. Identify unresolved label conflict groups

label_counts = source.groupby(
    "conservative_split_group"
)["original_label"].nunique()

cross_groups = set(
    label_counts[label_counts > 1].index
)

# Previously contradicted components remain
# quarantined pending adequate resolution.

contradicted_groups = {
    roots[fid]
    for fid in conflicted["file_id"]
}

suspected_children = set(aug["child_id"])

assert len(suspected_children) == 20

reasons = defaultdict(list)

for r in source.itertuples(index=False):

    fid = r.file_id
    group = r.conservative_split_group

    if group in cross_groups:
        reasons[fid].append(
            "potential_cross_class_conflict"
        )

    if group in contradicted_groups:
        reasons[fid].append(
            "previous_component_contradiction"
        )

    if fid in suspected_children:
        reasons[fid].append(
            "suspected_offline_augmentation"
        )

# 7. Keep one exact decoded-pixel representative
# among otherwise provisionally eligible images.

for _, group in source.groupby("pixel_hash"):

    candidates = sorted([
        fid for fid in group["file_id"]
        if not reasons[fid]
    ])

    for fid in candidates[1:]:
        reasons[fid].append(
            "exact_pixel_duplicate"
        )

source["proposed_exclusion_reason"] = [
    " | ".join(reasons[fid])
    for fid in source["file_id"]
]

source["provisional_source_eligible"] = (
    source["proposed_exclusion_reason"].eq("")
)

source["final_eligibility"] = "pending"
source["canonical_label"] = "pending"
source["plant_id"] = "unknown"
source["leaf_id"] = "unknown"
source["split"] = "unassigned"

eligible = source.loc[
    source["provisional_source_eligible"]
].copy()

excluded = source.loc[
    ~source["provisional_source_eligible"]
].copy()

assert len(eligible) + len(excluded) == 3415
assert eligible["pixel_hash"].is_unique

assert eligible.groupby(
    "conservative_split_group"
)["original_label"].nunique().max() == 1

# 8. Calculate cleaning impact

summary = source.groupby(
    "original_label"
).agg(
    original_images=("file_id", "count"),
    provisionally_eligible=(
        "provisional_source_eligible", "sum"
    )
)

summary["proposed_exclusions"] = (
    summary["original_images"]
    - summary["provisionally_eligible"]
)

summary["eligible_split_groups"] = (
    eligible.groupby("original_label")[
        "conservative_split_group"
    ].nunique().reindex(summary.index, fill_value=0)
)

summary["retained_percent"] = (
    100 * summary["provisionally_eligible"]
    / summary["original_images"]
).round(2)

print("\nPROVISIONAL SOURCE CLEANING IMPACT")
print(summary.to_string())

print("\nOriginal images:", len(source))
print("Provisionally eligible:", len(eligible))
print("Proposed exclusions:", len(excluded))

print(
    "Eligible split groups:",
    eligible["conservative_split_group"].nunique()
)

print("Potential cross-class groups:", len(cross_groups))
print("Contradicted groups quarantined:", len(contradicted_groups))

print("\nPROPOSED EXCLUSION REASONS")
print(
    excluded["proposed_exclusion_reason"]
    .value_counts().to_string()
)

# 9. Reserve audit after urgent reassessment

review_lookup = latest.set_index(
    "geometry_review_id"
)["latest_relationship"].to_dict()

reserve["latest_relationship"] = [
    review_lookup.get(
        rid, old
    )
    for rid, old in zip(
        reserve["geometry_review_id"],
        reserve["human_relationship"]
    )
]

reserve_positives = int(
    reserve["latest_relationship"]
    .eq("same_image_or_derivative").sum()
)

reserve_unreviewed = int(
    reserve["latest_relationship"]
    .eq("not_human_reviewed").sum()
)

assert reserve_positives == 1

print("\nRESERVE SAMPLE STATUS")

print(
    reserve["latest_relationship"]
    .value_counts().to_string()
)

print("Remaining reserve positive:", reserve_positives)
print("Sampled pairs without human review:", reserve_unreviewed)
print("Untested reserve candidates: 28924")

# 10. Save provisional manifests

OUT.mkdir(parents=True, exist_ok=False)

tables = {
    "urgent_human_reassessment.csv": urgent,
    "latest_supplementary_reviews.csv": latest,
    "conservative_grouping_edges.csv": pd.DataFrame(edges),
    "source_provisional_cleaning_manifest.csv": source,
    "source_provisionally_eligible.csv": eligible,
    "source_proposed_exclusions.csv": excluded,
    "source_cleaning_class_summary.csv": summary.reset_index(),
    "reserve_reassessment_outcomes.csv": reserve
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
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09-S1.10",
    "cell": "27",
    "run_id": RUN,

    "urgent_reassessments": 9,
    "urgent_positive": 5,
    "urgent_negative": 4,

    "source_original_images": len(source),
    "provisionally_eligible": len(eligible),
    "proposed_exclusions": len(excluded),

    "eligible_split_groups": int(
        eligible["conservative_split_group"].nunique()
    ),

    "potential_cross_class_groups": len(cross_groups),
    "contradicted_groups_quarantined": len(contradicted_groups),

    "reserve_sample_latest_positives": reserve_positives,
    "reserve_sample_not_human_reviewed": reserve_unreviewed,
    "untested_reserve_candidates": 28924,

    "independent_verification_completed": False,
    "source_duplicate_audit_exhaustive": False,
    "final_eligibility_approved": False,
    "class_compatibility_verified": False,
    "cross_domain_audit_completed": False,

    "original_images_deleted": 0,
    "labels_changed": 0,
    "target_images_accessed": 0,
    "final_split_assigned": False,

    "artifacts": artifacts,
    "quality_gate": "pending_remaining_stage01_checks"
}

(OUT / "conservative_resolution_report.json").write_text(
    json.dumps(report, indent=4)
)

print("\nSaved manifest verification: PASS")
print("\nOutput directory:", OUT)

# 11. Inspect attached dataset mount names only.
# No target image is opened.

print("\nAVAILABLE KAGGLE INPUT MOUNTS")

base = Path("/kaggle/input")

for p in sorted(base.iterdir()):
    if p.is_dir() and p.name != "datasets":
        print(p)

dataset_base = base / "datasets"

if dataset_base.is_dir():
    for p in sorted(dataset_base.glob("*/*")):
        if p.is_dir():
            print(p)

print("\nSTATUS: CELL 27 COMPLETE")
print("STATUS: PROVISIONAL SOURCE CLEANING SAVED")
print("QUALITY GATE: Stage 01 still pending")
