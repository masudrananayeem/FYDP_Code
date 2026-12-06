
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Scientific Cell 25
# Human Decision Recording and Scientific Quality Control
# ============================================================

import json
import hashlib
import zipfile
import pandas as pd
import numpy as np

from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

CELL17_DIR = (
    HASH_DIR / "consolidated_evidence_audit"
    / "20261129T144104_688912Z"
)

CELL23_DIR = (
    HASH_DIR / "supplementary_geometry_audit"
    / "20261129T164231_217288Z"
)

CELL24_DIR = (
    HASH_DIR / "supplementary_bulk_review"
    / "20261129T171549_521026Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"
HASH_PATH = HASH_DIR / "source_image_hashes.csv"

REVIEWER_ID = "researcher_01"

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

TIMESTAMP = datetime.now(timezone.utc).isoformat()

OUTPUT_DIR = (
    HASH_DIR / "supplementary_human_adjudication"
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

def pair_key(a, b):
    return tuple(sorted([str(a), str(b)]))

print("=" * 70)
print("BI-EDE | HUMAN DECISION RECORDING AND QC")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous scientific artifacts
# ------------------------------------------------------------

report17 = read_json(
    CELL17_DIR / "consolidated_evidence_report.json"
)

report23 = read_json(
    CELL23_DIR / "geometry_verification_report.json"
)

report24 = read_json(
    CELL24_DIR / "bulk_review_preparation_report.json"
)

assert report17["cell"] == "17"
assert report23["cell"] == "23"
assert report24["cell"] == "24"

expected_hashes = {

    INVENTORY_PATH:
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce",

    HASH_PATH:
        "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da"
}

for folder, report in [

    (CELL17_DIR, report17),
    (CELL23_DIR, report23),
    (CELL24_DIR, report24)

]:

    for name, metadata in report["artifacts"].items():

        digest = (
            metadata["sha256"]
            if isinstance(metadata, dict)
            else metadata
        )

        expected_hashes[folder / name] = digest

for path, digest in expected_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == digest, (
        f"Checksum mismatch: {path}"
    )

WORKSHEET_PATH = (
    CELL24_DIR / "supplementary_review_worksheet.csv"
)

assert sha256_file(WORKSHEET_PATH) == (
    "bd393997fb0d9c84f2e20b09bfc86dcfd419a59b5fae37e238f68e227d67ecd4"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Load source and review records
# ------------------------------------------------------------

inventory = pd.read_csv(INVENTORY_PATH)
hashes = pd.read_csv(HASH_PATH)

previous = pd.read_csv(
    CELL17_DIR / "consolidated_human_review.csv"
)

membership = pd.read_csv(
    CELL17_DIR / "provisional_group_membership.csv"
)

queue = pd.read_csv(WORKSHEET_PATH)

original_queue = pd.read_csv(
    CELL23_DIR / "targeted_human_review_queue.csv"
)

mapping = pd.read_csv(
    CELL24_DIR / "review_sheet_pair_mapping.csv"
)

flagged_controls = pd.read_csv(
    CELL24_DIR / "flagged_unrelated_controls.csv"
)

reserve_sample = pd.read_csv(
    CELL23_DIR / "reserve_sample_manifest.csv"
)

scope = pd.read_csv(
    CELL23_DIR / "complete_candidate_geometry_scope.csv"
)

assert len(inventory) == 3415
assert len(hashes) == 3415
assert len(membership) == 3415
assert len(previous) == 450

assert len(queue) == 670
assert len(original_queue) == 670
assert len(mapping) == 670

assert len(flagged_controls) == 12
assert len(reserve_sample) == 200

assert len(scope) == 32185

assert queue["geometry_review_id"].is_unique
assert previous["review_id"].is_unique

assert queue["human_relationship"].eq("pending").all()

assert queue["geometry_evaluated"].all()
assert queue["review_recommended"].all()

identity_columns = [

    "geometry_review_id",
    "candidate_id",
    "file_id_a",
    "file_id_b"
]

for frame in [original_queue, mapping]:

    assert len(
        queue[identity_columns].merge(
            frame[identity_columns],
            on=identity_columns,
            validate="one_to_one"
        )
    ) == 670

assert queue["geometry_review_id"].tolist() == [

    f"GEO_{i:05d}"
    for i in range(1, 671)
]

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

for role in ["a", "b"]:

    assert queue[f"file_id_{role}"].map(
        lookup["relative_path"]
    ).eq(queue[f"relative_path_{role}"]).all()

    assert queue[f"file_id_{role}"].map(
        lookup["original_label"]
    ).eq(queue[f"label_{role}"]).all()

print("Review queue identity verification: PASS")

# ------------------------------------------------------------
# 4. Record confirmed researcher submissions
# ------------------------------------------------------------

# Actual submitted review batches.
# No inferred or invented image relationships.

submission_batches = [

    (1, 25, "A"),
    (26, 75, "A"),
    (76, 125, "A"),
    (126, 225, "A"),
    (226, 375, "A"),

    (376, 450, "C"),
    (451, 550, "C"),
    (551, 670, "C")
]

# Explicitly corrected exceptions.

exceptions = {

    "GEO_00036": "C",
    "GEO_00227": "C",
    "GEO_00249": "C"
}

decision_codes = {}
batch_lookup = {}

for batch_number, (start, end, code) in enumerate(

    submission_batches,
    start=1

):

    for number in range(start, end + 1):

        rid = f"GEO_{number:05d}"

        assert rid not in decision_codes

        decision_codes[rid] = code

        batch_lookup[rid] = batch_number

decision_codes.update(exceptions)

assert len(decision_codes) == 670

assert set(decision_codes) == set(
    queue["geometry_review_id"]
)

relationship_lookup = {

    "A": "same_image_or_derivative",
    "B": "same_leaf_different_photo",
    "C": "unrelated",
    "D": "uncertain"
}

decisions = queue.copy()

decisions["decision_code"] = (

    decisions["geometry_review_id"]
    .map(decision_codes)
)

decisions["human_relationship"] = (

    decisions["decision_code"]
    .map(relationship_lookup)
)

decisions["human_review_notes"] = np.where(

    decisions["decision_code"].eq("A"),

    "Same image or derivative",

    "Different leaf"
)

decisions["submission_batch"] = (

    decisions["geometry_review_id"]
    .map(batch_lookup)
)

decisions["explicitly_corrected_exception"] = (

    decisions["geometry_review_id"]
    .isin(exceptions)
)

decisions["human_reviewer_id"] = REVIEWER_ID

decisions["recorded_timestamp_utc"] = TIMESTAMP

decisions["review_source"] = (
    "researcher_bulk_comparison_sheet_submission"
)

decisions["original_resolution_verification"] = (
    "not_independently_verified"
)

decisions["independent_review_status"] = (
    "not_independently_verified"
)

decisions["review_submission_status"] = "recorded"

decisions["proposed_grouping"] = np.where(

    decisions["decision_code"].eq("A"),

    "candidate_duplicate_link_pending_qc",

    "no_link_proposed_pending_qc"
)

decisions["final_duplicate_decision"] = "pending"
decisions["final_exclusion_decision"] = "pending"
decisions["disease_label_verification"] = "pending"

distribution = (

    decisions["human_relationship"]
    .value_counts()
    .to_dict()
)

assert distribution == {

    "same_image_or_derivative": 372,
    "unrelated": 298
}

assert decisions["decision_code"].notna().all()

print("\nHUMAN DECISION RECORDING: PASS")

print(
    decisions["human_relationship"]
    .value_counts()
    .to_string()
)

print("Supplementary decisions recorded:", len(decisions))
print("Total pair-level submissions:", len(previous) + len(decisions))

# ------------------------------------------------------------
# 5. Human versus geometric evidence
# ------------------------------------------------------------

decisions["geometry_trigger"] = (

    decisions["screening_category"].isin([

        "geometric_review_trigger",
        "weak_review_trigger"
    ])
)

# Stricter evidence is used only as a QC flag.
# These are NOT validated duplicate thresholds.

decisions["strong_geometry_qc"] = (

    decisions["ransac_inliers"].ge(12)

    & decisions["inlier_ratio"].ge(0.50)

    & decisions["coverage_a"].ge(0.02)

    & decisions["coverage_b"].ge(0.02)

    & decisions["affine_condition_number"].le(10)

    & decisions["affine_determinant"].abs().gt(1e-8)
)

decisions["positive_without_geometry_trigger"] = (

    decisions["decision_code"].eq("A")

    & ~decisions["geometry_trigger"]
)

decisions["negative_with_strong_geometry"] = (

    decisions["decision_code"].eq("C")

    & decisions["strong_geometry_qc"]
)

decisions["positive_with_limited_geometry"] = (

    decisions["decision_code"].eq("A")

    & ~decisions["strong_geometry_qc"]
)

geometry_crosstab = pd.crosstab(

    decisions["human_relationship"],

    decisions["screening_category"],

    margins=True
)

print("\nHUMAN DECISION VS GEOMETRIC EVIDENCE")

print(geometry_crosstab.to_string())

# ------------------------------------------------------------
# 6. Map decoded-pixel equivalent images
# ------------------------------------------------------------

pixel_rep = (

    hashes.sort_values("file_id")

    .drop_duplicates("pixel_hash")

    .set_index("pixel_hash")["file_id"]

    .to_dict()
)

rep_lookup = {

    row.file_id: pixel_rep[row.pixel_hash]

    for row in hashes.itertuples(index=False)
}

assert len(rep_lookup) == 3415

prior_pairs = defaultdict(list)

for row in previous.itertuples(index=False):

    key = pair_key(

        rep_lookup[row.file_id_a],

        rep_lookup[row.file_id_b]
    )

    prior_pairs[key].append({

        "review_id": row.review_id,

        "relationship": row.human_relationship
    })

prior_ids = []
prior_relationships = []
prior_conflicts = []

for row in decisions.itertuples(index=False):

    key = pair_key(

        rep_lookup[row.file_id_a],

        rep_lookup[row.file_id_b]
    )

    records = prior_pairs.get(key, [])

    relationships = sorted({

        r["relationship"] for r in records
    })

    conflict = (

        (
            row.decision_code == "A"

            and "unrelated" in relationships
        )

        or

        (
            row.decision_code == "C"

            and "same_image_or_derivative"
            in relationships
        )
    )

    prior_ids.append(

        " | ".join(
            r["review_id"] for r in records
        )
    )

    prior_relationships.append(

        " | ".join(relationships)
    )

    prior_conflicts.append(conflict)

decisions["matched_prior_review_ids"] = prior_ids

decisions["matched_prior_relationships"] = (
    prior_relationships
)

decisions["direct_prior_review_conflict"] = (
    prior_conflicts
)

# ------------------------------------------------------------
# 7. Hypothetical graph consistency audit
# ------------------------------------------------------------

# IMPORTANT:
# This graph is created only to find contradictions.
# No actual duplicate group is updated.

file_ids = sorted(
    inventory["file_id"].tolist()
)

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

    ra = find(a)
    rb = find(b)

    if ra != rb:

        parent[max(ra, rb)] = min(ra, rb)

# Include existing provisional components.

for _, group in membership.groupby(

    "provisional_duplicate_group"

):

    members = sorted(
        group["file_id"].tolist()
    )

    for member in members[1:]:

        union(members[0], member)

# Temporarily include every submitted A link.

for row in decisions.loc[

    decisions["decision_code"].eq("A")

].itertuples(index=False):

    union(
        row.file_id_a,
        row.file_id_b
    )

roots = {

    file_id: find(file_id)

    for file_id in file_ids
}

component_sizes = (

    pd.Series(list(roots.values()))

    .value_counts()

    .to_dict()
)

decisions["hypothetical_component_a"] = (

    decisions["file_id_a"].map(roots)
)

decisions["hypothetical_component_b"] = (

    decisions["file_id_b"].map(roots)
)

decisions["hypothetical_component_size_a"] = (

    decisions["hypothetical_component_a"]
    .map(component_sizes)
)

decisions["hypothetical_same_component"] = (

    decisions["hypothetical_component_a"]

    == decisions["hypothetical_component_b"]
)

decisions["negative_inside_hypothetical_group"] = (

    decisions["decision_code"].eq("C")

    & decisions["hypothetical_same_component"]
)

previous_audit = previous.copy()

previous_audit["hypothetical_component_a"] = (

    previous_audit["file_id_a"].map(roots)
)

previous_audit["hypothetical_component_b"] = (

    previous_audit["file_id_b"].map(roots)
)

previous_conflicts = previous_audit.loc[

    previous_audit["human_relationship"].eq("unrelated")

    & previous_audit["hypothetical_component_a"].eq(

        previous_audit["hypothetical_component_b"]
    )

].copy()

new_conflicts = decisions.loc[

    decisions["negative_inside_hypothetical_group"]

].copy()

contradicted_components = (

    set(
        previous_conflicts[
            "hypothetical_component_a"
        ]
    )

    | set(
        new_conflicts[
            "hypothetical_component_a"
        ]
    )
)

decisions["positive_in_contradicted_component"] = (

    decisions["decision_code"].eq("A")

    & decisions["hypothetical_component_a"].isin(
        contradicted_components
    )
)

# Larger components require extra scrutiny,
# but are not automatically invalid.

decisions["positive_in_large_component"] = (

    decisions["decision_code"].eq("A")

    & decisions["hypothetical_component_size_a"].gt(5)
)

print("\nHYPOTHETICAL GRAPH QC")

print(
    "Hypothetical components:",
    len(component_sizes)
)

print(
    "Largest hypothetical component:",
    max(component_sizes.values())
)

print(
    "Contradicted components:",
    len(contradicted_components)
)

print(
    "Previous unrelated pairs inside hypothetical groups:",
    len(previous_conflicts)
)

print(
    "New unrelated pairs inside hypothetical groups:",
    len(new_conflicts)
)

print("Actual duplicate grouping changed: False")

# ------------------------------------------------------------
# 8. Generate targeted QC reasons
# ------------------------------------------------------------

flag_columns = {

    "positive_without_geometry_trigger":
        "positive_without_geometry_trigger",

    "positive_with_limited_geometry":
        "positive_without_strict_geometry_support",

    "negative_with_strong_geometry":
        "negative_despite_strong_geometry",

    "direct_prior_review_conflict":
        "direct_conflict_with_previous_review",

    "negative_inside_hypothetical_group":
        "negative_inside_hypothetical_group",

    "positive_in_contradicted_component":
        "positive_link_in_contradicted_component",

    "positive_in_large_component":
        "large_hypothetical_component"
}

def collect_flags(row):

    return " | ".join(

        reason

        for column, reason in flag_columns.items()

        if bool(row[column])
    )

decisions["qc_reasons"] = decisions.apply(

    collect_flags,

    axis=1
)

decisions["qc_required"] = (

    decisions["qc_reasons"].ne("")
)

# All proposed links still await final adjudication.

decisions["qc_status"] = np.where(

    decisions["qc_required"],

    "targeted_reassessment_required",

    "not_flagged_pending_final_adjudication"
)

qc_queue = decisions.loc[

    decisions["qc_required"]

].copy()

qc_queue["contradiction_priority"] = (

    qc_queue["direct_prior_review_conflict"]

    | qc_queue["negative_inside_hypothetical_group"]

    | qc_queue["positive_in_contradicted_component"]
)

qc_queue = qc_queue.sort_values(

    [

        "contradiction_priority",

        "negative_with_strong_geometry",

        "positive_without_geometry_trigger",

        "geometry_review_id"

    ],

    ascending=[False, False, False, True]

).reset_index(drop=True)

positive_cross_class = decisions.loc[

    decisions["decision_code"].eq("A")

    & decisions["cross_class_candidate"]

].copy()

positive_cross_class[
    "disease_label_adjudication"
] = "expert_review_pending"

# ------------------------------------------------------------
# 9. Previously unrelated control QC
# ------------------------------------------------------------

control_qc = flagged_controls.copy()

control_qc["previous_human_relationship"] = "unrelated"

control_qc["relative_path_a"] = (

    control_qc["file_id_a"]
    .map(lookup["relative_path"])
)

control_qc["relative_path_b"] = (

    control_qc["file_id_b"]
    .map(lookup["relative_path"])
)

control_qc["hypothetical_same_component"] = (

    control_qc["file_id_a"].map(roots)

    == control_qc["file_id_b"].map(roots)
)

control_qc["qc_status"] = (

    "visual_reassessment_pending"
)

control_qc["new_human_decision"] = "pending"

control_qc["final_duplicate_decision"] = "pending"

assert len(control_qc) == 12

# ------------------------------------------------------------
# 10. Reserve sampling outcome audit
# ------------------------------------------------------------

reserve_audit = reserve_sample[

    [

        "candidate_id",

        "rank_band",

        "cross_class_candidate"
    ]

].merge(

    decisions[

        [

            "candidate_id",

            "geometry_review_id",

            "human_relationship"
        ]
    ],

    on="candidate_id",

    how="left",

    validate="one_to_one"
)

assert len(reserve_audit) == 200

reserve_audit["human_relationship"] = (

    reserve_audit["human_relationship"]

    .fillna("not_human_reviewed")
)

reserve_summary = pd.crosstab(

    [

        reserve_audit["rank_band"],

        reserve_audit["cross_class_candidate"]
    ],

    reserve_audit["human_relationship"]
)

print("\nRESERVE SAMPLE HUMAN REVIEW OUTCOMES")

print(reserve_summary.to_string())

reserve_positive_count = int(

    reserve_audit["human_relationship"].eq(

        "same_image_or_derivative"

    ).sum()
)

# ------------------------------------------------------------
# 11. QC summary
# ------------------------------------------------------------

qc_summary = {

    column: int(decisions[column].sum())

    for column in flag_columns
}

print("\n" + "=" * 70)
print("SCIENTIFIC QUALITY CONTROL SUMMARY")
print("=" * 70)

for name, count in qc_summary.items():

    print(f"{name}: {count}")

print("\nUnique targeted QC pairs:", len(qc_queue))

print(
    "New proposed cross-class duplicate links:",
    len(positive_cross_class)
)

print(
    "Previously unrelated controls requiring reassessment:",
    len(control_qc)
)

print(
    "Human-reported positive links in reserve sample:",
    reserve_positive_count
)

print(
    "Final duplicate links approved: 0"
)

print(
    "Actual duplicate groups changed: 0"
)

# ------------------------------------------------------------
# 12. Save all scientific artifacts
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(

    parents=True,

    exist_ok=False
)

tables = {

    "supplementary_human_decisions.csv":
        decisions,

    "human_geometry_crosstab.csv":
        geometry_crosstab.reset_index(),

    "targeted_qc_queue.csv":
        qc_queue,

    "previous_review_graph_conflicts.csv":
        previous_conflicts,

    "supplementary_review_graph_conflicts.csv":
        new_conflicts,

    "proposed_cross_class_duplicate_links.csv":
        positive_cross_class,

    "flagged_control_qc_queue.csv":
        control_qc,

    "reserve_sample_human_outcomes.csv":
        reserve_audit,

    "reserve_sample_human_summary.csv":
        reserve_summary.reset_index()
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

# Verify all previous artifacts remain unchanged.

for path, digest in expected_hashes.items():

    assert sha256_file(path) == digest

saved_decisions = pd.read_csv(

    OUTPUT_DIR / "supplementary_human_decisions.csv"
)

assert len(saved_decisions) == 670

assert saved_decisions["geometry_review_id"].is_unique

assert saved_decisions["human_relationship"].value_counts().to_dict() == distribution

assert saved_decisions["final_duplicate_decision"].eq(

    "pending"

).all()

assert saved_decisions["final_exclusion_decision"].eq(

    "pending"

).all()

print("\nSaved decision verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 13. Scientific execution report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "25",
    "run_id": RUN_ID,

    "timestamp_utc": TIMESTAMP,

    "human_reviewer_id": REVIEWER_ID,

    "initial_human_reviews": 450,

    "supplementary_human_reviews": 670,

    "total_pair_level_submissions": 1120,

    "supplementary_decision_distribution":
        distribution,

    "supplementary_submission_coverage": 1.0,

    "supplementary_submission_pending": 0,

    "independently_verified_decisions": False,

    "original_resolution_verification":
        "not_independently_verified",

    "corrected_exceptions":
        exceptions,

    "qc_flag_counts":
        qc_summary,

    "targeted_qc_pairs":
        len(qc_queue),

    "proposed_cross_class_duplicate_links":
        len(positive_cross_class),

    "hypothetical_group_count":
        len(component_sizes),

    "largest_hypothetical_group":
        int(max(component_sizes.values())),

    "hypothetical_contradicted_components":
        len(contradicted_components),

    "previous_unrelated_graph_conflicts":
        len(previous_conflicts),

    "supplementary_unrelated_graph_conflicts":
        len(new_conflicts),

    "previous_unrelated_controls_pending_qc":
        len(control_qc),

    "reserve_sample_pairs": 200,

    "reserve_sample_human_reported_positives":
        reserve_positive_count,

    "untested_reserve_pairs": 28924,

    "tested_without_review_recommendation": 2591,

    "actual_duplicate_grouping_changed": False,

    "actual_new_duplicate_links_approved": 0,

    "final_exclusions": 0,

    "target_images_accessed": 0,

    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "previous_artifacts_unchanged": True,

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_targeted_qc_and_final_adjudication"
}

REPORT_PATH = (

    OUTPUT_DIR / "supplementary_adjudication_report.json"
)

save_json(REPORT_PATH, report)

assert read_json(REPORT_PATH) == report

print("\n" + "=" * 70)
print("FINAL SCIENTIFIC ADJUDICATION REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUTPUT_DIR)

# ============================================================
# 14. Verified checkpoint backup
# ============================================================

BACKUP_PATH = WORK_DIR / (

    f"BI-EDE_Stage01_Cell25_{RUN_ID}.zip"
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

        "relative_path":
            str(p.relative_to(WORK_DIR)),

        "size_bytes":
            p.stat().st_size,

        "sha256":
            sha256_file(p)
    }

    for p in files
]

backup_manifest = {

    "project": "BI-EDE",

    "architecture_version": "2.1",

    "stage": "01",

    "latest_scientific_cell": "25",

    "run_id": RUN_ID,

    "total_research_files": len(files),

    "initial_human_decisions": 450,

    "supplementary_human_decisions": 670,

    "total_pair_level_submissions": 1120,

    "source_images_included": False,

    "comparison_sheets_included": False,

    "quality_gate": report["quality_gate"],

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

    assert len(archive.namelist()) == len(files) + 1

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
print("CELL 25 CHECKPOINT BACKUP")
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

print("\nSTATUS: HUMAN DECISION RECORDING COMPLETE")

print("STATUS: CELL 25 CHECKPOINT BACKUP PASS")

print("QUALITY GATE: Targeted QC and final adjudication pending.")
