
# ============================================================
# BI-EDE RESEARCH PROJECT
# Stage 01: Research Protocol & Dataset Engineering
# Cell 04: Label Conflict & Augmentation Investigation
# Tasks: S1.05, S1.09, S1.10
# ============================================================

import pandas as pd
import hashlib
import json
import re

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

MANIFEST_DIR = PROJECT_DIR / "manifests"
REVIEW_DIR = MANIFEST_DIR / "expert_review"

REVIEW_DIR.mkdir(parents=True, exist_ok=True)

inventory_path = (
    MANIFEST_DIR / "archive_inventory.csv"
)

summary_path = (
    MANIFEST_DIR / "inventory_summary.json"
)

assert inventory_path.exists(), "Run Cell 2 first."
assert summary_path.exists(), "Inventory summary missing."

with open(summary_path) as f:
    inventory_summary = json.load(f)

# Verify original inventory hash

inventory_hash = hashlib.sha256(
    inventory_path.read_bytes()
).hexdigest()

assert (
    inventory_hash ==
    inventory_summary["inventory_sha256"]
), "Inventory integrity check failed."

SOURCE_DIR = Path(
    inventory_summary["source_path"]
)

assert SOURCE_DIR.is_dir(), "Source dataset missing."

df = pd.read_csv(inventory_path)

df = df[df["status"] == "valid"].copy()

assert len(df) == inventory_summary["valid_images"]
assert df["file_id"].is_unique
assert df["sha256"].notna().all()

print("=" * 70)
print("BI-EDE | DATASET CONFLICT INVESTIGATION")
print("=" * 70)

print("Inventory integrity: PASS")
print("Total valid images:", len(df))

# ------------------------------------------------------------
# 2. Initialize audit columns
# ------------------------------------------------------------

df["filename"] = df["relative_path"].map(
    lambda x: Path(x).name
)

df["filename_stem"] = df["relative_path"].map(
    lambda x: Path(x).stem
)

df["exact_duplicate_group"] = ""
df["exact_duplicate_type"] = "none"

df["suspected_augmented"] = False
df["augmentation_flag_reason"] = ""

df["candidate_parent_stem"] = ""
df["candidate_parent_ids"] = ""
df["candidate_parent_paths"] = ""
df["parent_candidate_count"] = 0

df["review_status"] = "pending_full_audit"

# ------------------------------------------------------------
# 3. Detailed exact duplicate groups
# ------------------------------------------------------------

duplicate_rows = df[
    df.duplicated("sha256", keep=False)
].copy()

duplicate_group_records = []
conflict_review_records = []

for index, (sha, group) in enumerate(
    duplicate_rows.groupby("sha256", sort=True),
    start=1
):

    group_id = f"EXACT_{index:04d}"

    labels = sorted(
        group["original_label"].unique()
    )

    cross_class = len(labels) > 1

    duplicate_type = (
        "cross_class"
        if cross_class
        else "same_class"
    )

    df.loc[
        group.index,
        "exact_duplicate_group"
    ] = group_id

    df.loc[
        group.index,
        "exact_duplicate_type"
    ] = duplicate_type

    duplicate_group_records.append({
        "group_id": group_id,
        "sha256": sha,
        "duplicate_type": duplicate_type,
        "image_count": len(group),
        "class_count": len(labels),
        "original_labels": " | ".join(labels),
        "file_ids": " | ".join(group["file_id"]),
        "relative_paths": " | ".join(
            group["relative_path"]
        )
    })

    if cross_class:

        conflict_review_records.append({
            "group_id": group_id,
            "sha256": sha,
            "original_labels": " | ".join(labels),
            "file_ids": " | ".join(
                group["file_id"]
            ),
            "relative_paths": " | ".join(
                group["relative_path"]
            ),
            "expert_verified_label": "",
            "suspected_disease_subtype": "",
            "diagnostic_basis": "",
            "diagnostic_confidence": "",
            "expert_name_or_id": "",
            "review_date": "",
            "expert_notes": "",
            "decision": "pending"
        })

group_df = pd.DataFrame(
    duplicate_group_records,
    columns=[
        "group_id", "sha256", "duplicate_type",
        "image_count", "class_count",
        "original_labels", "file_ids",
        "relative_paths"
    ]
)

conflict_df = pd.DataFrame(
    conflict_review_records,
    columns=[
        "group_id", "sha256", "original_labels",
        "file_ids", "relative_paths",
        "expert_verified_label",
        "suspected_disease_subtype",
        "diagnostic_basis",
        "diagnostic_confidence",
        "expert_name_or_id",
        "review_date", "expert_notes", "decision"
    ]
)

same_class_df = group_df[
    group_df["duplicate_type"] == "same_class"
].copy()

cross_class_df = group_df[
    group_df["duplicate_type"] == "cross_class"
].copy()

print("\nEXACT DUPLICATE GROUP SUMMARY")
print("Total groups:", len(group_df))
print("Same-class groups:", len(same_class_df))
print("Cross-class groups:", len(cross_class_df))

# ------------------------------------------------------------
# 4. Cross-class conflict combinations
# ------------------------------------------------------------

print("\nCROSS-CLASS CONFLICT COMBINATIONS")

if not cross_class_df.empty:

    conflict_combinations = (
        cross_class_df["original_labels"]
        .value_counts()
    )

    print(conflict_combinations.to_string())

else:
    print("No cross-class conflicts found.")

# ------------------------------------------------------------
# 5. Per-class duplicate impact
# ------------------------------------------------------------

print("\nPER-CLASS DUPLICATE IMPACT")

duplicate_impact = pd.crosstab(
    df["original_label"],
    df["exact_duplicate_type"]
).reindex(
    columns=["none", "same_class", "cross_class"],
    fill_value=0
)

print(duplicate_impact.to_string())

# ------------------------------------------------------------
# 6. Improved augmentation filename screening
# ------------------------------------------------------------

# Example:
# Mosaic Virus Disease Image 109_0_1677.jpeg
#
# Suspected parent stem:
# Mosaic Virus Disease Image 109
#
# This pattern is a screening rule, not proof.

suffix_pattern = re.compile(
    r"^(.+?)_(\d+)_(\d+)$"
)

keyword_pattern = re.compile(
    r"(?:^|[^a-z])"
    r"(?:aug(?:mented|mentation)?|"
    r"flip(?:ped)?|rotat(?:e|ed|ion)?|"
    r"zoom(?:ed)?|shear(?:ed)?|"
    r"brightness|contrast|noise|"
    r"crop(?:ped)?|resiz(?:e|ed)|"
    r"synthetic|transform(?:ed)?)"
    r"(?:[^a-z]|$)",
    re.IGNORECASE
)

# Create lookup for all image stems within each class

parent_lookup = {}

for row in df.itertuples():

    key = (
        row.original_label,
        row.filename_stem.casefold()
    )

    parent_lookup.setdefault(key, []).append({
        "file_id": row.file_id,
        "relative_path": row.relative_path
    })

# ------------------------------------------------------------
# 7. Identify suspected images and parent candidates
# ------------------------------------------------------------

for idx, row in df.iterrows():

    stem = row["filename_stem"]

    suffix_match = suffix_pattern.fullmatch(stem)
    keyword_match = keyword_pattern.search(stem)

    reasons = []

    if keyword_match:
        reasons.append("augmentation_keyword")

    if suffix_match:
        reasons.append("numeric_augmentation_suffix")

    if not reasons:
        continue

    df.at[idx, "suspected_augmented"] = True

    df.at[idx, "augmentation_flag_reason"] = (
        " | ".join(reasons)
    )

    if suffix_match:

        parent_stem = suffix_match.group(1)

        key = (
            row["original_label"],
            parent_stem.casefold()
        )

        candidates = parent_lookup.get(key, [])

        df.at[idx, "candidate_parent_stem"] = (
            parent_stem
        )

        df.at[idx, "parent_candidate_count"] = (
            len(candidates)
        )

        df.at[idx, "candidate_parent_ids"] = (
            " | ".join(
                c["file_id"] for c in candidates
            )
        )

        df.at[idx, "candidate_parent_paths"] = (
            " | ".join(
                c["relative_path"]
                for c in candidates
            )
        )

# ------------------------------------------------------------
# 8. Augmentation review report
# ------------------------------------------------------------

aug_review = df[
    df["suspected_augmented"]
].copy()

aug_review["verified_derivative"] = "pending"
aug_review["verified_parent_id"] = ""
aug_review["review_notes"] = ""
aug_review["decision"] = "pending"

print("\nSUSPECTED OFFLINE AUGMENTATION")

print("Total suspected images:", len(aug_review))

print(
    "Exactly one filename-matched parent:",
    int(
        (
            aug_review["parent_candidate_count"] == 1
        ).sum()
    )
)

print(
    "No filename-matched parent:",
    int(
        (
            aug_review["parent_candidate_count"] == 0
        ).sum()
    )
)

print(
    "Multiple filename-matched parents:",
    int(
        (
            aug_review["parent_candidate_count"] > 1
        ).sum()
    )
)

if not aug_review.empty:

    print("\nSUSPECTED AUGMENTATION BY CLASS")

    print(
        aug_review["original_label"]
        .value_counts()
        .to_string()
    )

    print("\nPARENT IMAGE CANDIDATES")

    print(
        aug_review[[
            "filename",
            "width",
            "height",
            "candidate_parent_paths",
            "parent_candidate_count"
        ]].head(30).to_string(index=False)
    )

# ------------------------------------------------------------
# 9. Assign provisional review status
# ------------------------------------------------------------

# No images are deleted or declared finally eligible.

same_class_mask = (
    df["exact_duplicate_type"] == "same_class"
)

cross_class_mask = (
    df["exact_duplicate_type"] == "cross_class"
)

aug_mask = df["suspected_augmented"]

df.loc[
    same_class_mask,
    "review_status"
] = "hold_same_class_duplicate"

df.loc[
    aug_mask,
    "review_status"
] = "hold_suspected_augmentation"

# Cross-class conflicts receive highest review priority.

df.loc[
    cross_class_mask,
    "review_status"
] = "hold_cross_class_conflict"

print("\nPROVISIONAL REVIEW STATUS BY CLASS")

review_table = pd.crosstab(
    df["original_label"],
    df["review_status"],
    margins=True,
    margins_name="TOTAL"
)

print(review_table.to_string())

# ------------------------------------------------------------
# 10. Save research audit artifacts
# ------------------------------------------------------------

group_df.to_csv(
    REVIEW_DIR / "exact_duplicate_groups.csv",
    index=False
)

conflict_df.to_csv(
    REVIEW_DIR / "cross_class_expert_review.csv",
    index=False
)

aug_review.to_csv(
    REVIEW_DIR / "augmentation_parent_review.csv",
    index=False
)

duplicate_impact.to_csv(
    REVIEW_DIR / "duplicate_impact_by_class.csv"
)

review_table.to_csv(
    REVIEW_DIR / "provisional_review_summary.csv"
)

df.to_csv(
    MANIFEST_DIR / "source_preliminary_review.csv",
    index=False
)

# ------------------------------------------------------------
# 11. Final investigation report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "cell": "04",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "total_images": int(len(df)),
    "exact_duplicate_groups": int(len(group_df)),
    "same_class_duplicate_groups": int(
        len(same_class_df)
    ),
    "cross_class_duplicate_groups": int(
        len(cross_class_df)
    ),
    "cross_class_conflict_images": int(
        cross_class_mask.sum()
    ),
    "same_class_duplicate_images": int(
        same_class_mask.sum()
    ),
    "suspected_augmented_images": int(
        aug_mask.sum()
    ),
    "augmentation_candidates_with_one_parent": int(
        (
            aug_review["parent_candidate_count"] == 1
        ).sum()
    ),
    "augmentation_candidates_without_parent": int(
        (
            aug_review["parent_candidate_count"] == 0
        ).sum()
    ),
    "augmentation_and_exact_duplicate_overlap": int(
        (
            aug_mask &
            df["exact_duplicate_type"].ne("none")
        ).sum()
    ),
    "final_labels_changed": 0,
    "original_images_deleted": 0,
    "original_images_modified": 0,
    "near_duplicate_audit": "pending",
    "expert_review": "pending",
    "final_eligible_dataset": "not_defined",
    "quality_gate": "repair_required"
}

report_path = (
    REVIEW_DIR / "conflict_investigation_report.json"
)

with open(report_path, "w") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 70)
print("FINAL CONFLICT INVESTIGATION REPORT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nSAVED REVIEW ARTIFACTS")

for path in sorted(REVIEW_DIR.iterdir()):
    print(" -", path.name)

print("\nSTATUS: INVESTIGATION EXECUTED")
print("QUALITY GATE: Expert and duplicate review pending.")
