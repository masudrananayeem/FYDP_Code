
# ============================================================
# BI-EDE RESEARCH PROJECT
# Stage 01: Research Protocol & Dataset Engineering
# Task S1.05 | Cell 03: Metadata and Raw Image Audit
# ============================================================

import pandas as pd
import numpy as np
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

MANIFEST_DIR = PROJECT_DIR / "manifests"
CONFIG_DIR = PROJECT_DIR / "configs"

inventory_path = (
    MANIFEST_DIR / "archive_inventory.csv"
)

summary_path = (
    MANIFEST_DIR / "inventory_summary.json"
)

assert inventory_path.exists(), "Run Cell 2 first."
assert summary_path.exists(), "Inventory summary missing."

with open(summary_path) as f:
    previous_summary = json.load(f)

# Verify previous inventory integrity
actual_hash = hashlib.sha256(
    inventory_path.read_bytes()
).hexdigest()

assert (
    actual_hash == previous_summary["inventory_sha256"]
), "Inventory hash mismatch. Stop and investigate."

df = pd.read_csv(inventory_path)

df = df[df["status"] == "valid"].copy()

assert len(df) == previous_summary["valid_images"]
assert df["sha256"].notna().all()
assert df["file_id"].is_unique
assert df["relative_path"].is_unique

print("=" * 65)
print("BI-EDE | METADATA AND RAW IMAGE AUDIT")
print("=" * 65)

print("Previous inventory integrity: PASS")
print("Valid images loaded:", len(df))

# ------------------------------------------------------------
# 2. Derived image metadata
# ------------------------------------------------------------

df["filename"] = df["relative_path"].apply(
    lambda x: Path(x).name
)

df["short_side"] = df[
    ["width", "height"]
].min(axis=1)

df["long_side"] = df[
    ["width", "height"]
].max(axis=1)

df["megapixels"] = (
    df["width"] * df["height"] / 1_000_000
)

df["aspect_ratio"] = (
    df["long_side"] / df["short_side"]
)

df["file_size_kib"] = (
    df["file_size_bytes"] / 1024
)

df["resolution"] = (
    df["width"].astype(int).astype(str)
    + "x"
    + df["height"].astype(int).astype(str)
)

# ------------------------------------------------------------
# 3. Class-wise metadata statistics
# ------------------------------------------------------------

stats = df.groupby("original_label").agg(
    image_count=("file_id", "count"),
    min_width=("width", "min"),
    max_width=("width", "max"),
    min_height=("height", "min"),
    max_height=("height", "max"),
    median_megapixels=("megapixels", "median"),
    median_file_kib=("file_size_kib", "median"),
    median_aspect_ratio=("aspect_ratio", "median")
).round(3)

print("\nCLASS-WISE METADATA STATISTICS")
print(stats.to_string())

stats.to_csv(
    MANIFEST_DIR / "source_metadata_statistics.csv"
)

# ------------------------------------------------------------
# 4. Resolution distribution
# ------------------------------------------------------------

df["resolution_group"] = pd.cut(
    df["short_side"],
    bins=[0, 512, 1024, 2048, 3072, 4096, np.inf],
    labels=[
        "<=512 px",
        "513-1024 px",
        "1025-2048 px",
        "2049-3072 px",
        "3073-4096 px",
        ">4096 px"
    ]
)

resolution_table = pd.crosstab(
    df["original_label"],
    df["resolution_group"],
    dropna=False
)

print("\nRESOLUTION DISTRIBUTION")
print("(Based on image short side)")
print(resolution_table.to_string())

resolution_table.to_csv(
    MANIFEST_DIR / "resolution_distribution.csv"
)

print("\nTOP 15 MOST COMMON RESOLUTIONS")
print(df["resolution"].value_counts().head(15).to_string())

# ------------------------------------------------------------
# 5. Low-resolution review candidates
# ------------------------------------------------------------

# Review threshold only.
# Do not automatically remove these images.

low_res = df[df["short_side"] <= 512].copy()

print("\nLOW-RESOLUTION REVIEW CANDIDATES:", len(low_res))

if not low_res.empty:
    print(
        low_res[
            ["relative_path", "width", "height"]
        ].head(30).to_string(index=False)
    )

low_res.to_csv(
    MANIFEST_DIR / "low_resolution_review.csv",
    index=False
)

# ------------------------------------------------------------
# 6. Filename-based augmentation indicators
# ------------------------------------------------------------

# Filename indicators are screening hints,
# not proof of augmentation.

augmentation_pattern = (
    r"(?i)(?:^|[^a-z])"
    r"(?:aug(?:mented|mentation)?|flip(?:ped)?|"
    r"rotat(?:e|ed|ion)?|zoom(?:ed)?|"
    r"shear(?:ed)?|brightness|contrast|"
    r"noise|crop(?:ped)?|resiz(?:e|ed)|"
    r"synthetic|transform(?:ed)?)"
    r"(?:[^a-z]|$)"
)

df["augmentation_name_flag"] = (
    df["filename"].str.contains(
        augmentation_pattern,
        regex=True,
        na=False
    )
)

aug_flags = df[
    df["augmentation_name_flag"]
].copy()

print("\nAUGMENTATION FILENAME FLAGS:", len(aug_flags))

if not aug_flags.empty:
    print(
        aug_flags["relative_path"]
        .head(30)
        .to_string(index=False)
    )

aug_flags.to_csv(
    MANIFEST_DIR / "augmentation_name_review.csv",
    index=False
)

# ------------------------------------------------------------
# 7. Inspect filename conventions
# ------------------------------------------------------------

print("\nFILENAME SAMPLES BY CLASS")

for class_name, group in df.groupby("original_label"):

    print(f"\n{class_name}")

    for name in sorted(group["filename"])[:12]:
        print(" -", name)

# ------------------------------------------------------------
# 8. Preliminary exact-file duplicate audit
# ------------------------------------------------------------

duplicate_mask = df.duplicated(
    subset=["sha256"],
    keep=False
)

exact_duplicates = df[duplicate_mask].copy()

exact_duplicates = exact_duplicates.sort_values(
    ["sha256", "original_label", "relative_path"]
)

duplicate_groups = int(
    exact_duplicates["sha256"].nunique()
)

redundant_copies = (
    len(exact_duplicates) - duplicate_groups
)

conflict_hashes = (
    exact_duplicates
    .groupby("sha256")["original_label"]
    .nunique()
)

conflict_hashes = conflict_hashes[
    conflict_hashes > 1
].index

label_conflicts = exact_duplicates[
    exact_duplicates["sha256"].isin(conflict_hashes)
]

print("\nEXACT FILE DUPLICATE AUDIT")

print(
    "Images involved in duplicate groups:",
    len(exact_duplicates)
)

print("Exact duplicate groups:", duplicate_groups)

print("Redundant file copies:", redundant_copies)

print(
    "Cross-class duplicate groups:",
    len(conflict_hashes)
)

if not exact_duplicates.empty:
    print(
        exact_duplicates[
            ["relative_path", "sha256"]
        ].head(20).to_string(index=False)
    )

exact_duplicates.to_csv(
    MANIFEST_DIR / "exact_file_duplicates.csv",
    index=False
)

label_conflicts.to_csv(
    MANIFEST_DIR / "exact_duplicate_label_conflicts.csv",
    index=False
)

# ------------------------------------------------------------
# 9. Repository count comparison
# ------------------------------------------------------------

repository_counts = {
    "Healthy Leaf": 1451,
    "Leaf Spot Disease": 602,
    "Mosaic Virus Disease": 1362
}

actual_counts = (
    df["original_label"].value_counts().to_dict()
)

comparison = pd.DataFrame({
    "repository_original_count": repository_counts,
    "actual_valid_count": actual_counts
})

comparison["difference"] = (
    comparison["actual_valid_count"]
    - comparison["repository_original_count"]
)

comparison["count_match"] = (
    comparison["difference"] == 0
)

print("\nREPOSITORY COUNT COMPARISON")
print(comparison.to_string())

comparison.to_csv(
    MANIFEST_DIR / "repository_count_comparison.csv"
)

# ------------------------------------------------------------
# 10. Mounted dataset content fingerprint
# ------------------------------------------------------------

# This fingerprint identifies the mounted image collection.
# It is NOT the original ZIP archive checksum.

fingerprint = hashlib.sha256()

for row in df.sort_values("relative_path").itertuples():

    entry = json.dumps(
        [row.relative_path, row.sha256],
        ensure_ascii=False
    )

    fingerprint.update(
        (entry + "\n").encode("utf-8")
    )

dataset_fingerprint = fingerprint.hexdigest()

# ------------------------------------------------------------
# 11. Save provenance evidence
# ------------------------------------------------------------

provenance = {
    "candidate_dataset": (
        "Eggplant Leaf Disease Detection Dataset"
    ),
    "candidate_version": 2,
    "repository_doi": "10.17632/d3ypkphghb.2",
    "article_doi": "10.1016/j.dib.2025.111353",
    "repository_license": "CC BY 4.0",
    "repository_url": (
        "https://data.mendeley.com/datasets/d3ypkphghb/2"
    ),
    "repository_counts_match": bool(
        comparison["count_match"].all()
    ),
    "mounted_dataset_identity": (
        "candidate_three_class_subset"
    ),
    "file_level_repository_match": "not_verified",
    "raw_vs_augmented_status": "pending_verification",
    "background_processing": "unverified",
    "original_zip_checksum": "unavailable",
    "mounted_dataset_fingerprint": dataset_fingerprint
}

with open(
    CONFIG_DIR / "source_provenance.json", "w"
) as f:
    json.dump(provenance, f, indent=4)

# ------------------------------------------------------------
# 12. Final audit report
# ------------------------------------------------------------

report = {
    "project": "BI-EDE",
    "architecture_version": "2.1",
    "task": "S1.05",
    "cell": "03",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "total_images": int(len(df)),
    "unique_file_hashes": int(df["sha256"].nunique()),
    "low_resolution_candidates": int(len(low_res)),
    "augmentation_filename_flags": int(len(aug_flags)),
    "images_in_exact_duplicate_groups": int(
        len(exact_duplicates)
    ),
    "exact_duplicate_groups": duplicate_groups,
    "redundant_file_copies": int(redundant_copies),
    "cross_class_duplicate_groups": int(
        len(conflict_hashes)
    ),
    "repository_counts_match": bool(
        comparison["count_match"].all()
    ),
    "dataset_fingerprint": dataset_fingerprint,
    "raw_vs_augmented_status": "pending",
    "near_duplicate_status": "not_executed",
    "images_removed": 0,
    "quality_gate": "pending_review"
}

df.to_csv(
    MANIFEST_DIR / "source_metadata_inventory.csv",
    index=False
)

with open(
    MANIFEST_DIR / "metadata_audit_summary.json", "w"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("FINAL METADATA AUDIT REPORT")
print("=" * 65)

print(json.dumps(report, indent=4))

print("\nArtifacts saved successfully.")
print("Original images modified: 0")
print("STATUS: METADATA AUDIT EXECUTED")
print("QUALITY GATE: Pending output review.")
