
# BI-EDE | Scientific Cell 43
# Source Manifest Reconstruction and Recovery

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

BASE = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv"
)

REC = BASE / "bi-ede-stage01-audit-recovery"
DEV = BASE / "bi-ede-source-development"
TEST = BASE / "bi-ede-source-internal-test"

OUT = Path("/kaggle/working/BI-EDE_Audit_Recovery")

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert REC.exists()
assert DEV.exists()
assert TEST.exists()

# 1. Recover verified original inventory

inventory_matches = [
    p for p in REC.rglob("archive_inventory.csv")
    if sha(p) ==
    "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce"
]

assert inventory_matches, "Verified inventory not found"

raw = pd.read_csv(inventory_matches[0])

assert len(raw) == 3415
assert raw["file_id"].is_unique

print("Original source inventory: PASS")

# 2. Verify mounted source packages

def verify_package(folder, expected_count):

    matches = list(folder.rglob("manifest.csv"))

    assert len(matches) == 1, (
        f"Expected extracted manifest: {folder}"
    )

    manifest_path = matches[0]
    data_root = manifest_path.parent

    release = json.loads(
        (data_root / "release_info.json").read_text()
    )

    assert sha(manifest_path) == (
        release["manifest_sha256"]
    )

    df = pd.read_csv(manifest_path)

    assert len(df) == expected_count
    assert df["file_id"].is_unique

    for r in df.itertuples(index=False):

        path = data_root / r.relative_path

        assert path.is_file(), path
        assert sha(path) == r.sha256

    print(folder.name, ": PASS")

    return df, sha(manifest_path)

dev, dev_sha = verify_package(DEV, 2504)

test, test_sha = verify_package(TEST, 443)

# 3. Verify frozen development manifest

protocol_matches = list(
    REC.rglob("research_protocol_v2_2_freeze.json")
)

assert len(protocol_matches) == 1

protocol = json.loads(
    protocol_matches[0].read_text()
)

assert dev_sha == protocol[
    "dataset"
]["development_manifest_sha256"]

assert dev["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert test["proposed_split"].eq(
    "internal_test"
).all()

# 4. Reconstruct retained source cohort

source = pd.concat(
    [dev, test],
    ignore_index=True
)

assert len(source) == 2947

for col in ["file_id", "sha256", "pixel_hash"]:

    assert source[col].is_unique

assert source.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

assert source.groupby(
    "conservative_split_group"
)["class_id"].nunique().max() == 1

# Compare retained images with original inventory

lookup = raw.set_index("file_id")

assert set(source["file_id"]).issubset(
    lookup.index
)

for r in source.itertuples(index=False):

    original = lookup.loc[r.file_id]

    assert original["sha256"] == r.sha256

    assert original["relative_path"] == (
        r.original_relative_path
    )

print("\nOriginal inventory linkage: PASS")
print("Source group isolation: PASS")
print("Source file hash isolation: PASS")
print("Source pixel hash isolation: PASS")

# 5. Recover excluded image identities

excluded = raw.loc[
    ~raw["file_id"].isin(source["file_id"])
].copy()

assert len(excluded) == 468

excluded["recovery_status"] = (
    "excluded_from_packaged_source_cohort"
)

excluded["original_exclusion_reason"] = (
    "unavailable_in_recovered_artifacts"
)

print("\nSOURCE RECOVERY SUMMARY")

print("Original images:", len(raw))
print("Retained images:", len(source))
print("Excluded images:", len(excluded))

print("\nRECOVERED SOURCE PARTITIONS")

print(pd.crosstab(
    source["canonical_label"],
    source["proposed_split"],
    margins=True
).to_string())

print("\nRetained source statistical groups:",
      source["conservative_split_group"].nunique())

# 6. Reverify external manifest

external_matches = [
    p for p in REC.rglob("*.csv")
    if p.name.startswith(
        "external_target_candidate_manifest"
    )
    and sha(p) ==
    "06c727d05beadb443a6fdb397e74549ddb713f4733391fa2271a275249d44b23"
]

assert external_matches

external = pd.read_csv(external_matches[0])

assert len(external) == 1568
assert external["file_id"].is_unique
assert external["pixel_hash_common"].is_unique

assert external[
    "canonical_label"
].value_counts().to_dict() == {
    "Healthy": 512,
    "Fungal": 507,
    "Mosaic Virus": 549
}

# Exact file overlap against all original source files

assert set(raw["sha256"]).isdisjoint(
    external["sha256"]
)

print("\nExternal manifest: PASS")
print("External images:", len(external))
print("Source-target exact file overlap: NONE")

# 7. Save reconstructed metadata

tables = {

    "recovered_source_partition_manifest.csv":
        source,

    "recovered_source_excluded_ids.csv":
        excluded
}

artifacts = {}

for name, df in tables.items():

    path = OUT / name
    df.to_csv(path, index=False)

    assert len(pd.read_csv(path)) == len(df)

    artifacts[name] = {
        "rows": len(df),
        "sha256": sha(path)
    }

report = {

    "cell": 43,
    "run_id": RUN,

    "source_original_images": 3415,
    "source_retained_images": 2947,
    "source_excluded_images": 468,

    "source_groups": int(
        source["conservative_split_group"].nunique()
    ),

    "source_partitions": {
        "train": 1823,
        "selection": 445,
        "fusion": 236,
        "internal_test": 443
    },

    "external_images": 1568,

    "external_proxy_groups": int(
        external[
            "conservative_statistical_group"
        ].nunique()
    ),

    "development_manifest_sha256": dev_sha,
    "internal_manifest_sha256": test_sha,

    "original_inventory_linkage_verified": True,
    "source_partition_reconstructed": True,
    "excluded_image_identities_reconstructed": True,

    "original_exclusion_reasons_recovered": False,
    "cell26_to_cell33_detailed_evidence_recovered": False,

    "source_target_exact_file_overlap": False,

    "new_near_duplicate_screening_performed": False,

    "model_training_performed": False,
    "test_pixels_decoded": False,

    "artifacts": artifacts,

    "unconditional_quality_gate_passed": False
}

report_path = OUT / "manifest_recovery_report.json"

report_path.write_text(
    json.dumps(report, indent=4)
)

assert json.loads(report_path.read_text()) == report

# 8. Compact recovery backup

BACKUP = Path(
    f"/kaggle/working/BI-EDE_Audit_Recovery_{RUN}.zip"
)

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for path in sorted(OUT.rglob("*")):

        if path.is_file():
            z.write(path, path.relative_to(OUT))

with zipfile.ZipFile(BACKUP) as z:
    assert z.testzip() is None

print("\nRecovery artifact verification: PASS")
print("Backup:", BACKUP)
print("Backup SHA256:", sha(BACKUP))

print("\nSTATUS: CELL 43 COMPLETE")
print("STATUS: SOURCE PARTITION RECOVERED")
print("STATUS: EXCLUDED IMAGE IDENTITIES RECOVERED")
print("MISSING ORIGINAL AUDIT DETAILS: DOCUMENTED")
