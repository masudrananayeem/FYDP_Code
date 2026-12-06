
# BI-EDE | Scientific Cell 34
# Development Dataset Mount Verification

from pathlib import Path
import hashlib
import zipfile
import pandas as pd
import json

INPUT = Path("/kaggle/input")

EXPECTED_ARCHIVE_SHA = (
    "908ca7004434a11f1f810f95e7426f31"
    "ac713443c6ec5ca49b6b8d3201c6c136"
)

def sha(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# 1. Inspect mounted inputs

files = sorted(
    p for p in INPUT.rglob("*")
    if p.is_file()
)

assert files, "No dataset attached"

print("MOUNTED INPUTS")

for folder in sorted(
    INPUT.iterdir()
):
    print(folder)

# 2. Detect ZIP or extracted dataset

archives = [
    p for p in files
    if p.name ==
    "BI-EDE_Source_Development_Candidate.zip"
]

manifests = [
    p for p in files
    if p.name == "manifest.csv"
]

if archives:

    assert len(archives) == 1

    archive = archives[0]

    assert sha(archive) == EXPECTED_ARCHIVE_SHA

    assert all(
        p == archive or
        p.name == archive.name + ".sha256"
        for p in files
    ), "Unexpected mounted files"

    with zipfile.ZipFile(archive) as z:

        manifest_bytes = z.read("manifest.csv")

        release = json.loads(
            z.read("release_info.json")
        )

        from io import BytesIO

        manifest = pd.read_csv(
            BytesIO(manifest_bytes)
        )

        expected = set(
            manifest["relative_path"]
        ) | {
            "manifest.csv",
            "release_info.json"
        }

        assert set(z.namelist()) == expected

        for r in manifest.itertuples(index=False):

            raw = z.read(r.relative_path)

            assert hashlib.sha256(
                raw
            ).hexdigest() == r.sha256

    print("\nOriginal archive checksum: PASS")
    mode = "ZIP"

else:

    assert len(manifests) == 1

    manifest_path = manifests[0]

    DATA = manifest_path.parent

    manifest_bytes = manifest_path.read_bytes()

    manifest = pd.read_csv(manifest_path)

    release = json.loads(
        (DATA / "release_info.json").read_text()
    )

    expected = {
        DATA / p
        for p in manifest["relative_path"]
    } | {
        DATA / "manifest.csv",
        DATA / "release_info.json"
    }

    unexpected = set(files) - expected

    assert all(
        p.name ==
        "BI-EDE_Source_Development_Candidate.zip.sha256"
        for p in unexpected
    ), "Unexpected mounted files"

    for r in manifest.itertuples(index=False):

        path = DATA / r.relative_path

        assert path.is_file()
        assert sha(path) == r.sha256

    print("\nExtracted image checksums: PASS")
    print("Original ZIP checksum: Not applicable")

    mode = "EXTRACTED"

# 3. Validate development manifest

assert hashlib.sha256(
    manifest_bytes
).hexdigest() == release["manifest_sha256"]

assert len(manifest) == 2504

assert manifest["file_id"].is_unique
assert manifest["sha256"].is_unique
assert manifest["pixel_hash"].is_unique

expected_counts = {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert (
    manifest["proposed_split"]
    .value_counts().to_dict()
    == expected_counts
)

assert manifest.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

assert set(manifest["class_id"]) == {0, 1, 2}

assert not release["target_images_included"]

assert manifest["release_status"].eq(
    "provisional_pending_approval"
).all()

print("\nDATASET FORMAT:", mode)

print("\nDEVELOPMENT CLASS DISTRIBUTION")

print(pd.crosstab(
    manifest["canonical_label"],
    manifest["proposed_split"],
    margins=True
).to_string())

print("\nManifest integrity: PASS")
print("Image integrity: PASS")
print("Group isolation: PASS")
print("Unexpected input files: NONE")
print("Internal test images mounted: 0")
print("External target images mounted: 0")

print("\nSTATUS: CELL 34 COMPLETE")
print("STATUS: DEVELOPMENT INPUT ISOLATION PASS")
print("QUALITY GATE: Final Stage 01 approval pending")
