
# BI-EDE | Stage 01 | Scientific Cell 33
# Physical Data Isolation and Candidate Release

import json
import hashlib
import zipfile
import shutil
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Research"

SOURCE = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-dataset-raw/Public dataset"
)

TARGET = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-target-dataset-raw/primary dataset"
)

C31 = WORK / (
    "BI-EDE_Eligibility_Audit/"
    "20261129T201827_031284Z"
)

C32 = WORK / (
    "BI-EDE_Provisional_Split/"
    "20261129T202102_012821Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = WORK / "BI-EDE_Candidate_Release" / RUN

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# 1. Verify previous artifacts

for folder, filename in [
    (C31, "eligibility_feasibility_report.json"),
    (C32, "provisional_split_probe_report.json")
]:
    report = json.loads(
        (folder / filename).read_text()
    )

    for name, meta in report["artifacts"].items():

        assert sha(folder / name) == meta["sha256"], name

source = pd.read_csv(
    C32 / "source_provisional_split.csv"
)

target = pd.read_csv(
    C31 / "target_updated_candidate_cohort.csv"
)

assert len(source) == 2947
assert len(target) == 1568

assert source["file_id"].is_unique
assert target["file_id"].is_unique

print("Previous artifact integrity: PASS")

# 2. Physically separate source partitions

development = source.loc[
    source["proposed_split"].isin([
        "train", "selection", "fusion"
    ])
].copy()

internal = source.loc[
    source["proposed_split"].eq("internal_test")
].copy()

assert len(development) == 2504
assert len(internal) == 443

for column in [
    "file_id",
    "sha256",
    "pixel_hash",
    "conservative_split_group"
]:

    assert set(
        development[column]
    ).isdisjoint(
        internal[column]
    ), column

print("Development/test isolation: PASS")

# 3. Verify required paths and available disk

source_bytes = 0

for r in source.itertuples(index=False):

    path = SOURCE / r.relative_path

    assert path.is_file(), path

    source_bytes += path.stat().st_size

for r in target.itertuples(index=False):

    assert (
        TARGET / r.relative_path
    ).is_file()

free_bytes = shutil.disk_usage(WORK).free

print(
    "Source packaging size GiB:",
    round(source_bytes / 1024**3, 3)
)

print(
    "Available disk GiB:",
    round(free_bytes / 1024**3, 3)
)

assert free_bytes > source_bytes + 512 * 1024**2

OUT.mkdir(
    parents=True,
    exist_ok=False
)

# 4. Create checksum-verified private dataset packages

def package_source(frame, package_name):

    archive_path = OUT / (
        package_name + ".zip"
    )

    manifest = frame[
        [
            "file_id",
            "relative_path",
            "class_id",
            "canonical_label",
            "conservative_split_group",
            "sha256",
            "pixel_hash",
            "proposed_split"
        ]
    ].copy()

    manifest["original_relative_path"] = (
        manifest["relative_path"]
    )

    manifest["relative_path"] = [

        f"images/{fid}{Path(relative).suffix.lower()}"

        for fid, relative in zip(
            manifest["file_id"],
            manifest["original_relative_path"]
        )
    ]

    manifest["release_status"] = (
        "provisional_pending_approval"
    )

    expected = {}

    with zipfile.ZipFile(
        archive_path,
        mode="x",
        compression=zipfile.ZIP_STORED
    ) as z:

        for i, r in enumerate(
            manifest.itertuples(index=False),
            start=1
        ):

            path = SOURCE / r.original_relative_path

            raw = path.read_bytes()

            assert hashlib.sha256(
                raw
            ).hexdigest() == r.sha256

            z.writestr(
                r.relative_path,
                raw
            )

            expected[r.relative_path] = r.sha256

            if i % 500 == 0 or i == len(manifest):

                print(
                    f"{package_name}: "
                    f"{i}/{len(manifest)}"
                )

        manifest_bytes = manifest.to_csv(
            index=False
        ).encode("utf-8")

        z.writestr(
            "manifest.csv",
            manifest_bytes
        )

        release_info = {

            "package": package_name,
            "run_id": RUN,
            "status": "provisional_pending_approval",

            "images": len(manifest),

            "manifest_sha256":
                hashlib.sha256(
                    manifest_bytes
                ).hexdigest(),

            "target_images_included": False,

            "partitions":
                manifest["proposed_split"]
                .value_counts().to_dict()
        }

        z.writestr(
            "release_info.json",
            json.dumps(release_info, indent=4)
        )

    # Verify all image bytes inside the archive.

    with zipfile.ZipFile(archive_path) as z:

        assert len(z.namelist()) == len(expected) + 2

        assert set(z.namelist()) == (
            set(expected)
            | {"manifest.csv", "release_info.json"}
        )

        for name, digest in expected.items():

            assert hashlib.sha256(
                z.read(name)
            ).hexdigest() == digest

        assert z.read(
            "manifest.csv"
        ) == manifest_bytes

    archive_sha = sha(archive_path)

    checksum_path = Path(
        str(archive_path) + ".sha256"
    )

    checksum_path.write_text(
        f"{archive_sha}  {archive_path.name}\n"
    )

    print(package_name, "verification: PASS")

    return {

        "filename": archive_path.name,
        "images": len(manifest),
        "sha256": archive_sha,
        "size_mib": round(
            archive_path.stat().st_size / 1024**2,
            3
        )
    }

dev_package = package_source(
    development,
    "BI-EDE_Source_Development_Candidate"
)

test_package = package_source(
    internal,
    "BI-EDE_Source_Internal_Test_Candidate"
)

# 5. External candidate manifest
# Keep the existing target dataset separate.
# Do not reopen target pixels.

external = target.copy()

external["proposed_split"] = "external_test"

external["release_status"] = (
    "provisional_pending_approval"
)

external_path = (
    OUT / "external_target_candidate_manifest.csv"
)

external.to_csv(
    external_path,
    index=False
)

assert len(pd.read_csv(external_path)) == 1568

# 6. Save complete release report

report = {

    "cell": "33",
    "stage": "01",
    "run_id": RUN,

    "source_development_images": 2504,
    "source_training_images": 1823,
    "source_selection_images": 445,
    "source_fusion_images": 236,
    "source_internal_test_images": 443,

    "external_target_candidate_images": 1568,

    "development_package": dev_package,
    "internal_test_package": test_package,

    "external_manifest_sha256":
        sha(external_path),

    "development_internal_overlap": False,

    "target_images_in_development": 0,

    "archive_integrity_verified": True,

    "private_dataset_upload_verified": False,

    "stage02_input_isolation_verified": False,

    "final_eligibility_approved": False,

    "actual_split_frozen": False,

    "stage01_quality_gate_passed": False
}

report_path = OUT / "candidate_release_report.json"

report_path.write_text(
    json.dumps(report, indent=4)
)

assert json.loads(
    report_path.read_text()
) == report

print("\n" + "=" * 60)
print("CANDIDATE RELEASE SUMMARY")
print("=" * 60)

print(json.dumps(report, indent=4))

print("\nOutput directory:", OUT)

print("\nSTATUS: CELL 33 COMPLETE")
print("STATUS: DATASET PACKAGING PASS")
print("QUALITY GATE: Final approval and private upload pending")
