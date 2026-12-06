
# BI-EDE | Stage 01 | Scientific Cell 42
# Backup Recovery and Integrity Verification

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone

INPUT = Path("/kaggle/input")

EXPECTED = {
    "cell25":
        "d0d3cd532f5779dcb83c3540a36bc162eaac163f8969fc659e8d6f2441a20b13",

    "closeout":
        "8ceadf419b78b6affc39991a7ae741d75e133e0a603f28e1679c6e6cb2825592",

    "external_manifest":
        "06c727d05beadb443a6fdb397e74549ddb713f4733391fa2271a275249d44b23"
}

files = sorted(
    p for p in INPUT.rglob("*")
    if p.is_file()
)

assert files, "No recovery dataset attached"

print("Mounted files:", len(files))

def digest(data):
    return hashlib.sha256(data).hexdigest()

# 1. Inspect ZIP archives, if not auto-extracted

archives = {}
members = []

for path in files:

    if path.suffix.lower() != ".zip":
        continue

    archive_sha = digest(path.read_bytes())

    kind = next(
        (
            k for k, v in EXPECTED.items()
            if v == archive_sha
        ),
        "unknown"
    )

    print("\nARCHIVE:", path.name)
    print("SHA256:", archive_sha)
    print("Identity:", kind)

    with zipfile.ZipFile(path) as z:

        assert z.testzip() is None

        names = [
            n for n in z.namelist()
            if not n.endswith("/")
        ]

        print("Archive files:", len(names))
        print("ZIP integrity: PASS")

        for name in names:
            members.append((path, name))

    archives[str(path)] = {
        "sha256": archive_sha,
        "identity": kind,
        "files": len(names)
    }

# 2. Read artifacts from ZIP or extracted files

def locate(name):

    found = [
        (p, None) for p in files
        if p.name == name
    ]

    found.extend([
        (p, n) for p, n in members
        if Path(n).name == name
    ])

    return found

def read_item(item):

    path, member = item

    if member is None:
        return path.read_bytes()

    with zipfile.ZipFile(path) as z:
        return z.read(member)

def read_unique(name):

    matches = locate(name)

    assert matches, f"Missing artifact: {name}"

    contents = [
        read_item(item) for item in matches
    ]

    assert len({
        digest(b) for b in contents
    }) == 1, f"Conflicting copies: {name}"

    return contents[0]

# 3. Verify external test manifest

external_matches = [
    p for p in files
    if p.name.startswith(
        "external_target_candidate_manifest"
    )
    and p.suffix.lower() == ".csv"
]

assert external_matches, "External manifest missing"

valid_external = [
    p for p in external_matches
    if digest(p.read_bytes())
    == EXPECTED["external_manifest"]
]

assert valid_external, "External manifest checksum mismatch"

external = pd.read_csv(valid_external[0])

assert len(external) == 1568
assert external["file_id"].is_unique

assert external[
    "canonical_label"
].value_counts().to_dict() == {
    "Healthy": 512,
    "Fungal": 507,
    "Mosaic Virus": 549
}

assert external[
    "pixel_hash_common"
].is_unique

print("\nEXTERNAL MANIFEST")
print("Original checksum: PASS")
print("Images:", len(external))
print("Statistical groups:", external[
    "conservative_statistical_group"
].nunique())

print(
    external["canonical_label"]
    .value_counts().to_string()
)

# 4. Verify Cell 25 evidence

report_name = "supplementary_adjudication_report.json"

cell25 = json.loads(
    read_unique(report_name)
)

verified = []
missing = []
mismatched = []

for name, meta in cell25["artifacts"].items():

    expected_sha = (
        meta["sha256"]
        if isinstance(meta, dict)
        else meta
    )

    matches = locate(Path(name).name)

    if not matches:
        missing.append(name)
        continue

    if any(
        digest(read_item(item)) == expected_sha
        for item in matches
    ):
        verified.append(name)

    else:
        mismatched.append(name)

print("\nCELL 25 AUDIT RECOVERY")
print("Verified artifacts:", len(verified))
print("Missing artifacts:", missing)
print("Checksum mismatches:", mismatched)

# 5. Verify latest closeout evidence

closeout = json.loads(
    read_unique("stage01_closeout_report.json")
)

protocol_bytes = read_unique(
    "research_protocol_v2_2_freeze.json"
)

assert digest(protocol_bytes) == (
    closeout["protocol_sha256"]
)

qa_bytes = read_unique(
    "background_qa_final_decisions.csv"
)

assert digest(qa_bytes) == (
    closeout["qa_decisions_sha256"]
)

qa = pd.read_csv(BytesIO(qa_bytes))

assert len(qa) == 36

for name, expected_sha in closeout[
    "qa_sheet_hashes"
].items():

    assert digest(
        read_unique(name)
    ) == expected_sha

print("\nCLOSEOUT RECOVERY")
print("Frozen protocol checksum: PASS")
print("Background QA checksum: PASS")
print("QA images:", len(qa))

# 6. Check later audit evidence availability

later_reports = [
    "targeted_alignment_report.json",
    "conservative_resolution_report.json",
    "target_audit_report.json",
    "local_leakage_audit_report.json",
    "target_grouping_report.json",
    "eligibility_feasibility_report.json",
    "provisional_split_probe_report.json",
    "candidate_release_report.json"
]

availability = {
    name: bool(locate(name))
    for name in later_reports
}

print("\nCELL 26-33 AUDIT AVAILABILITY")

for name, available in availability.items():

    print(
        name,
        ":", "FOUND" if available else "MISSING"
    )

# 7. Save recovery verification record

OUT = Path(
    "/kaggle/working/BI-EDE_Audit_Recovery"
)

OUT.mkdir(parents=True, exist_ok=True)

report = {

    "cell": 42,

    "recorded_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "archives": archives,

    "external_manifest_checksum_pass": True,
    "external_images": len(external),

    "cell25_verified_artifacts": verified,
    "cell25_missing_artifacts": missing,
    "cell25_checksum_mismatches": mismatched,

    "closeout_protocol_checksum_pass": True,
    "closeout_qa_checksum_pass": True,

    "later_audit_report_availability": availability,

    "all_earlier_audit_evidence_recovered": False,

    "image_pixels_opened": 0,
    "model_training_performed": False,

    "stage01_unconditional_gate_passed": False
}

path = OUT / "audit_recovery_report.json"

path.write_text(
    json.dumps(report, indent=4)
)

assert json.loads(path.read_text()) == report

print("\nSaved recovery report:", path)
print("STATUS: CELL 42 COMPLETE")
print("STATUS: RECOVERY VERIFICATION RECORDED")
