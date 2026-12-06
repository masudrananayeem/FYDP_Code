
# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | Diagnostic Cell 01
# Research Artifact Availability Check
# ============================================================

from pathlib import Path

PROJECT_DIR = Path(
    "/kaggle/working/BI-EDE_Research"
)

INPUT_DIR = Path("/kaggle/input")

print("=" * 65)
print("BI-EDE | ARTIFACT AVAILABILITY CHECK")
print("=" * 65)

# 1. Check working directory

print("\nPROJECT DIRECTORY EXISTS:", PROJECT_DIR.exists())

files = [
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
]

print("Total research files available:", len(files))

# 2. Check important research artifacts

required = {
    "Cell 2": "archive_inventory.csv",
    "Cell 3": "metadata_audit_summary.json",
    "Cell 4": "conflict_investigation_report.json",
    "Cell 5": "hashing_summary.json",
    "Cell 6": "similarity_audit_report.json",
    "Cell 7": "expanded_screening_report.json",
    "Visual Review": "first_batch_review_report.json",
    "Cell 8": "geometric_matching_report.json",
    "Cell 8 Results": "geometric_matching_results.csv"
}

print("\nWORKING DIRECTORY ARTIFACTS")

for cell, filename in required.items():

    matches = list(
        PROJECT_DIR.rglob(filename)
    )

    print(
        f"\n{cell}:",
        "FOUND" if matches else "MISSING"
    )

    for path in matches:
        print(" -", path)

# 3. Search attached datasets for Cell 8 outputs

print("\nSEARCHING ATTACHED INPUTS")

for filename in [
    "geometric_matching_report.json",
    "geometric_matching_results.csv"
]:

    matches = list(
        INPUT_DIR.rglob(filename)
    )

    print(f"\n{filename}: {len(matches)} found")

    for path in matches:
        print(" -", path)

# 4. Check available backups

print("\nAVAILABLE BACKUP FILES")

for root in [Path("/kaggle/working"), INPUT_DIR]:

    for path in root.rglob("*.zip"):

        if "BI-EDE" in path.name:
            print(" -", path)

print("\nSTATUS: DIAGNOSTIC COMPLETE")
