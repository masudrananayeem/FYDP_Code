# ============================================================
# BI-EDE | Architecture V2.1
# Stage 01 | Diagnostic Cell 02
# Scientific Cell 14 Recovery Check
# ============================================================

from pathlib import Path

PROJECT_DIR = Path("/kaggle/working/BI-EDE_Research")
INPUT_DIR = Path("/kaggle/input")

print("=" * 65)
print("BI-EDE | SESSION AND ARTIFACT CHECK")
print("=" * 65)

files = [
    p for p in PROJECT_DIR.rglob("*")
    if p.is_file()
]

print("Project directory exists:", PROJECT_DIR.exists())
print("Total research files:", len(files))

required = {
    "Cell 02": "archive_inventory.csv",
    "Cell 05": "source_image_hashes.csv",
    "Cell 06": "similarity_audit_report.json",
    "Cell 07": "expanded_screening_report.json",
    "Cell 08": "geometric_matching_report.json",
    "Cell 09": "alignment_review_report.json",
    "Cell 10": "evidence_validation_report.json",
    "Cell 12": "priority_batch01_human_review.csv",
    "Cell 14": "consolidated_review_report.json"
}

print("\nWORKING DIRECTORY CHECK")

for cell, filename in required.items():

    matches = list(PROJECT_DIR.rglob(filename))

    print(f"\n{cell}:",
          "FOUND" if matches else "MISSING")

    for path in matches:
        print(" -", path)

print("\nATTACHED BACKUP CHECK")

for filename in required.values():

    matches = list(INPUT_DIR.rglob(filename))

    for path in matches:
        print("FOUND:", path)

print("\nAVAILABLE BACKUP ARCHIVES")

for root in [
    Path("/kaggle/working"),
    INPUT_DIR
]:

    for path in root.rglob("*.zip"):

        if "bi-ede" in path.name.lower():
            print(path)

print("\nINTERNAL BACKUP MANIFESTS")

for path in INPUT_DIR.rglob("backup_manifest.json"):
    print(path)

print("\nSTATUS: DIAGNOSTIC COMPLETE")
