
# Cell 34A - Unexpected File Diagnosis

from pathlib import Path
import pandas as pd

INPUT = Path("/kaggle/input")

files = {
    p for p in INPUT.rglob("*")
    if p.is_file()
}

manifests = [
    p for p in files
    if p.name == "manifest.csv"
]

print("MOUNTED DATASETS")

for p in sorted(INPUT.iterdir()):
    print(p)

print("\nMANIFEST LOCATIONS")

for p in manifests:
    print(p)

assert len(manifests) == 1

manifest_path = manifests[0]
DATA = manifest_path.parent

manifest = pd.read_csv(manifest_path)

expected = {
    DATA / p
    for p in manifest["relative_path"]
} | {
    DATA / "manifest.csv",
    DATA / "release_info.json"
}

unexpected = files - expected
missing = expected - files

print("\nDATASET ROOT:", DATA)
print("Total mounted files:", len(files))
print("Expected files:", len(expected))
print("Unexpected files:", len(unexpected))
print("Missing files:", len(missing))

print("\nUNEXPECTED FILE DETAILS")

for p in sorted(unexpected)[:50]:
    print(
        str(p),
        "| Size:", p.stat().st_size,
        "| Extension:", p.suffix
    )

print("\nMISSING FILE DETAILS")

for p in sorted(missing)[:20]:
    print(p)

print("\nSTATUS: DIAGNOSTIC COMPLETE")
