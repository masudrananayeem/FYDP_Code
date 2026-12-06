# BI-EDE | Scientific Cell 50
# Record P1 Batch 01 and Display Batch 02

import pandas as pd
import hashlib
import zipfile
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

decision_path = QA / "mask_review_decisions.csv"

assert decision_path.is_file()
assert callable(show_mask_batch)

decisions = pd.read_csv(
    decision_path,
    keep_default_na=False
)

assert len(decisions) == 1327
assert decisions["review_id"].is_unique

reviews = {
    "MASKQA_0001": (
        "B",
        "Detached background remnants"
    ),

    "MASKQA_0044": (
        "D",
        "Pale fragments near left stem"
    ),

    "MASKQA_0137": (
        "D",
        "Uncertain lower stem boundary"
    ),

    "MASKQA_0140": (
        "D",
        "Residual region near stem base"
    ),

    "MASKQA_0147": (
        "D",
        "Stem versus background ambiguity"
    ),

    "MASKQA_0050": (
        "B",
        "Detached background remnant above leaf"
    ),

    "MASKQA_0151": (
        "A",
        "Leaf shape and pale regions preserved"
    ),

    "MASKQA_0154": (
        "D",
        "Pale detached region above stem"
    )
}

timestamp = datetime.now(timezone.utc)

if "reviewed_utc" not in decisions.columns:
    decisions["reviewed_utc"] = ""

for review_id, (decision, note) in reviews.items():

    idx = decisions["review_id"].eq(review_id)

    assert idx.sum() == 1

    existing = decisions.loc[idx, "decision"].iloc[0]

    assert existing in ["pending", decision]

    decisions.loc[idx, "decision"] = decision

    decisions.loc[idx, "review_notes"] = note

    decisions.loc[idx, "reviewer"] = (
        "AI_assisted_contact_sheet_review"
    )

    decisions.loc[idx, "reviewed_utc"] = (
        timestamp.isoformat()
    )

# Atomic save

temp = decision_path.with_suffix(".tmp")

decisions.to_csv(temp, index=False)

temp.replace(decision_path)

saved = pd.read_csv(
    decision_path,
    keep_default_na=False
)

assert len(saved) == 1327

reviewed = saved["decision"].ne("pending").sum()

print("Batch 01 decisions saved: PASS")

print("\nREVIEW SUMMARY")
print(saved["decision"].value_counts().to_string())

print("\nReviewed:", reviewed, "/ 1327")
print("Pending:", 1327 - reviewed)

# Incremental backup

run = timestamp.strftime("%Y%m%dT%H%M%S_%fZ")

backup = Path(
    f"/kaggle/working/BI-EDE_VisualQA_Cell50_{run}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for path in [
        decision_path,
        QA / "mask_acceptance_rules.json",
        QA / "contact_sheets/P1_batch_001.png"
    ]:

        z.write(path, path.relative_to(QA))

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nIncremental backup:", backup)

print(
    "SHA256:",
    hashlib.sha256(backup.read_bytes()).hexdigest()
)

print("Backup integrity: PASS")

# Display next batch

show_mask_batch(
    priority="P1",
    batch=2,
    batch_size=8
)
