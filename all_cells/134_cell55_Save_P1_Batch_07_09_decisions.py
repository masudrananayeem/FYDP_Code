# BI-EDE | Scientific Cell 55
# Save P1 Batch 07-09 decisions

import pandas as pd
import json
import hashlib
import zipfile

from pathlib import Path
from datetime import datetime, timezone

QA = Path(
    "/kaggle/working/BI-EDE_Stage02/visual_mask_qa"
)

REC = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-stage02-mask-recovery"
)

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

decision_path = QA / "mask_review_decisions.csv"

assert decision_path.exists(), (
    "Restore Cell54 decision backup first"
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

assert hashlib.sha256(
    queue_path.read_bytes()
).hexdigest() == report["prioritized_review_queue_sha256"]

queue = pd.read_csv(
    queue_path, keep_default_na=False
)

decisions = pd.read_csv(
    decision_path, keep_default_na=False
)

assert len(decisions) == 1327
assert decisions["review_id"].is_unique

assert set(decisions["review_id"]) == set(
    queue["review_id"]
)

reviews = {
    # Batch 07
    "0429": ("D", "Upper boundary ambiguity"),
    "0437": ("D", "Large attached pale region"),
    "0117": ("B", "Detached background remnant"),
    "0451": ("D", "Stem boundary ambiguity"),
    "0453": ("B", "Large detached background remnant"),
    "0455": ("B", "Small detached remnant"),
    "0456": ("A", "Leaf structure preserved"),
    "0460": ("B", "Detached background remnant"),

    # Batch 08
    "0462": ("D", "Left stem ambiguity"),
    "0471": ("D", "Detached possible plant fragment"),
    "0473": ("D", "Large attached pale region"),
    "0043": ("D", "Upper stem ambiguity"),
    "0127": ("D", "Lower stem fragments"),
    "0493": ("D", "Small leaf and stem ambiguity"),
    "0541": ("B", "Detached background remnant"),
    "0547": ("D", "Residual region near stem"),

    # Batch 09
    "0568": ("A", "Irregular diseased boundary preserved"),
    "0573": ("A", "Necrotic regions visibly preserved"),
    "0527": ("D", "Upper stem fragments"),
    "0507": ("A", "Leaf structure preserved"),
    "0586": ("D", "Detached pale stem-like region"),
    "0593": ("D", "Additional leaf fragment"),
    "0595": ("D", "Pale boundary and fragments"),
    "0599": ("D", "Upper stem ambiguity")
}

p1 = queue.loc[
    queue["review_priority"].str.startswith("P1_")
].sort_values("review_order")

assert {
    "MASKQA_" + k for k in reviews
} == set(p1.iloc[48:72]["review_id"])

timestamp = datetime.now(timezone.utc)

for key, (decision, note) in reviews.items():

    idx = decisions["review_id"].eq(
        "MASKQA_" + key
    )

    assert idx.sum() == 1

    existing = decisions.loc[idx, "decision"].iloc[0]

    assert existing in ["pending", decision]

    if existing == "pending":

        decisions.loc[idx, "decision"] = decision
        decisions.loc[idx, "review_notes"] = note

        decisions.loc[idx, "reviewer"] = (
            "AI_assisted_contact_sheet_review"
        )

        decisions.loc[idx, "record_origin"] = (
            "conversation_visual_review"
        )

        decisions.loc[idx, "recorded_utc"] = (
            timestamp.isoformat()
        )

counts = {
    k: int(v)
    for k, v in decisions[
        "decision"
    ].value_counts().items()
}

assert counts == {
    "pending": 1255,
    "D": 50,
    "B": 14,
    "A": 8
}

temp = decision_path.with_suffix(".tmp")

decisions.to_csv(temp, index=False)
temp.replace(decision_path)

print("Review decisions saved: PASS")

print("\nCUMULATIVE REVIEW")
print(decisions["decision"].value_counts())

checkpoint = {
    "cell": 55,
    "initially_inspected": 72,
    "accepted": 8,
    "repair_required": 14,
    "uncertain": 50,
    "critical_detected": 0,
    "pending_initial_reviews": 1255,
    "mask_algorithm_frozen": False,
    "next_task": "Training-only conservative mask repair pilot",
    "full_visual_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "decision_sha256": hashlib.sha256(
        decision_path.read_bytes()
    ).hexdigest()
}

checkpoint_path = QA / "cell55_checkpoint.json"

checkpoint_path.write_text(
    json.dumps(checkpoint, indent=4)
)

run = timestamp.strftime("%Y%m%dT%H%M%S_%fZ")

backup = Path(
    f"/kaggle/working/BI-EDE_QA_Cell55_{run}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in [decision_path, checkpoint_path]:
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)

print(
    "SHA256:",
    hashlib.sha256(backup.read_bytes()).hexdigest()
)

print("Backup integrity: PASS")

print("\nSTATUS: CELL 55 COMPLETE")
print("NEXT: CONSERVATIVE MASK REPAIR PILOT")
print("TEST DATA: LOCKED")
