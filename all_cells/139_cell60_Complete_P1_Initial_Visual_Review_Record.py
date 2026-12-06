
# BI-EDE | Stage 02 | Scientific Cell 60
# Complete P1 Initial Visual Review Record

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

P1 = ROOT / (
    "bulk_p1_review/20261130T062423_294944Z"
)

decision_path = QA / "mask_review_decisions.csv"

worksheet_path = P1 / "p1_remaining_worksheet.csv"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify previous evidence

checkpoint = json.loads(
    (P1 / "checkpoint.json").read_text()
)

assert sha(worksheet_path) == (
    checkpoint["worksheet_sha256"]
)

assert sha(decision_path) == (
    checkpoint["previous_decisions_sha256"]
)

worksheet = pd.read_csv(
    worksheet_path,
    keep_default_na=False
)

decisions = pd.read_csv(
    decision_path,
    keep_default_na=False
)

assert len(worksheet) == 81
assert len(decisions) == 1327

assert worksheet["review_id"].is_unique
assert decisions["review_id"].is_unique

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1255,
    "D": 50,
    "B": 14,
    "A": 8
}

print("Previous QA evidence: PASS")

# 2. Record individual visual judgments

reviews = {

    # Sheet 01
    "0612": ("A", "Leaf and visible stem preserved"),
    "0530": ("A", "Leaf and pale lesion regions preserved"),
    "0622": ("A", "Necrotic boundary visibly preserved"),
    "0627": ("D", "Pale stem tip requires inspection"),
    "0629": ("B", "Large detached gray background remnant"),
    "0631": ("D", "Small leaf and stem ambiguity"),
    "0632": ("D", "Pale stem tip and small remnants"),
    "0641": ("D", "Small leaf and ambiguous stem base"),
    "0647": ("A", "Irregular leaf shape preserved"),
    "0648": ("A", "Irregular leaf boundary preserved"),
    "0650": ("A", "Visible diseased regions preserved"),
    "0653": ("D", "Small leaf and stem boundary"),

    # Sheet 02
    "0654": ("D", "Large attached residual region"),
    "0655": ("A", "Leaf and stem preserved"),
    "0661": ("A", "Leaf and visible stem preserved"),
    "0538": ("D", "Pale fragment near upper stem"),
    "0669": ("D", "Small leaf and stem ambiguity"),
    "0515": ("D", "Large adjacent pale region"),
    "0884": ("A", "Leaf structure visibly preserved"),
    "0695": ("D", "Additional tissue near image edge"),
    "0896": ("D", "Residual fragments near stem"),
    "0898": ("A", "Leaf and long stem preserved"),
    "0909": ("B", "Large detached gray remnant"),
    "0912": ("A", "Large leaf area preserved"),

    # Sheet 03
    "0917": ("D", "Lower stem and fragments"),
    "0921": ("D", "Detached possible plant fragment"),
    "0928": ("D", "Pale right boundary"),
    "0955": ("D", "Residual region near stem"),
    "0963": ("D", "Detached pale stem-like region"),
    "0964": ("D", "Large attached pale remnants"),
    "0705": ("A", "Leaf and visible long stem preserved"),
    "0986": ("D", "Large lateral residual region"),
    "0991": ("D", "Multiple leaves and stem ambiguity"),
    "0992": ("A", "Leaf and branched stem preserved"),
    "0779": ("D", "Uncertain pale upper stem"),
    "0782": ("D", "Peripheral fragment ambiguity"),

    # Sheet 04
    "1005": ("D", "Left boundary residual region"),
    "1008": ("D", "Large attached upper residual region"),
    "0710": ("D", "Detached possible stem fragment"),
    "1032": ("B", "Detached remnant below leaf"),
    "0714": ("A", "Irregular leaf shape preserved"),
    "1037": ("B", "Large retained blue background region"),
    "1041": ("B", "Detached pale background near stem"),
    "0717": ("D", "Additional leaf at image edge"),
    "1072": ("A", "Leaf shape and mosaic pattern preserved"),
    "1073": ("A", "Irregular leaf and mosaic pattern preserved"),
    "1080": ("D", "Upper stem boundary ambiguity"),
    "1088": ("D", "Detached stem-like fragments"),

    # Sheet 05
    "1099": ("D", "Upper stem and attached remnants"),
    "1100": ("D", "Large residual region below leaf"),
    "1104": ("B", "Small detached background remnant"),
    "0808": ("D", "Ambiguous stem and fragments"),
    "1115": ("D", "Lower boundary contamination"),
    "0813": ("D", "Complex leaf shape and internal gaps"),
    "1131": ("D", "Additional upper plant tissue"),
    "0819": ("D", "Pale residual region near stem"),
    "0823": ("D", "Large lateral gray region"),
    "1156": ("D", "Folded boundary and pale fragments"),
    "0827": ("D", "Lower stem fragments"),
    "1183": ("D", "Large ambiguous upper boundary"),

    # Sheet 06
    "1191": ("D", "Large residual region below leaf"),
    "1199": ("D", "Additional possible plant fragment"),
    "1201": ("D", "Internal pale spot and stem fragments"),
    "1208": ("A", "Leaf and visible stem preserved"),
    "1209": ("D", "Pale upper stem boundary"),
    "1217": ("D", "Additional upper plant tissue"),
    "1218": ("D", "Pale stem and detached fragments"),
    "0847": ("D", "Upper stem and plant tissue ambiguity"),
    "1225": ("A", "Leaf and visible stem preserved"),
    "1238": ("D", "Large lower residual region"),
    "0741": ("D", "Pale lower boundary"),
    "0746": ("D", "Large residual region near stem"),

    # Sheet 07
    "1278": ("A", "Irregular leaf structure preserved"),
    "1280": ("D", "Upper stem and residual fragments"),
    "1288": ("D", "Large attached lateral residual region"),
    "1290": ("D", "Pale folded leaf boundary"),
    "1291": ("D", "Additional upper plant tissue"),
    "1315": ("D", "Upper stem fragments"),
    "1320": ("D", "Lower stem and edge ambiguity"),
    "0868": ("A", "Leaf shape and mosaic pattern preserved"),
    "1327": ("D", "Detached possible plant fragment")
}

assert len(reviews) == 81

assert {
    "MASKQA_" + k for k in reviews
} == set(worksheet["review_id"])

timestamp = datetime.now(timezone.utc)

# 3. Save latest decisions

for key, (decision, note) in reviews.items():

    idx = decisions["review_id"].eq("MASKQA_" + key)

    assert idx.sum() == 1

    assert decisions.loc[
        idx, "decision"
    ].iloc[0] == "pending"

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

    decisions.loc[idx, "reviewed_mask_version"] = (
        "original"
    )

counts = decisions["decision"].value_counts().to_dict()

assert counts == {
    "pending": 1174,
    "D": 105,
    "A": 28,
    "B": 20
}

p1 = decisions.loc[
    decisions["review_priority"].str.startswith("P1_")
]

assert len(p1) == 153

assert p1["decision"].ne("pending").all()

temp = decision_path.with_suffix(".tmp")

decisions.to_csv(temp, index=False)
temp.replace(decision_path)

print("\nP1 INITIAL REVIEW COMPLETE")
print(p1["decision"].value_counts().to_string())

print("\nOVERALL REVIEW STATUS")
print(decisions["decision"].value_counts().to_string())

# 4. Save checkpoint

summary = {
    "cell": 60,
    "p1_initial_inspection_complete": True,
    "p1_inspected": 153,
    "accepted": 28,
    "repair_required": 20,
    "uncertain": 105,
    "critical_detected": 0,
    "pending_initial_reviews": 1174,
    "p1_final_acceptance_complete": False,
    "original_masks_modified": False,
    "mask_algorithm_frozen": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "decision_sha256": sha(decision_path),
    "next_task": "Remaining mask QA"
}

summary_path = QA / "cell60_checkpoint.json"

summary_path.write_text(
    json.dumps(summary, indent=4)
)

# 5. Immediate compact backup

run = timestamp.strftime("%Y%m%dT%H%M%S_%fZ")

backup = Path(
    f"/kaggle/working/BI-EDE_Cell60_{run}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in [decision_path, summary_path]:
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 60 COMPLETE")
print("P1 INITIAL INSPECTION: 153/153")
print("FINAL MASK ACCEPTANCE: PENDING")
print("TEST DATA: LOCKED")
