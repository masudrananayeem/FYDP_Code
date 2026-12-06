# BI-EDE | Stage 02 | Scientific Cell 76
# Consolidated Mask Reinspection and Version Tracking

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

PREV = ROOT / (
    "selective_mask_correction/20261130T075148_394173Z"
)

BULK = ROOT / (
    "bulk_qa_completion/20261130T073436_226258Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "consolidated_mask_qa" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Verify existing evidence
# ==========================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

decision_path = QA / "mask_review_decisions.csv"

old_checkpoint = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

assert sha(decision_path) == (
    old_checkpoint["decision_sha256"]
)

checkpoint = json.loads(
    (PREV / "checkpoint.json").read_text()
)

for name, checksum in checkpoint["artifacts"].items():
    assert sha(PREV / name) == checksum, name

decisions = pd.read_csv(
    decision_path,
    keep_default_na=False
)

corrections = pd.read_csv(
    PREV / "selective_correction_results.csv"
)

assert len(decisions) == 1327
assert len(corrections) == 21

assert decisions["review_id"].is_unique
assert corrections["review_id"].is_unique

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1078,
    "D": 117,
    "A": 111,
    "B": 21
}

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

# ==========================================
# 2. Corrected candidate decisions
# ==========================================

accepted_corrected = {
    "0001", "0050", "0187", "0201",
    "0384", "0408", "0411", "0117",
    "0455", "0460", "0541", "0909",
    "1032", "1104"
}

uncertain_corrected = {
    "0155", "0199", "0211", "0453",
    "0629", "1037", "1041"
}

assert len(accepted_corrected) == 14
assert len(uncertain_corrected) == 7

assert not accepted_corrected & uncertain_corrected

assert {
    "MASKQA_" + k
    for k in accepted_corrected | uncertain_corrected
} == set(corrections["review_id"])

assert set(corrections["review_id"]) == set(
    decisions.loc[
        decisions["decision"].eq("B"),
        "review_id"
    ]
)

# ==========================================
# 3. Reinspect 117 uncertain masks
# Exact IDs from five supplied sheets
# ==========================================

sheet_ids = {
    1: """
    0133 0134 0044 0137 0140 0147
    0154 0179 0184 0189 0200 0210
    0064 0220 0222 0224 0008 0230
    0235 0258 0015 0271 0080 0082
    """,

    2: """
    0283 0294 0295 0304 0019 0332
    0350 0353 0365 0369 0382 0031
    0412 0103 0417 0419 0422 0424
    0427 0429 0437 0451 0462 0466
    """,

    3: """
    0471 0473 0043 0127 0493 0547
    0527 0586 0591 0593 0595 0599
    0608 0627 0631 0632 0641 0653
    0654 0538 0515 0673 0695 0896
    """,

    4: """
    0917 0918 0928 0955 0963 0964
    0986 0991 0779 0782 1005 1008
    0710 1040 0717 1080 1088 1099
    1103 0808 1115 0813 1131 0819
    """,

    5: """
    0823 1156 0827 1183 1191 1199
    1201 1209 1217 1218 0847 1238
    0741 0746 1280 1288 1290 1291
    1315 1320 1327
    """
}

reviewed_ids = [
    "MASKQA_" + k
    for values in sheet_ids.values()
    for k in values.split()
]

assert len(reviewed_ids) == 117
assert len(set(reviewed_ids)) == 117

expected_d = set(
    decisions.loc[
        decisions["decision"].eq("D"),
        "review_id"
    ]
)

assert set(reviewed_ids) == expected_d, {
    "missing": sorted(expected_d - set(reviewed_ids)),
    "unexpected": sorted(set(reviewed_ids) - expected_d)
}

accepted_original = {
    "0133": "Visible leaf and clipped stem retained",
    "0295": "Leaf outline and internal pale regions retained",
    "0493": "Small leaf structure visibly preserved",
    "0641": "Small leaf and visible stem preserved",
    "0653": "Leaf and visible lower plant tissue retained",
    "0695": "Leaf and edge-contact stem retained",
    "0717": "Visible main and adjacent plant tissue retained",
    "1131": "Leaf and additional stem tissue retained"
}

assert {
    "MASKQA_" + k for k in accepted_original
}.issubset(expected_d)

# Prioritize substantial visible contamination.
# These are NOT automatically removed.

priority_residuals = {
    "0283", "0258", "0332", "0350",
    "0437", "0473", "0654", "0515",
    "0673", "0964", "0986", "1008",
    "1103", "0823", "1183", "1238",
    "0746", "1288"
}

uncertain_notes = {
    "0155": "Residual pale region near lower leaf",
    "0199": "Detached possible stem preserved",
    "0211": "Detached possible plant tissue preserved",
    "0453": "Large remnant removed; stem boundary uncertain",
    "0629": "Large remnant removed; possible tissue preserved",
    "1037": "Blue region mostly removed; residual outline",
    "1041": "Pale region adjacent to lower stem"
}

print("Exact reinspection ID mapping: PASS")

# ==========================================
# 4. Version-aware QA ledger
# ==========================================

ledger = decisions.copy()

ledger["previous_decision"] = ledger["decision"]
ledger["candidate_decision"] = ledger["decision"]
ledger["candidate_mask_version"] = "original"
ledger["candidate_mask_path"] = ""
ledger["candidate_mask_sha256"] = ""
ledger["reinspection_notes"] = ""
ledger["reinspection_performed"] = False
ledger["correction_priority"] = ""
ledger["candidate_reviewer"] = ""

for r in corrections.itertuples(index=False):

    rid = r.review_id
    key = rid.replace("MASKQA_", "")

    idx = ledger["review_id"].eq(rid)

    assert idx.sum() == 1
    assert ledger.loc[idx, "file_id"].iloc[0] == r.file_id

    mask_path = PREV / r.corrected_candidate_path

    assert sha(mask_path) == r.corrected_candidate_sha256

    ledger.loc[idx, "candidate_mask_version"] = (
        "cell75_corrected_candidate"
    )

    ledger.loc[idx, "candidate_mask_path"] = str(mask_path)

    ledger.loc[idx, "candidate_mask_sha256"] = (
        r.corrected_candidate_sha256
    )

    ledger.loc[idx, "reinspection_performed"] = True

    ledger.loc[idx, "candidate_reviewer"] = (
        "AI_assisted_contact_sheet_review"
    )

    if key in accepted_corrected:

        ledger.loc[idx, "candidate_decision"] = "A"

        ledger.loc[idx, "reinspection_notes"] = (
            "Provisional preview acceptance; "
            "main visible leaf retained"
        )

    else:

        ledger.loc[idx, "candidate_decision"] = "D"

        ledger.loc[idx, "reinspection_notes"] = (
            uncertain_notes[key]
        )

        ledger.loc[idx, "correction_priority"] = (
            "focused_followup"
        )

for rid in reviewed_ids:

    key = rid.replace("MASKQA_", "")

    idx = ledger["review_id"].eq(rid)

    assert idx.sum() == 1

    ledger.loc[idx, "reinspection_performed"] = True

    ledger.loc[idx, "candidate_reviewer"] = (
        "AI_assisted_contact_sheet_review"
    )

    if key in accepted_original:

        ledger.loc[idx, "candidate_decision"] = "A"

        ledger.loc[idx, "reinspection_notes"] = (
            accepted_original[key]
        )

    else:

        ledger.loc[idx, "candidate_decision"] = "D"

        if key in priority_residuals:

            ledger.loc[idx, "correction_priority"] = (
                "substantial_residual_review"
            )

            ledger.loc[idx, "reinspection_notes"] = (
                "Visible residual or complex boundary; "
                "targeted correction required"
            )

        else:

            ledger.loc[idx, "correction_priority"] = (
                "conservative_preservation"
            )

            ledger.loc[idx, "reinspection_notes"] = (
                "Boundary or plant tissue remains uncertain; "
                "no automatic removal authorized"
            )

assert ledger["reinspection_performed"].sum() == 138

assert ledger["candidate_decision"].value_counts().to_dict() == {
    "pending": 1078,
    "A": 133,
    "D": 116
}

# ==========================================
# 5. Save consolidated evidence
# ==========================================

OUT.mkdir(parents=True, exist_ok=False)

ledger_path = OUT / "version_aware_mask_qa.csv"

ledger.to_csv(ledger_path, index=False)

unresolved = ledger.loc[
    ledger["candidate_decision"].eq("D")
].copy()

unresolved.to_csv(
    OUT / "remaining_uncertain_masks.csv",
    index=False
)

pending = ledger.loc[
    ledger["candidate_decision"].eq("pending")
].copy()

pending.to_csv(
    OUT / "pending_initial_reviews.csv",
    index=False
)

priority = ledger.loc[
    ledger["correction_priority"].eq(
        "substantial_residual_review"
    )
].copy()

priority.to_csv(
    OUT / "priority_residual_cases.csv",
    index=False
)

print("\nCORRECTED CANDIDATES")

print("Provisional acceptance:", len(accepted_corrected))
print("Uncertain:", len(uncertain_corrected))

print("\nUNCERTAIN MASK REINSPECTION")

print("Reinspected:", len(reviewed_ids))
print("Provisional acceptance:", len(accepted_original))

print("\nCONSOLIDATED CANDIDATE STATUS")

print(ledger["candidate_decision"].value_counts())

print("\nREMAINING CORRECTION PRIORITIES")

print(unresolved["correction_priority"].value_counts())

# Original review ledger must remain unchanged.

assert sha(decision_path) == (
    old_checkpoint["decision_sha256"]
)

# ==========================================
# 6. Locate remaining bulk review sheets
# ==========================================

sheets = sorted(
    BULK.rglob("Pending_QA_*.png")
)

assert len(sheets) == 45

print("\nNEXT BULK REVIEW BATCH")

for p in sheets[:5]:
    print(p)

# ==========================================
# 7. Verified checkpoint and backup
# ==========================================

summary = {
    "cell": 76,
    "run_id": RUN,
    "total_review_queue": 1327,
    "unique_initially_inspected": 249,
    "reinspection_cases": 138,
    "corrected_candidate_preview_accepted": 14,
    "original_mask_reinspection_accepted": 8,
    "provisionally_accepted_total": 133,
    "uncertain_total": 116,
    "pending_initial_inspection": 1078,
    "pending_contact_sheets": 45,
    "original_ledger_sha256": sha(decision_path),
    "cell75_checkpoint_sha256": sha(
        PREV / "checkpoint.json"
    ),
    "original_masks_modified": False,
    "original_ledger_modified": False,
    "full_visual_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "test_data_access": "locked",
    "artifacts": {
        p.name: sha(p)
        for p in OUT.iterdir()
        if p.is_file()
    }
}

(OUT / "checkpoint.json").write_text(
    json.dumps(summary, indent=4)
)

backup = Path(
    f"/kaggle/working/BI-EDE_Cell76_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in OUT.iterdir():

        assert hashlib.sha256(
            z.read(p.name)
        ).hexdigest() == sha(p)

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 76 COMPLETE")
print("REINSPECTION DECISIONS: CONSOLIDATED")
print("ORIGINAL MASKS: UNCHANGED")
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")
