# BI-EDE | Stage 02 | Scientific Cell 78
# Consolidated Bulk Mask QA - Sheets 006-045

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")
DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

PREV = ROOT / "bulk_mask_qa/20261130T080752_371880Z"

BULK = ROOT / (
    "bulk_qa_completion/20261130T073436_226258Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "bulk_mask_qa_complete" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify previous evidence

assert DATA.exists() and REC.exists()

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

checkpoint = json.loads(
    (PREV / "checkpoint.json").read_text()
)

for name, checksum in checkpoint["artifacts"].items():
    assert sha(PREV / name) == checksum, name

ledger_path = PREV / "version_aware_mask_qa.csv"

ledger = pd.read_csv(
    ledger_path, keep_default_na=False
)

assert len(ledger) == 1327
assert ledger["review_id"].is_unique

assert ledger["candidate_decision"].value_counts().to_dict() == {
    "pending": 958,
    "A": 227,
    "D": 142
}

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

# 2. Verify original contact-sheet mapping

config = json.loads(
    (BULK / "bulk_qa_config.json").read_text()
)

worksheet_path = BULK / "bulk_review_worksheet.csv"

assert sha(worksheet_path) == config["artifacts"][
    "bulk_review_worksheet.csv"
]

worksheet = pd.read_csv(
    worksheet_path, keep_default_na=False
)

assert worksheet["review_id"].is_unique

# Verify all 40 uploaded contact sheets against
# the original Kaggle-generated contact sheets.

combined = hashlib.sha256()

for i in range(6, 46):

    name = f"contact_sheets/Pending_QA_{i:03d}.png"

    p = BULK / name

    current_hash = sha(p)

    assert current_hash == config["artifacts"][name], name

    combined.update(bytes.fromhex(current_hash))

assert combined.hexdigest() == (
    "4e57f03654fede352a5776a862461f4b9"
    "fe556c9e70c087773a982c40df1d5c6"
), "Uploaded contact-sheet identity mismatch"

print("Uploaded contact-sheet identity: PASS")
print("Verified contact sheets: 40/40")

# 3. AI-assisted visual screening decisions
# Listed positions = D (uncertain)
# Remaining inspected positions = provisional A

uncertain_positions = {
    6:  [2, 3, 7, 8, 11, 20],
    7:  [7, 8, 9, 10, 21],
    8:  [1, 12, 13, 21],
    9:  [9, 13, 18],
    10: [2, 7, 9],

    11: [4, 11, 15, 16],
    12: [1, 3, 7, 20],
    13: [1, 5, 11, 18, 21],
    14: [2, 5, 13, 16, 21, 22],
    15: [10, 11, 12, 17, 20],

    16: [7, 14, 16, 21],
    17: [8, 9, 16, 17, 22],
    18: [2, 16, 17, 18, 24],
    19: [8, 9, 12, 23],
    20: [14, 18, 19, 23],

    21: [1, 5, 9, 11, 14, 15, 16, 17, 19, 20, 22],
    22: [1, 9, 12, 16, 17, 18, 23],
    23: [7, 11, 13, 20, 22],
    24: [4, 13, 18, 20, 21],
    25: [8, 10, 13, 19],

    26: [3, 8, 12, 14, 15, 17, 18],
    27: [3, 4, 5, 7, 9, 13, 14, 18, 22],
    28: [2, 7, 8, 10, 11, 15, 17, 19],
    29: [1, 2, 9, 18, 23],
    30: [3, 4, 15, 17, 23],

    31: [1, 9, 10, 18],
    32: [1, 5, 7, 16, 24],
    33: [7, 9, 12, 14, 16, 18, 19, 21],
    34: [5, 20, 21],
    35: [4, 9, 14, 21, 23, 24],

    36: [5, 11, 15, 18, 21, 24],
    37: [3, 7, 10, 19, 20],
    38: [3, 5, 12, 18, 22],
    39: [8, 10, 13, 17, 19, 24],
    40: [14],

    41: [5, 9, 11, 22],
    42: [5, 8, 15, 17, 18, 20],
    43: [1, 7, 17, 18, 19, 24],
    44: [5, 15, 22],
    45: [5, 7, 16, 17]
}

assert set(uncertain_positions) == set(range(6, 46))

lookup = ledger.set_index(
    "review_id", verify_integrity=True
)

history = []

timestamp = datetime.now(timezone.utc).isoformat()

# 4. Record exact sheet-position decisions

for number, uncertain in uncertain_positions.items():

    name = f"Pending_QA_{number:03d}.png"

    frame = worksheet.loc[
        worksheet["sheet"].eq(name)
    ].sort_values("position")

    expected = 22 if number == 45 else 24

    assert len(frame) == expected, name

    assert frame["position"].tolist() == list(
        range(1, expected+1)
    )

    assert len(uncertain) == len(set(uncertain))

    assert set(uncertain).issubset(
        set(frame["position"])
    )

    sheet_hash = sha(BULK / "contact_sheets" / name)

    for r in frame.itertuples(index=False):

        row = lookup.loc[r.review_id]

        assert row["file_id"] == r.file_id
        assert row["candidate_decision"] == "pending"
        assert r.previous_decision == "pending"

        code = "D" if r.position in uncertain else "A"

        note = (
            "Potential residual material, complex stem, "
            "or ambiguous foreground boundary; retain "
            "for conservative resolution"
            if code == "D" else
            "Main visible leaf retained; no major mask "
            "error apparent at contact-sheet resolution"
        )

        history.append({
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": row["canonical_label"],
            "sheet": name,
            "position": int(r.position),
            "sheet_sha256": sheet_hash,
            "mask_version": row["candidate_mask_version"],
            "mask_sha256": row["candidate_mask_sha256"],
            "previous_decision": "pending",
            "new_decision": code,
            "review_notes": note,
            "reviewer": "AI_assisted_contact_sheet_review",
            "recorded_utc": timestamp
        })

history = pd.DataFrame(history)

assert len(history) == 958
assert history["review_id"].is_unique

assert set(history["review_id"]) == set(
    ledger.loc[
        ledger["candidate_decision"].eq("pending"),
        "review_id"
    ]
)

print("Exact review mapping: PASS")
print("Remaining queue coverage: PASS")

# 5. Update ledger without altering original masks

updated = ledger.copy()

for r in history.itertuples(index=False):

    idx = updated["review_id"].eq(r.review_id)

    assert idx.sum() == 1

    updated.loc[idx, "candidate_decision"] = r.new_decision

    updated.loc[idx, "candidate_reviewer"] = r.reviewer

    updated.loc[idx, "bulk_initial_review_batch"] = (
        "cell78_consolidated"
    )

    updated.loc[idx, "bulk_initial_review_notes"] = (
        r.review_notes
    )

    updated.loc[idx, "bulk_initial_review_reviewer"] = (
        r.reviewer
    )

    if r.new_decision == "D":

        updated.loc[idx, "correction_priority"] = (
            "bulk_uncertain_followup"
        )

# Verify preservation of previous 369 decisions

unchanged = ~ledger["review_id"].isin(history["review_id"])

assert unchanged.sum() == 369

pd.testing.assert_frame_equal(
    ledger.loc[unchanged].reset_index(drop=True),
    updated.loc[unchanged, ledger.columns].reset_index(drop=True)
)

assert updated["candidate_decision"].isin(["A", "D"]).all()

for col in [
    "candidate_mask_version",
    "candidate_mask_path",
    "candidate_mask_sha256"
]:
    assert updated[col].equals(ledger[col]), col

assert sha(ledger_path) == checkpoint["artifacts"][
    "version_aware_mask_qa.csv"
]

print("Previous decisions preserved: PASS")
print("Mask paths and hashes unchanged: PASS")

# 6. Consolidated results

OUT.mkdir(parents=True, exist_ok=False)

updated.to_csv(
    OUT / "version_aware_mask_qa.csv",
    index=False
)

history.to_csv(
    OUT / "bulk_review_history_cell78.csv",
    index=False
)

unresolved = updated.loc[
    updated["candidate_decision"].eq("D")
].copy()

unresolved.to_csv(
    OUT / "remaining_uncertain_masks.csv",
    index=False
)

batch_summary = pd.crosstab(
    history["sheet"],
    history["new_decision"]
).reindex(columns=["A", "D"], fill_value=0)

batch_summary.to_csv(
    OUT / "batch_review_summary.csv"
)

class_summary = pd.crosstab(
    updated["canonical_label"],
    updated["candidate_decision"]
).reindex(columns=["A", "D"], fill_value=0)

class_summary.to_csv(
    OUT / "classwise_mask_qa_summary.csv"
)

counts = updated["candidate_decision"].value_counts()

print("\nNEW BATCH SUMMARY")
print(history["new_decision"].value_counts())

print("\nFINAL INITIAL INSPECTION COVERAGE")
print("Inspected:", len(updated))
print("Pending inspection: 0")

print("\nCLASS-WISE QA STATUS")
print(class_summary.to_string())

print("\nCUMULATIVE MASK QA")
print(counts.to_string())

# Additional breakdown for efficient correction

print("\nREMAINING CORRECTION PRIORITIES")

priority = pd.crosstab(
    unresolved["canonical_label"],
    unresolved["correction_priority"]
)

print(priority.to_string())

priority.to_csv(
    OUT / "remaining_correction_priorities.csv"
)

# 7. Checkpoint

summary = {
    "cell": 78,
    "run_id": RUN,
    "reviewed_sheets": list(range(6, 46)),
    "new_initial_reviews": len(history),
    "total_review_queue": 1327,
    "unique_initially_inspected": 1327,
    "pending_initial_inspection": 0,
    "provisionally_accepted": int(counts.get("A", 0)),
    "uncertain": int(counts.get("D", 0)),
    "parent_ledger_sha256": sha(ledger_path),
    "review_method": "AI_assisted_contact_sheet_review",
    "uploaded_sheet_identity_verified": True,
    "original_masks_modified": False,
    "initial_queue_inspection_complete": True,
    "ground_truth_segmentation_available": False,
    "full_mask_qa_complete": False,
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

# 8. Verified backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell78_{RUN}.zip"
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

backup.with_suffix(".zip.sha256").write_text(
    f"{sha(backup)}  {backup.name}\n"
)

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 78 COMPLETE")
print("INITIAL QUEUE INSPECTION: 1327/1327")
print("PENDING INITIAL INSPECTION: 0")
print("UNCERTAIN MASKS:", len(unresolved))
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")
