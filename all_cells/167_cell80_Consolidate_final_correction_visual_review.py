
# BI-EDE | Stage 02 | Scientific Cell 80
# Consolidate final correction visual review

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

C79 = ROOT / (
    "final_mask_correction_candidates/"
    "20261130T082911_914579Z"
)

C78 = ROOT / (
    "bulk_mask_qa_complete/"
    "20261130T082515_521995Z"
)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()

# 1. Verify previous evidence

checkpoint_path = C79 / "checkpoint.json"
candidate_path = C79 / "correction_candidates.csv"

assert checkpoint_path.exists(), (
    "Cell 79 checkpoint missing. Restore backup first."
)

checkpoint = json.loads(
    checkpoint_path.read_text()
)

assert sha(candidate_path) == (
    "fb810045f0603843bea80afd9efc925914"
    "188fe3966a361ed89a210309e4771c"
)

assert sha(candidate_path) == checkpoint[
    "artifacts"
]["correction_candidates.csv"]

candidates = pd.read_csv(
    candidate_path, keep_default_na=False
)

assert len(candidates) == 347
assert candidates["review_id"].is_unique
assert candidates["file_id"].is_unique
assert checkpoint["previous_acceptance_count"] == 980

# Recover exact previous ledger by checksum

ledger_matches = [
    p for p in C78.rglob("*.csv")
    if sha(p) == checkpoint["parent_ledger_sha256"]
]

assert len(ledger_matches) == 1, (
    "Original Cell 78 ledger missing or ambiguous."
)

ledger_path = ledger_matches[0]

ledger = pd.read_csv(
    ledger_path, keep_default_na=False
)

assert len(ledger) == 1327
assert ledger["review_id"].is_unique

assert ledger["candidate_decision"].value_counts().to_dict() == {
    "A": 980,
    "D": 347
}

assert set(candidates["review_id"]) == set(
    ledger.loc[
        ledger["candidate_decision"].eq("D"),
        "review_id"
    ]
)

print("Previous QA evidence: PASS")

# 2. Development-only input isolation

mounted = list(
    Path("/kaggle/input/datasets").glob("*/*")
)

blocked = [
    str(p) for p in mounted
    if any(
        x in p.name.lower()
        for x in [
            "internal-test",
            "target-dataset",
            "source-dataset-raw"
        ]
    )
]

assert not blocked, blocked

print("Development-only isolation: PASS")

# 3. AI-assisted visual acceptance
# Positions are 1-based, within each sheet.
# All other positions remain uncertain.

accepted_positions = {
    1: [23],
    2: [2,5,8,9,10,11,13,14,15,17,23,24],
    3: [1,3,5,6,7,10],
    4: [2,13,18,20],
    5: [5,6,9,15,17],
    6: [2,3,10,13,14,19,20,21,22,23],
    7: [1,2,6,9,12,18,19,20,23],
    8: [1,2,4,6,7,8,11,14,15,16,17,19,20,23],
    9: [3,6,7,8,18,19,20,22,24],
    10: [3,4,5,6,10,14,17,18,19,20,22,24],
    11: [1,3,4,5,6,7,10,11,12,13,14,15,18,20,21],
    12: [1,5,7,20],
    13: [4,6,20,22],
    14: [9,18],
    15: []
}

assert sum(
    len(v) for v in accepted_positions.values()
) == 107

# 4. Verify exact contact sheet mapping

for i in range(1, 16):

    name = f"Final_Correction_{i:03d}.png"

    frame = candidates.loc[
        candidates["sheet"].eq(name)
    ].sort_values("position")

    n = 24 if i < 15 else 11

    assert len(frame) == n

    assert frame["position"].tolist() == list(
        range(1, n + 1)
    )

    assert frame["sheet_sha256"].nunique() == 1

    paths = list(C79.rglob(name))
    assert len(paths) == 1

    assert sha(paths[0]) == (
        frame["sheet_sha256"].iloc[0]
    )

    assert set(accepted_positions[i]).issubset(
        set(frame["position"])
    )

print("Contact sheet identity: 15/15 PASS")
print("Exact review mapping: PASS")

# 5. Record decisions and verify mask versions

timestamp = datetime.now(timezone.utc)
records = []

for r in candidates.itertuples(index=False):

    sheet_id = int(
        Path(r.sheet).stem.split("_")[-1]
    )

    parent = Path(r.parent_mask_path)
    candidate = Path(r.candidate_mask_path)

    assert parent.exists(), parent
    assert candidate.exists(), candidate

    assert sha(parent) == r.parent_mask_sha256
    assert sha(candidate) == r.candidate_mask_sha256

    old = ledger.loc[
        ledger["review_id"].eq(r.review_id)
    ]

    assert len(old) == 1
    assert old["file_id"].iloc[0] == r.file_id
    assert old["candidate_decision"].iloc[0] == "D"

    accepted = (
        r.position in accepted_positions[sheet_id]
    )

    decision = "A" if accepted else "D"

    note = (
        "Visible main leaf and symptom regions retained; "
        "no major residual problem detected at preview scale."
        if accepted else
        "Residual background, possible plant tissue, "
        "boundary ambiguity or insufficient visual certainty."
    )

    records.append({
        "review_id": r.review_id,
        "file_id": r.file_id,
        "canonical_label": r.canonical_label,
        "partition": r.partition,
        "sheet": r.sheet,
        "position": r.position,
        "previous_decision": "D",
        "new_decision": decision,
        "review_notes": note,
        "candidate_mask_path": str(candidate),
        "candidate_mask_sha256": r.candidate_mask_sha256,
        "parent_mask_path": str(parent),
        "parent_mask_sha256": r.parent_mask_sha256,
        "removed_pixels": r.removed_pixels,
        "reviewer": "AI_assisted_contact_sheet_review",
        "review_resolution": "contact_sheet_preview",
        "accepted_mask_path": (
            str(candidate) if accepted else ""
        ),
        "accepted_mask_sha256": (
            r.candidate_mask_sha256 if accepted else ""
        ),
        "recorded_utc": timestamp.isoformat()
    })

reviews = pd.DataFrame(records)

assert len(reviews) == 347

assert reviews["new_decision"].value_counts().to_dict() == {
    "D": 240,
    "A": 107
}

print("Parent and candidate mask hashes: PASS")

# 6. Consolidated status without overwriting history

updated = ledger.copy()

mapping = reviews.set_index(
    "review_id"
)["new_decision"]

updated["cell80_visual_decision"] = (
    updated["review_id"].map(mapping)
    .fillna(updated["candidate_decision"])
)

assert updated.loc[
    ledger["candidate_decision"].eq("A"),
    "cell80_visual_decision"
].eq("A").all()

assert updated[
    "cell80_visual_decision"
].value_counts().to_dict() == {
    "A": 1087,
    "D": 240
}

print("\nCORRECTION REVIEW SUMMARY")

print(pd.crosstab(
    reviews["canonical_label"],
    reviews["new_decision"]
))

print("\nCUMULATIVE MASK QA")

print(updated[
    "cell80_visual_decision"
].value_counts())

print("\nCLASS-WISE QA")

print(pd.crosstab(
    updated["canonical_label"],
    updated["cell80_visual_decision"]
))

# 7. Save evidence

run = timestamp.strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "correction_visual_review" / run
OUT.mkdir(parents=True, exist_ok=False)

reviews.to_csv(
    OUT / "correction_visual_decisions.csv",
    index=False
)

updated.to_csv(
    OUT / "consolidated_mask_review_ledger.csv",
    index=False
)

unresolved = reviews.loc[
    reviews["new_decision"].eq("D")
].copy()

unresolved.to_csv(
    OUT / "remaining_uncertain_masks.csv",
    index=False
)

summary = {
    "cell": 80,
    "reviewed_candidates": 347,
    "previous_accepted": 980,
    "new_provisional_acceptance": 107,
    "cumulative_provisional_acceptance": 1087,
    "remaining_uncertain": 240,
    "pending_initial_inspection": 0,
    "review_queue_size": 1327,
    "reviewer": "AI_assisted_contact_sheet_review",
    "ground_truth_segmentation_available": False,
    "original_masks_modified": False,
    "final_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "test_data_access": "locked",
    "parent_ledger_sha256": sha(ledger_path),
    "candidate_metadata_sha256": sha(candidate_path),
    "artifacts": {
        p.name: sha(p)
        for p in OUT.glob("*.csv")
    }
}

summary_path = OUT / "checkpoint.json"

summary_path.write_text(
    json.dumps(summary, indent=4)
)

# 8. Immediate verified backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell80_{run}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in OUT.iterdir():
        if p.is_file():
            z.write(p, p.name)

    z.write(
        ledger_path,
        "evidence/cell78_original_ledger.csv"
    )

    z.write(
        candidate_path,
        "evidence/cell79_correction_candidates.csv"
    )

    z.write(
        checkpoint_path,
        "evidence/cell79_checkpoint.json"
    )

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

assert sha(ledger_path) == checkpoint[
    "parent_ledger_sha256"
]

print("\nPrevious decisions preserved: PASS")
print("Output directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 80 COMPLETE")
print("CORRECTION VISUAL REVIEW: COMPLETE")
print("PROVISIONALLY ACCEPTED: 1087")
print("UNCERTAIN MASKS: 240")
print("FINAL MASK QA: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
