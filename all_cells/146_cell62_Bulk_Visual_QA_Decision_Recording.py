# BI-EDE | Stage 02 | Scientific Cell 62
# Bulk Visual QA Decision Recording

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

BULK = ROOT / (
    "bulk_visual_qa/20261130T063723_253087Z"
)

MASK_RUN = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-stage02-mask-recovery/"
    "development_masks/20261130T044749_526056Z"
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify existing evidence

decision_path = QA / "mask_review_decisions.csv"

worksheet_path = BULK / "bulk_qa_worksheet.csv"

checkpoint = json.loads(
    (BULK / "checkpoint.json").read_text()
)

assert sha(worksheet_path) == checkpoint[
    "worksheet_sha256"
]

assert sha(decision_path) == checkpoint[
    "previous_decisions_sha256"
]

worksheet = pd.read_csv(
    worksheet_path, keep_default_na=False
)

decisions = pd.read_csv(
    decision_path, keep_default_na=False
)

assert len(worksheet) == 96
assert len(decisions) == 1327

assert worksheet["review_id"].is_unique
assert decisions["review_id"].is_unique

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1174,
    "D": 105,
    "A": 28,
    "B": 20
}

print("Previous QA evidence: PASS")

# 2. Individual visual decisions
# Order: left to right, top to bottom

review_codes = {
    1: "D A A D A A D A A D D A",
    2: "A D A A A A D D A A A A",
    3: "A A A D A D D D A A A A",
    4: "A A A A A A A A D D D A",
    5: "A A A A A D A D A A D A",
    6: "A A A D A A D A D A A A",
    7: "A D A A A A D A A A A A",
    8: "A D D A A A A A A A A A"
}

uncertain_notes = {
    1: {
        1: "Detached possible plant tissue",
        4: "Pale lower boundary",
        7: "Large adjacent gray region",
        10: "Upper stem tip ambiguity",
        11: "Pale upper stem fragments"
    },
    2: {
        2: "Upper pale stem fragments",
        7: "Small detached pale speck",
        8: "Pale lower leaf boundary"
    },
    3: {
        4: "Possible incomplete pale stem",
        6: "Internal white region",
        7: "Internal pale region or hole",
        8: "Uncertain upper leaf boundary"
    },
    4: {
        9: "Internal pale gap",
        10: "Pale upper boundary",
        11: "Detached pale stem-like fragment"
    },
    5: {
        6: "Internal white spot",
        8: "Complex stem boundary",
        11: "Additional tissue near stem"
    },
    6: {
        4: "Pale upper stem fragments",
        7: "Attached pale lateral region",
        9: "Small internal pale regions"
    },
    7: {
        2: "Internal white region",
        7: "Stem-end boundary ambiguity"
    },
    8: {
        2: "Upper stem ambiguity",
        3: "Pale left stem boundary"
    }
}

# 3. Verify worksheet positions

assert set(worksheet["sheet"]) == set(range(1, 9))

new_reviews = []

for sheet_id, codes in review_codes.items():

    codes = codes.split()

    frame = worksheet.loc[
        worksheet["sheet"].eq(sheet_id)
    ].sort_values("position")

    assert len(frame) == len(codes) == 12
    assert frame["position"].tolist() == list(
        range(1, 13)
    )

    assert set(codes).issubset({"A", "D"})

    assert {
        i + 1 for i, c in enumerate(codes)
        if c == "D"
    } == set(uncertain_notes[sheet_id])

    for row, code in zip(
        frame.itertuples(index=False), codes
    ):

        note = (
            "Visible leaf structure preserved; "
            "no obvious damaging mask error"
            if code == "A"
            else uncertain_notes[sheet_id][row.position]
        )

        new_reviews.append({
            "review_id": row.review_id,
            "file_id": row.file_id,
            "decision": code,
            "note": note
        })

assert len(new_reviews) == 96

assert Counter(
    r["decision"] for r in new_reviews
) == {"A": 71, "D": 25}

print("Sheet-position decision mapping: PASS")

# 4. Record decisions

timestamp = datetime.now(timezone.utc)

for r in new_reviews:

    idx = decisions["review_id"].eq(r["review_id"])

    assert idx.sum() == 1

    assert decisions.loc[idx, "file_id"].iloc[0] == (
        r["file_id"]
    )

    assert decisions.loc[idx, "decision"].iloc[0] == (
        "pending"
    )

    decisions.loc[idx, "decision"] = r["decision"]
    decisions.loc[idx, "review_notes"] = r["note"]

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
    "pending": 1078,
    "D": 130,
    "A": 99,
    "B": 20
}

# 5. Verify random QA sample coverage

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

queue = pd.read_csv(queue_path)

assert queue["review_id"].is_unique

merged = queue[[
    "review_id",
    "file_id",
    "canonical_label",
    "random_qa_sample"
]].merge(
    decisions[["review_id", "file_id", "decision"]],
    on=["review_id", "file_id"],
    validate="one_to_one"
)

assert len(merged) == 1327

random_sample = merged.loc[
    merged["random_qa_sample"].eq(True)
].copy()

assert len(random_sample) == 90

random_sample["inspected"] = (
    random_sample["decision"].ne("pending")
)

random_summary = random_sample.groupby(
    "canonical_label"
).agg(
    required=("review_id", "count"),
    inspected=("inspected", "sum")
)

assert random_summary["required"].eq(30).all()

random_complete = bool(
    random_summary["inspected"].eq(30).all()
)

print("\nRANDOM QA COVERAGE")
print(random_summary.to_string())

print(
    "Random inspection requirement:",
    "COMPLETE" if random_complete else "PENDING"
)

print("\nRANDOM SAMPLE DECISIONS")

print(pd.crosstab(
    random_sample["canonical_label"],
    random_sample["decision"]
).to_string())

# 6. Save verified decisions

temp = decision_path.with_suffix(".tmp")

decisions.to_csv(temp, index=False)
temp.replace(decision_path)

print("\nCUMULATIVE REVIEW STATUS")
print(decisions["decision"].value_counts())

random_path = QA / "random_qa_coverage_cell62.csv"

random_summary.to_csv(random_path)

summary = {
    "cell": 62,
    "initially_inspected": 249,
    "accepted": 99,
    "repair_required": 20,
    "uncertain": 130,
    "critical_detected": 0,
    "pending_initial_reviews": 1078,
    "random_samples_required": 90,
    "random_samples_inspected": int(
        random_sample["inspected"].sum()
    ),
    "random_initial_inspection_complete": random_complete,
    "random_final_acceptance_complete": bool(
        random_sample["decision"].eq("A").all()
    ),
    "full_visual_qa_complete": False,
    "mask_algorithm_frozen": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "decision_sha256": sha(decision_path),
    "random_summary_sha256": sha(random_path)
}

summary_path = QA / "cell62_checkpoint.json"

summary_path.write_text(
    json.dumps(summary, indent=4)
)

# 7. Immediate backup

run = timestamp.strftime("%Y%m%dT%H%M%S_%fZ")

backup = Path(
    f"/kaggle/working/BI-EDE_Cell62_{run}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in [
        decision_path,
        random_path,
        summary_path
    ]:
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 62 COMPLETE")
print("BULK REVIEWS RECORDED: 96")
print("TOTAL INITIAL REVIEWS: 249")
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")
