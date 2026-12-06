# BI-EDE | Stage 02 | Scientific Cell 64
# Record Random Mask Reinspection Results

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

FOCUSED = ROOT / (
    "random_focused_qa/20261130T064623_255101Z"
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

worksheet_path = FOCUSED / "reinspection_worksheet.csv"

checkpoint = json.loads(
    (FOCUSED / "checkpoint.json").read_text()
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

assert len(worksheet) == 30
assert len(decisions) == 1327

assert worksheet["review_id"].is_unique
assert decisions["review_id"].is_unique

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1078,
    "D": 130,
    "A": 99,
    "B": 20
}

print("Previous QA evidence: PASS")

# 2. Zoomed visual review decisions
# Each sheet: top to bottom

reviews = {
    1: [
        ("A", "Visible additional plant tissue retained"),
        ("B", "Residual background below leaf"),
        ("D", "Pale lower boundary remains ambiguous"),
        ("D", "Adjacent gray region may include plant tissue"),
        ("A", "Internal pale spot retained")
    ],
    2: [
        ("A", "Visible stem and leaf preserved"),
        ("D", "Upper pale boundary remains ambiguous"),
        ("D", "Complex gray region near stem"),
        ("D", "Pale stem and detached fragments"),
        ("B", "Small detached background speck")
    ],
    3: [
        ("D", "Upper folded tissue and pale boundary"),
        ("D", "Lower gray boundary remains ambiguous"),
        ("D", "Additional tissue and pale stem-base region"),
        ("D", "Possible incomplete pale stem tip"),
        ("D", "Uncertain upper stem region")
    ],
    4: [
        ("D", "Upper pale fragments remain ambiguous"),
        ("A", "Internal white region preserved"),
        ("A", "Internal pale region and leaf preserved"),
        ("B", "Large detached gray background remnant"),
        ("A", "Visible pale and necrotic regions preserved")
    ],
    5: [
        ("A", "Visible leaf and stem structure preserved"),
        ("D", "Attached pale lateral region"),
        ("A", "Internal pale regions visibly retained"),
        ("A", "Internal pale gap retained"),
        ("A", "Pale upper stem region visibly retained")
    ],
    6: [
        ("D", "Detached pale stem-like fragment"),
        ("A", "Internal white region preserved"),
        ("D", "Upper stem and attached pale region"),
        ("B", "Small detached gray background remnant"),
        ("A", "Visible upper and lower stems preserved")
    ]
}

# 3. Validate exact worksheet mapping

expected_ids = {
    1: "0153 0155 0189 0258 0274",
    2: "0275 0294 0350 0353 0408",
    3: "0424 0427 0466 0591 0599",
    4: "0608 0610 0614 0629 0640",
    5: "0669 0673 0680 0987 0997",
    6: "1040 1045 1099 1104 1140"
}

timestamp = datetime.now(timezone.utc)

history = []

for sheet_id, entries in reviews.items():

    frame = worksheet.loc[
        worksheet["sheet"].eq(sheet_id)
    ].sort_values("position")

    assert len(frame) == len(entries) == 5

    assert frame["position"].tolist() == [
        1, 2, 3, 4, 5
    ]

    assert frame["review_id"].tolist() == [
        "MASKQA_" + k
        for k in expected_ids[sheet_id].split()
    ]

    for r, (code, note) in zip(
        frame.itertuples(index=False), entries
    ):

        idx = decisions["review_id"].eq(r.review_id)

        assert idx.sum() == 1

        old = decisions.loc[idx, "decision"].iloc[0]

        assert old == r.previous_decision
        assert old in ["B", "D"]

        assert decisions.loc[idx, "file_id"].iloc[0] == (
            r.file_id
        )

        history.append({
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "previous_decision": old,
            "previous_notes": r.previous_notes,
            "reinspection_decision": code,
            "reinspection_notes": note,
            "mask_sha256": r.mask_sha256,
            "mask_version": "original",
            "reviewer": "AI_assisted_zoomed_review",
            "recorded_utc": timestamp.isoformat()
        })

        decisions.loc[idx, "decision"] = code
        decisions.loc[idx, "review_notes"] = note
        decisions.loc[idx, "reviewer"] = (
            "AI_assisted_zoomed_review"
        )
        decisions.loc[idx, "record_origin"] = (
            "focused_random_reinspection"
        )
        decisions.loc[idx, "recorded_utc"] = (
            timestamp.isoformat()
        )

assert len(history) == 30

assert Counter(
    r["reinspection_decision"] for r in history
) == {
    "A": 12,
    "B": 4,
    "D": 14
}

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1078,
    "D": 117,
    "A": 111,
    "B": 21
}

print("Reinspection mapping: PASS")

# 4. Verify random sample results

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

queue = pd.read_csv(queue_path)

random_sample = queue.loc[
    queue["random_qa_sample"].eq(True),
    ["review_id", "file_id", "canonical_label"]
].merge(
    decisions[["review_id", "file_id", "decision"]],
    on=["review_id", "file_id"],
    validate="one_to_one"
)

assert len(random_sample) == 90

random_summary = pd.crosstab(
    random_sample["canonical_label"],
    random_sample["decision"]
).reindex(columns=["A", "B", "D"], fill_value=0)

assert random_summary.sum(axis=1).eq(30).all()

assert random_summary.sum().to_dict() == {
    "A": 72,
    "B": 4,
    "D": 14
}

assert random_summary.loc["Healthy"].tolist() == [20, 2, 8]
assert random_summary.loc["Fungal"].tolist() == [25, 1, 4]
assert random_summary.loc["Mosaic Virus"].tolist() == [27, 1, 2]

print("\nUPDATED RANDOM SAMPLE QA")
print(random_summary.to_string())

print("\nRandom visually accepted: 72/90")
print("Random unresolved: 18/90")

# 5. Save previous and updated decisions

history_path = QA / "random_reinspection_history.csv"

pd.DataFrame(history).to_csv(
    history_path, index=False
)

random_path = QA / "random_qa_summary_cell64.csv"

random_summary.to_csv(random_path)

temp = decision_path.with_suffix(".tmp")

decisions.to_csv(temp, index=False)
temp.replace(decision_path)

summary = {
    "cell": 64,
    "initially_inspected": 249,
    "reinspected_random_masks": 30,
    "accepted": 111,
    "repair_required": 21,
    "uncertain": 117,
    "pending_initial_reviews": 1078,
    "random_sample_size": 90,
    "random_initial_accepted": 60,
    "random_reinspection_accepted_total": 72,
    "random_repair_required": 4,
    "random_uncertain": 14,
    "random_visual_acceptance_fraction": 0.8,
    "original_masks_modified": False,
    "ground_truth_segmentation_available": False,
    "full_visual_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "decision_sha256": sha(decision_path),
    "history_sha256": sha(history_path),
    "random_summary_sha256": sha(random_path)
}

summary_path = QA / "cell64_checkpoint.json"

summary_path.write_text(
    json.dumps(summary, indent=4)
)

print("\nCUMULATIVE QA STATUS")
print(decisions["decision"].value_counts())

# 6. Immediate compact backup

run = timestamp.strftime("%Y%m%dT%H%M%S_%fZ")

backup = Path(
    f"/kaggle/working/BI-EDE_Cell64_{run}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in [
        decision_path,
        history_path,
        random_path,
        summary_path
    ]:
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 64 COMPLETE")
print("RANDOM REINSPECTION: COMPLETE")
print("RANDOM ACCEPTANCE: 72/90")
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")
