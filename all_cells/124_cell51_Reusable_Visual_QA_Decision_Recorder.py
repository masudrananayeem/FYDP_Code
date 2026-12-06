
# BI-EDE | Scientific Cell 51
# Reusable Visual QA Decision Recorder

import pandas as pd
import hashlib
import zipfile

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

decision_path = QA / "mask_review_decisions.csv"

def save_mask_reviews(reviews, priority, batch):

    decisions = pd.read_csv(
        decision_path,
        keep_default_na=False
    )

    assert len(decisions) == 1327
    assert decisions["review_id"].is_unique

    # Verify review IDs against the displayed batch

    subset = queue.loc[
        queue["review_priority"]
        .str.startswith(priority + "_")
    ].sort_values("review_order")

    frame = subset.iloc[
        (batch - 1) * 8:batch * 8
    ]

    assert set(reviews) == set(frame["review_id"])

    timestamp = datetime.now(timezone.utc)

    if "reviewed_utc" not in decisions.columns:
        decisions["reviewed_utc"] = ""

    for review_id, (decision, note) in reviews.items():

        assert decision in ["A", "B", "C", "D"]

        idx = decisions["review_id"].eq(review_id)

        assert idx.sum() == 1

        existing = decisions.loc[
            idx, "decision"
        ].iloc[0]

        assert existing in ["pending", decision]

        decisions.loc[idx, "decision"] = decision
        decisions.loc[idx, "review_notes"] = note

        decisions.loc[idx, "reviewer"] = (
            "AI_assisted_contact_sheet_review"
        )

        decisions.loc[idx, "reviewed_utc"] = (
            timestamp.isoformat()
        )

    temp = decision_path.with_suffix(".tmp")

    decisions.to_csv(temp, index=False)
    temp.replace(decision_path)

    saved = pd.read_csv(
        decision_path,
        keep_default_na=False
    )

    assert len(saved) == 1327

    print("Review decisions saved: PASS")

    print("\nCUMULATIVE REVIEW SUMMARY")
    print(saved["decision"].value_counts().to_string())

    reviewed = int(
        saved["decision"].ne("pending").sum()
    )

    print("\nReviewed:", reviewed, "/ 1327")
    print("Pending:", 1327 - reviewed)

    run = timestamp.strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    backup = Path(
        f"/kaggle/working/"
        f"BI-EDE_VisualQA_{priority}_Batch{batch:03d}_{run}.zip"
    )

    with zipfile.ZipFile(
        backup, "x", zipfile.ZIP_DEFLATED
    ) as z:

        for path in sorted(QA.rglob("*")):

            if path.is_file():
                z.write(path, path.relative_to(QA))

    with zipfile.ZipFile(backup) as z:
        assert z.testzip() is None

    print("\nBackup:", backup)

    print(
        "SHA256:",
        hashlib.sha256(backup.read_bytes()).hexdigest()
    )

    print("Backup integrity: PASS")

# Verify previous batch was recorded

previous = pd.read_csv(
    decision_path,
    keep_default_na=False
)

assert previous["decision"].ne("pending").sum() == 8

# P1 Batch 02 decisions

reviews = {
    "MASKQA_0155": (
        "B", "Residual background below leaf"
    ),

    "MASKQA_0179": (
        "D", "Stem and detached fragment ambiguity"
    ),

    "MASKQA_0184": (
        "D", "Detached brown fragment may be plant tissue"
    ),

    "MASKQA_0187": (
        "B", "Detached background remnant above leaf"
    ),

    "MASKQA_0199": (
        "B", "Detached pale fragment above leaf"
    ),

    "MASKQA_0200": (
        "D", "Uncertain stem boundary"
    ),

    "MASKQA_0201": (
        "B", "Small detached remnants beside stem"
    ),

    "MASKQA_0210": (
        "D", "Uncertain pale upper boundary"
    )
}

save_mask_reviews(
    reviews,
    priority="P1",
    batch=2
)

show_mask_batch(
    priority="P1",
    batch=3,
    batch_size=8
)

print("\nSTATUS: CELL 51 COMPLETE")
