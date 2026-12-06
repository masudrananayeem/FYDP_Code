# BI-EDE | Stage 02 | Scientific Cell 73
# Proposed Mask Eligibility Feasibility Audit

import json
import hashlib
import zipfile
import pandas as pd
import numpy as np

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

QA = ROOT / "visual_mask_qa"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "mask_eligibility_feasibility" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify previous evidence

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

qa_report = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

manifest_path = DATA / "manifest.csv"
queue_path = MASK_RUN / "prioritized_review_queue.csv"
decision_path = QA / "mask_review_decisions.csv"

assert sha(manifest_path) == report[
    "development_manifest_sha256"
]

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

assert sha(decision_path) == qa_report[
    "decision_sha256"
]

manifest = pd.read_csv(manifest_path)
queue = pd.read_csv(queue_path)
decisions = pd.read_csv(decision_path)

assert len(manifest) == 2504
assert len(queue) == 1327
assert len(decisions) == 1327

assert manifest["file_id"].is_unique
assert queue["file_id"].is_unique
assert decisions["file_id"].is_unique

assert set(queue["file_id"]) == set(decisions["file_id"])
assert set(queue["file_id"]).issubset(manifest["file_id"])

assert decisions["decision"].value_counts().to_dict() == {
    "pending": 1078,
    "D": 117,
    "A": 111,
    "B": 21
}

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

# 2. Construct candidate eligibility metadata

audit = manifest[
    [
        "file_id",
        "class_id",
        "canonical_label",
        "proposed_split",
        "conservative_split_group"
    ]
].merge(
    decisions[["file_id", "decision"]],
    on="file_id",
    how="left",
    validate="one_to_one"
)

audit["decision"] = audit["decision"].fillna(
    "outside_review_queue"
)

audit["proposed_mask_candidate"] = audit[
    "decision"
].isin(["A", "outside_review_queue"])

audit["proposed_action"] = np.where(
    audit["proposed_mask_candidate"],
    "background_candidate",
    "standard_fallback"
)

audit["eligibility_basis"] = audit["decision"].map({
    "A": "AI_assisted_visual_acceptance",
    "B": "repair_required",
    "D": "unresolved_uncertainty",
    "pending": "not_visually_inspected",
    "outside_review_queue": "outside_original_review_queue"
})

assert len(audit) == 2504

assert audit["decision"].eq(
    "outside_review_queue"
).sum() == 1177

assert audit["eligibility_basis"].notna().all()

# 3. Class-wise and partition-wise coverage

summary = audit.groupby(
    ["proposed_split", "canonical_label"]
).agg(
    total_images=("file_id", "count"),
    candidate_images=("proposed_mask_candidate", "sum"),
    visually_accepted=(
        "decision", lambda x: x.eq("A").sum()
    ),
    automated_only_candidates=(
        "decision",
        lambda x: x.eq("outside_review_queue").sum()
    )
).reset_index()

summary["fallback_images"] = (
    summary["total_images"]
    - summary["candidate_images"]
)

summary["candidate_coverage_pct"] = (
    100 * summary["candidate_images"]
    / summary["total_images"]
)

print("\nPROPOSED ELIGIBILITY BY CLASS AND PARTITION")
print(summary.round(2).to_string(index=False))

partition_summary = audit.groupby(
    "proposed_split"
).agg(
    total_images=("file_id", "count"),
    candidate_images=("proposed_mask_candidate", "sum")
)

partition_summary["fallback_images"] = (
    partition_summary["total_images"]
    - partition_summary["candidate_images"]
)

partition_summary["coverage_pct"] = (
    100 * partition_summary["candidate_images"]
    / partition_summary["total_images"]
)

print("\nPARTITION COVERAGE")
print(partition_summary.round(2).to_string())

# 4. Assess class differences in coverage

coverage_gap = summary.groupby(
    "proposed_split"
)["candidate_coverage_pct"].agg(
    ["min", "max"]
)

coverage_gap["gap_percentage_points"] = (
    coverage_gap["max"] - coverage_gap["min"]
)

print("\nCLASS COVERAGE GAPS")
print(coverage_gap.round(2).to_string())

# 5. Challenge cohort feasibility

challenge = summary.loc[
    summary["proposed_split"].isin(
        ["selection", "fusion"]
    )
].copy()

challenge["candidate_variants"] = (
    3 * challenge["candidate_images"]
)

print("\nPROPOSED CHALLENGE COHORT")
print(
    challenge[
        [
            "proposed_split",
            "canonical_label",
            "total_images",
            "candidate_images",
            "candidate_variants",
            "candidate_coverage_pct"
        ]
    ].round(2).to_string(index=False)
)

# 6. Save feasibility results

OUT.mkdir(parents=True, exist_ok=False)

audit.to_csv(
    OUT / "proposed_mask_eligibility.csv", index=False
)

summary.to_csv(
    OUT / "class_partition_coverage.csv", index=False
)

partition_summary.to_csv(
    OUT / "partition_coverage.csv"
)

coverage_gap.to_csv(
    OUT / "class_coverage_gaps.csv"
)

challenge.to_csv(
    OUT / "challenge_feasibility.csv", index=False
)

config = {
    "cell": 73,
    "run_id": RUN,
    "proposed_amendment": 10,
    "amendment_status": "not_yet_approved",
    "total_images": len(audit),
    "candidate_images": int(
        audit["proposed_mask_candidate"].sum()
    ),
    "fallback_images": int(
        (~audit["proposed_mask_candidate"]).sum()
    ),
    "outside_queue_not_visually_verified": True,
    "original_split_modified": False,
    "original_masks_modified": False,
    "source_images_opened": 0,
    "target_images_opened": 0,
    "internal_test_images_opened": 0,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "artifacts": {
        p.name: sha(p)
        for p in OUT.iterdir()
        if p.is_file()
    }
}

(OUT / "eligibility_feasibility_report.json").write_text(
    json.dumps(config, indent=4)
)

# 7. Immediate verified backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell73_{RUN}.zip"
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

print("\nTOTAL CANDIDATE IMAGES:",
      config["candidate_images"])

print("TOTAL FALLBACK IMAGES:",
      config["fallback_images"])

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 73 COMPLETE")
print("FEASIBILITY AUDIT: COMPLETE")
print("AMENDMENT 10: PROPOSED ONLY")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
