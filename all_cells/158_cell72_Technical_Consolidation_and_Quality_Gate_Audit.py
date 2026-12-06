
# BI-EDE | Stage 02 | Scientific Cell 72
# Technical Consolidation and Quality Gate Audit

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

QA = ROOT / "visual_mask_qa"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "technical_closeout" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Input isolation

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

print("Development-only isolation: PASS")

# 2. Verify previous evidence

evidence = [
    (
        "augmentation_pilot/20261130T070954_016438Z",
        "augmentation_candidate_config.json",
        {
            "augmentation_candidate.py": "module_sha256",
            "augmentation_pilot_results.csv": "results_sha256",
            "class_weights.csv": "class_weights_sha256"
        }
    ),
    (
        "dataset_pipeline/20261130T071428_954383Z",
        "pipeline_tests.json",
        {
            "dataset_pipeline.py": "pipeline_sha256"
        }
    ),
    (
        "challenge_validation/20261130T072000_484563Z",
        "challenge_config.json",
        {
            "challenge_pipeline.py": "module_sha256",
            "challenge_variant_manifest.csv": "schedule_sha256",
            "challenge_smoke_tests.csv": "smoke_tests_sha256"
        }
    ),
    (
        "t4_strong_augmentation/20261130T072345_088431Z",
        "t4_candidate_config.json",
        {
            "t4_augmentation_candidate.py": "module_sha256",
            "t4_pilot_results.csv": "results_sha256"
        }
    )
]

verified = []

for folder, config_name, artifacts in evidence:

    directory = ROOT / folder

    config_path = directory / config_name

    config = json.loads(config_path.read_text())

    verified.append(config_path)

    for filename, checksum_key in artifacts.items():

        path = directory / filename

        assert sha(path) == config[checksum_key], (
            f"Checksum mismatch: {filename}"
        )

        verified.append(path)

print("Pipeline evidence integrity: PASS")

# 3. Verify T4 results

T4 = ROOT / (
    "t4_strong_augmentation/20261130T072345_088431Z"
)

results = pd.read_csv(T4 / "t4_pilot_results.csv")

assert len(results) == 24

assert results["file_id"].nunique() == 12

assert results.groupby(
    "file_id"
).size().eq(2).all()

assert results["partition"].eq("train").all()

assert results["finite_tensor"].all()
assert results["deterministic_replay"].all()

assert not results["mask_used"].any()
assert not results["background_replaced"].any()

print("T4 numerical evidence: PASS")

# 4. Record AI-assisted contact-sheet review

OUT.mkdir(parents=True, exist_ok=False)

visual = results[
    [
        "file_id", "canonical_label",
        "view_id", "selected_operations",
        "clipped_channel_fraction"
    ]
].copy()

visual["reviewer"] = "AI_assisted_contact_sheet_review"

visual["major_visible_lesion_loss"] = "none_detected"

visual["decision"] = "provisional_pilot_acceptance"

visual["review_limitation"] = (
    "Contact-sheet resolution; "
    "fine detail and tissue-specific clipping "
    "not quantitatively validated"
)

visual_path = OUT / "t4_visual_review.csv"

visual.to_csv(visual_path, index=False)

print("\nT4 VISUAL REVIEW")
print("Reviewed images: 12")
print("Reviewed augmented views: 24")
print("Major visible lesion removal: NONE DETECTED")
print("Acceptance: PROVISIONAL")

# 5. Verify mask QA status

qa_path = QA / "cell64_checkpoint.json"

qa_report = json.loads(qa_path.read_text())

decision_path = QA / "mask_review_decisions.csv"

assert sha(decision_path) == qa_report[
    "decision_sha256"
]

decisions = pd.read_csv(decision_path)

counts = decisions["decision"].value_counts()

assert counts.to_dict() == {
    "pending": 1078,
    "D": 117,
    "A": 111,
    "B": 21
}

inspected = int(counts["A"] + counts["B"] + counts["D"])

unresolved = int(counts["B"] + counts["D"])

print("\nMASK QA STATUS")
print("Total review queue:", len(decisions))
print("Initially inspected:", inspected)
print("Accepted:", int(counts["A"]))
print("Unresolved inspected masks:", unresolved)
print("Pending inspection:", int(counts["pending"]))

verified.extend([qa_path, decision_path])

# 6. Record actual quality gate status

gates = pd.DataFrame([
    {
        "requirement": "Final resolution and lesion visibility",
        "status": "PENDING",
        "reason": "Prespecified resolution pilot remains"
    },
    {
        "requirement": "Mask inspection and error resolution",
        "status": "NOT_PASSED",
        "reason": "1078 pending inspections; 138 unresolved"
    },
    {
        "requirement": "Independent background banks",
        "status": "TECHNICAL_PASS",
        "reason": "Disjoint assets and provenance recorded"
    },
    {
        "requirement": "Deterministic clean evaluation",
        "status": "PILOT_PASS",
        "reason": "Selection and fusion smoke tests passed"
    },
    {
        "requirement": "Paired geometry and labels",
        "status": "PILOT_PASS",
        "reason": "Nine accepted training images tested"
    },
    {
        "requirement": "Mask halo audit",
        "status": "NOT_PASSED",
        "reason": "Residual white fringes remain"
    },
    {
        "requirement": "Independent challenge pipeline",
        "status": "PILOT_PASS",
        "reason": "15 of 2043 planned variants tested"
    },
    {
        "requirement": "T4 augmentation safety",
        "status": "PROVISIONAL",
        "reason": "24 views reviewed; no obvious major lesion loss"
    }
])

gate_path = OUT / "stage02_quality_gate.csv"

gates.to_csv(gate_path, index=False)

print("\nSTAGE 02 QUALITY GATE")
print(gates.to_string(index=False))

# 7. Technical consolidation record

summary = {
    "cell": 72,
    "run_id": RUN,
    "technical_preparation_consolidated": True,
    "development_images": 2504,
    "generated_masks": 2504,
    "mask_review_queue": len(decisions),
    "mask_initial_inspections": inspected,
    "mask_accepted": int(counts["A"]),
    "mask_unresolved": unresolved,
    "mask_pending": int(counts["pending"]),
    "random_masks_reviewed": 90,
    "random_masks_accepted": 72,
    "random_visual_acceptance": 0.8,
    "t4_visual_review_complete_for_pilot": True,
    "t4_final_policy_frozen": False,
    "full_mask_qa_complete": False,
    "halo_audit_passed": False,
    "challenge_pipeline_frozen": False,
    "final_resolution_frozen": False,
    "stage02_quality_gate_passed": False,
    "stage03_authorized": False,
    "definitive_training_authorized": False,
    "new_model_training_performed": False,
    "test_data_access": "locked",
    "review_origin": "AI_assisted_visual_review",
    "verified_artifacts": {
        str(p.relative_to(ROOT)): sha(p)
        for p in verified
    },
    "t4_visual_review_sha256": sha(visual_path),
    "quality_gate_sha256": sha(gate_path)
}

summary_path = OUT / "stage02_technical_consolidation.json"

summary_path.write_text(
    json.dumps(summary, indent=4)
)

# 8. Compact recovery archive

backup = Path(
    f"/kaggle/working/BI-EDE_Cell72_{RUN}.zip"
)

files = sorted(set(
    verified + [visual_path, gate_path, summary_path]
))

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in files:

        z.write(p, p.relative_to(ROOT))

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in files:

        name = str(p.relative_to(ROOT))

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == sha(p)

print("\nBackup:", backup)
print("Archived files:", len(files))
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 72 COMPLETE")
print("STAGE 02 TECHNICAL CONSOLIDATION: COMPLETE")
print("SCIENTIFIC QUALITY GATE: NOT PASSED")
print("STAGE 03: NOT YET AUTHORIZED")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
