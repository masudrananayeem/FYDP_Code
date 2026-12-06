
# BI-EDE | Stage 01 | Scientific Cell 38
# Protocol Amendment Approval Record

import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

OUT = Path(
    "/kaggle/working/BI-EDE_Research/protocol"
)

draft_path = OUT / "research_protocol_v2_2_draft.json"

protocol = json.loads(draft_path.read_text())

integrity = json.loads(
    (OUT / "protocol_draft_integrity.json").read_text()
)

for name, digest in integrity["artifacts"].items():
    assert hashlib.sha256(
        (OUT / name).read_bytes()
    ).hexdigest() == digest

print("Previous protocol integrity: PASS")

approval = {
    "recorded_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_version": "2.2",

    "approval_status": "researcher_reported_approved",

    "independent_approval_document_verified": False,

    "approved_amendments": [
        "62:23:15 group-aware source split",
        "Broad fungal classification",
        "Broad three-class external evaluation",
        "Conservative proxy grouping",
        "Retention of existing uncertain labels",
        "Limited duplicate screening policy",
        "Proxy-group bootstrap sensitivity analysis",
        "Unknown metadata documentation"
    ],

    "unchanged_components": {
        "backbones": [
            "MobileNetV3-Small",
            "EfficientNet-B0",
            "ConvNeXt-Tiny"
        ],
        "seeds": [42, 123, 2026],
        "definitive_training_runs": 30,
        "training_regimes": ["T1", "T2", "T3", "T4"],
        "primary_metric": "External Macro-F1",
        "primary_contrast": "T3 uniform minus T1 uniform",
        "target_training_allowed": False
    },

    "remaining_limitations": {
        "source_archive_identity_verified": False,
        "fungal_etiological_equivalence_verified": False,
        "label_uncertainty_resolved": False,
        "actual_plant_ids_available": False,
        "exhaustive_duplicate_verification": False,
        "literature_count_reconciled": False
    },

    "parent_draft_sha256": hashlib.sha256(
        draft_path.read_bytes()
    ).hexdigest(),

    "final_protocol_frozen": False,
    "stage01_quality_gate_passed": False
}

path = OUT / "protocol_amendment_approval.json"

path.write_text(
    json.dumps(approval, indent=4)
)

assert json.loads(path.read_text()) == approval

print("\nPROTOCOL APPROVAL SUMMARY")
print("Version: V2.2")
print("Approved amendments:", len(
    approval["approved_amendments"]
))
print("Approval: RESEARCHER REPORTED")
print("Backbones: 3")
print("Definitive training runs: 30")
print("Target training: PROHIBITED")

print("\nSaved artifact verification: PASS")
print("Saved file:", path)
print("\nSTATUS: CELL 38 COMPLETE")
print("STATUS: AMENDMENT APPROVAL RECORDED")
