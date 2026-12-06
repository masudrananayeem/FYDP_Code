
# BI-EDE | Scientific Cell 35
# Preliminary Literature Novelty Record

from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import pandas as pd

OUT = Path(
    "/kaggle/working/BI-EDE_Research/protocol"
)
OUT.mkdir(parents=True, exist_ok=True)

papers = [
    (
        "Mohanty et al.",
        2016,
        "10.3389/fpls.2016.01419",
        "Controlled-to-external performance gap"
    ),
    (
        "Hendrycks et al.",
        2020,
        "arXiv:1912.02781",
        "AugMix and JS consistency"
    ),
    (
        "Gui et al.",
        2021,
        "10.1016/j.compag.2021.106523",
        "Background replacement"
    ),
    (
        "Uncovering bias in PlantVillage",
        2022,
        "arXiv:2206.04374",
        "Background shortcut evidence"
    ),
    (
        "From Laboratory to Field",
        2023,
        "10.34133/plantphenomics.0038",
        "Unsupervised domain adaptation"
    ),
    (
        "Howlader et al.",
        2025,
        "10.1016/j.dib.2025.111353",
        "Candidate source dataset publication"
    ),
    (
        "Ergun and Okumus",
        2026,
        "10.1016/j.inpa.2026.03.010",
        "Weighted ensemble and TTA"
    ),
    (
        "Unseen-Crop Disease Classification",
        2026,
        "10.3390/electronics15081553",
        "Two-view background randomization"
    ),
    (
        "Quantifying the Reliability Gap",
        2026,
        "10.3389/fpls.2026.1826962",
        "Cross-domain shortcut diagnostics"
    ),
    (
        "Molhi et al.",
        2026,
        "10.1109/CSPA68262.2026.11517900",
        "EfficientNet background bias assessment"
    )
]

df = pd.DataFrame(
    papers,
    columns=[
        "reference",
        "year",
        "identifier",
        "methodological_relevance"
    ]
)

df["review_status"] = (
    "preliminary_web_evidence_screened"
)

path = OUT / "literature_novelty_evidence.csv"
df.to_csv(path, index=False)

report = {
    "cell": "35",
    "recorded_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "search_date": "2026-11-30",

    "search_method":
        "Targeted web literature discovery",

    "source_types": [
        "Publisher websites",
        "PubMed and PubMed Central",
        "arXiv",
        "Mendeley Data"
    ],

    "representative_search_queries": [
        "eggplant disease recognition learnable weighted deep ensemble test time augmentation",
        "plant disease classification domain generalization background randomization consistency loss plant village field images",
        "eggplant disease classification background augmentation domain generalization consistency cross dataset field",
        "plant disease background replacement randomization consistency regularization Jensen Shannon AugMix plant disease classification background augmentation single source domain generalization",
        "eggplant disease classification background randomization consistency loss ensemble single source domain generalization"
    ],

    "inclusion_scope":
        "Plant disease classification, background "
        "bias, consistency learning, ensembles "
        "and cross-domain evaluation",

    "literature_matrix_entries": 23,
    "literature_map_claimed_entries": 25,
    "paper_count_discrepancy_resolved": False,

    "selected_relevant_references": len(df),

    "candidate_source_doi":
        "10.17632/d3ypkphghb.2",

    "candidate_source_license": "CC BY 4.0",

    "repository_class_counts_match": True,
    "original_archive_identity_verified": False,

    "novelty_position":
        "Integrated empirical framework for "
        "background robustness and independent "
        "eggplant field evaluation",

    "novelty_guaranteed": False,
    "systematic_review_completed": False,
    "supervisor_approval": "pending",
    "stage01_quality_gate_passed": False,

    "evidence_csv_sha256":
        hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
}

report_path = (
    OUT / "literature_novelty_report.json"
)

report_path.write_text(
    json.dumps(report, indent=4)
)

assert len(pd.read_csv(path)) == 10
assert json.loads(
    report_path.read_text()
) == report

print(df.to_string(index=False))

print("\nSelected references:", len(df))
print("Candidate repository license: CC BY 4.0")
print("Repository class count match: PASS")
print("Exact source archive identity: PENDING")
print("Literature novelty: PROVISIONAL")
print("Saved artifact verification: PASS")
print("Output directory:", OUT)

print("\nSTATUS: CELL 35 COMPLETE")
print("QUALITY GATE: Final protocol approval pending")
