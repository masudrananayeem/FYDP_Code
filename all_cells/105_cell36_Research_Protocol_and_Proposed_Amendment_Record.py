
# BI-EDE | Stage 01 | Scientific Cell 36
# Research Protocol and Proposed Amendment Record

import json
import hashlib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

OUT = Path(
    "/kaggle/working/BI-EDE_Research/protocol"
)

OUT.mkdir(parents=True, exist_ok=True)

NOW = datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# 1. Verify literature record

literature_path = (
    OUT / "literature_novelty_report.json"
)

literature = json.loads(
    literature_path.read_text()
)

assert sha(
    OUT / "literature_novelty_evidence.csv"
) == literature["evidence_csv_sha256"]

print("Literature artifact integrity: PASS")

# 2. Verify mounted development manifest

DATA = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-development"
)

manifest_path = DATA / "manifest.csv"

manifest = pd.read_csv(manifest_path)

release = json.loads(
    (DATA / "release_info.json").read_text()
)

assert sha(manifest_path) == release["manifest_sha256"]

assert len(manifest) == 2504

assert manifest[
    "proposed_split"
].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

expected = {
    DATA / p
    for p in manifest["relative_path"]
} | {
    manifest_path,
    DATA / "release_info.json"
}

mounted = {
    p for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
}

assert mounted == expected

print("Development manifest integrity: PASS")
print("Input isolation: PASS")

# 3. Record collection and pathology information

pathology = {

    "recorded_utc": NOW,

    "crop": "Solanum melongena L.",

    "collection_environment":
        "Natural agricultural field",

    "exact_collection_location": None,
    "collection_month_year": None,

    "capture_device": "Mobile phone",
    "device_model": None,

    "collection_permission":
        "Yes - researcher reported",

    "labeling_authority": "Agriculture Expert",
    "expert_specific_qualification": None,

    "independent_second_expert_verified": False,
    "laboratory_pathogen_confirmation": "Unknown",

    "source_leaf_spot_mapped_to_fungal":
        "Researcher confirmed",

    "source_target_mosaic_compatibility":
        "Researcher confirmed",

    "expert_written_confirmation_available": False,

    "target_fungal_subtype_classification":
        "Not performed",

    "multiple_photographs_of_same_leaf_or_plant":
        True,

    "plant_identifiers_available": False,
    "leaf_identifiers_available": False,

    "co_infected_or_ambiguous_images_present":
        True,

    "specific_affected_image_ids_available":
        False,

    "expert_reassessment_possible":
        False,

    "existing_labels_changed": False,

    "proposed_policy":
        "Evaluate agreement with existing broad "
        "single-class labels, subject to approval",

    "label_uncertainty_resolved": False
}

# 4. Record research protocol

protocol = {

    "protocol_version": "2.2-draft",
    "parent_version": "2.1",

    "recorded_utc": NOW,
    "status": "DRAFT_PENDING_APPROVAL",

    "research_title":
        "Background-Robust Ensemble Deep Learning "
        "for Single-Source Domain Generalization "
        "in Eggplant Leaf Disease Classification: "
        "Independent Field Validation and "
        "Shortcut Diagnostics",

    "framework_name": "BI-EDE",

    "task":
        "Single-label three-class image classification",

    "class_mapping": {
        "Healthy": 0,
        "Fungal": 1,
        "Mosaic Virus": 2
    },

    "dataset": {

        "source_raw": 3415,
        "source_candidate_exclusions": 468,
        "source_candidate_total": 2947,

        "train": 1823,
        "selection": 445,
        "fusion": 236,
        "internal_test": 443,

        "target_raw": 1570,
        "target_candidate_exclusions": 2,
        "target_external_candidates": 1568,

        "target_candidate_class_counts": {
            "Healthy": 512,
            "Fungal": 507,
            "Mosaic Virus": 549
        },

        "target_statistical_proxy_groups": 930,

        "source_repository_doi":
            "10.17632/d3ypkphghb.2",

        "candidate_repository_license": "CC BY 4.0",

        "repository_class_count_match": True,
        "exact_original_archive_identity_verified": False,

        "development_dataset":
            "mdmahamudulhanhv/bi-ede-source-development",

        "internal_test_dataset":
            "mdmahamudulhanhv/bi-ede-source-internal-test",

        "development_manifest_sha256":
            sha(manifest_path),

        "external_candidate_manifest_sha256":
            "06c727d05beadb443a6fdb397e74549ddb713f4733391fa2271a275249d44b23"
    },

    "backbones": [
        "MobileNetV3-Small",
        "EfficientNet-B0",
        "ConvNeXt-Tiny"
    ],

    "pretraining": "ImageNet",

    "seeds": [42, 123, 2026],

    "training_regimes": {

        "T1": "Standard two-view baseline",

        "T2":
            "Original and randomized-background "
            "views with mean weighted cross entropy",

        "T3":
            "T2 plus Jensen-Shannon "
            "prediction consistency regularization",

        "T4":
            "Strong generic augmentation control "
            "using EfficientNet-B0 only"
    },

    "definitive_training_runs": {

        "T1": 9,
        "T2": 9,
        "T3": 9,
        "T4": 3,

        "total": 30
    },

    "training_loss":
        "Inverse-frequency weighted cross entropy",

    "initial_resolution": 224,

    "resolution_pilot_required": True,
    "final_resolution_frozen": False,

    "ensemble": {

        "primary": "Uniform probability averaging",

        "secondary":
            "Weighted probability averaging fitted "
            "exclusively on source fusion subset"
    },

    "checkpoint_selection": {

        "primary": "Minimum unweighted challenge NLL",

        "sensitivity": "Minimum unweighted clean NLL",

        "tie_break": "Earlier epoch",

        "test_guided_selection": False
    },

    "primary_endpoint": {

        "metric": "External Macro-F1",

        "original_cohort": "Label-matched field cohort",

        "proposed_cohort": "Broad three-class field cohort",

        "contrast": "T3 uniform minus T1 uniform",

        "checkpoint_policy": "Challenge NLL",

        "aggregation":
            "Mean of three seed-paired Macro-F1 differences"
    },

    "statistics": {

        "bootstrap_iterations": 10000,

        "confidence_level": 0.95,

        "paired_resampling": True,

        "same_resample_across_regimes_and_seeds": True,

        "original_resampling_policy":
            "Plant-cluster bootstrap when available; "
            "otherwise image-level bootstrap with limitations",

        "proposed_sensitivity_analysis":
            "Conservative statistical proxy-group bootstrap",

        "proxy_groups_are_verified_plants": False,

        "secondary_consistency_contrast": "T3 minus T2",

        "multiplicity_control": "Holm",

        "seed_variation_reported_separately": True,

        "precision_simulation_completed": False,

        "primary_improvement_criterion":
            "Lower bound of paired 95% CI exceeds zero"
    },

    "data_access": {

        "training": "Source train only",

        "selection": "Source selection only",

        "fusion_fitting": "Source fusion only",

        "internal_test_for_tuning": False,

        "target_for_training": False,

        "target_for_fine_tuning": False,

        "target_for_augmentation_design": False,

        "target_for_model_selection": False,

        "target_for_fusion_fitting": False,

        "test_unlock_stage": 5,

        "development_input_isolation_verified": True
    },

    "deployment_input_spec_proposal": {

        "image_type": "RGB mobile leaf photograph",

        "capture_environment": "Natural field",

        "background": "Retain original",

        "orientation": "Apply EXIF correction",

        "multi_frame_policy": "First frame only",

        "inference_preprocessing":
            "Deterministic source-pilot-frozen preprocessing",

        "target_derived_tuning": False,

        "final_preprocessing_frozen": False
    },

    "preliminary_source_shortcut_probe": {

        "majority_balanced_accuracy": 0.3333,
        "stratified_balanced_accuracy": 0.3311,
        "logistic_balanced_accuracy": 0.4142,
        "random_forest_balanced_accuracy": 0.4894,

        "random_forest_macro_f1": 0.4501,

        "group_permutations": 19,
        "bootstrap_iterations": 500,

        "background_proxy_manually_verified": False,

        "cnn_shortcut_reliance_proven": False
    },

    "literature": {

        "matrix_entries": 23,

        "literature_map_claimed_entries": 25,

        "count_reconciliation_completed": False,

        "working_citation_policy":
            "Use identifiable paper-level records; "
            "do not claim 25 verified papers",

        "additional_evidence_references": 10,

        "evidence_record":
            "literature_novelty_evidence.csv",

        "novelty_status": "Provisional"
    },

    "scientific_limitations": [

        "Unknown original source archive identity",

        "Unverified fungal etiological equivalence",

        "Unknown fungal subtype distribution",

        "Unresolved co-infection or label ambiguity",

        "Actual plant and leaf identifiers unavailable",

        "Conservative similarity groups are proxy groups",

        "Incomplete near-duplicate candidate adjudication",

        "Residual source-target overlap cannot be ruled out",

        "Limited prior target exposure during eligibility audit",

        "Incomplete collection metadata",

        "Preliminary background nuisance probe only",

        "Literature novelty not conclusively established"
    ],

    "approval": {

        "researcher_metadata_recorded": True,

        "supervisor_approval": "pending",

        "final_eligibility_approved": False,

        "split_frozen": False,

        "protocol_frozen": False,

        "stage01_quality_gate_passed": False
    }
}

# 5. Save timestamped draft records

records = {

    "pathology_answers_draft.json": pathology,

    "research_protocol_v2_2_draft.json": protocol
}

hashes = {}

for name, content in records.items():

    path = OUT / name

    path.write_text(
        json.dumps(content, indent=4)
    )

    assert json.loads(
        path.read_text()
    ) == content

    hashes[name] = sha(path)

approval_report = {

    "recorded_utc": NOW,

    "cell": 36,

    "status": "PENDING_SUPERVISOR_APPROVAL",

    "artifacts": hashes,

    "stage02_authorized": False,
    "definitive_training_authorized": False,
    "test_access_authorized": False
}

(OUT / "protocol_draft_integrity.json").write_text(
    json.dumps(approval_report, indent=4)
)

print("\nPROTOCOL SUMMARY")

print("Version: 2.2-draft")
print("Source candidate images: 2947")
print("Target candidate images: 1568")
print("Backbones: 3")
print("Definitive training runs: 30")
print("Seeds: 42, 123, 2026")
print("Primary metric: External Macro-F1")
print("Primary contrast: T3 uniform vs T1 uniform")

print("\nSaved artifact verification: PASS")
print("Output directory:", OUT)

print("\nSTATUS: CELL 36 COMPLETE")
print("STATUS: PROTOCOL DRAFT SAVED")
print("SUPERVISOR APPROVAL: PENDING")
print("QUALITY GATE: Stage 01 still pending")
