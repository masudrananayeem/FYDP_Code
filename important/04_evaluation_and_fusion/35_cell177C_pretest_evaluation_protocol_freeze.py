# ============================================================
# BI-EDE | Cell 177C
# Pre-test evaluation protocol freeze candidate
# No training | No inference | No test dataset access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import ast
import json
import hashlib
import zipfile

import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "final_evaluation_protocol_v1"
OUT.mkdir(parents=True, exist_ok=True)

CLOSEOUT = (
    ROOT / "stage04_consolidated_closeout_v1"
    / "20261202T044439_538809Z"
    / "stage04_closeout_evidence.json"
)

CLOSEOUT_BACKUP = (
    CLOSEOUT.parent.parent
    / "BI-EDE_Cell176C_Closeout_20261202T044439_538809Z.zip"
)

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

PREP = (
    ROOT / "ensemble_inference_preparation_v1"
    / "20261202T035906_046695Z"
    / "ensemble_inference_preparation.json"
)

ENSEMBLE = (
    ROOT / "ensemble_weight_freeze_v1"
    / "20261202T043446_044850Z"
    / "frozen_ensemble_report.json"
)

MASTER = (
    ROOT / "master_checkpoint_consolidation_v1"
    / "master_inventory_corrected_v1.json"
)

EXPECTED = {

    CLOSEOUT:
        "4adfd825182435532b5de156f2a21e3288e77e37de706f6e155485fe2b8b023e",

    CLOSEOUT_BACKUP:
        "9131d0b6f536ceb26b18bed941717dc3a94a42d9539410d05720538b39957c73",

    PROTO:
        "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0",

    PREP:
        "99e100483aff50a69b8722369a4b64811147d5345bf7248365dbe7e72b0c03f7",

    ENSEMBLE:
        "9f118b8b5689c4a97862c46aeef81a61649ba5d8f788766676306f33f62743cb",

    MASTER:
        "54860cac2320117cd92534a093e938cf1447f6bbd97f6c290ea6ec7d86b8f639"
}

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()

def read_json(path):

    return json.loads(
        Path(path).read_text()
    )

# ------------------------------------------------------------
# 1. Verify consolidated scientific evidence
# ------------------------------------------------------------

for path, expected in EXPECTED.items():

    assert sha(path) == expected, path

    print(path.name, "| SHA256 PASS")

closeout = read_json(CLOSEOUT)
protocol = read_json(PROTO)
prep = read_json(PREP)
ensemble = read_json(ENSEMBLE)
master = read_json(MASTER)

for report in [
    closeout, prep, ensemble, master
]:

    assert report["test_data_accessed"] is False

assert closeout["training_completion_verified"]

assert closeout["cpu_scientific_audit_complete"]

assert closeout[
    "selected_checkpoint_inference_audit_complete"
]

assert closeout["fusion_refresh_complete"]

assert closeout["ensemble_weights_frozen"]

assert closeout[
    "reviewer_logged_js_evidence_complete"
]

assert closeout["verified_completed_runs"] == 30

assert closeout["verified_completed_epochs"] == 340

assert closeout["verified_checkpoint_policies"] == 60

assert closeout["individual_fusion_rows"] == 52320

assert closeout["optimized_weight_sets"] == 18

assert closeout["ensemble_report_sha256"] == sha(ENSEMBLE)

assert closeout["master_inventory_sha256"] == sha(MASTER)

assert closeout["protocol_sha256"] == sha(PROTO)

for comparison in closeout[
    "t2_t3_configuration_comparisons"
]:

    assert set(comparison["differences"]) == {

        "lambda_js", "regime", "run_id"
    }

print("\nConsolidated scientific evidence: PASS")
print("T2/T3 configuration isolation: 9/9 PASS")

# ------------------------------------------------------------
# 2. Verify previously prepared evaluation modules
# ------------------------------------------------------------

modules = closeout[
    "evaluation_module_inventory"
]

for name, item in modules.items():

    path = Path(item["path"])

    assert sha(path) == item["sha256"], name

    if path.suffix == ".py":

        compile(
            path.read_text(),
            str(path),
            "exec"
        )

    print(name, "| VERIFIED")

statistical_candidate = read_json(

    modules["statistical_plan"]["path"]
)

explainability_candidate = read_json(

    modules["explainability_plan"]["path"]
)

assert statistical_candidate[
    "test_data_accessed"
] is False

assert explainability_candidate[
    "test_data_accessed"
] is False

assert statistical_candidate[
    "metrics_module_sha256"
] == modules["evaluation_metrics"]["sha256"]

assert statistical_candidate[
    "statistics_module_sha256"
] == modules["statistical_comparisons"]["sha256"]

# ------------------------------------------------------------
# 3. Recover exact frozen preprocessing source
# ------------------------------------------------------------

def find_verified_artifact(key, filename):

    expected = protocol[
        "input_artifacts"
    ][key]["sha256"]

    candidates = sorted(
        ROOT.rglob(filename)
    )

    matches = [

        path for path in candidates

        if path.is_file()

        and sha(path) == expected
    ]

    assert matches, (
        f"Verified artifact unavailable: {filename}"
    )

    return matches[0]

PAIRED = find_verified_artifact(

    "paired_pipeline",

    "fallback_dataset_pipeline.py"
)

CHALLENGE = find_verified_artifact(

    "challenge_pipeline",

    "challenge_pipeline.py"
)

TRAINER = find_verified_artifact(

    "trainer",

    "trainer_core.py"
)

print("\nFrozen paired pipeline:", PAIRED)
print("Frozen challenge pipeline:", CHALLENGE)
print("Frozen trainer:", TRAINER)

paired_source = PAIRED.read_text()

paired_tree = ast.parse(paired_source)

paired_functions = {

    node.name: ast.get_source_segment(
        paired_source, node
    )

    for node in paired_tree.body

    if isinstance(node, ast.FunctionDef)
}

print("\nFROZEN PREPROCESSING FUNCTIONS")

for name in [

    "load_rgb",

    "clean_view",

    "normalize_imagenet"
]:

    if name in paired_functions:

        print("\n", name)
        print(paired_functions[name])

    else:

        print(
            name,
            "| Not defined directly in paired module"
        )

print("\nFROZEN CHALLENGE PIPELINE FUNCTIONS")

challenge_source = CHALLENGE.read_text()

challenge_tree = ast.parse(challenge_source)

print([

    node.name

    for node in challenge_tree.body

    if isinstance(node, ast.FunctionDef)
])

# ------------------------------------------------------------
# 4. Freeze checkpoint and ensemble identities
# ------------------------------------------------------------

tasks = prep["selected_checkpoint_tasks"]

assert len(tasks) == 60

task_lookup = {

    (row["run_id"], row["policy"]): row

    for row in tasks
}

assert len(task_lookup) == 60

assert len({

    row["run_id"]

    for row in tasks

}) == 30

assert len(ensemble["results"]) == 18

weights = []

for row in ensemble["results"]:

    policy = row["checkpoint_policy"]

    members = row["member_run_ids"]

    assert len(members) == 3

    optimized = np.asarray(
        row["optimized_weights"],
        dtype=float
    )

    assert optimized.shape == (3,)

    assert (optimized >= 0).all()

    assert abs(
        optimized.sum() - 1
    ) < 1e-12

    checkpoints = []

    for run_id, evidence in zip(

        members,

        row["member_evidence"]
    ):

        task = task_lookup[(run_id, policy)]

        assert task["checkpoint_sha256"] == (

            evidence["checkpoint_sha256"]
        )

        checkpoints.append({

            "run_id": run_id,

            "checkpoint_sha256":
                task["checkpoint_sha256"],

            "selected_epoch":
                task["selected_epoch"]
        })

    weights.append({

        "ensemble_id": row["ensemble_id"],

        "regime": row["regime"],

        "seed": int(row["seed"]),

        "checkpoint_policy": policy,

        "members": checkpoints,

        "backbone_order": row["backbone_order"],

        "uniform_weights": [1 / 3] * 3,

        "optimized_weights":
            optimized.tolist()
    })

assert len(weights) == 18

print("\nSelected checkpoint identities: 60/60 PASS")

print("Frozen ensemble weight identities: 18/18 PASS")

# ------------------------------------------------------------
# 5. Prespecify final main evaluation
# ------------------------------------------------------------

main_evaluation = {

    "task":
        "Whole-image three-class classification",

    "class_mapping": {

        "0": "Healthy",

        "1": "Fungal",

        "2": "Mosaic Virus"
    },

    "internal": {

        "dataset": "Locked source internal test",

        "expected_images": 443,

        "expected_class_counts": {

            "Healthy": 195,

            "Fungal": 63,

            "Mosaic Virus": 185
        }
    },

    "external": {

        "dataset": "Locked natural field target",

        "expected_images": 1568,

        "expected_class_counts": {

            "Healthy": 512,

            "Fungal": 507,

            "Mosaic Virus": 549
        },

        "expected_proxy_groups": 930,

        "endpoint":
            "Broad existing-label agreement",

        "independent_pathology_confirmation":
            False,

        "subtype_matched_cohort_available":
            False
    },

    "preprocessing": {

        "resolution": 384,

        "rgb": True,

        "exif_orientation_correction": True,

        "preserve_aspect_ratio": True,

        "resize_interpolation": "BILINEAR",

        "padding": "Centered white padding",

        "normalization": "ImageNet",

        "implementation_policy":
            "Reuse verified original clean preprocessing",

        "pipeline_sha256": sha(PAIRED),

        "retain_original_image_background": True,

        "segmentation_for_main_inference": False,

        "test_time_augmentation": False,

        "test_time_adaptation": False
    },

    "inference": {

        "precision": "FP32",

        "batch_size": 16,

        "model_eval_mode": True,

        "optimizer_updates": 0,

        "probability_fusion": "Soft voting",

        "primary_checkpoint_policy": "challenge",

        "sensitivity_checkpoint_policy": "clean",

        "primary_fusion_method": "uniform",

        "secondary_fusion_method": "weighted",

        "target_calibration": False,

        "target_prior_adjustment": False
    },

    "metrics": [

        "accuracy",

        "macro_precision",

        "macro_recall",

        "macro_f1",

        "weighted_f1",

        "balanced_accuracy",

        "classwise_precision",

        "classwise_recall",

        "classwise_f1",

        "classwise_support",

        "one_vs_rest_specificity",

        "one_vs_rest_roc_auc_where_defined",

        "macro_roc_auc_where_defined",

        "confusion_matrix",

        "nll",

        "multiclass_brier_score",

        "top_label_ece_15_equal_width_bins"
    ],

    "generalization_gap":
        "Internal macro-F1 minus external macro-F1",

    "missing_metric_policy":
        "Report undefined metrics explicitly",

    "individual_checkpoint_policies": 60,

    "ensemble_method_policy_combinations": 36,

    "expected_prediction_rows": {

        "individual_internal": 60 * 443,

        "individual_external": 60 * 1568,

        "ensemble_internal": 36 * 443,

        "ensemble_external": 36 * 1568
    }
}

assert sum(

    main_evaluation[
        "expected_prediction_rows"
    ].values()

) == 193056

# ------------------------------------------------------------
# 6. Prespecify statistical analysis
# ------------------------------------------------------------

statistics = {

    "primary": {

        "dataset": "external",

        "endpoint":
            "Broad existing-label agreement macro-F1",

        "proposed": "T3_uniform",

        "reference": "T1_uniform",

        "checkpoint_policy": "challenge",

        "seeds": [42, 123, 2026],

        "estimand":
            "Mean of three matched-seed macro-F1 differences",

        "bootstrap_repeats": 10000,

        "bootstrap_seed": 2026,

        "resampling_unit": "image",

        "same_resample_across_all_seeds_and_methods":
            True,

        "stratified_by_true_class": False,

        "absent_class_resample_policy":
            "Redraw and record number of redraws",

        "confidence_interval":
            "Two-sided percentile 95%",

        "percentiles": [2.5, 97.5],

        "improvement_rule":
            "Lower confidence bound strictly above zero"
    },

    "secondary": {

        "inferential_status": "Exploratory",

        "confidence_intervals":
            "Unadjusted paired percentile 95%",

        "confirmatory_secondary_claims_allowed":
            False,

        "secondary_pvalues": False,

        "multiplicity_decision":
            "No confirmatory secondary family; no unsupported p-values",

        "contrasts": [

            "T2_uniform_minus_T1_uniform",

            "T3_uniform_minus_T2_uniform",

            "T3_minus_T1_within_each_backbone",

            "T2_minus_T1_within_each_backbone",

            "T3_minus_T2_within_each_backbone",

            "Weighted_minus_uniform_within_regime",

            "Uniform_minus_each_member_within_regime",

            "Weighted_minus_each_member_within_regime",

            "T4_minus_T1_EfficientNet",

            "T4_minus_T2_EfficientNet",

            "T4_minus_T3_EfficientNet"
        ]
    },

    "sensitivity": {

        "clean_selected_checkpoint": True,

        "proxy_group_preserving_bootstrap": True,

        "proxy_groups_are_verified_plant_ids": False,

        "group_resampling":
            "Resample whole groups with replacement",

        "group_bootstrap_stratified": False,

        "same_resample_across_seeds_and_methods":
            True,

        "bootstrap_repeats": 10000,

        "bootstrap_seed": 2026
    },

    "reporting": {

        "per_seed_metrics": True,

        "seed_mean_and_sample_sd": True,

        "pooled_seed_pseudoreplication": False,

        "conditional_on_realized_training_seeds":
            True,

        "unfavorable_results_retained": True,

        "subgroups":
            "Only where genuine frozen metadata support them"
    }
}

print("\nPRIMARY STATISTICAL CONTRAST")

print(json.dumps(
    statistics["primary"],
    indent=2
))

# ------------------------------------------------------------
# 7. Prespecify shortcut diagnostic procedures
# ------------------------------------------------------------

diagnostics = {

    "mandatory_source_background_replacement": {

        "cohort":
            "Locked source internal test",

        "candidate_images": 443,

        "mask_attempt_policy":
            "Attempt mask generation for every internal test image",

        "mask_method":
            "Reuse development-frozen mask generation and QA rules",

        "mask_review": {

            "review_before_model_predictions": True,

            "hide_model_identity_and_predictions": True,

            "require_foreground_and_disease_preservation":
                True,

            "uncertain_or_failed_masks":
                "Exclude from intervention only",

            "excluded_from_main_evaluation": False,

            "record_mask_coverage_by_class": True,

            "independent_human_review_required":
                True
        },

        "background_bank": {

            "name": "Locked diagnostic background bank",

            "expected_assets": 96,

            "families": [

                "neutral",

                "soil_like",

                "vegetation_like"
            ],

            "assets_per_family": 32,

            "reuse_training_backgrounds": False,

            "reuse_selection_or_fusion_backgrounds": False,

            "target_derived_assets": False
        },

        "assignment": {

            "variants_per_eligible_image": 3,

            "one_background_per_family": True,

            "seed": 2026,

            "selection_rule":
                "Sort within family by SHA256 of salt, file ID and asset ID; choose first",

            "salt": "BI-EDE-DIAGNOSTIC-BG-V1",

            "same_assignments_across_all_methods": True
        },

        "intervention":
            "Preserve foreground and replace background only",

        "reference":
            "Original clean image with same eligible image ID",

        "checkpoint_policy": "challenge",

        "evaluate_individual_models": True,

        "evaluate_frozen_ensembles": True,

        "metrics": [

            "prediction_agreement_rate",

            "prediction_flip_rate",

            "true_label_confidence_change",

            "reference_accuracy",

            "intervention_accuracy",

            "reference_macro_f1",

            "intervention_macro_f1"
        ],

        "per_image_aggregation":
            "Average the three intervention probabilities for image-level macro-F1; also report per-variant flips and confidence changes",

        "limitations":
            "Diagnostic subset and synthetic intervention do not establish causal field robustness"
    },

    "target_optional_diagnostics": {

        "background_only":
            "Unavailable unless valid reviewed masks and artifact controls exist",

        "leaf_only":
            "Unavailable unless valid reviewed masks exist",

        "lesion_occlusion":
            "Unavailable unless independent lesion annotations exist",

        "matched_nonlesion_occlusion":
            "Requires valid lesion and matched nonlesion annotations",

        "invent_annotations": False,

        "use_diagnostics_for_tuning": False
    }
}

# ------------------------------------------------------------
# 8. Freeze Grad-CAM and efficiency policies
# ------------------------------------------------------------

gradcam = dict(

    explainability_candidate["gradcam"]
)

gradcam["representative_seed"] = 42

gradcam.pop(
    "representative_seed_candidate",
    None
)

gradcam["checkpoint_policy"] = "challenge"

gradcam["evaluate_all_regime_backbone_pairs"] = True

gradcam["shared_samples_per_partition"] = 6

gradcam["sample_selection"] = dict(

    gradcam["candidate_sample_selection"]
)

gradcam["sample_selection"][
    "shared_samples_selected_before_prediction_inspection"
] = True

gradcam["sample_selection"][
    "additional_correct_incorrect_cases"
] = (

    "Select only by prespecified correctness category "
    "and deterministic hash ranking after inference"
)

gradcam["ensemble_attribution_policy"] = (

    "Per-backbone Grad-CAM is primary; "
    "any fused visualization is descriptive only"
)

gradcam["interpretation"] = (

    "Qualitative supporting evidence only; "
    "not proof of causal reasoning or lesion localization"
)

efficiency = dict(

    explainability_candidate["efficiency"]
)

efficiency["latency_batch_size"] = 1

efficiency["throughput_batch_size"] = 16

efficiency.pop(
    "candidate_latency_batch_size",
    None
)

efficiency.pop(
    "candidate_throughput_batch_size",
    None
)

efficiency["gpu_benchmark_input"] = (

    "Fixed source development tensor; "
    "not selected by measured test performance"
)

efficiency["report_training_time_by_environment"] = True

efficiency["report_peak_gpu_memory"] = True

efficiency["report_checkpoint_file_size"] = True

efficiency["ensemble_cost_policy"] = (

    "Benchmark all three backbones sequentially, "
    "including softmax and fusion; "
    "zero-weight pruning is not the primary comparison"
)

# ------------------------------------------------------------
# 9. Document scope and limitations
# ------------------------------------------------------------

limitations = [

    "Source validation and fusion are not independent field testing.",

    "Source public data and target field data may differ in disease subtype, acquisition and background.",

    "External labels are existing expert-provided labels, not independently confirmed pathology.",

    "A subtype-matched external cohort is unavailable under the revised scope.",

    "Proxy groups are not verified plant identities.",

    "Image-level bootstrap may underestimate dependence.",

    "Bootstrap intervals are conditional on three realized training seeds.",

    "Cross-platform and runtime migration may affect reproducibility.",

    "Positive logged JS loss does not establish historical gradient contribution at every optimizer update.",

    "Fresh selected-checkpoint inference agreement does not prove bitwise equivalent training.",

    "Grad-CAM does not establish causal reasoning or pathology localization.",

    "Secondary contrasts remain exploratory without multiplicity-adjusted confirmatory inference."
]

# ------------------------------------------------------------
# 10. Prepare immutable candidate release
# ------------------------------------------------------------

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

RELEASE = OUT / STAMP

RELEASE.mkdir(exist_ok=False)

final_candidate = {

    "timestamp": STAMP,

    "version": "1.0-candidate",

    "closeout_evidence_sha256":
        sha(CLOSEOUT),

    "training_protocol_sha256":
        sha(PROTO),

    "master_inventory_sha256":
        sha(MASTER),

    "ensemble_report_sha256":
        sha(ENSEMBLE),

    "preparation_sha256":
        sha(PREP),

    "evaluation_module_inventory":
        modules,

    "pipeline_sources": {

        "paired_pipeline": {

            "path": str(PAIRED),

            "sha256": sha(PAIRED)
        },

        "challenge_pipeline": {

            "path": str(CHALLENGE),

            "sha256": sha(CHALLENGE)
        },

        "trainer": {

            "path": str(TRAINER),

            "sha256": sha(TRAINER)
        }
    },

    "selected_checkpoint_tasks": tasks,

    "frozen_ensembles": weights,

    "main_evaluation": main_evaluation,

    "statistical_analysis": statistics,

    "shortcut_diagnostics": diagnostics,

    "gradcam": gradcam,

    "efficiency": efficiency,

    "limitations": limitations,

    "decisions_requiring_review": [

        "Keep secondary statistical comparisons exploratory",

        "Image-level primary bootstrap and whole-proxy-group sensitivity",

        "15 equal-width bins for calibration ECE",

        "Deterministic three-family diagnostic background assignment",

        "Independent human mask review before intervention inference",

        "Representative Grad-CAM seed 42"
    ],

    "remaining_release_requirements": [

        "Confirm exact deterministic preprocessing implementation",

        "Confirm locked dataset and manifest hashes from existing release evidence",

        "Confirm original diagnostic bank identity and implementation compatibility",

        "Supervisor approval of this pre-test evaluation plan",

        "Freeze actual evaluation execution scripts before test inference"
    ],

    "model_and_ensemble_identities_frozen": True,

    "supervisor_approval_confirmed": False,

    "final_evaluation_protocol_frozen": False,

    "formal_stage04_gate_passed": False,

    "final_test_access_authorized": False,

    "additional_training": False,

    "test_data_accessed": False
}

REPORT = RELEASE / "evaluation_protocol_candidate.json"

with open(REPORT, "x") as f:

    json.dump(

        final_candidate,

        f,

        indent=2,

        allow_nan=False
    )

assert read_json(REPORT) == final_candidate

# Store checkpoint and ensemble task tables.

TASKS = RELEASE / "frozen_checkpoint_tasks.csv"

pd.DataFrame(tasks).to_csv(
    TASKS,
    index=False
)

assert len(pd.read_csv(TASKS)) == 60

WEIGHTS = RELEASE / "frozen_ensemble_identities.json"

with open(WEIGHTS, "x") as f:

    json.dump(weights, f, indent=2)

assert read_json(WEIGHTS) == weights

# ------------------------------------------------------------
# 11. Permanent evidence backup
# ------------------------------------------------------------

BACKUP = OUT / (
    f"BI-EDE_Cell177C_Pretest_{STAMP}.zip"
)

bundle = {

    "candidate/" + REPORT.name: REPORT,

    "candidate/" + TASKS.name: TASKS,

    "candidate/" + WEIGHTS.name: WEIGHTS,

    "evidence/" + CLOSEOUT.name: CLOSEOUT,

    "evidence/" + PROTO.name: PROTO,

    "evidence/" + ENSEMBLE.name: ENSEMBLE,

    "pipeline/" + PAIRED.name: PAIRED,

    "pipeline/" + CHALLENGE.name: CHALLENGE,

    "pipeline/" + TRAINER.name: TRAINER
}

for name, item in modules.items():

    path = Path(item["path"])

    bundle[
        "evaluation_modules/" + path.name
    ] = path

with zipfile.ZipFile(

    BACKUP,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for name, path in bundle.items():

        z.write(path, name)

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == set(bundle)

    for name, path in bundle.items():

        assert hashlib.sha256(

            z.read(name)

        ).hexdigest() == sha(path)

for path, expected in EXPECTED.items():

    assert sha(path) == expected

# ------------------------------------------------------------
# 12. Final output
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STATUS: CELL 177C COMPLETE")
print("MODEL IDENTITIES: 30/30")
print("CHECKPOINT POLICIES: 60/60")
print("ENSEMBLE WEIGHT SETS: 18/18")
print("EVALUATION MODULE INTEGRITY: PASS")
print("PRIMARY STATISTICAL PLAN: PREPARED")
print("SECONDARY CONTRASTS: EXPLORATORY")
print("SHORTCUT DIAGNOSTIC PLAN: PREPARED")
print("GRADCAM POLICY: PREPARED")
print("EFFICIENCY POLICY: PREPARED")
print("EXPECTED MAIN TEST PREDICTIONS: 193056")
print("PERMANENT CANDIDATE BACKUP: VERIFIED")
print("SUPERVISOR APPROVAL: PENDING")
print("FINAL EVALUATION RELEASE: PENDING")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))
print("BACKUP:", BACKUP)
print("BACKUP SHA256:", sha(BACKUP))
print("=" * 70)
