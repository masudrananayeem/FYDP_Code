# ============================================================
# BI-EDE | Cell 176C
# Consolidated Stage 04 scientific evidence
# Pre-test evaluation preparation
# No training | No inference | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import ast
import json
import hashlib
import zipfile
import shutil

import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "stage04_consolidated_closeout_v1"
OUT.mkdir(parents=True, exist_ok=True)

PROTO = ROOT / "definitive_protocol_v1"

MASTER = (
    ROOT / "master_checkpoint_consolidation_v1"
    / "master_inventory_corrected_v1.json"
)

AUDIT = (
    ROOT / "formal_training_audit_v1"
    / "20261202T035450_693753Z"
    / "scientific_audit_report.json"
)

PREP = (
    ROOT / "ensemble_inference_preparation_v1"
    / "20261202T035906_046695Z"
    / "ensemble_inference_preparation.json"
)

INFERENCE = (
    ROOT / "stage04_fresh_inference_v1"
    / "release_20261202T042956_632249Z"
    / "fresh_inference_report.json"
)

ENSEMBLE = (
    ROOT / "ensemble_weight_freeze_v1"
    / "20261202T043446_044850Z"
    / "frozen_ensemble_report.json"
)

REVIEW = (
    ROOT / "reviewer_audit_supplement_v1"
    / "20261202T040100_727204Z"
    / "reviewer_evidence_report.json"
)

CORRECTION = (
    ROOT / "formal_training_audit_v1"
    / "cell172c_correction_receipt.json"
)

PROTOCOL = PROTO / "frozen_training_protocol.json"

EXPECTED = {
    MASTER:
        "54860cac2320117cd92534a093e938cf1447f6bbd97f6c290ea6ec7d86b8f639",

    AUDIT:
        "620fcba5690ee8414ad5dfdabc6df59bfadbe00c3cfadc8d09aef394036cf1f3",

    PREP:
        "99e100483aff50a69b8722369a4b64811147d5345bf7248365dbe7e72b0c03f7",

    INFERENCE:
        "4e6d3a5b7b9a0710cb18fe87e7956ae577487e1b7a19dbcf811e4bb810cb33dc",

    ENSEMBLE:
        "9f118b8b5689c4a97862c46aeef81a61649ba5d8f788766676306f33f62743cb",

    REVIEW:
        "07ef76a750ac786091236c1af66f19664a341c5301a26faa76bec61665b9d5b2",

    CORRECTION:
        "bce330ab8bc1b5f1de6965441f399790000e985f444379cbec30113a16acf79e",

    PROTOCOL:
        "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"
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
# 1. Verify all previous scientific reports
# ------------------------------------------------------------

for path, expected in EXPECTED.items():

    assert sha(path) == expected, path

    print(path.name, "| SHA256 PASS")

master = read_json(MASTER)
audit = read_json(AUDIT)
prep = read_json(PREP)
inference = read_json(INFERENCE)
ensemble = read_json(ENSEMBLE)
review = read_json(REVIEW)
correction = read_json(CORRECTION)
protocol = read_json(PROTOCOL)

for report in [
    master, audit, prep, inference,
    ensemble, review, correction
]:

    assert report["test_data_accessed"] is False

assert master["master_inventory_complete"]
assert audit["cpu_scientific_audit_passed"]
assert prep["checkpoint_selection_frozen"]

assert inference["fresh_inference_audit_complete"]
assert inference["fusion_refresh_complete"]

assert ensemble["ensemble_weights_frozen"]
assert review["logged_js_audit_passed"]

assert correction["metric_reconstruction_corrected"]
assert correction["numerical_tolerances_relaxed"] is False
assert correction["training_algorithm_changed"] is False

# Cross-link reports to their verified predecessors.

assert audit["master_inventory_sha256"] == sha(MASTER)

assert prep["scientific_audit_sha256"] == sha(AUDIT)

assert inference["preparation_sha256"] == sha(PREP)

assert inference["scientific_audit_sha256"] == sha(AUDIT)

assert ensemble["inference_report_sha256"] == sha(INFERENCE)

assert ensemble["scientific_audit_sha256"] == sha(AUDIT)

assert review["scientific_audit_sha256"] == sha(AUDIT)

assert review["correction_receipt_sha256"] == sha(CORRECTION)

print("\nAll scientific report dependencies: PASS")

# ------------------------------------------------------------
# 2. Reverify saved audit, ensemble and reviewer artifacts
# ------------------------------------------------------------

artifact_count = 0

for path, report in [
    (AUDIT, audit),
    (ENSEMBLE, ensemble),
    (REVIEW, review)
]:

    for filename, expected in (
        report["artifact_hashes"].items()
    ):

        relative = Path(filename)

        assert not relative.is_absolute()
        assert ".." not in relative.parts

        assert sha(
            path.parent / relative
        ) == expected

        artifact_count += 1

print("Supporting artifacts verified:", artifact_count)

ENSEMBLE_BACKUP = (
    ENSEMBLE.parent.parent
    / "BI-EDE_Cell175C_Ensemble_20261202T043446_044850Z.zip"
)

REVIEW_BACKUP = (
    REVIEW.parent.parent
    / "BI-EDE_Reviewer_Evidence_20261202T040100_727204Z.zip"
)

assert sha(ENSEMBLE_BACKUP) == (
    "af74d9a25242fbf36b70e2d931ea934484"
    "2fd972c8a2b0d28cf9213567f2a513"
)

assert sha(REVIEW_BACKUP) == (
    "419301bc658358cab46d2a94f418129f5"
    "d3ad61a39c54c590feee1f84f55ecdb"
)

print("Ensemble permanent backup: PASS")
print("Reviewer permanent backup: PASS")

# ------------------------------------------------------------
# 3. Global scientific accounting
# ------------------------------------------------------------

expected_totals = {

    "verified_runs": 30,

    "verified_epochs": 340,

    "protected_checkpoints_verified": 90,

    "training_images_seen": 619820,

    "randomized_image_exposures": 341116,

    "optimizer_updates": 38757,

    "amp_skipped_updates": 3,

    "validation_predictions_verified": 552160
}

for key, expected in expected_totals.items():

    assert audit["totals"][key] == expected

assert audit["failures"] == []
assert inference["failures"] == []

assert inference["verified_checkpoint_policies"] == 60
assert inference["verified_complete_runs"] == 30

assert inference["fresh_selection_prediction_rows"] == 97440

assert inference["fusion_prediction_rows"] == 52320

assert ensemble["optimized_weight_sets"] == 18
assert ensemble["total_candidate_evaluations"] == 4158
assert ensemble["ensemble_prediction_rows"] == 31392

assert ensemble["uniform_ensemble_primary"]
assert ensemble["weighted_ensemble_secondary"]

assert ensemble["changed_image_level_predictions"] == 0

assert ensemble["maximum_fresh_probability_difference"] <= 1e-4

assert ensemble["maximum_fresh_nll_difference"] <= 1e-3

print("Global scientific accounting: PASS")

# ------------------------------------------------------------
# 4. Verify AMP and JS reviewer evidence
# ------------------------------------------------------------

amp = review["amp_skip_locations"]

assert sum(
    r["amp_skipped_updates"] for r in amp
) == 3

assert {
    (r["run_id"], int(r["epoch"]))
    for r in amp
} == {

    ("T1__mobilenet_v3_small__seed2026", 15),

    ("T1__mobilenet_v3_small__seed42", 10),

    ("T4__efficientnet_b0__seed42", 9)
}

assert all(
    r["optimizer_updates"] == 113
    and r["amp_skipped_updates"] == 1
    for r in amp
)

js = pd.DataFrame(
    review["js_consistency_summary"]
)

assert len(js) == 30
assert js.run_id.is_unique

t3 = js.loc[js.regime.eq("T3")]
control = js.loc[~js.regime.eq("T3")]

assert len(t3) == 9
assert len(control) == 21

assert t3.epochs.sum() == 109
assert t3.positive_js_epochs.sum() == 109

assert t3.zero_js_epochs.sum() == 0

assert t3.lambda_js.eq(0.1).all()

assert t3.minimum_js.gt(0).all()

assert control.lambda_js.eq(0).all()

assert control.maximum_js.eq(0).all()

assert control.minimum_js.eq(0).all()

assert not any(

    r["identical_challenge_nll_trajectories"]

    for r in review["mobilenet_comparisons"]
)

print("AMP skip accounting: 3/3 PASS")
print("T3 positive JS epochs: 109/109 PASS")
print("Non-T3 zero JS epochs: 231/231 PASS")
print("MobileNet trajectory comparison: PASS")

# ------------------------------------------------------------
# 5. Compare T2/T3 frozen configurations
# ------------------------------------------------------------

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

configs = {}

for row in registry.itertuples(index=False):

    path = PROTO / row.config_path

    assert sha(path) == row.config_sha256

    configs[row.run_id] = read_json(path)

comparisons = []

for backbone in [

    "mobilenet_v3_small",

    "efficientnet_b0",

    "convnext_tiny"
]:

    for seed in [42, 123, 2026]:

        a_id = f"T2__{backbone}__seed{seed}"
        b_id = f"T3__{backbone}__seed{seed}"

        a = configs[a_id]
        b = configs[b_id]

        for key in [

            "backbone",

            "seed",

            "resolution",

            "batch_size",

            "epochs"
        ]:

            assert a[key] == b[key], key

        assert float(a["lambda_js"]) == 0.0
        assert float(b["lambda_js"]) == 0.1

        differences = {

            key: {
                "T2": a.get(key),
                "T3": b.get(key)
            }

            for key in sorted(set(a) | set(b))

            if a.get(key) != b.get(key)
        }

        comparisons.append({

            "backbone": backbone,

            "seed": seed,

            "differences": differences
        })

assert len(comparisons) == 9

print("\nT2/T3 CONFIGURATION DIFFERENCES")

print(json.dumps(
    comparisons,
    indent=2
))

# All differences are explicitly recorded.
# Do not silently assume additional differences are harmless.

# ------------------------------------------------------------
# 6. Verify checkpoint-to-ensemble provenance
# ------------------------------------------------------------

tasks = {

    (r["run_id"], r["policy"]): r

    for r in prep["selected_checkpoint_tasks"]
}

receipts = {

    (r["run_id"], r["policy"]): r

    for r in inference["results"]
}

assert len(tasks) == 60
assert set(tasks) == set(receipts)

for key, task in tasks.items():

    r = receipts[key]

    assert r["checkpoint_sha256"] == (
        task["checkpoint_sha256"]
    )

    assert r["selected_epoch"] == (
        task["selected_epoch"]
    )

    assert r["strict_model_load_passed"]

    assert r["fresh_inference_audit_passed"]

    assert sha(
        Path(r["receipt_path"])
    ) == r["receipt_sha256"]

assert len(ensemble["results"]) == 18

for item in ensemble["results"]:

    policy = item["checkpoint_policy"]

    members = item["member_run_ids"]

    assert len(members) == 3

    w = np.asarray(
        item["optimized_weights"],
        dtype=float
    )

    assert w.shape == (3,)
    assert (w >= 0).all()

    assert abs(w.sum() - 1) < 1e-12

    assert np.allclose(
        w * 20,
        np.round(w * 20),
        atol=1e-12
    )

    assert np.allclose(

        item["uniform_weights"],

        [1 / 3] * 3
    )

    for run_id, evidence in zip(

        members,

        item["member_evidence"]
    ):

        key = (run_id, policy)

        assert evidence["checkpoint_sha256"] == (
            tasks[key]["checkpoint_sha256"]
        )

        assert evidence["receipt_sha256"] == (
            receipts[key]["receipt_sha256"]
        )

    assert item["optimization_cohort"] == (
        "source_fusion_challenge"
    )

print("Checkpoint-policy provenance: 60/60 PASS")
print("Ensemble-member provenance: 18/18 PASS")

# ------------------------------------------------------------
# 7. Recover previously prepared evaluation modules
# ------------------------------------------------------------

evaluation_paths = {

    "evaluation_metrics":

        ROOT / "evaluation_preparation_v1"
        / "evaluation_metrics_v2.py",

    "statistical_comparisons":

        ROOT / "statistical_preparation_v1"
        / "statistical_comparisons.py",

    "statistical_plan":

        ROOT / "statistical_preparation_v1"
        / "candidate_statistical_plan.json",

    "explainability_efficiency":

        ROOT / "explainability_efficiency_v1"
        / "explainability_efficiency.py",

    "explainability_plan":

        ROOT / "explainability_efficiency_v1"
        / "candidate_explainability_efficiency_plan.json"
}

module_inventory = {}

for key, path in evaluation_paths.items():

    assert path.is_file(), path

    module_inventory[key] = {

        "path": str(path),

        "sha256": sha(path)
    }

    if path.suffix == ".py":

        source = path.read_text()

        compile(source, str(path), "exec")

        tree = ast.parse(source)

        module_inventory[key]["functions"] = [

            node.name

            for node in tree.body

            if isinstance(node, ast.FunctionDef)
        ]

    print(key, "| AVAILABLE")

# Verify the previously corrected metrics implementation.

assert module_inventory[
    "evaluation_metrics"
]["sha256"] == (
    "97fc41bd0ece31da00c3ad1ba0cd06d4d"
    "0b35df62fabba724b5a8571d765c7e6"
)

statistical_plan = read_json(
    evaluation_paths["statistical_plan"]
)

explainability_plan = read_json(
    evaluation_paths["explainability_plan"]
)

print("\nORIGINAL CANDIDATE STATISTICAL PLAN")

print(json.dumps(
    statistical_plan, indent=2
))

print("\nORIGINAL CANDIDATE EXPLAINABILITY PLAN")

print(json.dumps(
    explainability_plan, indent=2
))

print("\nEVALUATION MODULE INVENTORY")

print(json.dumps(
    module_inventory, indent=2
))

# ------------------------------------------------------------
# 8. Update the consolidated 30-run ledger
# ------------------------------------------------------------

OLD_LEDGER = (
    REVIEW.parent
    / "definitive_run_ledger_30of30.csv"
)

assert sha(OLD_LEDGER) == (
    review["artifact_hashes"][OLD_LEDGER.name]
)

ledger = pd.read_csv(OLD_LEDGER)

assert len(ledger) == 30
assert ledger.run_id.is_unique

assert set(ledger.run_id) == set(registry.run_id)

ledger["fresh_inference_audit_complete"] = True

ledger["fusion_completion_reverified"] = True

ledger["ensemble_member_eligible"] = (
    ledger.regime.isin(["T1", "T2", "T3"])
)

ledger["individual_fusion_rows"] = 1744

ledger["final_test_evaluated"] = False

assert ledger.individual_fusion_rows.sum() == 52320

assert ledger.completed_epochs.sum() == 340

assert ledger.amp_skipped_updates.sum() == 3

# ------------------------------------------------------------
# 9. Permanent consolidated closeout evidence
# ------------------------------------------------------------

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

RELEASE = OUT / STAMP

RELEASE.mkdir(exist_ok=False)

LEDGER = RELEASE / "definitive_run_ledger_final_pretest.csv"

ledger.to_csv(
    LEDGER, index=False
)

assert len(pd.read_csv(LEDGER)) == 30

report = {

    "timestamp": STAMP,

    "protocol_sha256": sha(PROTOCOL),

    "master_inventory_sha256": sha(MASTER),

    "cpu_audit_sha256": sha(AUDIT),

    "fresh_inference_sha256": sha(INFERENCE),

    "ensemble_report_sha256": sha(ENSEMBLE),

    "reviewer_evidence_sha256": sha(REVIEW),

    "correction_receipt_sha256": sha(CORRECTION),

    "verified_completed_runs": 30,

    "verified_completed_epochs": 340,

    "verified_checkpoint_policies": 60,

    "individual_fusion_rows": 52320,

    "optimized_weight_sets": 18,

    "ensemble_prediction_rows": 31392,

    "amp_skipped_updates": 3,

    "positive_t3_js_epochs": 109,

    "zero_non_t3_js_epochs": 231,

    "t2_t3_configuration_comparisons":
        comparisons,

    "evaluation_module_inventory":
        module_inventory,

    "candidate_statistical_plan":
        statistical_plan,

    "candidate_explainability_plan":
        explainability_plan,

    "updated_ledger_sha256":
        sha(LEDGER),

    "training_completion_verified": True,

    "cpu_scientific_audit_complete": True,

    "selected_checkpoint_inference_audit_complete":
        True,

    "fusion_refresh_complete": True,

    "ensemble_weights_frozen": True,

    "reviewer_logged_js_evidence_complete": True,

    "historical_js_gradient_contribution_proven":
        False,

    "cross_platform_bitwise_training_equivalence":
        False,

    "evaluation_protocol_frozen": False,

    "supervisor_final_release_confirmed": False,

    "formal_stage04_gate_passed": False,

    "final_test_access_authorized": False,

    "additional_training": False,

    "test_data_accessed": False
}

REPORT = RELEASE / "stage04_closeout_evidence.json"

with open(REPORT, "x") as f:

    json.dump(
        report,
        f,
        indent=2,
        allow_nan=False
    )

assert read_json(REPORT) == report

# Compact evidence backup.
# Original model checkpoints stay in their verified archives.

BACKUP = OUT / (
    f"BI-EDE_Cell176C_Closeout_{STAMP}.zip"
)

bundle = {

    "closeout/stage04_closeout_evidence.json":
        REPORT,

    "closeout/definitive_run_ledger_final_pretest.csv":
        LEDGER
}

for path in EXPECTED:

    relative = path.relative_to(ROOT)

    bundle[
        "scientific_evidence/" + relative.as_posix()
    ] = path

for key, path in evaluation_paths.items():

    bundle[
        "evaluation_preparation/" + path.name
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

print("\n" + "=" * 70)

print("STATUS: CELL 176C COMPLETE")

print("DEFINITIVE MODELS: 30/30")

print("TRAINING EPOCHS: 340")

print("CPU SCIENTIFIC AUDIT: PASS")

print("GPU SELECTED-CHECKPOINT AUDIT: PASS")

print("FUSION REFRESH: 52320/52320")

print("ENSEMBLE WEIGHTS: 18/18")

print("AMP ACCOUNTING: PASS")

print("LOGGED JS AUDIT: PASS")

print("PRETEST RUN LEDGER: UPDATED")

print("EVALUATION MODULES: AVAILABLE")

print("CANDIDATE EVALUATION PLANS: RECOVERED")

print("FINAL EVALUATION FREEZE: PENDING")

print("STAGE 04 FULL GATE: PENDING")

print("PERMANENT BACKUP: VERIFIED")

print("TEST DATA: LOCKED")

print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))

print("BACKUP:", BACKUP)
print("BACKUP SHA256:", sha(BACKUP))

print("=" * 70)
