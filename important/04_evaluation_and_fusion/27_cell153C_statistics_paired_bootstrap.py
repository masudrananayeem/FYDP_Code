# ============================================================
# BI-EDE | Cell 153C
# Statistical comparison and prediction alignment
# CPU only | Synthetic tests | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import zipfile
import importlib.util
import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "statistical_preparation_v1"
OUT.mkdir(exist_ok=True)

METRICS = (
    ROOT / "evaluation_preparation_v1"
    / "evaluation_metrics_v2.py"
)

EXPECTED_SHA = (
    "97fc41bd0ece31da00c3ad1ba0cd06d4d0"
    "b35df62fabba724b5a8571d765c7e6"
)

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()

assert sha(METRICS) == EXPECTED_SHA

spec = importlib.util.spec_from_file_location(
    "evaluation153", METRICS
)

ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

print("Corrected evaluation module: VERIFIED")

# ------------------------------------------------------------
# 1. Reusable statistical comparison functions
# ------------------------------------------------------------

SOURCE = r'''
import numpy as np
import pandas as pd

SEEDS = [42, 123, 2026]
PROB_COLUMNS = ["p_0", "p_1", "p_2"]

def align_predictions(frame, manifest):

    required = {
        "file_id", "label",
        "p_0", "p_1", "p_2"
    }

    assert required.issubset(frame.columns)

    assert {"file_id", "label"}.issubset(
        manifest.columns
    )

    assert frame.file_id.notna().all()
    assert manifest.file_id.notna().all()

    assert frame.file_id.is_unique
    assert manifest.file_id.is_unique

    assert set(frame.file_id) == set(
        manifest.file_id
    )

    indexed = frame.set_index("file_id")

    aligned = indexed.loc[
        manifest.file_id.tolist()
    ].reset_index()

    assert np.array_equal(
        aligned.file_id.to_numpy(),
        manifest.file_id.to_numpy()
    )

    assert np.array_equal(
        aligned.label.to_numpy(),
        manifest.label.to_numpy()
    )

    p = aligned[
        PROB_COLUMNS
    ].to_numpy(dtype=np.float64)

    assert p.shape == (len(manifest), 3)
    assert np.isfinite(p).all()
    assert (p >= 0).all()

    assert np.max(
        np.abs(p.sum(axis=1) - 1)
    ) <= 1e-6

    return p

def seed_matched_contrast(
    reference_frames,
    proposed_frames,
    manifest,
    evaluation,
    group_column=None,
    repeats=10000,
    bootstrap_seed=2026
):

    assert set(reference_frames) == set(SEEDS)
    assert set(proposed_frames) == set(SEEDS)

    assert len(manifest) > 0
    assert manifest.file_id.is_unique

    labels = manifest.label.to_numpy()

    assert set(labels) == {0, 1, 2}

    y = labels.astype(int)

    reference = {}
    proposed = {}

    for seed in SEEDS:

        reference[seed] = align_predictions(
            reference_frames[seed],
            manifest
        )

        proposed[seed] = align_predictions(
            proposed_frames[seed],
            manifest
        )

    groups = None

    if group_column is not None:

        assert group_column in manifest.columns

        assert manifest[
            group_column
        ].notna().all()

        groups = manifest[
            group_column
        ].astype(str).to_numpy()

    result = evaluation.paired_bootstrap(
        y,
        reference,
        proposed,
        groups=groups,
        repeats=repeats,
        bootstrap_seed=bootstrap_seed
    )

    result["n_images"] = len(y)

    result["n_resampling_units"] = (
        len(np.unique(groups))
        if groups is not None else len(y)
    )

    result["paired_image_alignment_verified"] = True

    result["mean_macro_f1_difference_pp"] = (
        result["mean_macro_f1_difference"] * 100
    )

    result["ci95_lower_pp"] = (
        result["ci95_lower"] * 100
    )

    result["ci95_upper_pp"] = (
        result["ci95_upper"] * 100
    )

    return result

def holm_adjust(pvalues, alpha=0.05):

    p = np.asarray(
        pvalues,
        dtype=np.float64
    )

    assert p.ndim == 1
    assert len(p) > 0

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    assert 0 < alpha < 1

    order = np.argsort(
        p,
        kind="stable"
    )

    m = len(p)

    sorted_p = p[order]

    adjusted_sorted = np.maximum.accumulate(
        sorted_p * np.arange(m, 0, -1)
    )

    adjusted_sorted = np.minimum(
        adjusted_sorted, 1
    )

    adjusted = np.empty_like(p)

    adjusted[order] = adjusted_sorted

    return {
        "raw_pvalues": p.tolist(),
        "holm_adjusted_pvalues": adjusted.tolist(),
        "reject": (adjusted <= alpha).tolist(),
        "alpha": alpha,
        "family_size": m
    }

def summarize_seed_metrics(values):

    assert set(values) == set(SEEDS)

    array = np.array([
        values[s] for s in SEEDS
    ], dtype=float)

    assert np.isfinite(array).all()

    return {
        "seed_order": SEEDS,
        "seed_values": array.tolist(),
        "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1))
    }

def paired_generalization_gap(
    internal_metrics,
    external_metrics
):

    assert set(internal_metrics) == set(SEEDS)
    assert set(external_metrics) == set(SEEDS)

    gaps = {
        seed: (
            internal_metrics[seed]
            - external_metrics[seed]
        )
        for seed in SEEDS
    }

    return summarize_seed_metrics(gaps)
'''

MODULE = OUT / "statistical_comparisons.py"

compile(SOURCE, str(MODULE), "exec")

if MODULE.exists():
    assert MODULE.read_text() == SOURCE
else:
    MODULE.write_text(SOURCE)

spec = importlib.util.spec_from_file_location(
    "statistics153", MODULE
)

stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)

# ------------------------------------------------------------
# 2. Synthetic prediction alignment
# ------------------------------------------------------------

y = np.tile([0, 1, 2], 20)

manifest = pd.DataFrame({
    "file_id": [
        f"SYNTHETIC_{i:03d}"
        for i in range(len(y))
    ],
    "label": y,
    "proxy_group": np.repeat(
        np.arange(20), 3
    )
})

perfect = np.eye(3)[y]
wrong = np.eye(3)[(y + 1) % 3]

def prediction_frame(p):

    frame = manifest[
        ["file_id", "label"]
    ].copy()

    frame[[
        "p_0", "p_1", "p_2"
    ]] = p

    return frame.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

good = prediction_frame(perfect)
bad = prediction_frame(wrong)

aligned = stats.align_predictions(
    good, manifest
)

assert np.array_equal(
    aligned, perfect
)

print("Shuffled prediction alignment: PASS")

# ------------------------------------------------------------
# 3. Negative controls
# ------------------------------------------------------------

def expect_rejection(frame, description):

    rejected = False

    try:

        stats.align_predictions(
            frame, manifest
        )

    except AssertionError:

        rejected = True

    assert rejected, description

    print(description, "| PASS")

expect_rejection(
    good.iloc[:-1],
    "Missing image rejection"
)

expect_rejection(
    pd.concat([good, good.iloc[:1]]),
    "Duplicate image rejection"
)

wrong_label = good.copy()

wrong_label.loc[0, "label"] = (
    wrong_label.loc[0, "label"] + 1
) % 3

expect_rejection(
    wrong_label,
    "Label mismatch rejection"
)

invalid_probability = good.copy()

invalid_probability.loc[
    0, "p_0"
] += 0.1

expect_rejection(
    invalid_probability,
    "Invalid probability rejection"
)

# ------------------------------------------------------------
# 4. Seed-matched bootstrap comparison
# ------------------------------------------------------------

reference = {
    seed: bad.copy()
    for seed in stats.SEEDS
}

proposed = {
    seed: good.copy()
    for seed in stats.SEEDS
}

result = stats.seed_matched_contrast(
    reference,
    proposed,
    manifest,
    ev,
    repeats=10000,
    bootstrap_seed=2026
)

assert np.isclose(
    result["mean_macro_f1_difference"], 1
)

assert np.isclose(
    result["ci95_lower"], 1
)

assert np.isclose(
    result["ci95_upper"], 1
)

print("10,000 seed-matched paired replicates: PASS")

# ------------------------------------------------------------
# 5. Proxy-group bootstrap sensitivity
# ------------------------------------------------------------

cluster = stats.seed_matched_contrast(
    proposed,
    proposed,
    manifest,
    ev,
    group_column="proxy_group",
    repeats=10000,
    bootstrap_seed=2026
)

assert cluster["n_resampling_units"] == 20
assert cluster["mean_macro_f1_difference"] == 0
assert cluster["ci95_lower"] == 0
assert cluster["ci95_upper"] == 0

print("10,000 group-preserving replicates: PASS")

# ------------------------------------------------------------
# 6. Holm adjustment mathematical check
# ------------------------------------------------------------

holm = stats.holm_adjust([
    0.01, 0.04, 0.03
])

assert np.allclose(
    holm["holm_adjusted_pvalues"],
    [0.03, 0.06, 0.06]
)

assert holm["reject"] == [
    True, False, False
]

print("Holm multiplicity adjustment: PASS")

# ------------------------------------------------------------
# 7. Generalization gap check
# ------------------------------------------------------------

gap = stats.paired_generalization_gap(
    {
        42: 0.9,
        123: 0.8,
        2026: 0.85
    },
    {
        42: 0.7,
        123: 0.6,
        2026: 0.65
    }
)

assert np.isclose(gap["mean"], 0.2)
assert np.isclose(gap["sample_sd"], 0)

print("Seed-paired generalization gap: PASS")

# ------------------------------------------------------------
# 8. Candidate statistical analysis plan
# No test access or final protocol freeze
# ------------------------------------------------------------

plan = {
    "primary_endpoint": (
        "External broad existing-label agreement macro-F1 "
        "under revised research scope"
    ),

    "primary_contrast": {
        "reference": "T1_uniform",
        "proposed": "T3_uniform",
        "checkpoint_policy": "best_challenge",
        "estimand": (
            "Mean of three matched-seed macro-F1 differences"
        ),
        "bootstrap_repeats": 10000,
        "candidate_bootstrap_seed": 2026,
        "confidence_interval": "Percentile 95%",
        "improvement_rule": "Lower CI bound above zero"
    },

    "secondary_contrasts": [
        "T2_uniform_minus_T1_uniform",
        "T3_uniform_minus_T2_uniform",
        "Weighted_vs_uniform_within_regime",
        "T4_vs_T1_T2_T3_EfficientNet"
    ],

    "sensitivity_analyses": [
        "Clean-selected checkpoint policy",
        "Proxy-group-preserving bootstrap"
    ],

    "resampling": {
        "same_indices_across_regimes_and_seeds": True,
        "verified_plant_ids_available": False,
        "primary_unit_candidate": "image",
        "proxy_cluster_sensitivity": True,
        "proxy_groups_are_not_verified_plant_ids": True
    },

    "multiplicity": {
        "holm_utility_verified": True,
        "valid_secondary_pvalue_method_pending": True,
        "confirmatory_secondary_family_pending": True,
        "unadjusted_secondary_intervals": "Exploratory"
    },

    "limitations": [
        "Existing labels are not independent pathology confirmation.",
        "Image-level uncertainty may underestimate dependence.",
        "Proxy groups are not verified plant identities.",
        "Bootstrap CIs are conditional on the three realized seeds.",
        "MobileNet platform migration is a potential confound.",
        "No pooled-seed pseudo-replication.",
        "No test-guided tuning or checkpoint selection."
    ],

    "metrics_module_sha256": EXPECTED_SHA,
    "statistics_module_sha256": sha(MODULE),
    "synthetic_verification_only": True,
    "final_protocol_frozen": False,
    "actual_test_evaluation": False,
    "test_data_accessed": False
}

PLAN = OUT / "candidate_statistical_plan.json"

PLAN.write_text(
    json.dumps(plan, indent=2)
)

# ------------------------------------------------------------
# 9. Permanent verification backup
# ------------------------------------------------------------

report = {
    "prediction_alignment": "PASS",
    "negative_controls": 4,
    "image_bootstrap_repeats": 10000,
    "group_bootstrap_repeats": 10000,
    "holm_mathematical_check": "PASS",
    "generalization_gap_check": "PASS",
    "statistics_module_sha256": sha(MODULE),
    "candidate_plan_sha256": sha(PLAN),
    "synthetic_only": True,
    "test_data_accessed": False
}

REPORT = OUT / "verification_report.json"

REPORT.write_text(
    json.dumps(report, indent=2)
)

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

BACKUP = ROOT / (
    f"BI-EDE_Statistical_Preparation_{STAMP}.zip"
)

files = [
    METRICS,
    MODULE,
    PLAN,
    REPORT
]

integrity = {
    p.name: sha(p)
    for p in files
}

with zipfile.ZipFile(
    BACKUP,
    "x",
    zipfile.ZIP_DEFLATED
) as z:

    for p in files:
        z.write(p, p.name)

    z.writestr(
        "integrity.json",
        json.dumps(integrity, indent=2)
    )

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for name, checksum in integrity.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == checksum

print("\n" + "=" * 60)
print("STATUS: CELL 153C COMPLETE")
print("PREDICTION ALIGNMENT: PASS")
print("NEGATIVE CONTROLS: 4/4 PASS")
print("PAIRED BOOTSTRAP: PASS")
print("PROXY-GROUP BOOTSTRAP: PASS")
print("HOLM ADJUSTMENT UTILITY: PASS")
print("GENERALIZATION GAP: PASS")
print("PERMANENT BACKUP: PASS")
print("STATISTICAL PROTOCOL FREEZE: PENDING")
print("ACTUAL TEST EVALUATION: NOT STARTED")
print("TEST DATA: LOCKED")
print("BACKUP:", BACKUP)
print("SHA256:", sha(BACKUP))
print("=" * 60)
