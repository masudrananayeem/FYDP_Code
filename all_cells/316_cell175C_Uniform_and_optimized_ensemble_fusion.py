# ============================================================
# BI-EDE | Cell 175C
# Uniform and optimized ensemble fusion
# 18 weight sets | 231 candidates per set
# CPU only | No retraining | No final test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import json
import hashlib
import zipfile

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    log_loss
)

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "ensemble_weight_freeze_v1"

OUT.mkdir(parents=True, exist_ok=True)

INFERENCE = (
    ROOT / "stage04_fresh_inference_v1"
    / "release_20261202T042956_632249Z"
    / "fresh_inference_report.json"
)

LEDGER = INFERENCE.parent / "fusion_prediction_ledger.csv"

PREP = (
    ROOT / "ensemble_inference_preparation_v1"
    / "20261202T035906_046695Z"
    / "ensemble_inference_preparation.json"
)

AUDIT = (
    ROOT / "formal_training_audit_v1"
    / "20261202T035450_693753Z"
    / "scientific_audit_report.json"
)

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

EXPECTED = {

    INFERENCE:
        "4e6d3a5b7b9a0710cb18fe87e7956ae577487e1b7a19dbcf811e4bb810cb33dc",

    LEDGER:
        "e6ce57a0896a2b0c7440eccfa09ec0715d4514ed86dacafbae3b4db18c3eddee",

    PREP:
        "99e100483aff50a69b8722369a4b64811147d5345bf7248365dbe7e72b0c03f7",

    AUDIT:
        "620fcba5690ee8414ad5dfdabc6df59bfadbe00c3cfadc8d09aef394036cf1f3",

    PROTO:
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

# ------------------------------------------------------------
# 1. Verify previous scientific evidence
# ------------------------------------------------------------

for path, expected in EXPECTED.items():

    assert sha(path) == expected, path

inference = json.loads(INFERENCE.read_text())

prep = json.loads(PREP.read_text())

audit = json.loads(AUDIT.read_text())

protocol = json.loads(PROTO.read_text())

assert inference["fresh_inference_audit_complete"]

assert inference["fusion_refresh_complete"]

assert inference["verified_checkpoint_policies"] == 60

assert inference["verified_complete_runs"] == 30

assert inference["fresh_selection_prediction_rows"] == 97440

assert inference["fusion_prediction_rows"] == 52320

assert inference["failures"] == []

assert audit["cpu_scientific_audit_passed"]

for report in [inference, prep, audit]:

    assert report["test_data_accessed"] is False

assert inference["preparation_sha256"] == sha(PREP)

assert inference["scientific_audit_sha256"] == sha(AUDIT)

tasks = {

    (r["run_id"], r["policy"]): r

    for r in prep["selected_checkpoint_tasks"]
}

assert len(tasks) == 60

print("Scientific evidence: PASS")
print("Fresh inference audit: 60/60 PASS")
print("Fusion refresh: 52,320 rows VERIFIED")

# ------------------------------------------------------------
# 2. Verify common source fusion cohorts
# ------------------------------------------------------------

MASK = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_mask_manifest.csv"
)

SCHEDULE = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_challenge_schedule.csv"
)

assert sha(MASK) == (
    protocol["input_artifacts"]
    ["revised_mask_manifest"]["sha256"]
)

assert sha(SCHEDULE) == (
    protocol["input_artifacts"]
    ["revised_challenge_schedule"]["sha256"]
)

manifest = pd.read_csv(MASK)

schedule = pd.read_csv(SCHEDULE)

fusion = manifest.loc[
    manifest.proposed_split == "fusion"
].copy()

selection = manifest.loc[
    manifest.proposed_split == "selection"
].copy()

train = manifest.loc[
    manifest.proposed_split == "train"
].copy()

challenge = schedule.loc[
    schedule.file_id.isin(fusion.file_id)
].copy()

assert len(fusion) == 236
assert len(challenge) == 636

assert fusion.file_id.is_unique
assert challenge.variant_id.is_unique

assert challenge.file_id.nunique() == 212

assert challenge.groupby(
    "file_id"
).size().eq(3).all()

assert set(fusion.file_id).isdisjoint(
    selection.file_id
)

assert set(fusion.file_id).isdisjoint(
    train.file_id
)

labels = dict(zip(
    fusion.file_id,
    fusion.class_id.astype(int)
))

variants = set(zip(
    challenge.file_id,
    challenge.variant_id
))

PCOLS = ["p_0", "p_1", "p_2"]

print("Source fusion cohort: PASS")
print("Selection/fusion isolation: PASS")

# ------------------------------------------------------------
# 3. Verify every checkpoint-linked prediction receipt
# ------------------------------------------------------------

predictions = {}

receipt_index = {}

probability_errors = []
nll_errors = []
changed_images = 0
total_rows = 0

ledger = pd.read_csv(LEDGER)

assert len(ledger) == 60

assert not ledger.duplicated(
    ["run_id", "policy"]
).any()

ledger_map = {

    (r["run_id"], r["policy"]): r

    for r in ledger.to_dict("records")
}

assert set(ledger_map) == set(tasks)

def validate(frame, cohort):

    assert len(frame) == (
        236 if cohort == "clean" else 636
    )

    expected_labels = frame.file_id.map(labels)

    assert expected_labels.notna().all()

    assert np.array_equal(

        expected_labels.to_numpy(dtype=int),

        frame.label.to_numpy(dtype=int)
    )

    if cohort == "clean":

        assert frame.file_id.is_unique

        assert set(frame.file_id) == set(labels)

    else:

        assert frame.variant_id.is_unique

        assert set(zip(

            frame.file_id,

            frame.variant_id

        )) == variants

    p = frame[PCOLS].to_numpy(dtype=float)

    assert np.isfinite(p).all()

    assert (p >= 0).all()
    assert (p <= 1).all()

    assert np.max(
        np.abs(p.sum(axis=1) - 1)
    ) < 1e-5

    assert np.isfinite(frame.nll).all()

    assert (frame.nll >= -1e-7).all()

for result in inference["results"]:

    key = (
        result["run_id"],
        result["policy"]
    )

    assert key not in receipt_index

    task = tasks[key]
    row = ledger_map[key]

    receipt_path = Path(
        result["receipt_path"]
    )

    assert sha(receipt_path) == (
        result["receipt_sha256"]
    )

    assert sha(receipt_path) == (
        row["receipt_sha256"]
    )

    receipt = json.loads(
        receipt_path.read_text()
    )

    assert receipt["run_id"] == key[0]
    assert receipt["policy"] == key[1]

    assert receipt["checkpoint_sha256"] == (
        task["checkpoint_sha256"]
    )

    assert receipt["checkpoint_sha256"] == (
        row["checkpoint_sha256"]
    )

    assert receipt["config_sha256"] == (
        task["config_sha256"]
    )

    assert receipt["selected_epoch"] == (
        task["selected_epoch"]
    )

    assert receipt["protocol_sha256"] == sha(PROTO)

    assert receipt["settings_sha256"] == (
        inference["settings_sha256"]
    )

    assert receipt["cache_receipt_sha256"] == (
        inference["cache_receipt_sha256"]
    )

    assert receipt["strict_model_load_passed"]

    assert receipt["fresh_inference_audit_passed"]

    assert receipt["optimizer_updates"] == 0

    assert receipt["test_data_accessed"] is False

    for c in receipt["selection_comparisons"].values():

        assert c["passed"]

        assert c[
            "max_probability_absolute_error"
        ] <= 1e-4

        assert c[
            "max_nll_absolute_error"
        ] <= 1e-3

        assert c[
            "changed_image_level_predictions"
        ] == 0

        probability_errors.append(
            c["max_probability_absolute_error"]
        )

        nll_errors.append(
            c["max_nll_absolute_error"]
        )

        changed_images += c[
            "changed_image_level_predictions"
        ]

    assert set(receipt["artifact_hashes"]) == {

        "selection_clean_predictions.csv",

        "selection_challenge_predictions.csv",

        "fusion_clean_predictions.csv",

        "fusion_challenge_predictions.csv"
    }

    for filename, expected in (
        receipt["artifact_hashes"].items()
    ):

        assert sha(
            receipt_path.parent / filename
        ) == expected

    for cohort in ["clean", "challenge"]:

        path = receipt_path.parent / (
            f"fusion_{cohort}_predictions.csv"
        )

        frame = pd.read_csv(path)

        validate(frame, cohort)

        keys = ["file_id"]

        if cohort == "challenge":

            keys.append("variant_id")

        frame = frame.sort_values(
            keys
        ).reset_index(drop=True)

        predictions[
            (*key, cohort)
        ] = frame

        total_rows += len(frame)

    receipt_index[key] = {

        "receipt_path": str(receipt_path),

        "receipt_sha256": sha(receipt_path),

        "checkpoint_sha256":
            task["checkpoint_sha256"]
    }

assert set(receipt_index) == set(tasks)

assert len(predictions) == 120

assert total_rows == 52320

assert len(probability_errors) == 120
assert changed_images == 0

print("Checkpoint-linked receipts: 60/60 PASS")
print("Prediction files: 120/120 PASS")

print(
    "Maximum probability difference:",
    max(probability_errors)
)

print(
    "Maximum NLL difference:",
    max(nll_errors)
)

# ------------------------------------------------------------
# 4. Frozen simplex weight search
# ------------------------------------------------------------

# Integer grid avoids floating-point step accumulation.
# 0.05 increments = integer units out of 20.

grid = []

for i in range(21):

    for j in range(21 - i):

        k = 20 - i - j

        grid.append(
            np.array([i, j, k], dtype=float) / 20
        )

GRID = np.stack(grid)

UNIFORM = np.array(
    [1 / 3, 1 / 3, 1 / 3],
    dtype=float
)

assert GRID.shape == (231, 3)

assert np.allclose(
    GRID.sum(axis=1), 1
)

assert (GRID >= 0).all()

assert len(np.unique(
    GRID, axis=0
)) == 231

TIE_TOL = 1e-12

print("Simplex candidates: 231")
print("Uniform primary weights:", UNIFORM.tolist())

# ------------------------------------------------------------
# 5. Align predictions and evaluate ensemble probabilities
# ------------------------------------------------------------

def align_members(composition, cohort):

    members = composition["member_run_ids"]

    policy = composition["policy"]

    frames = [

        predictions[(run_id, policy, cohort)]

        for run_id in members
    ]

    key_columns = ["file_id", "label"]

    if cohort == "challenge":

        key_columns.insert(1, "variant_id")

    base = frames[0][key_columns].copy()

    for frame in frames[1:]:

        pd.testing.assert_frame_equal(

            base,

            frame[key_columns],

            check_dtype=False
        )

    probabilities = np.stack([

        f[PCOLS].to_numpy(dtype=np.float64)

        for f in frames

    ], axis=0)

    assert probabilities.shape == (

        3, len(base), 3
    )

    return base, probabilities

def fuse(probabilities, weights):

    weights = np.asarray(
        weights, dtype=np.float64
    )

    assert weights.shape == (3,)
    assert (weights >= 0).all()

    assert abs(
        weights.sum() - 1
    ) < 1e-12

    p = np.einsum(
        "m,mnc->nc",
        weights,
        probabilities
    )

    assert np.isfinite(p).all()
    assert (p >= 0).all()

    # Normalize floating-point rounding only.

    totals = p.sum(axis=1, keepdims=True)

    assert np.max(
        np.abs(totals - 1)
    ) < 1e-5

    return p / totals

def evaluate_fusion(base, p):

    frame = base.copy()

    frame[PCOLS] = p

    y = frame.label.to_numpy(dtype=int)

    eps = np.finfo(np.float64).eps

    frame["nll"] = -np.log(

        np.clip(

            p[np.arange(len(y)), y],

            eps,

            1 - eps
        )
    )

    # Same original-image metric convention:
    # mean variant NLL, mean variant probability.

    grouped = frame.groupby(
        "file_id", as_index=False
    ).agg({

        "label": "first",

        "p_0": "mean",

        "p_1": "mean",

        "p_2": "mean",

        "nll": "mean"
    })

    truth = grouped.label.to_numpy(dtype=int)

    predicted = grouped[
        PCOLS
    ].to_numpy().argmax(axis=1)

    metrics = {

        "nll": float(
            grouped.nll.mean()
        ),

        "macro_f1": float(

            f1_score(

                truth,
                predicted,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),

        "accuracy": float(
            accuracy_score(truth, predicted)
        ),

        "original_images": len(grouped),

        "prediction_rows": len(frame)
    }

    # Clean = one row/image; challenge = three/image.
    # Thus row-weighted and image-weighted NLL agree.

    assert abs(

        metrics["nll"]

        - log_loss(y, p, labels=[0, 1, 2])

    ) < 1e-10

    return metrics, frame

# ------------------------------------------------------------
# 6. Optimize and freeze all 18 weight sets
# ------------------------------------------------------------

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

RELEASE = OUT / STAMP

RELEASE.mkdir(exist_ok=False)

compositions = prep["ensemble_compositions"]

assert len(compositions) == 18

assert {

    (c["regime"], int(c["seed"]), c["policy"])

    for c in compositions

} == {

    (regime, seed, policy)

    for regime in ["T1", "T2", "T3"]

    for seed in [42, 123, 2026]

    for policy in ["challenge", "clean"]
}

BACKBONES = [

    "mobilenet_v3_small",

    "efficientnet_b0",

    "convnext_tiny"
]

weight_results = []

search_records = []

metric_records = []

artifacts = {}

for number, composition in enumerate(
    compositions, 1
):

    regime = composition["regime"]

    seed = int(composition["seed"])

    policy = composition["policy"]

    members = composition["member_run_ids"]

    assert composition["backbone_order"] == BACKBONES

    assert members == [

        f"{regime}__{b}__seed{seed}"

        for b in BACKBONES
    ]

    ensemble_id = (
        f"{regime}__seed{seed}__{policy}"
    )

    base, probabilities = align_members(

        composition, "challenge"
    )

    y = base.label.to_numpy(dtype=int)

    # Optimize exclusively on source fusion challenge.

    scores = np.array([

        log_loss(

            y,

            fuse(probabilities, w),

            labels=[0, 1, 2]
        )

        for w in GRID
    ])

    assert np.isfinite(scores).all()

    minimum = float(scores.min())

    tied = np.flatnonzero(

        np.abs(scores - minimum) <= TIE_TOL
    )

    # Tie-break:
    # nearest to uniform, then lexicographic order.

    best_index = min(

        tied.tolist(),

        key=lambda idx: (

            round(
                float(
                    np.sum(
                        (GRID[idx] - UNIFORM) ** 2
                    )
                ),
                14
            ),

            tuple(GRID[idx].tolist())
        )
    )

    best = GRID[best_index].copy()

    assert abs(
        best.sum() - 1
    ) < 1e-12

    assert scores[best_index] <= (
        minimum + TIE_TOL
    )

    for i, w in enumerate(GRID):

        search_records.append({

            "ensemble_id": ensemble_id,

            "w_mobile": float(w[0]),

            "w_efficientnet": float(w[1]),

            "w_convnext": float(w[2]),

            "fusion_challenge_nll":
                float(scores[i]),

            "selected": i == best_index
        })

    record = {

        "ensemble_id": ensemble_id,

        "regime": regime,

        "seed": seed,

        "checkpoint_policy": policy,

        "member_run_ids": members,

        "backbone_order": BACKBONES,

        "member_evidence": [

            receipt_index[(r, policy)]

            for r in members
        ],

        "uniform_weights": UNIFORM.tolist(),

        "optimized_weights": best.tolist(),

        "optimization_cohort":
            "source_fusion_challenge",

        "candidate_count": 231,

        "minimum_grid_nll": minimum,

        "selected_grid_nll":
            float(scores[best_index]),

        "numerically_tied_candidates":
            len(tied),

        "test_data_accessed": False
    }

    for method, w in [

        ("uniform", UNIFORM),

        ("weighted", best)
    ]:

        for cohort in [
            "clean", "challenge"
        ]:

            cohort_base, cohort_probs = (
                align_members(
                    composition, cohort
                )
            )

            p = fuse(cohort_probs, w)

            metrics, frame = evaluate_fusion(

                cohort_base, p
            )

            filename = (

                f"{ensemble_id}__"

                f"{method}__{cohort}.csv"
            )

            path = RELEASE / filename

            frame.to_csv(path, index=False)

            assert len(
                pd.read_csv(path)
            ) == len(frame)

            artifacts[filename] = sha(path)

            metric_records.append({

                "ensemble_id": ensemble_id,

                "regime": regime,

                "seed": seed,

                "checkpoint_policy": policy,

                "fusion_method": method,

                "cohort": cohort,

                **metrics
            })

            record[
                f"{method}_{cohort}_metrics"
            ] = metrics

    weight_results.append(record)

    print(

        f"{number:02d}/18",

        "|", ensemble_id,

        "| Weights:", best.tolist(),

        "| Uniform NLL:", round(

            record[
                "uniform_challenge_metrics"
            ]["nll"], 6
        ),

        "| Weighted NLL:", round(

            record[
                "weighted_challenge_metrics"
            ]["nll"], 6
        )
    )

# ------------------------------------------------------------
# 7. Global ensemble accounting
# ------------------------------------------------------------

assert len(weight_results) == 18

search_table = pd.DataFrame(
    search_records
)

metrics_table = pd.DataFrame(
    metric_records
)

assert len(search_table) == 18 * 231

assert search_table.groupby(
    "ensemble_id"
).selected.sum().eq(1).all()

assert len(metrics_table) == 18 * 2 * 2

assert len(artifacts) == 72

ensemble_prediction_rows = int(

    metrics_table.prediction_rows.sum()
)

assert ensemble_prediction_rows == (
    18 * 2 * (236 + 636)
)

weights_table = pd.DataFrame([

    {

        "ensemble_id": r["ensemble_id"],

        "regime": r["regime"],

        "seed": r["seed"],

        "checkpoint_policy":
            r["checkpoint_policy"],

        "w_mobile":
            r["optimized_weights"][0],

        "w_efficientnet":
            r["optimized_weights"][1],

        "w_convnext":
            r["optimized_weights"][2],

        "uniform_challenge_nll":
            r["uniform_challenge_metrics"]["nll"],

        "weighted_challenge_nll":
            r["weighted_challenge_metrics"]["nll"],

        "uniform_challenge_macro_f1":
            r["uniform_challenge_metrics"]["macro_f1"],

        "weighted_challenge_macro_f1":
            r["weighted_challenge_metrics"]["macro_f1"]
    }

    for r in weight_results
])

tables = {

    "frozen_ensemble_weights.csv":
        weights_table,

    "complete_weight_grid_search.csv":
        search_table,

    "source_fusion_metrics.csv":
        metrics_table
}

for name, frame in tables.items():

    path = RELEASE / name

    frame.to_csv(path, index=False)

    assert len(pd.read_csv(path)) == len(frame)

    artifacts[name] = sha(path)

# ------------------------------------------------------------
# 8. Permanent ensemble weight freeze
# ------------------------------------------------------------

report = {

    "timestamp": STAMP,

    "protocol_sha256": sha(PROTO),

    "scientific_audit_sha256": sha(AUDIT),

    "inference_report_sha256": sha(INFERENCE),

    "prediction_ledger_sha256": sha(LEDGER),

    "preparation_sha256": sha(PREP),

    "verified_individual_runs": 30,

    "verified_checkpoint_policies": 60,

    "individual_fusion_prediction_rows": 52320,

    "uniform_ensemble_primary": True,

    "weighted_ensemble_secondary": True,

    "seed_matched_ensembles": 9,

    "ensemble_checkpoint_policy_count": 18,

    "optimized_weight_sets": 18,

    "simplex_step": 0.05,

    "candidate_count_per_set": 231,

    "total_candidate_evaluations":
        len(search_table),

    "numerical_tie_tolerance": TIE_TOL,

    "tie_break":
        "closest_to_uniform_then_lexicographic",

    "maximum_fresh_probability_difference":
        max(probability_errors),

    "maximum_fresh_nll_difference":
        max(nll_errors),

    "changed_image_level_predictions": 0,

    "ensemble_prediction_rows":
        ensemble_prediction_rows,

    "optimization_cohort":
        "source_fusion_challenge",

    "results": weight_results,

    "artifact_hashes": artifacts,

    "ensemble_weights_frozen": True,

    "fresh_inference_audit_complete": True,

    "formal_stage04_gate_passed": False,

    "additional_training": False,

    "test_data_accessed": False
}

REPORT = RELEASE / (
    "frozen_ensemble_report.json"
)

with open(REPORT, "x") as f:

    json.dump(
        report,
        f,
        indent=2,
        allow_nan=False
    )

assert json.loads(
    REPORT.read_text()
) == report

# ------------------------------------------------------------
# 9. Permanent backup with full readback
# ------------------------------------------------------------

BACKUP = OUT / (
    f"BI-EDE_Cell175C_Ensemble_{STAMP}.zip"
)

with zipfile.ZipFile(

    BACKUP,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for path in sorted(RELEASE.iterdir()):

        z.write(path, path.name)

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    assert set(z.namelist()) == {

        p.name for p in RELEASE.iterdir()
    }

    for path in RELEASE.iterdir():

        assert hashlib.sha256(

            z.read(path.name)

        ).hexdigest() == sha(path)

for path, expected in EXPECTED.items():

    assert sha(path) == expected

# ------------------------------------------------------------
# 10. Final output
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FROZEN ENSEMBLE WEIGHTS")
print("=" * 70)

print(
    weights_table.to_string(index=False)
)

print("\nSOURCE FUSION CHALLENGE SUMMARY")

primary = metrics_table.loc[

    metrics_table.checkpoint_policy.eq(
        "challenge"
    )

    & metrics_table.cohort.eq(
        "challenge"
    )
]

print(

    primary.groupby(

        ["regime", "fusion_method"]

    ).agg(

        mean_macro_f1=("macro_f1", "mean"),

        std_macro_f1=("macro_f1", "std"),

        mean_nll=("nll", "mean"),

        mean_accuracy=("accuracy", "mean")

    ).to_string()
)

print("\n" + "=" * 70)
print("STATUS: CELL 175C COMPLETE")
print("INDIVIDUAL MODELS: 30/30")
print("FUSION PREDICTIONS: 52320/52320")
print("OPTIMIZED WEIGHT SETS: 18/18")
print("GRID CANDIDATE EVALUATIONS: 4158")
print("ENSEMBLE PREDICTION FILES: 72")
print("ENSEMBLE PREDICTION ROWS:",
      ensemble_prediction_rows)
print("UNIFORM ENSEMBLE: PRIMARY")
print("WEIGHTED ENSEMBLE: SECONDARY")
print("ENSEMBLE WEIGHTS: FROZEN")
print("PERMANENT BACKUP: VERIFIED")
print("STAGE 04 FULL GATE: PENDING")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))
print("BACKUP:", BACKUP)
print("BACKUP SHA256:", sha(BACKUP))
print("=" * 70)
