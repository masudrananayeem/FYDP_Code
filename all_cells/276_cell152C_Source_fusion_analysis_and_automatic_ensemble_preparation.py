# ============================================================
# BI-EDE | Cell 152C
# Source fusion analysis and automatic ensemble preparation
# CPU only | No training | No test access
# ============================================================

from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations

import hashlib
import json
import zipfile
import io
import importlib.util
import numpy as np
import pandas as pd

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "ensemble_analysis_v1" / STAMP
OUT.mkdir(parents=True, exist_ok=False)

def sha(p):
    h = hashlib.sha256()

    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)

    return h.hexdigest()

def readj(p):
    return json.loads(Path(p).read_text())

def savej(p, obj):
    Path(p).write_text(
        json.dumps(obj, indent=2, default=str)
    )

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

PROTO = ROOT / "definitive_protocol_v1"

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

registry = pd.read_csv(
    PROTO / "run_registry.csv"
)

assert len(registry) == 30

# ------------------------------------------------------------
# 1. Verified evaluation utilities
# ------------------------------------------------------------

module = (
    ROOT / "evaluation_preparation_v1"
    / "evaluation_metrics.py"
)

assert sha(module) == (
    "8d903211dcd8114bb03b17fdb2184c30d"
    "772a32553859ac7b2785c37558b407b"
)

spec = importlib.util.spec_from_file_location(
    "evaluation152", module
)

ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

print("Frozen protocol and evaluation utilities: PASS")

# ------------------------------------------------------------
# 2. Verified prediction locations
# ------------------------------------------------------------

MOBILE = ROOT / "colab_baseline_completion_v1"

EFF = ROOT / "efficientnet_baseline_completion_v2"

STAGE4 = ROOT / "stage04_fusion_completion_v3"

CONV = (
    ROOT / "convnext_t1_fusion_recovery_v1"
    / "BI-EDE_ConvNeXt_T1_Fusion_20261201T002751_059201Z.zip"
)

assert sha(CONV) == (
    "b104a18f24769e746c11a8cac61cddb913"
    "44c75e99e8d6b7c35bcc2911ccd7ed"
)

MASTER = ROOT / "BI-EDE_Kaggle_Master_Stage04_V3.zip"

assert sha(MASTER) == (
    "b7adaaff8966ba05b306ccff1bcee0d73"
    "a001901e591031ab0eec999b7c0d66c"
)

with zipfile.ZipFile(MASTER) as z:
    frozen_t1_weights = json.loads(
        z.read("T1_fusion_weights.json")
    )

backbones = [
    "mobilenet_v3_small",
    "efficientnet_b0",
    "convnext_tiny"
]

seeds = [42, 123, 2026]

policies = [
    "best_challenge",
    "best_clean"
]

partitions = [
    "fusion_clean",
    "fusion_challenge"
]

def get_predictions(
    regime, backbone, seed, policy, partition
):

    rid = f"{regime}__{backbone}__seed{seed}"

    filename = f"{partition}_predictions.csv"

    relative = f"{policy}/{filename}"

    if regime == "T1":

        if backbone == "convnext_tiny":

            with zipfile.ZipFile(CONV) as z:

                integrity = json.loads(
                    z.read("integrity.json")
                )

                member = f"{rid}/{relative}"
                raw = z.read(member)

                assert hashlib.sha256(
                    raw
                ).hexdigest() == integrity[member]

        else:

            folder = (
                MOBILE if backbone == backbones[0]
                else EFF
            ) / rid

            integrity = readj(
                folder / "integrity.json"
            )

            p = folder / relative

            assert sha(p) == integrity[relative]

            raw = p.read_bytes()

    else:

        archive = STAGE4 / f"{rid}_fusion.zip"

        if not archive.exists():
            return None

        with zipfile.ZipFile(archive) as z:

            integrity = json.loads(
                z.read("integrity.json")
            )

            report_raw = z.read(
                "fusion_completion.json"
            )

            assert hashlib.sha256(
                report_raw
            ).hexdigest() == integrity[
                "fusion_completion.json"
            ]

            report = json.loads(report_raw)

            assert report["run_id"] == rid
            assert report["checkpoint_audit_passed"]
            assert report["checkpoint_policies"] == 2
            assert report["test_data_accessed"] is False

            raw = z.read(relative)

            assert hashlib.sha256(
                raw
            ).hexdigest() == integrity[relative]

    df = pd.read_csv(io.BytesIO(raw))

    keys = ["file_id", "label"]

    if partition == "fusion_challenge":
        keys.append("variant_id")

    df = df.sort_values(keys).reset_index(drop=True)

    assert len(df) == (
        636 if partition == "fusion_challenge"
        else 236
    )

    assert not df.duplicated(keys).any()

    p = df[
        ["p_0", "p_1", "p_2"]
    ].to_numpy(dtype=np.float64)

    ev.validate(
        df.label.to_numpy(), p
    )

    if partition == "fusion_challenge":

        assert df.file_id.nunique() == 212
        assert df.variant_id.is_unique
        assert (df.groupby("file_id").size() == 3).all()

    else:

        assert df.file_id.is_unique

    assert (
        df.groupby("file_id").label.nunique() == 1
    ).all()

    return df

# ------------------------------------------------------------
# 3. Align prediction matrices
# ------------------------------------------------------------

def align(frames, partition):

    keys = ["file_id", "label"]

    if partition == "fusion_challenge":
        keys.append("variant_id")

    for f in frames[1:]:

        pd.testing.assert_frame_equal(
            frames[0][keys],
            f[keys],
            check_dtype=False
        )

    return np.stack([
        f[["p_0", "p_1", "p_2"]].to_numpy(
            dtype=np.float64
        )
        for f in frames
    ])

def equal_image_nll(frame, p):

    y = frame.label.to_numpy(dtype=int)

    true_probability = p[
        np.arange(len(y)), y
    ]

    losses = -np.log(
        np.clip(true_probability, 1e-12, 1)
    )

    return float(
        pd.DataFrame({
            "file_id": frame.file_id,
            "loss": losses
        }).groupby("file_id").loss.mean().mean()
    )

def original_image_predictions(frame, p):

    f = pd.DataFrame(
        p,
        columns=["p_0", "p_1", "p_2"]
    )

    f["file_id"] = frame.file_id.to_numpy()
    f["label"] = frame.label.to_numpy()

    grouped = f.groupby(
        ["file_id", "label"],
        as_index=False
    ).mean()

    y = grouped.label.to_numpy(dtype=int)

    probs = grouped[
        ["p_0", "p_1", "p_2"]
    ].to_numpy()

    return grouped, y, probs

# ------------------------------------------------------------
# 4. Predeclared weight search
# ------------------------------------------------------------

grid = [
    (i / 20, j / 20, (20-i-j) / 20)
    for i in range(21)
    for j in range(21-i)
]

assert len(grid) == 231

def fit_weights(frame, p):

    scores = [
        (
            equal_image_nll(
                frame,
                ev.weighted_fusion(p, w)
            ),
            w
        )
        for w in grid
    ]

    minimum = min(x[0] for x in scores)

    tied = [
        x for x in scores
        if abs(x[0] - minimum) <= 1e-12
    ]

    loss, weights = min(
        tied,
        key=lambda x: (
            sum((w - 1/3)**2 for w in x[1]),
            x[1]
        )
    )

    return list(weights), loss

# ------------------------------------------------------------
# 5. Analyze individual models
# ------------------------------------------------------------

predictions = {}
individual_results = []
ensemble_results = []
fusion_weights = []
diversity = []
pending_groups = []

for row in registry.itertuples(index=False):

    rid = row.run_id

    for policy in policies:

        for partition in partitions:

            df = get_predictions(
                row.regime,
                row.backbone,
                row.seed,
                policy,
                partition
            )

            if df is None:
                continue

            key = (
                row.regime,
                row.backbone,
                row.seed,
                policy,
                partition
            )

            predictions[key] = df

            p = df[
                ["p_0", "p_1", "p_2"]
            ].to_numpy(dtype=np.float64)

            _, y, probs = (
                original_image_predictions(df, p)
            )

            metrics = ev.classification_metrics(
                y, probs
            )

            individual_results.append({
                "run_id": rid,
                "regime": row.regime,
                "backbone": row.backbone,
                "seed": row.seed,
                "checkpoint_policy": policy,
                "partition": partition,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": (
                    metrics["balanced_accuracy"]
                ),
                "equal_image_variant_nll": (
                    equal_image_nll(df, p)
                ),
                "n_original_images": len(y)
            })

print(
    "Available individual result records:",
    len(individual_results)
)

# ------------------------------------------------------------
# 6. Core ensemble analysis
# ------------------------------------------------------------

for regime in ["T1", "T2", "T3"]:

    for seed in seeds:

        for policy in policies:

            challenge_keys = [
                (
                    regime, b, seed, policy,
                    "fusion_challenge"
                )
                for b in backbones
            ]

            if not all(
                k in predictions
                for k in challenge_keys
            ):

                pending_groups.append({
                    "regime": regime,
                    "seed": seed,
                    "policy": policy
                })

                continue

            frames = [
                predictions[k]
                for k in challenge_keys
            ]

            p = align(
                frames, "fusion_challenge"
            )

            weights, fitted_nll = fit_weights(
                frames[0], p
            )

            # Verify T1 weights against Cell 145C.

            if regime == "T1":

                prior = next(
                    r for r in frozen_t1_weights
                    if r["seed"] == seed
                    and r["checkpoint_policy"] == policy
                )

                assert np.allclose(
                    weights,
                    prior["secondary_weights"],
                    atol=1e-12,
                    rtol=0
                )

                assert np.isclose(
                    fitted_nll,
                    prior["weighted_fusion_nll"],
                    atol=1e-8,
                    rtol=0
                )

            fusion_weights.append({
                "regime": regime,
                "seed": seed,
                "checkpoint_policy": policy,
                "backbone_order": backbones,
                "uniform_weights": [1/3]*3,
                "secondary_weights": weights,
                "fitted_challenge_nll": fitted_nll,
                "grid_step": 0.05,
                "grid_candidates": 231,
                "test_data_accessed": False
            })

            for partition in partitions:

                frames = [
                    predictions[
                        regime, b, seed,
                        policy, partition
                    ]
                    for b in backbones
                ]

                p = align(frames, partition)

                outputs = {
                    "uniform": ev.uniform_fusion(p),
                    "weighted": ev.weighted_fusion(
                        p, weights
                    )
                }

                for method, probs in outputs.items():

                    grouped, y, image_probs = (
                        original_image_predictions(
                            frames[0], probs
                        )
                    )

                    metrics = (
                        ev.classification_metrics(
                            y, image_probs
                        )
                    )

                    ensemble_results.append({
                        "regime": regime,
                        "seed": seed,
                        "policy": policy,
                        "partition": partition,
                        "ensemble": method,
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "balanced_accuracy": (
                            metrics["balanced_accuracy"]
                        ),
                        "equal_image_variant_nll": (
                            equal_image_nll(
                                frames[0], probs
                            )
                        ),
                        "n_original_images": len(y)
                    })

                    grouped.to_csv(
                        OUT / (
                            f"{regime}_seed{seed}_"
                            f"{policy}_{partition}_"
                            f"{method}.csv"
                        ),
                        index=False
                    )

                # Pairwise diversity on original images.

                classes = []

                for i in range(3):

                    _, y, probs = (
                        original_image_predictions(
                            frames[i], p[i]
                        )
                    )

                    classes.append(
                        probs.argmax(axis=1)
                    )

                for i, j in combinations(range(3), 2):

                    a = classes[i]
                    b = classes[j]

                    diversity.append({
                        "regime": regime,
                        "seed": seed,
                        "policy": policy,
                        "partition": partition,
                        "model_a": backbones[i],
                        "model_b": backbones[j],
                        "prediction_disagreement": float(
                            np.mean(a != b)
                        ),
                        "double_fault_rate": float(
                            np.mean(
                                (a != y) & (b != y)
                            )
                        ),
                        "exactly_one_correct": float(
                            np.mean(
                                (a == y) ^ (b == y)
                            )
                        )
                    })

            print(
                regime, seed, policy,
                "| Ensemble weights:", weights,
                "| PASS"
            )

# ------------------------------------------------------------
# 7. Save verified source-only results
# ------------------------------------------------------------

individual_df = pd.DataFrame(individual_results)
ensemble_df = pd.DataFrame(ensemble_results)

individual_df.to_csv(
    OUT / "individual_fusion_metrics.csv",
    index=False
)

ensemble_df.to_csv(
    OUT / "ensemble_fusion_metrics.csv",
    index=False
)

pd.DataFrame(diversity).to_csv(
    OUT / "model_error_diversity.csv",
    index=False
)

savej(
    OUT / "ensemble_weights.json",
    fusion_weights
)

savej(
    OUT / "pending_groups.json",
    pending_groups
)

assert sum(
    x["regime"] == "T1"
    for x in fusion_weights
) == 6

available_runs = sorted(
    individual_df.run_id.unique()
)

report = {
    "available_runs": available_runs,
    "available_run_count": len(available_runs),
    "individual_result_records": len(
        individual_results
    ),
    "ensemble_weight_sets": len(fusion_weights),
    "target_weight_sets": 18,
    "ensemble_result_records": len(
        ensemble_results
    ),
    "diversity_records": len(diversity),
    "pending_ensemble_groups": len(
        pending_groups
    ),
    "baseline_weight_reproduction": True,
    "source_fusion_only": True,
    "t4_single_model_only": True,
    "additional_training": False,
    "final_evaluation_freeze": False,
    "test_data_accessed": False
}

savej(
    OUT / "analysis_report.json",
    report
)

# ------------------------------------------------------------
# 8. Permanent backup and read-back verification
# ------------------------------------------------------------

integrity = {
    p.name: sha(p)
    for p in OUT.iterdir()
    if p.is_file()
}

savej(
    OUT / "integrity.json",
    integrity
)

BACKUP = (
    ROOT / f"BI-EDE_Ensemble_Analysis_{STAMP}.zip"
)

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for name, expected in integrity.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\nAVAILABLE ENSEMBLE PERFORMANCE")

print(
    ensemble_df[
        (ensemble_df.policy == "best_challenge")
        & (
            ensemble_df.partition
            == "fusion_challenge"
        )
    ][[
        "regime",
        "seed",
        "ensemble",
        "accuracy",
        "macro_f1",
        "equal_image_variant_nll"
    ]].round(4).to_string(index=False)
)

print("\n" + "=" * 60)
print("STATUS: CELL 152C COMPLETE")
print("AVAILABLE MODELS:", len(available_runs))
print("ENSEMBLE WEIGHTS:", len(fusion_weights), "/ 18")
print("T1 FROZEN WEIGHTS REPRODUCED: 6/6 PASS")
print("DIVERSITY RECORDS:", len(diversity))
print("PENDING ENSEMBLE GROUPS:", len(pending_groups))
print("PERMANENT BACKUP: PASS")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("BACKUP:", BACKUP)
print("SHA256:", sha(BACKUP))
print("=" * 60)
