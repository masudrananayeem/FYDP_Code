# ============================================================
# BI-EDE | Cell 151C
# Scientific evaluation utilities
# Synthetic verification only | No test access
# ============================================================

from pathlib import Path
import hashlib
import json
import importlib.util
import numpy as np

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "evaluation_preparation_v1"
OUT.mkdir(exist_ok=True)

SOURCE = r'''
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    log_loss
)

LABELS = [0, 1, 2]
SEEDS = [42, 123, 2026]

def validate(y, probs):

    y = np.asarray(y)
    probs = np.asarray(probs, dtype=np.float64)

    assert y.ndim == 1
    assert len(y) > 0
    assert probs.shape == (len(y), 3)
    assert np.isin(y, LABELS).all()
    assert np.isfinite(probs).all()
    assert (probs >= 0).all()
    assert np.allclose(
        probs.sum(axis=1), 1,
        atol=1e-6, rtol=0
    )

    return y.astype(int), probs

def classification_metrics(y, probs):

    y, probs = validate(y, probs)

    pred = probs.argmax(axis=1)

    cm = confusion_matrix(
        y, pred, labels=LABELS
    )

    result = {
        "n_images": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(precision_score(
            y, pred, labels=LABELS,
            average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y, pred, labels=LABELS,
            average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y, pred, labels=LABELS,
            average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y, pred, labels=LABELS,
            average="weighted", zero_division=0
        )),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "nll": float(log_loss(
            y, probs, labels=LABELS
        )),
        "brier_score": float(np.mean(
            np.sum(
                (probs - np.eye(3)[y])**2,
                axis=1
            )
        )),
        "confusion_matrix": cm.tolist(),
        "classwise": []
    }

    for c in LABELS:

        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else None

        f1 = (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0
        )

        specificity = (
            tn / (tn + fp)
            if tn + fp else None
        )

        binary = (y == c).astype(int)

        auc = (
            float(roc_auc_score(binary, probs[:, c]))
            if len(np.unique(binary)) == 2
            else None
        )

        result["classwise"].append({
            "class_id": c,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "roc_auc": auc,
            "support": int((y == c).sum())
        })

    return result

def uniform_fusion(probabilities):

    p = np.asarray(probabilities, dtype=np.float64)

    assert p.ndim == 3
    assert p.shape[0] == 3
    assert p.shape[2] == 3
    assert np.isfinite(p).all()
    assert (p >= 0).all()
    assert np.allclose(p.sum(axis=2), 1, atol=1e-6)

    return p.mean(axis=0)

def weighted_fusion(probabilities, weights):

    p = np.asarray(probabilities, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    assert p.ndim == 3
    assert p.shape[0] == 3
    assert p.shape[2] == 3
    assert w.shape == (3,)
    assert (w >= 0).all()
    assert np.isclose(w.sum(), 1)
    assert np.isfinite(p).all()
    assert (p >= 0).all()
    assert np.allclose(p.sum(axis=2), 1, atol=1e-6)

    return np.tensordot(w, p, axes=1)

def fast_macro_f1(y, pred):

    cm = np.bincount(
        3 * y + pred,
        minlength=9
    ).reshape(3, 3)

    tp = np.diag(cm)

    denominator = (
        cm.sum(axis=0) + cm.sum(axis=1)
    )

    return float(np.mean(
        np.divide(
            2 * tp,
            denominator,
            out=np.zeros(3, dtype=float),
            where=denominator != 0
        )
    ))

def paired_bootstrap(
    y,
    reference,
    proposed,
    groups=None,
    repeats=10000,
    bootstrap_seed=2026
):

    y = np.asarray(y, dtype=int)

    assert set(np.unique(y)) == set(LABELS)
    assert repeats >= 2

    for seed in SEEDS:

        validate(y, reference[seed])
        validate(y, proposed[seed])

    a = np.stack([
        np.asarray(reference[s]).argmax(axis=1)
        for s in SEEDS
    ])

    b = np.stack([
        np.asarray(proposed[s]).argmax(axis=1)
        for s in SEEDS
    ])

    def differences(idx):

        return np.array([
            fast_macro_f1(y[idx], b[j, idx])
            - fast_macro_f1(y[idx], a[j, idx])
            for j in range(3)
        ])

    observed = differences(np.arange(len(y)))

    rng = np.random.default_rng(bootstrap_seed)

    if groups is not None:

        groups = np.asarray(groups)

        assert groups.shape == y.shape

        unique = np.unique(groups)

        members = [
            np.flatnonzero(groups == g)
            for g in unique
        ]

    else:

        members = None

    estimates = []
    redraws = 0

    while len(estimates) < repeats:

        if members is None:

            idx = rng.integers(
                0, len(y), size=len(y)
            )

        else:

            drawn = rng.integers(
                0, len(members),
                size=len(members)
            )

            idx = np.concatenate([
                members[i] for i in drawn
            ])

        if len(np.unique(y[idx])) != 3:

            redraws += 1

            assert redraws < repeats * 20
            continue

        estimates.append(
            differences(idx).mean()
        )

    ci = np.percentile(estimates, [2.5, 97.5])

    return {
        "seed_order": SEEDS,
        "seed_paired_differences": observed.tolist(),
        "mean_macro_f1_difference": float(observed.mean()),
        "between_seed_sd": float(observed.std(ddof=1)),
        "ci95_lower": float(ci[0]),
        "ci95_upper": float(ci[1]),
        "bootstrap_repeats": repeats,
        "bootstrap_seed": bootstrap_seed,
        "absent_class_redraws": redraws,
        "resampling_unit": (
            "supplied_cluster"
            if groups is not None else "image"
        ),
        "primary_improvement_supported": bool(ci[0] > 0)
    }

def generalization_gap(internal_f1, external_f1):

    return float(internal_f1 - external_f1)
'''

module_path = OUT / "evaluation_metrics.py"

compile(SOURCE, str(module_path), "exec")

if module_path.exists():
    assert module_path.read_text() == SOURCE
else:
    module_path.write_text(SOURCE)

spec = importlib.util.spec_from_file_location(
    "evaluation151",
    module_path
)

ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

# ------------------------------------------------------------
# Synthetic mathematical checks
# These are NOT research performance results.
# ------------------------------------------------------------

y = np.tile([0, 1, 2], 10)

perfect = np.eye(3)[y]

wrong = np.eye(3)[(y + 1) % 3]

p = ev.classification_metrics(y, perfect)

assert p["accuracy"] == 1.0
assert p["macro_f1"] == 1.0
assert p["balanced_accuracy"] == 1.0
assert p["brier_score"] == 0.0

print("Perfect-prediction metric check: PASS")

q = ev.classification_metrics(y, wrong)

assert q["accuracy"] == 0.0
assert q["macro_f1"] == 0.0

print("Incorrect-prediction metric check: PASS")

ensemble = ev.uniform_fusion([
    perfect, perfect, perfect
])

assert np.allclose(ensemble, perfect)

ensemble = ev.weighted_fusion(
    [perfect, perfect, perfect],
    [0.2, 0.3, 0.5]
)

assert np.allclose(ensemble, perfect)

print("Uniform and weighted fusion checks: PASS")

reference = {
    s: wrong.copy()
    for s in ev.SEEDS
}

proposed = {
    s: perfect.copy()
    for s in ev.SEEDS
}

b = ev.paired_bootstrap(
    y,
    reference,
    proposed,
    repeats=10000
)

assert np.isclose(
    b["mean_macro_f1_difference"], 1.0
)

assert np.isclose(b["ci95_lower"], 1.0)
assert np.isclose(b["ci95_upper"], 1.0)

print("10,000 paired bootstrap checks: PASS")

null = ev.paired_bootstrap(
    y,
    proposed,
    proposed,
    repeats=10000
)

assert null["mean_macro_f1_difference"] == 0.0
assert null["ci95_lower"] == 0.0
assert null["ci95_upper"] == 0.0

print("Null-effect bootstrap check: PASS")

cluster = ev.paired_bootstrap(
    y,
    proposed,
    proposed,
    groups=np.repeat(np.arange(10), 3),
    repeats=1000
)

assert cluster["mean_macro_f1_difference"] == 0.0

print("Cluster bootstrap check: PASS")

checksum = hashlib.sha256(
    module_path.read_bytes()
).hexdigest()

report = {
    "metric_functions_verified": True,
    "uniform_weighted_fusion_verified": True,
    "paired_bootstrap_synthetic_checks": True,
    "cluster_bootstrap_synthetic_check": True,
    "planned_bootstrap_repeats": 10000,
    "candidate_bootstrap_seed": 2026,
    "synthetic_data_only": True,
    "actual_test_evaluation_performed": False,
    "evaluation_protocol_final_freeze": False,
    "secondary_multiplicity_adjustment_pending": True,
    "module_sha256": checksum,
    "additional_training": False,
    "test_data_accessed": False
}

(OUT / "verification_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 60)
print("STATUS: CELL 151C COMPLETE")
print("EVALUATION METRICS: PASS")
print("ENSEMBLE FUNCTIONS: PASS")
print("PAIRED BOOTSTRAP: PASS")
print("CLUSTER BOOTSTRAP: PASS")
print("PERMANENT EVALUATION MODULE:", module_path)
print("SHA256:", checksum)
print("ACTUAL TEST EVALUATION: NOT STARTED")
print("TEST DATA: LOCKED")
print("=" * 60)
