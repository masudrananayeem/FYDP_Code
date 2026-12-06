
# BI-EDE | Stage 01 | Scientific Cell 37
# Hypothetical Statistical Precision Simulation

import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Research")
PROTOCOL = ROOT / "protocol"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = PROTOCOL / "precision_simulation" / RUN

SEED = 73137
N_SIMULATIONS = 30
N_BOOTSTRAP = 300

rng = np.random.default_rng(SEED)

# 1. Verify protocol artifacts

report = json.loads(
    (PROTOCOL / "protocol_draft_integrity.json")
    .read_text()
)

for name, digest in report["artifacts"].items():

    assert hashlib.sha256(
        (PROTOCOL / name).read_bytes()
    ).hexdigest() == digest

print("Protocol artifact integrity: PASS")

# 2. Previously audited aggregate counts

COUNTS = {
    0: 512,
    1: 507,
    2: 549
}

GROUP_COUNTS = {
    0: 171,
    1: 392,
    2: 367
}

assert sum(COUNTS.values()) == 1568
assert sum(GROUP_COUNTS.values()) == 930

# 3. Hypothetical group-size scenarios

def group_sizes(c, scenario):

    n = COUNTS[c]

    if scenario == "independent_images":
        return np.ones(n, dtype=np.int64)

    # Synthetic sizes consistent with aggregate
    # counts, not actual observed group sizes.

    g = GROUP_COUNTS[c]

    q, r = divmod(n, g)

    sizes = np.full(g, q, dtype=np.int64)
    sizes[:r] += 1

    assert sizes.sum() == n

    return sizes

# 4. Hypothetical paired prediction probabilities

def joint_probabilities(c, baseline, gain, discordance):

    p10 = (discordance - gain) / 2
    p01 = (discordance + gain) / 2
    p11 = baseline - p10
    p00 = 1 - p11 - p10 - p01

    assert min(p00, p01, p10, p11) >= 0

    wrong = [k for k in range(3) if k != c]

    p = np.zeros((3, 3))

    p[c, c] = p11

    for k in wrong:

        p[c, k] = p10 / 2
        p[k, c] = p01 / 2

        for j in wrong:
            p[k, j] = p00 / 4

    assert np.isclose(p.sum(), 1)

    return p.ravel()

# 5. Macro-F1 calculation

def macro_f1(cm):

    tp = np.diagonal(
        cm, axis1=-2, axis2=-1
    )

    denominator = (
        cm.sum(axis=-1)
        + cm.sum(axis=-2)
    )

    f1 = np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(tp, dtype=float),
        where=denominator > 0
    )

    return f1.mean(axis=-1)

# 6. Simulate paired evaluation

def simulate_once(scenario, gain):

    joint = np.zeros((3, 3, 3))

    boot = np.zeros(
        (N_BOOTSTRAP, 3, 3, 3)
    )

    for c in range(3):

        sizes = group_sizes(c, scenario)
        n_groups = len(sizes)

        probs = joint_probabilities(
            c=c,
            baseline=0.70,
            gain=gain,
            discordance=0.30
        )

        codes = rng.choice(
            9,
            size=n_groups,
            p=probs
        )

        joint[c] = np.bincount(
            codes,
            weights=sizes,
            minlength=9
        ).reshape(3, 3)

        idx = rng.integers(
            0,
            n_groups,
            size=(N_BOOTSTRAP, n_groups)
        )

        offsets = (
            np.arange(N_BOOTSTRAP)[:, None] * 9
        )

        boot_codes = (
            codes[idx] + offsets
        ).ravel()

        boot_weights = sizes[idx].ravel()

        boot[:, c] = np.bincount(
            boot_codes,
            weights=boot_weights,
            minlength=N_BOOTSTRAP * 9
        ).reshape(N_BOOTSTRAP, 3, 3)

    baseline_f1 = macro_f1(joint.sum(axis=2))
    proposed_f1 = macro_f1(joint.sum(axis=1))

    boot_delta = (
        macro_f1(boot.sum(axis=2))
        - macro_f1(boot.sum(axis=3))
    )

    low, high = np.quantile(
        boot_delta, [0.025, 0.975]
    )

    return {
        "simulated_delta": float(
            proposed_f1 - baseline_f1
        ),
        "ci_low": float(low),
        "ci_high": float(high),
        "ci_width": float(high - low)
    }

# 7. Run hypothetical scenarios

rows = []

for scenario in [
    "independent_images",
    "correlated_proxy_groups"
]:

    for gain in [0.00, 0.05, 0.10]:

        for simulation in range(N_SIMULATIONS):

            result = simulate_once(
                scenario,
                gain
            )

            rows.append({
                "scenario": scenario,
                "hypothetical_recall_gain": gain,
                "simulation": simulation + 1,
                **result
            })

        print(
            "Scenario completed:",
            scenario,
            "| Gain:", gain
        )

results = pd.DataFrame(rows)

summary = results.groupby([
    "scenario",
    "hypothetical_recall_gain"
]).agg(
    median_simulated_delta=(
        "simulated_delta", "median"
    ),
    median_ci_width=(
        "ci_width", "median"
    ),
    median_ci_low=(
        "ci_low", "median"
    ),
    median_ci_high=(
        "ci_high", "median"
    )
).reset_index()

print("\nHYPOTHETICAL PRECISION RESULTS")
print(summary.round(4).to_string(index=False))

# 8. Save evidence

OUT.mkdir(parents=True, exist_ok=False)

results.to_csv(
    OUT / "precision_simulation_trials.csv",
    index=False
)

summary.to_csv(
    OUT / "precision_simulation_summary.csv",
    index=False
)

config = {
    "cell": 37,
    "run_id": RUN,
    "seed": SEED,

    "simulation_only": True,
    "actual_model_predictions_used": False,
    "target_images_opened": 0,

    "target_aggregate_count": 1568,
    "proxy_group_aggregate_count": 930,

    "group_sizes_synthetic": True,

    "baseline_recall_assumption": 0.70,
    "paired_discordance_assumption": 0.30,

    "hypothetical_recall_gains": [
        0.00, 0.05, 0.10
    ],

    "simulations_per_scenario": N_SIMULATIONS,
    "bootstrap_per_simulation": N_BOOTSTRAP,

    "correlated_scenario":
        "Perfect within-synthetic-group dependence",

    "three_seed_training_variability_simulated": False,

    "definitive_bootstrap_iterations": 10000,

    "actual_model_performance_estimated": False,

    "supervisor_approval": "pending",
    "stage01_quality_gate_passed": False
}

(OUT / "precision_simulation_config.json").write_text(
    json.dumps(config, indent=4)
)

assert len(results) == 180
assert len(summary) == 6

# 9. Protocol milestone backup

BACKUP = Path(
    f"/kaggle/working/BI-EDE_Protocol_Cell37_{RUN}.zip"
)

with zipfile.ZipFile(
    BACKUP,
    "x",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(PROTOCOL.rglob("*")):

        if p.is_file():
            z.write(
                p,
                p.relative_to(ROOT)
            )

with zipfile.ZipFile(BACKUP) as z:
    assert z.testzip() is None
    backup_files = len(z.namelist())

print("\nSaved artifact verification: PASS")
print("Output directory:", OUT)

print("\nPROTOCOL BACKUP")
print("Archive:", BACKUP)
print("Files:", backup_files)

print(
    "SHA256:",
    hashlib.sha256(
        BACKUP.read_bytes()
    ).hexdigest()
)

print("\nSTATUS: CELL 37 COMPLETE")
print("STATUS: HYPOTHETICAL PRECISION SIMULATION SAVED")
print("SUPERVISOR APPROVAL: PENDING")
print("QUALITY GATE: Stage 01 still pending")
