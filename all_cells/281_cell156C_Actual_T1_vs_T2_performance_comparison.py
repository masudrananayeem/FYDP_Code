# ============================================================
# BI-EDE | Cell 156C
# Actual T1 vs T2 performance comparison
# Verified source fusion predictions only
# CPU | No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import zipfile
import json
import io

import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

ARCHIVE = (
    ROOT /
    "BI-EDE_Ensemble_Analysis_20261201T093617_632764Z.zip"
)

EXPECTED_SHA = (
    "f65dc167d18eda8a09e4aa28e86cee2f92"
    "dc312ea2eff2c94054cae02cccebf3"
)

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()

assert sha(ARCHIVE) == EXPECTED_SHA

with zipfile.ZipFile(ARCHIVE) as z:

    integrity = json.loads(
        z.read("integrity.json")
    )

    def verified_read(name):

        raw = z.read(name)

        assert hashlib.sha256(
            raw
        ).hexdigest() == integrity[name]

        return raw

    df = pd.read_csv(
        io.BytesIO(
            verified_read("individual_fusion_metrics.csv")
        )
    )

    report = json.loads(
        verified_read("analysis_report.json")
    )

assert report["test_data_accessed"] is False
assert report["available_run_count"] == 15
assert len(df) == 60

print("Verified performance evidence: PASS")

backbones = [
    "mobilenet_v3_small",
    "efficientnet_b0"
]

metrics = [
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "equal_image_variant_nll"
]

keys = [
    "backbone",
    "seed",
    "checkpoint_policy",
    "partition"
]

t1 = df[
    (df.regime == "T1")
    & df.backbone.isin(backbones)
].copy()

t2 = df[
    (df.regime == "T2")
    & df.backbone.isin(backbones)
].copy()

assert len(t1) == 24
assert len(t2) == 24

assert not t1.duplicated(keys).any()
assert not t2.duplicated(keys).any()

comparison = t1[
    keys + metrics
].merge(
    t2[keys + metrics],
    on=keys,
    suffixes=("_T1", "_T2"),
    validate="one_to_one"
)

assert len(comparison) == 24

for metric in metrics:

    comparison[f"delta_{metric}"] = (
        comparison[f"{metric}_T2"]
        - comparison[f"{metric}_T1"]
    )

assert np.isfinite(
    comparison.select_dtypes(
        include="number"
    ).to_numpy()
).all()

# Primary checkpoint policy:
# minimum challenge validation NLL.

primary = comparison[
    (comparison.checkpoint_policy == "best_challenge")
    & (comparison.partition == "fusion_challenge")
].copy()

assert len(primary) == 6

display_table = primary[[
    "backbone",
    "seed",
    "accuracy_T1",
    "accuracy_T2",
    "delta_accuracy",
    "macro_f1_T1",
    "macro_f1_T2",
    "delta_macro_f1"
]].copy()

for col in display_table.columns[2:]:
    display_table[col] *= 100

print("\nSEED-WISE CHALLENGE FUSION PERFORMANCE (%)")

print(
    display_table.round(2).to_string(index=False)
)

# Mean and sample SD across three seeds.

summary = primary.groupby("backbone").agg(
    T1_accuracy=("accuracy_T1", "mean"),
    T2_accuracy=("accuracy_T2", "mean"),
    accuracy_gain=("delta_accuracy", "mean"),

    T1_macro_f1=("macro_f1_T1", "mean"),
    T2_macro_f1=("macro_f1_T2", "mean"),
    macro_f1_gain=("delta_macro_f1", "mean"),

    T1_macro_f1_sd=("macro_f1_T1", "std"),
    T2_macro_f1_sd=("macro_f1_T2", "std"),

    T1_nll=("equal_image_variant_nll_T1", "mean"),
    T2_nll=("equal_image_variant_nll_T2", "mean")
)

print("\nMEAN PERFORMANCE ACROSS THREE SEEDS")

display_summary = summary.copy()

for col in display_summary.columns:

    if not col.endswith("_nll"):
        display_summary[col] *= 100

print(
    display_summary.round(3).to_string()
)

# ------------------------------------------------------------
# Permanent evidence backup
# ------------------------------------------------------------

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "interim_performance_analysis" / STAMP

OUT.mkdir(parents=True, exist_ok=False)

comparison.to_csv(
    OUT / "all_matched_comparisons.csv",
    index=False
)

primary.to_csv(
    OUT / "primary_checkpoint_comparisons.csv",
    index=False
)

summary.to_csv(
    OUT / "mean_seed_performance.csv"
)

notes = {
    "matched_backbones": backbones,
    "seeds": [42, 123, 2026],
    "available_models": 15,
    "source_fusion_only": True,
    "primary_checkpoint_policy": "best_challenge",
    "statistical_significance_claimed": False,
    "mobile_platform_confound": True,
    "final_test_performance": False,
    "additional_training": False,
    "test_data_accessed": False,
    "source_archive_sha256": EXPECTED_SHA
}

(OUT / "analysis_report.json").write_text(
    json.dumps(notes, indent=2)
)

hashes = {
    p.name: sha(p)
    for p in OUT.iterdir()
    if p.is_file()
}

(OUT / "integrity.json").write_text(
    json.dumps(hashes, indent=2)
)

BACKUP = ROOT / (
    f"BI-EDE_Interim_Performance_{STAMP}.zip"
)

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in OUT.iterdir():
        z.write(p, p.name)

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for name, expected in hashes.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\n" + "=" * 60)
print("STATUS: CELL 156C COMPLETE")
print("MATCHED SEED COMPARISONS: 6/6")
print("ALL POLICY/PARTITION COMPARISONS: 24")
print("PERMANENT BACKUP: PASS")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("BACKUP:", BACKUP)
print("SHA256:", sha(BACKUP))
print("=" * 60)
