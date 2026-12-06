# ============================================================
# BI-EDE | Cell 173C-A
# Reviewer evidence supplement
# AMP audit + JS loss audit + correction receipt + run ledger
# No training | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import json
import hashlib
import zipfile

import pandas as pd
import numpy as np

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

BASE = ROOT / "formal_training_audit_v1"

AUDIT_DIR = BASE / "20261202T035450_693753Z"

AUDIT = AUDIT_DIR / "scientific_audit_report.json"

HISTORY = AUDIT_DIR / "all_epoch_histories.csv"

MASTER = (
    ROOT / "master_checkpoint_consolidation_v1"
    / "master_inventory_corrected_v1.json"
)

FAILED = (
    BASE / "20261202T034705_368035Z"
    / "scientific_audit_report.json"
)

CORRECTION = BASE / "cell172c_correction_receipt.json"

DIAGNOSTIC = (
    BASE / "metric_definition_diagnostics"
    / "metric_diagnostic_report.json"
)

ORIGINAL = BASE / "cell172c_original_v1.py"
CORRECTED = BASE / "cell172c_corrected_v1.py"

PROTO = ROOT / "definitive_protocol_v1"

EXPECTED = {

    AUDIT:
        "620fcba5690ee8414ad5dfdabc6df59bf"
        "adbe00c3cfadc8d09aef394036cf1f3",

    MASTER:
        "54860cac2320117cd92534a093e938cf"
        "1447f6bbd97f6c290ea6ec7d86b8f639",

    FAILED:
        "98f59b3918a7b875cfb6bac3bb1caf0"
        "ecf23e57a33cc25193ed0cfdbd0419fdf",

    CORRECTION:
        "bce330ab8bc1b5f1de6965441f399790"
        "000e985f444379cbec30113a16acf79e",

    DIAGNOSTIC:
        "dd9233e4cf58909ce0a3dd9721b9cf88"
        "e0043a85aeca19a20f49386d7cc1511d",

    CORRECTED:
        "911c905639d4def6442606ab4d8c8a965"
        "b82bc5bc0bc9b536dd2f35d27c007b6",

    PROTO / "frozen_training_protocol.json":
        "384a5b42a17042e2cb4ac55e58ea1bf114"
        "eebbe3ac51c6a4dff76e09eabe26d0"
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
# 1. Verify all previous audit evidence
# ------------------------------------------------------------

for path, digest in EXPECTED.items():

    assert sha(path) == digest, path

audit = json.loads(AUDIT.read_text())
master = json.loads(MASTER.read_text())
failed = json.loads(FAILED.read_text())
receipt = json.loads(CORRECTION.read_text())

assert audit["cpu_scientific_audit_passed"]
assert audit["test_data_accessed"] is False
assert audit["failures"] == []

assert master["master_inventory_complete"]

assert len(failed["failures"]) == 30

assert receipt["numerical_tolerances_relaxed"] is False

assert receipt["training_algorithm_changed"] is False

assert sha(ORIGINAL) == receipt[
    "original_code_sha256"
]

assert sha(CORRECTED) == receipt[
    "corrected_code_sha256"
]

assert sha(HISTORY) == (
    audit["artifact_hashes"][HISTORY.name]
)

print("Previous audit evidence: PASS")
print("Original audit preserved: PASS")
print("Correction receipt integrity: PASS")
print("Epoch history integrity: PASS")

# ------------------------------------------------------------
# 2. Print actual correction evidence
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("ORIGINAL AUDIT CORRECTION RECEIPT")
print("=" * 70)

print(json.dumps(receipt, indent=2))

print("\nORIGINAL FAILED AUDIT")

for item in failed["failures"]:

    print(
        item["run_id"],
        "|",
        item["error"]
    )

print("\nORIGINAL FAILURE COUNT:", len(failed["failures"]))

# ------------------------------------------------------------
# 3. Load all audited epoch histories
# ------------------------------------------------------------

history = pd.read_csv(HISTORY)

assert len(history) == 340

assert history.run_id.nunique() == 30

assert not history.duplicated(
    ["run_id", "epoch"]
).any()

assert history.images_seen.sum() == 619820

assert history.randomized_images.sum() == 341116

assert history.optimizer_updates.sum() == 38757

assert history.amp_skipped_updates.sum() == 3

assert (

    history.optimizer_updates
    + history.amp_skipped_updates

).eq(114).all()

# ------------------------------------------------------------
# 4. Identify exact AMP skipped updates
# ------------------------------------------------------------

amp = history.loc[

    history.amp_skipped_updates > 0,

    [

        "run_id",
        "regime",
        "backbone",
        "seed",
        "epoch",
        "optimizer_updates",
        "amp_skipped_updates"
    ]

].copy()

assert amp.amp_skipped_updates.sum() == 3

print("\n" + "=" * 70)
print("EXACT AMP SKIP LOCATIONS")
print("=" * 70)

print(amp.to_string(index=False))

print("\nTotal skipped updates:", 3)

# ------------------------------------------------------------
# 5. Verify actual JS consistency loss
# ------------------------------------------------------------

registry = pd.read_csv(
    PROTO / "run_registry.csv",
    dtype=str
)

assert len(registry) == 30
assert registry.run_id.is_unique

config_info = {}

for row in registry.itertuples(index=False):

    path = PROTO / row.config_path

    assert sha(path) == row.config_sha256

    cfg = json.loads(path.read_text())

    config_info[row.run_id] = {

        "lambda_js": float(cfg["lambda_js"]),

        "config_sha256": row.config_sha256
    }

assert np.isfinite(
    history.consistency_loss
).all()

js_records = []

for run_id, frame in history.groupby("run_id"):

    regime = frame.regime.iloc[0]

    js = frame.consistency_loss.to_numpy(
        dtype=float
    )

    coefficient = config_info[run_id]["lambda_js"]

    if regime == "T3":

        assert coefficient > 0

        assert (js >= -1e-7).all()

        js_passed = bool((js > 0).any())

    else:

        assert coefficient == 0

        js_passed = bool(
            np.max(np.abs(js)) < 1e-8
        )

    js_records.append({

        "run_id": run_id,

        "regime": regime,

        "backbone": frame.backbone.iloc[0],

        "seed": int(frame.seed.iloc[0]),

        "epochs": len(frame),

        "lambda_js": coefficient,

        "minimum_js": float(js.min()),

        "maximum_js": float(js.max()),

        "mean_js": float(js.mean()),

        "positive_js_epochs": int((js > 0).sum()),

        "zero_js_epochs": int((js == 0).sum()),

        "mean_weighted_js": float(
            coefficient * js.mean()
        ),

        "logged_js_audit_passed": js_passed
    })

js_table = pd.DataFrame(js_records)

print("\n" + "=" * 70)
print("T3 - ACTUAL LOGGED JS CONSISTENCY LOSS")
print("=" * 70)

print(

    js_table.loc[
        js_table.regime == "T3"
    ].to_string(index=False)
)

print("\nNON-T3 JS CONTROL")

print(

    js_table.loc[
        js_table.regime != "T3"
    ].groupby("regime").agg(

        runs=("run_id", "count"),

        maximum_js=("maximum_js", "max"),

        minimum_js=("minimum_js", "min"),

        positive_epochs=("positive_js_epochs", "sum")

    ).to_string()
)

# ------------------------------------------------------------
# 6. Compare MobileNet T2 and T3 directly
# ------------------------------------------------------------

mobile = history.loc[

    history.backbone.eq("mobilenet_v3_small")

    & history.regime.isin(["T2", "T3"])

].copy()

mobile_comparisons = []

for seed in [42, 123, 2026]:

    t2 = mobile.loc[

        mobile.regime.eq("T2")

        & mobile.seed.eq(seed)

    ].copy()

    t3 = mobile.loc[

        mobile.regime.eq("T3")

        & mobile.seed.eq(seed)

    ].copy()

    paired = t2.merge(

        t3,

        on="epoch",

        suffixes=("_T2", "_T3"),

        validate="one_to_one"
    )

    assert len(paired) > 0

    difference = np.abs(

        paired.challenge_nll_T3

        - paired.challenge_nll_T2
    )

    mobile_comparisons.append({

        "seed": seed,

        "T2_epochs": len(t2),

        "T3_epochs": len(t3),

        "matched_epochs": len(paired),

        "T2_mean_js": float(
            t2.consistency_loss.mean()
        ),

        "T3_mean_js": float(
            t3.consistency_loss.mean()
        ),

        "T3_positive_js_epochs": int(
            (t3.consistency_loss > 0).sum()
        ),

        "mean_absolute_challenge_nll_difference":
            float(difference.mean()),

        "maximum_challenge_nll_difference":
            float(difference.max()),

        "identical_challenge_nll_trajectories":
            bool((difference == 0).all())
    })

mobile_table = pd.DataFrame(mobile_comparisons)

print("\n" + "=" * 70)
print("MOBILENET T2 VS T3 - MATCHED EPOCHS")
print("=" * 70)

print(mobile_table.to_string(index=False))

# ------------------------------------------------------------
# 7. Create complete updated run ledger
# ------------------------------------------------------------

ledger = pd.DataFrame(audit["results"])

assert len(ledger) == 30

assert ledger.run_id.is_unique

ledger = ledger.merge(

    js_table.drop(
        columns=[
            "regime", "backbone", "seed", "epochs"
        ]
    ),

    on="run_id",

    validate="one_to_one"
)

ledger["training_finished"] = True

ledger["cpu_audit_passed"] = True

ledger["fresh_inference_audit_complete"] = False

ledger["fusion_completion_reverified"] = False

ledger["test_data_accessed"] = False

master_lookup = {

    row["run_id"]: row

    for row in master["records"]
}

ledger["archive_sha256"] = ledger.run_id.map(

    lambda run_id:

        master_lookup[run_id].get(
            "archive_sha256"
        )
)

ledger["checkpoint_source"] = ledger.run_id.map(

    lambda run_id:

        master_lookup[run_id].get("archive")

        or master_lookup[run_id].get("run_directory")
)

assert len(ledger) == 30

assert ledger.completed_epochs.sum() == 340

assert ledger.amp_skipped_updates.sum() == 3

print("\nUPDATED RUN LEDGER: 30/30")

# ------------------------------------------------------------
# 8. Permanent reviewer evidence
# ------------------------------------------------------------

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

OUT = (
    ROOT / "reviewer_audit_supplement_v1" / STAMP
)

OUT.mkdir(parents=True, exist_ok=False)

tables = {

    "amp_skip_locations.csv": amp,

    "js_consistency_summary.csv": js_table,

    "mobilenet_t2_t3_comparison.csv": mobile_table,

    "definitive_run_ledger_30of30.csv": ledger
}

artifacts = {}

for name, table in tables.items():

    path = OUT / name

    table.to_csv(path, index=False)

    assert len(pd.read_csv(path)) == len(table)

    artifacts[name] = sha(path)

report = {

    "timestamp": STAMP,

    "scientific_audit_sha256": sha(AUDIT),

    "master_inventory_sha256": sha(MASTER),

    "original_failed_audit_sha256": sha(FAILED),

    "correction_receipt_sha256": sha(CORRECTION),

    "metric_diagnostic_sha256": sha(DIAGNOSTIC),

    "original_failure_count": 30,

    "corrected_cpu_audit_failure_count": 0,

    "completed_runs": 30,

    "completed_epochs": 340,

    "amp_skipped_updates": 3,

    "amp_skip_locations":
        json.loads(amp.to_json(orient="records")),

    "js_consistency_summary":
        json.loads(js_table.to_json(orient="records")),

    "mobilenet_comparisons":
        json.loads(mobile_table.to_json(orient="records")),

    "logged_js_audit_passed": bool(
        js_table.logged_js_audit_passed.all()
    ),

    "historical_js_gradient_contribution_proven": False,

    "numerical_tolerances_relaxed": False,

    "fresh_inference_audit_complete": False,

    "fusion_completion_reverified": False,

    "formal_stage04_gate_passed": False,

    "additional_training": False,

    "test_data_accessed": False,

    "artifact_hashes": artifacts
}

REPORT = OUT / "reviewer_evidence_report.json"

with open(REPORT, "x") as f:

    json.dump(
        report, f, indent=2, allow_nan=False
    )

BACKUP = OUT.parent / (
    f"BI-EDE_Reviewer_Evidence_{STAMP}.zip"
)

with zipfile.ZipFile(

    BACKUP, "x", zipfile.ZIP_DEFLATED

) as z:

    for path in sorted(OUT.iterdir()):

        z.write(path, path.name)

    for path in [CORRECTION, FAILED, DIAGNOSTIC]:

        z.write(
            path,
            "original_evidence/"
            + path.parent.name
            + "/"
            + path.name
        )

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for path in OUT.iterdir():

        assert hashlib.sha256(
            z.read(path.name)
        ).hexdigest() == sha(path)

for path, digest in EXPECTED.items():

    assert sha(path) == digest

print("\n" + "=" * 70)
print("STATUS: CELL 173C-A COMPLETE")
print("RUN LEDGER: 30/30 UPDATED")
print("AMP SKIPS: 3/3 ACCOUNTED")
print("LOGGED JS AUDIT:",
      "PASS" if report["logged_js_audit_passed"]
      else "REVIEW REQUIRED")
print("ORIGINAL AUDIT EVIDENCE: PRESERVED")
print("CORRECTION RECEIPT: VERIFIED")
print("FRESH INFERENCE: PENDING")
print("STAGE 04 FULL GATE: PENDING")
print("TEST DATA: LOCKED")
print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))
print("BACKUP:", BACKUP)
print("BACKUP SHA256:", sha(BACKUP))
print("=" * 70)
