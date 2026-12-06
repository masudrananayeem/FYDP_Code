# ============================================================
# BI-EDE | Cell 177C-R
# Revised pre-test evaluation protocol
# Metadata only | No training | No test inference
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import ast
import io
import json
import hashlib
import zipfile

import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
OUT = ROOT / "final_evaluation_protocol_v2"

CLOSEOUT = (
    ROOT / "stage04_consolidated_closeout_v1"
    / "20261202T044439_538809Z"
    / "stage04_closeout_evidence.json"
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
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def byte_sha(data):
    return hashlib.sha256(data).hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

RELEASE = OUT / STAMP
RELEASE.mkdir(parents=True, exist_ok=False)

blockers = []

# ------------------------------------------------------------
# 1. Verify scientific evidence
# ------------------------------------------------------------

for path, digest in EXPECTED.items():

    assert sha(path) == digest, path

    print(path.name, "| SHA256 PASS")

closeout = load(CLOSEOUT)
protocol = load(PROTO)
prep = load(PREP)
ensemble = load(ENSEMBLE)
master = load(MASTER)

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
assert closeout["optimized_weight_sets"] == 18
assert closeout["individual_fusion_rows"] == 52320

for report in [closeout, prep, ensemble, master]:

    assert report["test_data_accessed"] is False

for comparison in closeout[
    "t2_t3_configuration_comparisons"
]:

    assert set(comparison["differences"]) == {
        "lambda_js", "regime", "run_id"
    }

print("\nConsolidated scientific evidence: PASS")

# ------------------------------------------------------------
# 2. Confirm T1 historical weight agreement
# ------------------------------------------------------------

historical_t1 = {
    (42, "challenge"): [0.0, 0.25, 0.75],
    (42, "clean"): [0.0, 0.15, 0.85],

    (123, "challenge"): [0.0, 0.30, 0.70],
    (123, "clean"): [0.0, 0.55, 0.45],

    (2026, "challenge"): [0.0, 0.40, 0.60],
    (2026, "clean"): [0.0, 0.25, 0.75]
}

weight_comparison = []

for r in ensemble["results"]:

    if r["regime"] != "T1":
        continue

    key = (
        int(r["seed"]),
        r["checkpoint_policy"]
    )

    previous = historical_t1[key]
    current = r["optimized_weights"]

    matched = bool(
        np.array_equal(previous, current)
    )

    assert matched, key

    weight_comparison.append({
        "seed": key[0],
        "policy": key[1],
        "previous_recorded_weights": previous,
        "refreshed_weights": current,
        "exact_match": matched
    })

assert len(weight_comparison) == 6

print("\nT1 HISTORICAL WEIGHT COMPARISON")

print(
    pd.DataFrame(weight_comparison)
    .to_string(index=False)
)

print("Recorded weight agreement: 6/6 PASS")

# Previous values recovered from conversation records,
# not independently authenticated old receipt files.

# ------------------------------------------------------------
# 3. Verify original evaluation modules
# ------------------------------------------------------------

modules = closeout[
    "evaluation_module_inventory"
]

for name, item in modules.items():

    path = Path(item["path"])

    assert sha(path) == item["sha256"]

    if path.suffix == ".py":

        compile(
            path.read_text(),
            str(path),
            "exec"
        )

    print(name, "| VERIFIED")

# ------------------------------------------------------------
# 4. Recover original preprocessing implementation
# ------------------------------------------------------------

def locate_verified(filename, expected):

    matches = []

    for path in sorted(ROOT.rglob(filename)):

        if path.is_file() and sha(path) == expected:

            matches.append(path)

    return matches[0] if matches else None

pipeline_specs = {
    "paired_pipeline":
        "fallback_dataset_pipeline.py",

    "challenge_pipeline":
        "challenge_pipeline.py",

    "challenge_dataset":
        "challenge_dataset.py",

    "trainer":
        "trainer_core.py"
}

pipeline_inventory = {}

for key, filename in pipeline_specs.items():

    expected = protocol[
        "input_artifacts"
    ][key]["sha256"]

    path = locate_verified(
        filename, expected
    )

    if path is None:

        blockers.append(
            f"Original pipeline unavailable: {filename}"
        )

        continue

    source = path.read_text()

    compile(source, str(path), "exec")

    tree = ast.parse(source)

    functions = [
        n.name for n in tree.body
        if isinstance(n, ast.FunctionDef)
    ]

    classes = [
        n.name for n in tree.body
        if isinstance(n, ast.ClassDef)
    ]

    pipeline_inventory[key] = {
        "path": str(path),
        "sha256": sha(path),
        "functions": functions,
        "classes": classes
    }

    print("\nPIPELINE:", key)
    print("Path:", path)
    print("Functions:", functions)
    print("Classes:", classes)

    if key in [
        "paired_pipeline",
        "challenge_pipeline"
    ]:

        print("Imports:")

        for node in tree.body:

            if isinstance(
                node, (ast.Import, ast.ImportFrom)
            ):

                print(
                    ast.get_source_segment(
                        source, node
                    )
                )

        for node in tree.body:

            if isinstance(
                node, ast.FunctionDef
            ) and any(

                word in node.name.lower()

                for word in [
                    "clean", "resize", "normalize",
                    "load_rgb", "composite"
                ]

            ):

                print("\n", node.name)

                print(
                    ast.get_source_segment(
                        source, node
                    )
                )

# ------------------------------------------------------------
# 5. Recover original Stage 01 release metadata
# ------------------------------------------------------------

STAGE01_SHA = (
    "6d279df0848be08db3f96a27091a1acc"
    "7e368d231b9a30a9725b3eb30c71ce8d"
)

STAGE01_NAME = (
    "BI-EDE_Stage01_Final_Release_"
    "20261129T222559_424066Z.zip"
)

EXTERNAL_SHA = (
    "06c727d05beadb443a6fdb397e74549dd"
    "b713f4733391fa2271a275249d44b23"
)

INTERNAL_ORIGINAL_ARCHIVE_SHA = (
    "68617554056d11fd145897f3057490f42"
    "09d4addf3fe9ea5c1b66d9256cadc2f"
)

stage01_archive = locate_verified(
    STAGE01_NAME,
    STAGE01_SHA
)

stage01_release = None
internal_manifest_sha = None

if stage01_archive is not None:

    with zipfile.ZipFile(stage01_archive) as z:

        names = [
            n for n in z.namelist()
            if Path(n).name ==
                "stage01_conditional_release.json"
        ]

        assert len(names) == 1

        stage01_release = json.loads(
            z.read(names[0])
        )

    internal_manifest_sha = stage01_release[
        "internal_manifest_sha256"
    ]

    assert stage01_release[
        "external_manifest_sha256"
    ] == EXTERNAL_SHA

    print("\nOriginal Stage 01 release: PASS")

    print(json.dumps(
        stage01_release, indent=2
    ))

else:

    blockers.append(
        "Original Stage 01 release archive "
        "not recovered at verified hash"
    )

    print("\nStage 01 release archive: NOT FOUND")

# ------------------------------------------------------------
# 6. Locate locked cohort manifests
# Metadata only: no image loading
# ------------------------------------------------------------

cohort_evidence = {}

manifest_requests = {
    "internal": {
        "expected_rows": 443,

        "expected_sha256":
            internal_manifest_sha,

        "filenames": [
            "manifest.csv",
            "internal_test_manifest.csv"
        ]
    },

    "external": {
        "expected_rows": 1568,

        "expected_sha256": EXTERNAL_SHA,

        "filenames": [
            "external_target_candidate_manifest.csv"
        ]
    }
}

for cohort, request in manifest_requests.items():

    expected = request["expected_sha256"]

    found = None

    if expected:

        for filename in request["filenames"]:

            found = locate_verified(
                filename, expected
            )

            if found is not None:
                break

    entry = {
        "expected_rows":
            request["expected_rows"],

        "expected_manifest_sha256":
            expected,

        "manifest_verified": False
    }

    if found is not None:

        frame = pd.read_csv(found)

        assert len(frame) == (
            request["expected_rows"]
        )

        assert frame.file_id.is_unique

        entry.update({
            "path": str(found),
            "manifest_verified": True,
            "columns": frame.columns.tolist(),
            "rows": len(frame)
        })

        print("\nCOHORT:", cohort)
        print("Manifest:", found)
        print("Rows:", len(frame))
        print("Columns:", frame.columns.tolist())

        for column in [
            "class_id", "canonical_label"
        ]:

            if column in frame.columns:

                print(
                    column,
                    frame[column]
                    .value_counts().to_dict()
                )

    else:

        blockers.append(
            f"Locked {cohort} manifest "
            "not yet recovered at original hash"
        )

        print(cohort, "| MANIFEST RECOVERY REQUIRED")

    cohort_evidence[cohort] = entry

# ------------------------------------------------------------
# 7. Verify original locked diagnostic bank
# ------------------------------------------------------------

DIAGNOSTIC_NAME = (
    "BI-EDE_Locked_Diagnostic_BG_"
    "20261130T065405_677016Z.zip"
)

DIAGNOSTIC_SHA = (
    "25b7bd0f759c36862df921db5af0c8cdd"
    "cc8738b80142b671fa81b9ea73bc5e3"
)

diagnostic_archive = locate_verified(
    DIAGNOSTIC_NAME,
    DIAGNOSTIC_SHA
)

diagnostic_evidence = {
    "archive_name": DIAGNOSTIC_NAME,
    "archive_sha256": DIAGNOSTIC_SHA,
    "archive_verified": False
}

if diagnostic_archive is not None:

    with zipfile.ZipFile(
        diagnostic_archive
    ) as z:

        matches = [

            n for n in z.namelist()

            if Path(n).name ==
                "diagnostic_background_manifest.csv"
        ]

        assert len(matches) == 1

        raw = z.read(matches[0])

        bg = pd.read_csv(
            io.BytesIO(raw)
        )

        assert len(bg) == 96

        assert bg.family.value_counts().to_dict() == {
            "neutral": 32,
            "soil": 32,
            "vegetation": 32
        }

        assert bg.bank.eq(
            "locked_diagnostic"
        ).all()

        diagnostic_evidence.update({
            "archive_path":
                str(diagnostic_archive),

            "archive_verified": True,

            "manifest_sha256":
                byte_sha(raw),

            "manifest_columns":
                bg.columns.tolist(),

            "family_counts":
                bg.family.value_counts().to_dict()
        })

    print("\nLOCKED DIAGNOSTIC BANK: PASS")

    print(
        bg.family.value_counts().to_string()
    )

    print("Manifest columns:", bg.columns.tolist())

else:

    blockers.append(
        "Original diagnostic bank archive "
        "not recovered at verified hash"
    )

    print("\nDIAGNOSTIC BANK RECOVERY REQUIRED")

# ------------------------------------------------------------
# 8. Revised statistical protocol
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
            "Mean of three matched-seed differences",

        "bootstrap_repeats": 10000,
        "bootstrap_seed": 2026,

        "resampling_unit": "image",

        "percentiles": [2.5, 97.5],

        "confidence_level": 0.95,

        "positive_improvement_rule":
            "Lower bound strictly above zero"
    },

    "confirmatory_secondary": {
        "dataset": "external",

        "metric": "macro_f1",

        "checkpoint_policy": "challenge",

        "fusion_method": "uniform",

        "contrasts": [
            "T2_minus_T1",
            "T3_minus_T2"
        ],

        "family_size": 2,

        "multiplicity":
            "Bonferroni adjusted percentile intervals",

        "family_alpha": 0.05,

        "per_contrast_alpha": 0.025,

        "confidence_level": 0.975,

        "percentiles": [1.25, 98.75],

        "bootstrap_repeats": 10000,

        "secondary_pvalues": False,

        "positive_improvement_rule":
            "Adjusted lower bound strictly above zero",

        "scope
