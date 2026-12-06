# ============================================================
# BI-EDE | Cell 128C
# ConvNeXt T1 Consolidated Completion Review
# Permanent backup | Cross-artifact integrity verification
# CPU only | No training | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import json
import hashlib
import shutil
import zipfile
import kagglehub
import pandas as pd
import numpy as np
import torch

drive.mount("/content/drive")

assert not torch.cuda.is_available(), (
    "Use the separate CPU Colab notebook."
)

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT128 = ROOT / "convnext_t1_completion_v1"
OUT128.mkdir(exist_ok=True)

PROTOCOL_SHA128 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

RECOVERY_SHA128 = (
    "b03294c2fe4ca50c6f76e1f2265e6c9f5"
    "3c7ff2587f7f73c7b130bd068b5baa1"
)

FUSION_SHA128 = (
    "b104a18f24769e746c11a8cac61cddb913"
    "44c75e99e8d6b7c35bcc2911ccd7ed"
)

def sha128(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def atomic_json128(path, obj):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(obj, indent=2)
    )

    temporary.replace(path)

# ------------------------------------------------------------
# 1. Frozen protocol and registry
# ------------------------------------------------------------

PROTO128 = ROOT / "definitive_protocol_v1"

protocol_path128 = (
    PROTO128 / "frozen_training_protocol.json"
)

assert sha128(protocol_path128) == PROTOCOL_SHA128

registry128 = pd.read_csv(
    PROTO128 / "run_registry.csv"
)

assert len(registry128) == 30

print("Frozen protocol: PASS")

# ------------------------------------------------------------
# 2. Recover permanent fresh GPU evidence
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

remote128 = Path(

    kagglehub.dataset_download(

        "mdmahamudulhanhv/"
        "bi-ede-convnext-t1-fresh-gpu-recovery"
        "/versions/1"

    )

)

matches128 = list(
    remote128.rglob("recovery_bundle.bin")
)

assert len(matches128) == 1

source128 = matches128[0]

assert sha128(source128) == RECOVERY_SHA128

print("Remote GPU recovery archive: EXACT MATCH")

recovery_archive128 = OUT128 / (
    "BI-EDE_ConvNeXt_T1_Fresh_GPU_Recovery.zip"
)

if recovery_archive128.exists():

    assert sha128(
        recovery_archive128
    ) == RECOVERY_SHA128

else:

    temporary = recovery_archive128.with_suffix(
        ".copying"
    )

    shutil.copy2(source128, temporary)

    assert sha128(temporary) == RECOVERY_SHA128

    temporary.replace(recovery_archive128)

assert sha128(
    recovery_archive128
) == RECOVERY_SHA128

print("Permanent Drive GPU recovery backup: PASS")

# ------------------------------------------------------------
# 3. Verify recovery evidence
# ------------------------------------------------------------

with zipfile.ZipFile(recovery_archive128) as z:

    assert z.testzip() is None

    integrity = json.loads(
        z.read("integrity.json")
    )

    assert len(integrity) == 8

    assert set(z.namelist()) == (
        set(integrity) | {"integrity.json"}
    )

    for name, expected in integrity.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    recovery_report128 = json.loads(
        z.read("recovery_report.json")
    )

    assert integrity["recovery_report.json"] == (
        "e2452b5d652c9d913b710d4c0e4b6566b"
        "f8a00372ac1991e3c66f20142618e52"
    )

assert recovery_report128[
    "protocol_sha256"
] == PROTOCOL_SHA128

assert recovery_report128["verified_runs"] == 3
assert recovery_report128["verified_epochs"] == 28

assert recovery_report128[
    "full_resume_state_verified"
] is True

assert recovery_report128[
    "fresh_gpu_checkpoint_recovery"
] is True

assert recovery_report128[
    "fusion_archive_recovery_verified"
] is True

assert recovery_report128[
    "fusion_archive_sha256"
] == FUSION_SHA128

assert recovery_report128[
    "additional_training_epochs"
] == 0

assert recovery_report128[
    "test_data_accessed"
] is False

print("Fresh GPU recovery evidence: 8/8 PASS")

# ------------------------------------------------------------
# 4. Verify permanent fusion backup
# ------------------------------------------------------------

FUSION128 = ROOT / "convnext_t1_fusion_recovery_v1"

fusion_archive128 = FUSION128 / (
    "BI-EDE_ConvNeXt_T1_Fusion_"
    "20261201T002751_059201Z.zip"
)

assert sha128(
    fusion_archive128
) == FUSION_SHA128

fusion_report_path128 = (
    FUSION128 / "recovery_report.json"
)

assert sha128(fusion_report_path128) == (
    "9667a11281fc5d181397013351f74bb674"
    "f1bfe1d49fc5ffad82ffa0d1a4a0b6"
)

fusion_report128 = json.loads(
    fusion_report_path128.read_text()
)

assert fusion_report128[
    "verified_checkpoint_evaluations"
] == 6

assert fusion_report128[
    "verified_prediction_files"
] == 12

assert fusion_report128[
    "total_prediction_rows"
] == 5232

assert fusion_report128[
    "google_drive_backup_verified"
] is True

assert fusion_report128[
    "test_data_accessed"
] is False

print("Permanent fusion prediction backup: PASS")

# ------------------------------------------------------------
# 5. Cross-check model checkpoints and fusion predictions
# ------------------------------------------------------------

CHECKPOINTS128 = (
    ROOT / "kaggle_baseline_recovery_v1"
)

expected128 = {

    42: {
        "epochs": 10,
        "sha256": (
            "2b48d4389fbe6369013221b7c965721bb"
            "861ef51a3d6d9a89d1aa08f32022d7a"
        )
    },

    123: {
        "epochs": 10,
        "sha256": (
            "2504c9d055dd6ab7f13c08435dae0229e"
            "21a6fd7b41f3c75c36a4a6757d4f8a3"
        )
    },

    2026: {
        "epochs": 8,
        "sha256": (
            "cfd0c3dc6d763eb3bc7642a39bb57b531"
            "de8740b5f6f60099fc71704f7de7e42"
        )
    }

}

results128 = []

with zipfile.ZipFile(fusion_archive128) as fusion_zip:

    assert fusion_zip.testzip() is None

    fusion_integrity = json.loads(
        fusion_zip.read("integrity.json")
    )

    assert len(fusion_integrity) == 20

    for name, expected_sha in fusion_integrity.items():

        assert hashlib.sha256(
            fusion_zip.read(name)
        ).hexdigest() == expected_sha

    for seed, expected in expected128.items():

        run_id = f"T1__convnext_tiny__seed{seed}"

        print("\n" + "=" * 60)
        print("REVIEW:", run_id)
        print("=" * 60)

        row = registry128.loc[
            registry128.run_id == run_id
        ]

        assert len(row) == 1

        row = row.iloc[0]

        config_path = PROTO128 / row.config_path

        assert sha128(
            config_path
        ) == row.config_sha256

        checkpoint_archive = (
            CHECKPOINTS128 / f"{run_id}.zip"
        )

        assert sha128(
            checkpoint_archive
        ) == expected["sha256"]

        with zipfile.ZipFile(
            checkpoint_archive
        ) as z:

            backup = json.loads(
                z.read("backup_manifest.json")
            )

            assert backup["run_id"] == run_id

            assert backup["training_finished"] is True

            assert backup["completed_epochs"] == (
                expected["epochs"]
            )

            assert backup["config_sha256"] == (
                row.config_sha256
            )

            assert backup["protocol_sha256"] == (
                PROTOCOL_SHA128
            )

            assert backup["test_data_accessed"] is False

            with z.open("run/history.csv") as f:

                history = pd.read_csv(f)

        assert len(history) == expected["epochs"]

        assert history.epoch.tolist() == list(
            range(1, expected["epochs"] + 1)
        )

        assert np.isfinite(
            history[[
                "clean_nll",
                "challenge_nll",
                "challenge_macro_f1"
            ]].to_numpy(dtype=float)
        ).all()

        best_clean = history.sort_values(
            ["clean_nll", "epoch"]
        ).iloc[0]

        best_challenge = history.sort_values(
            ["challenge_nll", "epoch"]
        ).iloc[0]

        # Match independent fresh GPU recovery.

        gpu_result = [

            r for r in recovery_report128["runs"]

            if r["run_id"] == run_id

        ]

        assert len(gpu_result) == 1

        gpu_result = gpu_result[0]

        assert gpu_result[
            "remote_archive_sha256"
        ] == expected["sha256"]

        assert gpu_result[
            "protected_checkpoints"
        ] == backup["protected_checkpoints"]

        assert gpu_result[
            "completed_epochs"
        ] == expected["epochs"]

        for key in [

            "model_state_verified",
            "optimizer_state_verified",
            "scheduler_state_verified",
            "scaler_state_verified",
            "resume_function_passed",
            "early_stopping_verified",
            "selection_predictions_recovered"

        ]:

            assert gpu_result[key] is True

        # Match both fusion checkpoint policies
        # against the original selected weights.

        for policy, selected in [

            ("best_clean", best_clean),

            ("best_challenge", best_challenge)

        ]:

            prefix = f"{run_id}/{policy}"

            receipt = json.loads(
                fusion_zip.read(
                    prefix + "/prediction_receipt.json"
                )
            )

            epoch = int(selected["epoch"])

            filename = (
                f"{policy}_epoch_{epoch - 1:04d}.pth"
            )

            assert receipt["selected_epoch"] == epoch

            assert receipt[
                "checkpoint_filename"
            ] == filename

            assert receipt[
                "checkpoint_sha256"
            ] == backup[
                "protected_checkpoints"
            ][filename]

            assert receipt[
                "remote_archive_sha256"
            ] == expected["sha256"]

            assert receipt[
                "config_sha256"
            ] == row.config_sha256

            assert receipt["clean_rows"] == 236

            assert receipt["challenge_rows"] == 636

            assert receipt["test_data_accessed"] is False

            print(
                policy,
                "| Epoch:", epoch,
                "| Checkpoint linkage: PASS"
            )

        # Preserve history and validation behavior.

        history.to_csv(
            OUT128 / f"{run_id}_history.csv",
            index=False
        )

        final_epoch = history.iloc[-1]

        result = {

            "run_id": run_id,

            "seed": seed,

            "completed_epochs": expected["epochs"],

            "best_clean_epoch": int(
                best_clean["epoch"]
            ),

            "best_clean_nll": float(
                best_clean["clean_nll"]
            ),

            "best_challenge_epoch": int(
                best_challenge["epoch"]
            ),

            "best_challenge_nll": float(
                best_challenge["challenge_nll"]
            ),

            "challenge_macro_f1": float(
                best_challenge["challenge_macro_f1"]
            ),

            "final_clean_nll": float(
                final_epoch["clean_nll"]
            ),

            "final_challenge_nll": float(
                final_epoch["challenge_nll"]
            ),

            "challenge_nll_increased_after_best": bool(

                final_epoch["challenge_nll"]
                > best_challenge["challenge_nll"]

            ),

            "checkpoint_archive_sha256": (
                expected["sha256"]
            ),

            "fresh_gpu_recovery_verified": True,

            "early_stopping_verified": True,

            "fusion_checkpoint_linkage_verified": True,

            "fusion_prediction_rows": 1744,

            "artifact_review_status": "PASS",

            "test_data_accessed": False

        }

        results128.append(result)

        print("Model checkpoint backup: PASS")
        print("Fresh GPU recovery linkage: PASS")
        print("Both fusion checkpoint links: PASS")
        print("Run artifact review: PASS")

# ------------------------------------------------------------
# 6. Consolidated completion evidence
# ------------------------------------------------------------

summary128 = pd.DataFrame(results128)

assert len(summary128) == 3

assert summary128.completed_epochs.sum() == 28

assert summary128.fusion_prediction_rows.sum() == 5232

summary_path128 = (
    OUT128 / "convnext_t1_completion_summary.csv"
)

summary128.to_csv(
    summary_path128,
    index=False
)

final128 = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": PROTOCOL_SHA128,

    "backbone": "convnext_tiny",

    "regime": "T1",

    "verified_runs": 3,

    "verified_epochs": 28,

    "verified_fusion_prediction_rows": 5232,

    "mean_challenge_macro_f1": float(
        summary128.challenge_macro_f1.mean()
    ),

    "sample_sd_challenge_macro_f1": float(
        summary128.challenge_macro_f1.std(ddof=1)
    ),

    "gpu_recovery_archive_sha256": RECOVERY_SHA128,

    "fusion_archive_sha256": FUSION_SHA128,

    "google_drive_gpu_recovery_backup_verified": True,

    "all_checkpoint_archives_verified": True,

    "all_fusion_checkpoint_links_verified": True,

    "convnext_t1_artifact_review_passed": True,

    "additional_training_epochs": 0,

    "next_epoch_numerical_replay_tested": False,

    "full_scientific_review_complete": False,

    "stage03_full_gate_passed": False,

    "fusion_weights_fitted": False,

    "test_data_accessed": False,

    "runs": results128

}

report_path128 = (
    OUT128 / "completion_report.json"
)

atomic_json128(
    report_path128,
    final128
)

# ------------------------------------------------------------
# 7. Final integrity manifest and permanent archive
# ------------------------------------------------------------

evidence128 = [

    recovery_archive128,

    report_path128,

    summary_path128

] + [

    OUT128 / f"T1__convnext_tiny__seed{s}_history.csv"

    for s in [42, 123, 2026]

]

integrity128 = {

    p.name: sha128(p)

    for p in evidence128

}

stamp128 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

archive128 = ROOT / (
    f"BI-EDE_ConvNeXt_T1_Completion_{stamp128}.zip"
)

with zipfile.ZipFile(

    archive128,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for path in evidence128:

        z.write(path, path.name)

    z.writestr(

        "integrity.json",

        json.dumps(integrity128, indent=2)

    )

with zipfile.ZipFile(archive128) as z:

    assert z.testzip() is None

    for name, expected in integrity128.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    assert json.loads(
        z.read("integrity.json")
    ) == integrity128

# ------------------------------------------------------------
# 8. Final output
# ------------------------------------------------------------

print("\nCONVNEXT T1 COMPLETION SUMMARY")

print(

    summary128[[
        "seed",
        "completed_epochs",
        "best_challenge_epoch",
        "best_challenge_nll",
        "challenge_macro_f1",
        "artifact_review_status"
    ]].to_string(index=False)

)

print(
    "\nMean challenge Macro-F1:",
    final128["mean_challenge_macro_f1"]
)

print(
    "Sample SD:",
    final128["sample_sd_challenge_macro_f1"]
)

print("\nCompletion report:", report_path128)

print("Report SHA256:", sha128(report_path128))

print("Permanent evidence archive:", archive128)

print("Archive SHA256:", sha128(archive128))

print("\nSTATUS: CELL 128C COMPLETE")
print("GOOGLE DRIVE GPU RECOVERY BACKUP: PASS")
print("CONVNEXT T1 ARTIFACT REVIEW: 3/3 PASS")
print("CHECKPOINT AND FUSION LINKAGE: 6/6 PASS")
print("VERIFIED EPOCHS: 28")
print("VERIFIED FUSION PREDICTIONS: 5232")
print("PERMANENT COMPLETION EVIDENCE: PASS")
print("ADDITIONAL TRAINING EPOCHS: 0")
print("STAGE 03 FULL GATE: PENDING")
print("FUSION WEIGHTS: NOT FITTED")
print("TEST DATA: LOCKED")
