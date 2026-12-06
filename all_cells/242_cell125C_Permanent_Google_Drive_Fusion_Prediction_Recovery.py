# ============================================================
# BI-EDE | Cell 125C
# Permanent Google Drive Fusion Prediction Recovery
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

assert ROOT.is_dir()

OUT125 = ROOT / "convnext_t1_fusion_recovery_v1"
OUT125.mkdir(exist_ok=True)

HANDLE125 = (
    "mdmahamudulhanhv/"
    "bi-ede-convnext-t1-fusion-predictions"
)

EXPECTED_SHA125 = (
    "b104a18f24769e746c11a8cac61cddb91"
    "344c75e99e8d6b7c35bcc2911ccd7ed"
)

PROTOCOL_SHA125 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

CACHE_SHA125 = (
    "6ab5b446f9971e3d1860e044368283fad"
    "5c78a4b0d189355852e7f4c928c804d"
)

def sha125(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# ------------------------------------------------------------
# 1. Verify frozen protocol
# ------------------------------------------------------------

protocol125 = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

assert sha125(protocol125) == PROTOCOL_SHA125

print("Frozen protocol: PASS")

# ------------------------------------------------------------
# 2. Recover exact remote fusion archive
# ------------------------------------------------------------

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

remote125 = Path(
    kagglehub.dataset_download(HANDLE125)
)

matches125 = list(
    remote125.rglob("fusion_bundle.bin")
)

assert len(matches125) == 1

source125 = matches125[0]

assert sha125(source125) == EXPECTED_SHA125

print("Remote fusion archive SHA256: EXACT MATCH")

# ------------------------------------------------------------
# 3. Create permanent Google Drive backup
# ------------------------------------------------------------

archive125 = OUT125 / (
    "BI-EDE_ConvNeXt_T1_Fusion_"
    "20261201T002751_059201Z.zip"
)

if archive125.exists():

    assert sha125(archive125) == EXPECTED_SHA125

    print("Existing Drive archive: VERIFIED")

else:

    temporary125 = archive125.with_suffix(".copying")

    shutil.copy2(source125, temporary125)

    assert sha125(temporary125) == EXPECTED_SHA125

    temporary125.replace(archive125)

assert sha125(archive125) == EXPECTED_SHA125

print("Permanent Google Drive archive: PASS")

# ------------------------------------------------------------
# 4. Recover exact fusion population metadata
# ------------------------------------------------------------

cache125 = ROOT / (
    "BI-EDE_Common_Fusion_Cache_"
    "20261201T001909_402242Z.zip"
)

assert sha125(cache125) == CACHE_SHA125

with zipfile.ZipFile(cache125) as z:

    clean_meta125 = pd.DataFrame(
        json.loads(
            z.read("fusion_clean/metadata.json")
        )
    )

    challenge_meta125 = pd.DataFrame(
        json.loads(
            z.read("fusion_challenge/metadata.json")
        )
    )

assert len(clean_meta125) == 236
assert len(challenge_meta125) == 636

assert clean_meta125.file_id.is_unique
assert challenge_meta125.variant_id.is_unique

assert challenge_meta125.file_id.nunique() == 212

print("Original fusion population metadata: PASS")

# ------------------------------------------------------------
# 5. Prediction validation function
# ------------------------------------------------------------

def verify_predictions125(
    pred, metadata, challenge=False
):

    key = "variant_id" if challenge else "file_id"

    assert len(pred) == len(metadata)
    assert pred[key].is_unique
    assert set(pred[key]) == set(metadata[key])

    p = pred.set_index(key)

    m = metadata.set_index(key).loc[p.index]

    assert np.array_equal(
        p.label.to_numpy(),
        m.label.to_numpy()
    )

    if challenge:

        assert np.array_equal(
            p.file_id.to_numpy(),
            m.file_id.to_numpy()
        )

    probabilities = p[
        ["p_0", "p_1", "p_2"]
    ].to_numpy(dtype=float)

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5,
        rtol=0
    )

    assert np.isfinite(
        p.nll.to_numpy(dtype=float)
    ).all()

# ------------------------------------------------------------
# 6. Independently verify archived predictions
# ------------------------------------------------------------

results125 = []

with zipfile.ZipFile(archive125) as z:

    assert z.testzip() is None

    integrity125 = json.loads(
        z.read("integrity.json")
    )

    assert len(integrity125) == 20

    assert set(z.namelist()) == (
        set(integrity125) | {"integrity.json"}
    )

    for name, expected in integrity125.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    print("Archived artifacts: 20/20 PASS")

    report125 = json.loads(
        z.read("fusion_inference_report.json")
    )

    assert report125["protocol_sha256"] == (
        PROTOCOL_SHA125
    )

    assert report125["checkpoint_evaluations"] == 6

    assert report125["total_prediction_rows"] == 5232

    assert report125["test_data_accessed"] is False

    assert report125["fusion_weights_fitted"] is False

    expected_epochs125 = {
        42: {
            "best_challenge": 3,
            "best_clean": 2
        },
        123: {
            "best_challenge": 3,
            "best_clean": 2
        },
        2026: {
            "best_challenge": 1,
            "best_clean": 1
        }
    }

    for seed, policies in expected_epochs125.items():

        run_id = f"T1__convnext_tiny__seed{seed}"

        for policy, epoch in policies.items():

            prefix = f"{run_id}/{policy}"

            clean_name = (
                prefix + "/fusion_clean_predictions.csv"
            )

            challenge_name = (
                prefix + "/fusion_challenge_predictions.csv"
            )

            with z.open(clean_name) as f:
                clean_pred = pd.read_csv(f)

            with z.open(challenge_name) as f:
                challenge_pred = pd.read_csv(f)

            verify_predictions125(
                clean_pred,
                clean_meta125,
                challenge=False
            )

            verify_predictions125(
                challenge_pred,
                challenge_meta125,
                challenge=True
            )

            receipt = json.loads(
                z.read(
                    prefix + "/prediction_receipt.json"
                )
            )

            assert receipt["run_id"] == run_id
            assert receipt["seed"] == seed

            assert receipt["checkpoint_policy"] == policy

            assert receipt["selected_epoch"] == epoch

            assert receipt["protocol_sha256"] == (
                PROTOCOL_SHA125
            )

            assert receipt["clean_prediction_sha256"] == (
                integrity125[clean_name]
            )

            assert receipt[
                "challenge_prediction_sha256"
            ] == integrity125[challenge_name]

            assert receipt["test_data_accessed"] is False

            results125.append({
                "run_id": run_id,
                "seed": seed,
                "checkpoint_policy": policy,
                "selected_epoch": epoch,
                "clean_rows": len(clean_pred),
                "challenge_rows": len(challenge_pred),
                "verified": True
            })

            print(
                run_id,
                "|", policy,
                "| 872 prediction rows: PASS"
            )

# ------------------------------------------------------------
# 7. Consolidated permanent research evidence
# ------------------------------------------------------------

summary125 = pd.DataFrame(results125)

assert len(summary125) == 6

assert summary125.clean_rows.sum() == 1416

assert summary125.challenge_rows.sum() == 3816

assert (
    summary125.clean_rows.sum()
    + summary125.challenge_rows.sum()
) == 5232

summary_path125 = (
    OUT125 / "fusion_recovery_summary.csv"
)

summary125.to_csv(
    summary_path125,
    index=False
)

final_receipt125 = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": PROTOCOL_SHA125,

    "remote_dataset": HANDLE125,

    "archive_path": str(archive125),

    "archive_sha256": sha125(archive125),

    "common_fusion_cache_sha256": CACHE_SHA125,

    "verified_checkpoint_evaluations": 6,

    "verified_prediction_files": 12,

    "verified_original_artifacts": 20,

    "clean_prediction_rows": 1416,

    "challenge_prediction_rows": 3816,

    "total_prediction_rows": 5232,

    "remote_backup_verified": True,

    "google_drive_backup_verified": True,

    "independent_cpu_recovery_verified": True,

    "prediction_population_verified": True,

    "fresh_kaggle_gpu_resume_test_passed": False,

    "stage03_full_gate_passed": False,

    "fusion_weights_fitted": False,

    "training_performed": False,

    "test_data_accessed": False

}

receipt_path125 = OUT125 / "recovery_report.json"

temporary_receipt125 = (
    receipt_path125.with_suffix(".tmp")
)

temporary_receipt125.write_text(
    json.dumps(final_receipt125, indent=2)
)

temporary_receipt125.replace(receipt_path125)

# ------------------------------------------------------------
# 8. Final status
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CONVNEXT T1 FUSION RECOVERY SUMMARY")
print("=" * 65)

print(summary125.to_string(index=False))

print("\nPermanent backup:", archive125)
print("Archive SHA256:", sha125(archive125))

print("Recovery report:", receipt_path125)
print("Report SHA256:", sha125(receipt_path125))

print("\nSTATUS: CELL 125C COMPLETE")
print("REMOTE FUSION ARCHIVE: VERIFIED")
print("GOOGLE DRIVE FUSION BACKUP: VERIFIED")
print("ARCHIVED ARTIFACTS: 20/20 PASS")
print("CHECKPOINT EVALUATIONS: 6/6 PASS")
print("PREDICTION FILES: 12/12 PASS")
print("TOTAL FUSION PREDICTIONS: 5232")
print("INDEPENDENT CPU RECOVERY: PASS")
print("FRESH KAGGLE GPU RESUME TEST: PENDING")
print("FORMAL COMPLETION REVIEW: PENDING")
print("FUSION WEIGHTS: NOT FITTED")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
