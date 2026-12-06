# ============================================================
# BI-EDE | Cell 144C
# Consolidated baseline recovery and fusion inference
# CPU only | No retraining | No test access
# ============================================================

from pathlib import Path
from google.colab import userdata

import os, json, hashlib, shutil
import zipfile, subprocess, tempfile
import torch
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()
assert not torch.cuda.is_available()

def sha144(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

# ------------------------------------------------------------
# 1. Complete remaining MobileNet fusion inference
# ------------------------------------------------------------

script144 = (
    ROOT / "cell138_recovery_v1"
    / "cell138_corrected.py"
)

assert sha144(script144) == (
    "107bbf2f10a523e32a17cc0e1877c9fb94"
    "df42edc8624a0f5fb909e104b690b8"
)

source144 = script144.read_text()

print("Verified CPU fusion executable: PASS")

exec(
    compile(source144, str(script144), "exec"),
    globals()
)

mobile144 = [
    r for r in results
    if r["backbone"] == "mobilenet_v3_small"
]

assert len(mobile144) == 3

assert sum(
    r["completed_epochs"] for r in mobile144
) == 38

print("\nMOBILENET BASELINE ARTIFACTS: 3/3 PASS")

# ------------------------------------------------------------
# 2. Recover all three EfficientNet remote archives
# ------------------------------------------------------------

expected144 = {
    42: {
        "epochs": 11,
        "sha256":
            "ac54ba6a0a7b2b8d718ddae3883b836abd591c55c97f9fa9f9af69e1456ba93e"
    },
    123: {
        "epochs": 8,
        "sha256":
            "6867fad727ee9ebb6670d69b24a7ec479db70dcfdb50f9ca078b288c1889b14d"
    },
    2026: {
        "epochs": 9,
        "sha256":
            "ae3c14cdafb0915e5c4f3f8ef1244fa14389632f88c1c1203eaec25434372aa6"
    }
}

BACKUP144 = ROOT / "efficientnet_baseline_recovery_v2"
BACKUP144.mkdir(exist_ok=True)

WORK144 = Path("/content/BI-EDE_EfficientNet_Recovery")
WORK144.mkdir(exist_ok=True)

RUNS144 = WORK144 / "runs"
QUEUE144 = WORK144 / "summaries"

RUNS144.mkdir(exist_ok=True)
QUEUE144.mkdir(exist_ok=True)

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

recovery144 = []

for seed, expected in expected144.items():

    run_id = f"T1__efficientnet_b0__seed{seed}"

    handle = (
        "mdmahamudulhanhv/"
        f"bi-ede-effnet-t1-s{seed}-definitive-v2"
    )

    archive = BACKUP144 / f"{run_id}.zip"

    if not archive.exists():

        with tempfile.TemporaryDirectory() as tmp:

            subprocess.run(
                [
                    "kaggle", "datasets", "download",
                    handle,
                    "-p", tmp, "--unzip", "-o", "-q"
                ],
                check=True,
                timeout=300
            )

            matches = list(
                Path(tmp).rglob("checkpoint_bundle.bin")
            )

            assert len(matches) == 1

            assert sha144(matches[0]) == expected["sha256"]

            temporary = archive.with_suffix(".copying")

            shutil.copy2(matches[0], temporary)

            assert sha144(temporary) == expected["sha256"]

            temporary.replace(archive)

    assert sha144(archive) == expected["sha256"]

    print("\n", run_id, "| Drive backup: EXACT MATCH")

    folder = RUNS144 / run_id
    folder.mkdir(exist_ok=True)

    row = registry.loc[
        registry.run_id == run_id
    ]

    assert len(row) == 1

    row = row.iloc[0]

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        backup = json.loads(
            z.read("backup_manifest.json")
        )

        assert backup["run_id"] == run_id

        assert backup["training_finished"] is True

        assert backup["completed_epochs"] == expected["epochs"]

        assert backup["protocol_sha256"] == PROTOCOL_SHA

        assert backup["config_sha256"] == row.config_sha256

        assert backup["test_data_accessed"] is False

        assert len(backup["protected_checkpoints"]) == 3

        for name, expected_hash in backup[
            "artifact_hashes"
        ].items():

            destination = folder / name

            assert destination.resolve().is_relative_to(
                folder.resolve()
            )

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            if not destination.exists():

                temporary = destination.with_name(
                    destination.name + ".copying"
                )

                with z.open(f"run/{name}") as src:
                    with open(temporary, "wb") as dst:
                        shutil.copyfileobj(src, dst)

                assert sha144(temporary) == expected_hash

                temporary.replace(destination)

            assert sha144(destination) == expected_hash

        for name, expected_hash in backup[
            "protected_checkpoints"
        ].items():

            assert sha144(folder / name) == expected_hash

    save_json(
        QUEUE144 / f"{run_id}.json",
        {
            "run_id": run_id,
            "training_finished": True,
            "completed_epochs": expected["epochs"],
            "remote_archive_sha256": expected["sha256"],
            "test_data_accessed": False
        }
    )

    recovery144.append({
        "run_id": run_id,
        "completed_epochs": expected["epochs"],
        "remote_dataset": handle,
        "archive_sha256": expected["sha256"],
        "drive_backup_verified": True,
        "checkpoint_artifacts_verified": True
    })

    print("All archived run artifacts: PASS")

assert len(recovery144) == 3

save_json(
    BACKUP144 / "recovery_report.json",
    {
        "verified_runs": 3,
        "verified_epochs": 28,
        "runs": recovery144,
        "test_data_accessed": False
    }
)

print("\nEFFICIENTNET CHECKPOINT RECOVERY: 3/3 PASS")

# ------------------------------------------------------------
# 3. Reuse successful CPU fusion audit loop
# ------------------------------------------------------------

# Keep Kaggle checkpoints separate from Colab training folders.
# No cross-platform training resume.

RUNS = RUNS144
QUEUE = QUEUE144

OUT = ROOT / "efficientnet_baseline_completion_v2"
OUT.mkdir(exist_ok=True)

baseline = registry[
    (registry.regime == "T1") &
    (registry.backbone == "efficientnet_b0")
].copy()

assert len(baseline) == 3

start_marker144 = (
    "results = []\n\n"
    "for row in baseline.itertuples(index=False):"
)

end_marker144 = "# 8. Final snapshot"

assert source144.count(start_marker144) == 1
assert source144.count(end_marker144) == 1

loop144 = source144[
    source144.index(start_marker144):
    source144.index(end_marker144)
]

print("\nSTARTING EFFICIENTNET CPU FUSION INFERENCE")

exec(
    compile(
        loop144,
        "efficientnet_fusion_audit144.py",
        "exec"
    ),
    globals()
)

efficient144 = list(results)

assert len(efficient144) == 3

assert sum(
    r["completed_epochs"] for r in efficient144
) == 28

assert sum(
    r["fusion_prediction_rows"] for r in efficient144
) == 5232

# ------------------------------------------------------------
# 4. Verify combined baseline evidence
# ------------------------------------------------------------

convnext_path144 = (
    ROOT / "convnext_t1_completion_v1"
    / "completion_report.json"
)

assert sha144(convnext_path144) == (
    "396f1f863989f04a6b0921780a845faf3"
    "ef6a9165bcf78befbe3a780dd9f8ad4"
)

convnext144 = json.loads(
    convnext_path144.read_text()
)

assert convnext144["verified_runs"] == 3
assert convnext144["verified_epochs"] == 28

assert convnext144[
    "verified_fusion_prediction_rows"
] == 5232

all144 = mobile144 + efficient144

assert len(all144) == 6

assert sum(
    r["completed_epochs"] for r in all144
) + 28 == 94

fusion_rows144 = sum(
    r["fusion_prediction_rows"] for r in all144
) + 5232

assert fusion_rows144 == 15696

final144 = {
    "protocol_sha256": PROTOCOL_SHA,
    "baseline_training_finished": 9,
    "baseline_checkpoint_artifact_reviews": 9,
    "verified_definitive_epochs": 94,
    "verified_fusion_prediction_rows": fusion_rows144,
    "mobilenet": mobile144,
    "efficientnet": efficient144,
    "convnext": convnext144,
    "all_baseline_fusion_predictions_complete": True,
    "fresh_gpu_recovery_pending": [
        "mobilenet_v3_small",
        "efficientnet_b0"
    ],
    "scientific_convergence_review_pending": True,
    "fusion_weights_fitted": False,
    "stage03_full_gate_passed": False,
    "additional_training_epochs": 0,
    "test_data_accessed": False
}

final_path144 = ROOT / (
    "Cell144C_Consolidated_Baseline_Report.json"
)

save_json(final_path144, final144)

print("\n" + "=" * 60)
print("STATUS: CELL 144C COMPLETE")
print("=" * 60)

print("BASELINE TRAINING: 9/9 FINISHED")
print("BASELINE ARTIFACT REVIEW: 9/9")
print("DEFINITIVE EPOCHS: 94")
print("FUSION PREDICTIONS: 15696")
print("EFFICIENTNET DRIVE BACKUP: 3/3 PASS")
print("ADDITIONAL TRAINING: NONE")
print("FRESH GPU RECOVERY: PENDING")
print("SCIENTIFIC REVIEW: PENDING")
print("STAGE 03 FULL GATE: PENDING")
print("TEST DATA: LOCKED")

print("\nReport:", final_path144)
print("Report SHA256:", sha144(final_path144))
