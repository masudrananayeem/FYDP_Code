# ============================================================
# BI-EDE | Cell 123K
# Automated ConvNeXt T1 Fusion Inference
# Exact shared cache | Three seeds | Two checkpoint policies
# No training | No weight fitting | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
from collections.abc import Mapping
from kaggle_secrets import UserSecretsClient
from torch.utils.data import Dataset, DataLoader

import os
import sys
import gc
import json
import hashlib
import shutil
import zipfile
import importlib.util
import kagglehub
import numpy as np
import pandas as pd
import torch
import torchvision

# ------------------------------------------------------------
# 1. Runtime and directory verification
# ------------------------------------------------------------

assert torch.cuda.is_available()

DEVICE123 = torch.device("cuda:0")

assert torch.__version__ == "2.11.0+cu130"
assert torchvision.__version__ == "0.26.0+cu130"

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)

assert "T4" in torch.cuda.get_device_name(0)

print("Kaggle GPU runtime: PASS")

def locate123(slug):

    candidates = [

        Path(
            "/kaggle/input/datasets/"
            "mdmahamudulhanhv"
        ) / slug,

        Path("/kaggle/input") / slug
    ]

    found = [
        p for p in candidates
        if p.is_dir()
    ]

    assert len(found) == 1, (
        f"Attach the Kaggle dataset: {slug}"
    )

    return found[0]

ROOT123 = locate123(
    "bi-ede-definitive-training-transfer"
)

INPUT123 = locate123(
    "bi-ede-common-fusion-cache"
)

PROTO123 = ROOT123 / "definitive_protocol_v1"

STAMP123 = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

OUT123 = Path(
    "/kaggle/working/BI-EDE_ConvNeXt_T1_Fusion"
) / STAMP123

OUT123.mkdir(
    parents=True,
    exist_ok=False
)

WORK123 = Path(
    "/kaggle/working/BI-EDE_Fusion_Work"
)

WORK123.mkdir(exist_ok=True)

assert shutil.disk_usage(
    "/kaggle/working"
).free > 6 * 1024**3

def sha123(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load123(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

def json123(path, obj):

    path.write_text(
        json.dumps(obj, indent=2)
    )

# ------------------------------------------------------------
# 2. Verify frozen protocol and trainer
# ------------------------------------------------------------

PROTOCOL_SHA123 = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol_path123 = (
    PROTO123 / "frozen_training_protocol.json"
)

assert sha123(protocol_path123) == (
    PROTOCOL_SHA123
)

protocol123 = json.loads(
    protocol_path123.read_text()
)

registry123 = pd.read_csv(
    PROTO123 / "run_registry.csv"
)

assert len(registry123) == 30

trainer_path123 = (
    ROOT123
    / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "trainer_core.py"
)

assert sha123(trainer_path123) == (
    protocol123["input_artifacts"]
    ["trainer"]["sha256"]
)

trainer123 = load123(
    "trainer123",
    trainer_path123
)

print("Frozen protocol: PASS")
print("Frozen trainer: PASS")

# ------------------------------------------------------------
# 3. Exact common fusion cache import
# ------------------------------------------------------------

EXPECTED_CACHE123 = {

    "fusion_clean": {

        "samples": 236,

        "images.npy": (
            "c0d2fd693218e470ef140d919dff687e5"
            "cc857d2acc5b4b00b1f9793c2ecbad4"
        ),

        "metadata.json": (
            "595a947ab70fc4594157b146cd7114044"
            "e67148107c5058261888cde48c20603"
        )
    },

    "fusion_challenge": {

        "samples": 636,

        "images.npy": (
            "6ff9eab286fcbcb9e82a5f5a293790b0"
            "09fd7fbcdadb97d12d885aa7da91c0f1"
        ),

        "metadata.json": (
            "35dfe3c41bfe92dacfed94c3ee164a86"
            "82f6dc83e2e818957e02232a36eaface"
        )
    }
}

CACHE_ARCHIVE_SHA123 = (
    "6ab5b446f9971e3d1860e044368283fad"
    "5c78a4b0d189355852e7f4c928c804d"
)

manifest_matches123 = list(
    INPUT123.rglob(
        "fusion_cache_manifest.json"
    )
)

if len(manifest_matches123) == 1:

    CACHE123 = manifest_matches123[0].parent

    print("Using extracted Kaggle cache")

elif len(manifest_matches123) == 0:

    archives123 = list(
        INPUT123.rglob(
            "BI-EDE_Common_Fusion_Cache_"
            "20261201T001909_402242Z.zip"
        )
    )

    assert len(archives123) == 1

    assert sha123(archives123[0]) == (
        CACHE_ARCHIVE_SHA123
    )

    CACHE123 = WORK123 / "exact_cache"

    CACHE123.mkdir(exist_ok=True)

    members123 = [
        "fusion_cache_manifest.json",
        "fusion_clean/images.npy",
        "fusion_clean/metadata.json",
        "fusion_challenge/images.npy",
        "fusion_challenge/metadata.json"
    ]

    with zipfile.ZipFile(
        archives123[0]
    ) as z:

        assert z.testzip() is None

        for name in members123:

            assert name in z.namelist()

            z.extract(name, CACHE123)

    print("Original fusion archive: EXACT MATCH")

else:

    raise RuntimeError(
        "Multiple fusion cache manifests found."
    )

cache_manifest123 = json.loads(
    (
        CACHE123
        / "fusion_cache_manifest.json"
    ).read_text()
)

assert cache_manifest123[
    "protocol_sha256"
] == PROTOCOL_SHA123

assert cache_manifest123[
    "input_resolution"
] == 384

assert cache_manifest123[
    "class_order"
] == [
    "Healthy",
    "Fungal",
    "Mosaic Virus"
]

assert cache_manifest123[
    "source_fusion_only"
] is True

assert cache_manifest123[
    "test_data_accessed"
] is False

for name, expected in EXPECTED_CACHE123.items():

    folder = CACHE123 / name

    assert sha123(
        folder / "images.npy"
    ) == expected["images.npy"]

    assert sha123(
        folder / "metadata.json"
    ) == expected["metadata.json"]

    array = np.load(
        folder / "images.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    assert array.shape == (
        expected["samples"],
        3, 384, 384
    )

    assert array.dtype == np.float32

    del array

    print(
        name,
        "| EXACT SHA256 MATCH"
    )

print("Common fusion cache: 2/2 PASS")

# ------------------------------------------------------------
# 4. Exact cached evaluation dataset
# ------------------------------------------------------------

class FusionCache123(Dataset):

    def __init__(self, folder):

        self.images = np.load(
            folder / "images.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.rows = json.loads(
            (
                folder / "metadata.json"
            ).read_text()
        )

        assert len(self.images) == len(self.rows)

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = dict(self.rows[index])

        image = np.array(
            self.images[index],
            dtype=np.float32,
            copy=True
        )

        assert np.isfinite(image).all()

        row["image"] = torch.from_numpy(image)

        row["label"] = int(row["label"])

        return row

clean123 = FusionCache123(
    CACHE123 / "fusion_clean"
)

challenge123 = FusionCache123(
    CACHE123 / "fusion_challenge"
)

assert len(clean123) == 236
assert len(challenge123) == 636

clean_meta123 = pd.DataFrame(
    clean123.rows
)

challenge_meta123 = pd.DataFrame(
    challenge123.rows
)

assert clean_meta123.file_id.is_unique

assert challenge_meta123.variant_id.is_unique

assert challenge_meta123.file_id.nunique() == 212

assert (
    challenge_meta123.groupby(
        "file_id"
    ).size() == 3
).all()

assert set(
    challenge_meta123.file_id
).issubset(
    set(clean_meta123.file_id)
)

label_lookup123 = dict(zip(
    clean_meta123.file_id,
    clean_meta123.label
))

assert all(

    int(row.label) == int(
        label_lookup123[row.file_id]
    )

    for row in challenge_meta123.itertuples(
        index=False
    )
)

clean_loader123 = DataLoader(

    clean123,
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=True

)

challenge_loader123 = DataLoader(

    challenge123,
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=True

)

print("Fusion population: PASS")
print("Clean originals: 236")
print("Challenge originals: 212")
print("Challenge variants: 636")

# ------------------------------------------------------------
# 5. Official pretrained weight verification
# ------------------------------------------------------------

pretrained_manifest123 = (
    ROOT123
    / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "pretrained_model_manifest.csv"
)

assert sha123(
    pretrained_manifest123
) == protocol123[
    "input_artifacts"
]["pretrained_model_manifest"]["sha256"]

weights_df123 = pd.read_csv(
    pretrained_manifest123
)

weight_row123 = weights_df123.loc[
    weights_df123.backbone == "convnext_tiny"
]

assert len(weight_row123) == 1

weight_row123 = weight_row123.iloc[0]

weight_name123 = Path(
    weight_row123.weight_path
).name

weight_paths123 = list(

    (
        ROOT123 / "pretrained_weights"
    ).rglob(weight_name123)

)

assert len(weight_paths123) == 1

WEIGHT123 = weight_paths123[0]

WEIGHT_SHA123 = str(
    weight_row123.weight_sha256
)

assert sha123(WEIGHT123) == WEIGHT_SHA123

print("Official ConvNeXt weights: PASS")

# ------------------------------------------------------------
# 6. Final remote archives from Cell 116K
# ------------------------------------------------------------

RUNS123 = [

    {
        "seed": 42,
        "epochs": 10,
        "clean_epoch": 2,
        "challenge_epoch": 3,
        "dataset": (
            "mdmahamudulhanhv/"
            "bi-ede-cnext-t1-s42-20261130-213847"
        ),
        "version": 4,
        "archive_sha256": (
            "2b48d4389fbe6369013221b7c965721bb"
            "861ef51a3d6d9a89d1aa08f32022d7a"
        )
    },

    {
        "seed": 123,
        "epochs": 10,
        "clean_epoch": 2,
        "challenge_epoch": 3,
        "dataset": (
            "mdmahamudulhanhv/"
            "bi-ede-cnext-t1-s123-20261130-213847"
        ),
        "version": 4,
        "archive_sha256": (
            "2504c9d055dd6ab7f13c08435dae0229e"
            "21a6fd7b41f3c75c36a4a6757d4f8a3"
        )
    },

    {
        "seed": 2026,
        "epochs": 8,
        "clean_epoch": 1,
        "challenge_epoch": 1,
        "dataset": (
            "mdmahamudulhanhv/"
            "bi-ede-cnext-t1-s2026-20261130-213847"
        ),
        "version": 3,
        "archive_sha256": (
            "cfd0c3dc6d763eb3bc7642a39bb57b531"
            "de8740b5f6f60099fc71704f7de7e42"
        )
    }

]

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret(
        "KAGGLE_API_TOKEN"
    )
)

print("Remote archive recovery configured")

# ------------------------------------------------------------
# 7. Strict model state restoration
# ------------------------------------------------------------

def restore_model123(
    model,
    checkpoint_path,
    expected_hash
):

    assert sha123(
        checkpoint_path
    ) == expected_hash

    # Only load our previously verified own checkpoint.
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    expected_keys = set(
        model.state_dict().keys()
    )

    candidates = []

    if isinstance(payload, Mapping):

        if set(payload.keys()) == expected_keys:

            candidates.append(payload)

        else:

            for value in payload.values():

                if isinstance(value, Mapping):

                    if set(
                        value.keys()
                    ) == expected_keys:

                        candidates.append(value)

    assert len(candidates) == 1, (
        "Unknown or ambiguous model checkpoint format."
    )

    model.load_state_dict(
        candidates[0],
        strict=True
    )

    del payload, candidates

    return model

# ------------------------------------------------------------
# 8. Prediction population validation
# ------------------------------------------------------------

def verify_predictions123(
    pred,
    metadata,
    challenge=False
):

    key = (
        "variant_id"
        if challenge
        else "file_id"
    )

    assert len(pred) == len(metadata)

    assert pred[key].is_unique

    assert set(pred[key]) == set(
        metadata[key]
    )

    meta_index = metadata.set_index(key)

    pred_index = pred.set_index(key)

    ordered = meta_index.loc[
        pred_index.index
    ]

    assert np.array_equal(

        pred_index.label.to_numpy(),

        ordered.label.to_numpy()

    )

    if challenge:

        assert np.array_equal(

            pred_index.file_id.astype(str)
            .to_numpy(),

            ordered.file_id.astype(str)
            .to_numpy()

        )

    probabilities = pred[
        ["p_0", "p_1", "p_2"]
    ].to_numpy(dtype=float)

    assert np.isfinite(probabilities).all()

    assert (
        probabilities >= 0
    ).all()

    assert (
        probabilities <= 1
    ).all()

    assert np.allclose(

        probabilities.sum(axis=1),

        1.0,

        atol=1e-5,
        rtol=0

    )

    assert np.isfinite(
        pred.nll.to_numpy(dtype=float)
    ).all()

# ------------------------------------------------------------
# 9. Automated inference queue
# ------------------------------------------------------------

results123 = []

for run in RUNS123:

    seed = run["seed"]

    run_id = (
        f"T1__convnext_tiny__seed{seed}"
    )

    print("\n" + "=" * 65)
    print("RECOVERING:", run_id)
    print("=" * 65)

    registry_row = registry123.loc[
        registry123.run_id == run_id
    ]

    assert len(registry_row) == 1

    registry_row = registry_row.iloc[0]

    config_path = (
        PROTO123 / registry_row.config_path
    )

    assert sha123(config_path) == (
        registry_row.config_sha256
    )

    config = json.loads(
        config_path.read_text()
    )

    assert config["regime"] == "T1"

    assert config["backbone"] == (
        "convnext_tiny"
    )

    assert config["seed"] == seed
    assert config["resolution"] == 384

    # Download the exact previously verified version.

    remote_handle = (

        f"{run['dataset']}"
        f"/versions/{run['version']}"

    )

    remote_path = Path(

        kagglehub.dataset_download(
            remote_handle
        )

    )

    matches = list(

        remote_path.rglob(
            "checkpoint_bundle.bin"
        )

    )

    assert len(matches) == 1

    archive = matches[0]

    assert sha123(archive) == (
        run["archive_sha256"]
    )

    print("Remote archive: EXACT SHA256 MATCH")

    run_out = OUT123 / run_id

    run_out.mkdir(exist_ok=False)

    with zipfile.ZipFile(archive) as z:

        manifest = json.loads(
            z.read("backup_manifest.json")
        )

        assert manifest["run_id"] == run_id

        assert manifest["completed_epochs"] == (
            run["epochs"]
        )

        assert manifest["training_finished"] is True

        assert manifest["protocol_sha256"] == (
            PROTOCOL_SHA123
        )

        assert manifest["config_sha256"] == (
            registry_row.config_sha256
        )

        assert manifest[
            "test_data_accessed"
        ] is False

        protected = manifest[
            "protected_checkpoints"
        ]

        assert len(protected) == 3

        for policy, epoch in [

            (
                "best_challenge",
                run["challenge_epoch"]
            ),

            (
                "best_clean",
                run["clean_epoch"]
            )

        ]:

            print(
                "\nINFERENCE:",
                run_id,
                "|", policy,
                "| selected epoch:", epoch,
                flush=True
            )

            filename = (
                f"{policy}_epoch_"
                f"{epoch - 1:04d}.pth"
            )

            assert filename in protected

            checkpoint_sha = protected[
                filename
            ]

            assert manifest[
                "artifact_hashes"
            ][filename] == checkpoint_sha

            member = f"run/{filename}"

            assert member in z.namelist()

            temporary_checkpoint = (
                WORK123
                / f"{run_id}_{filename}"
            )

            with z.open(member) as src:

                with open(
                    temporary_checkpoint,
                    "wb"
                ) as dst:

                    shutil.copyfileobj(src, dst)

            assert sha123(
                temporary_checkpoint
            ) == checkpoint_sha

            print("Best checkpoint hash: PASS")

            model = trainer123.make_model(

                "convnext_tiny",

                seed,

                WEIGHT123,

                WEIGHT_SHA123

            )

            model = restore_model123(

                model,

                temporary_checkpoint,

                checkpoint_sha

            )

            model = model.to(DEVICE123)

            model.eval()

            print("Strict model state recovery: PASS")

            policy_out = run_out / policy

            policy_out.mkdir(exist_ok=False)

            # Clean source fusion inference.

            with torch.inference_mode():

                clean_metrics, clean_pred = (
                    trainer123.evaluate(

                        model,

                        clean_loader123,

                        DEVICE123,

                        challenge=False

                    )
                )

            verify_predictions123(

                clean_pred,

                clean_meta123,

                challenge=False

            )

            clean_csv = (
                policy_out
                / "fusion_clean_predictions.csv"
            )

            clean_pred.to_csv(
                clean_csv,
                index=False
            )

            print(
                "Clean fusion predictions:",
                len(clean_pred),
                "| PASS"
            )

            # Challenge source fusion inference.

            with torch.inference_mode():

                challenge_metrics, challenge_pred = (
                    trainer123.evaluate(

                        model,

                        challenge_loader123,

                        DEVICE123,

                        challenge=True

                    )
                )

            verify_predictions123(

                challenge_pred,

                challenge_meta123,

                challenge=True

            )

            challenge_csv = (
                policy_out
                / "fusion_challenge_predictions.csv"
            )

            challenge_pred.to_csv(
                challenge_csv,
                index=False
            )

            print(
                "Challenge fusion predictions:",
                len(challenge_pred),
                "| PASS"
            )

            # Recheck saved prediction files.

            verify_predictions123(

                pd.read_csv(clean_csv),

                clean_meta123,

                challenge=False

            )

            verify_predictions123(

                pd.read_csv(challenge_csv),

                challenge_meta123,

                challenge=True

            )

            result = {

                "run_id": run_id,

                "regime": "T1",

                "backbone": "convnext_tiny",

                "seed": seed,

                "checkpoint_policy": policy,

                "selected_epoch": epoch,

                "checkpoint_filename": filename,

                "checkpoint_sha256": checkpoint_sha,

                "remote_archive_sha256": (
                    run["archive_sha256"]
                ),

                "protocol_sha256": (
                    PROTOCOL_SHA123
                ),

                "config_sha256": str(
                    registry_row.config_sha256
                ),

                "clean_rows": len(clean_pred),

                "challenge_rows": len(challenge_pred),

                "challenge_original_images": 212,

                "clean_prediction_sha256": (
                    sha123(clean_csv)
                ),

                "challenge_prediction_sha256": (
                    sha123(challenge_csv)
                ),

                "platform": "Kaggle",

                "gpu": torch.cuda.get_device_name(0),

                "torch": torch.__version__,

                "torchvision": torchvision.__version__,

                "source_fusion_only": True,

                "training_performed": False,

                "fusion_weights_fitted": False,

                "test_data_accessed": False

            }

            json123(

                policy_out / "prediction_receipt.json",

                result

            )

            results123.append(result)

            print("CHECKPOINT INFERENCE: PASS")

            del model
            del clean_pred, challenge_pred
            del clean_metrics, challenge_metrics

            # Remove only the temporary extracted copy.
            # Original remote and Drive backups remain intact.

            temporary_checkpoint.unlink()

            gc.collect()

            torch.cuda.empty_cache()

# ------------------------------------------------------------
# 10. Consolidated inference evidence
# ------------------------------------------------------------

summary123 = pd.DataFrame(
    results123
)

assert len(summary123) == 6

assert (
    summary123.groupby(
        "seed"
    ).size() == 2
).all()

assert (
    summary123.groupby(
        "checkpoint_policy"
    ).size() == 3
).all()

assert summary123.clean_rows.sum() == 1416

assert summary123.challenge_rows.sum() == 3816

assert (

    summary123.clean_rows.sum()

    + summary123.challenge_rows.sum()

) == 5232

summary_path123 = (
    OUT123 / "convnext_t1_fusion_summary.csv"
)

summary123.to_csv(
    summary_path123,
    index=False
)

report123 = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_sha256": PROTOCOL_SHA123,

    "verified_remote_runs": 3,

    "checkpoint_evaluations": 6,

    "clean_prediction_rows": 1416,

    "challenge_prediction_rows": 3816,

    "total_prediction_rows": 5232,

    "common_cache_import_verified": True,

    "all_prediction_files_verified": True,

    "source_fusion_only": True,

    "training_performed": False,

    "fusion_weights_fitted": False,

    "fresh_kaggle_gpu_resume_test_passed": False,

    "stage03_full_gate_passed": False,

    "test_data_accessed": False

}

json123(

    OUT123 / "fusion_inference_report.json",

    report123

)

# ------------------------------------------------------------
# 11. Integrity manifest and transferable archive
# ------------------------------------------------------------

artifact_hashes123 = {

    str(path.relative_to(OUT123)): sha123(path)

    for path in sorted(OUT123.rglob("*"))

    if path.is_file()

}

json123(

    OUT123 / "integrity.json",

    artifact_hashes123

)

archive123 = Path(
    "/kaggle/working"
) / (

    f"BI-EDE_ConvNeXt_T1_Fusion_"
    f"{STAMP123}.zip"

)

with zipfile.ZipFile(

    archive123,

    "x",

    zipfile.ZIP_DEFLATED

) as z:

    for path in sorted(OUT123.rglob("*")):

        if path.is_file():

            z.write(

                path,

                str(path.relative_to(OUT123))

            )

with zipfile.ZipFile(archive123) as z:

    assert z.testzip() is None

    for name, expected in artifact_hashes123.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    assert json.loads(
        z.read("integrity.json")
    ) == artifact_hashes123

# ------------------------------------------------------------
# 12. Final status
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CONVNEXT T1 FUSION INFERENCE SUMMARY")
print("=" * 65)

print(

    summary123[[
        "seed",
        "checkpoint_policy",
        "selected_epoch",
        "clean_rows",
        "challenge_rows"
    ]].to_string(index=False)

)

print("\nOutput directory:", OUT123)

print("Transfer archive:", archive123)

print("Archive SHA256:", sha123(archive123))

print(

    "Archive size MiB:",

    round(
        archive123.stat().st_size / 1024**2,
        3
    )

)

print("\nSTATUS: CELL 123K COMPLETE")
print("COMMON FUSION CACHE: 2/2 PASS")
print("REMOTE FINAL ARCHIVES: 3/3 VERIFIED")
print("CHECKPOINT INFERENCE: 6/6 PASS")
print("CLEAN PREDICTION ROWS: 1416")
print("CHALLENGE PREDICTION ROWS: 3816")
print("TOTAL FUSION PREDICTION ROWS: 5232")
print("PREDICTION INTEGRITY: PASS")
print("TRANSFER ARCHIVE: VERIFIED")
print("PERMANENT REMOTE FUSION BACKUP: PENDING")
print("FUSION WEIGHTS: NOT FITTED")
print("FRESH GPU RESUME TEST: PENDING")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
