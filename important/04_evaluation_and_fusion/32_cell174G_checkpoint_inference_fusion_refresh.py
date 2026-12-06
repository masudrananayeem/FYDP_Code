# ============================================================
# BI-EDE | Cell 174G
# Fresh checkpoint inference audit + full fusion refresh
# 60 checkpoint policies | Resumable Drive backups
# No retraining | No final test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone
from torch.utils.data import Dataset, DataLoader

import os
import sys
import gc
import io
import json
import shutil
import hashlib
import zipfile
import tempfile
import subprocess
import importlib.util

import numpy as np
import pandas as pd
import torch
import torchvision

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
OUT = ROOT / "stage04_fresh_inference_v1"
LOCAL = Path("/content/BI-EDE_174G")

OUT.mkdir(parents=True, exist_ok=True)
LOCAL.mkdir(parents=True, exist_ok=True)

PREP = (
    ROOT / "ensemble_inference_preparation_v1"
    / "20261202T035906_046695Z"
    / "ensemble_inference_preparation.json"
)

AUDIT = (
    ROOT / "formal_training_audit_v1"
    / "20261202T035450_693753Z"
    / "scientific_audit_report.json"
)

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

PREP_SHA = "99e100483aff50a69b8722369a4b64811147d5345bf7248365dbe7e72b0c03f7"

AUDIT_SHA = "620fcba5690ee8414ad5dfdabc6df59bfadbe00c3cfadc8d09aef394036cf1f3"

PSHA = "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"

FUSION_ARCHIVE_SHA = "6ab5b446f9971e3d1860e044368283fad5c78a4b0d189355852e7f4c928c804d"

# ------------------------------------------------------------
# 1. Utilities and frozen evidence verification
# ------------------------------------------------------------

def stream_sha(stream):
    h = hashlib.sha256()

    for chunk in iter(
        lambda: stream.read(1024 * 1024), b""
    ):
        h.update(chunk)

    return h.hexdigest()

def sha(path):
    with open(path, "rb") as f:
        return stream_sha(f)

def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".partial")

    tmp.write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        )
    )

    os.replace(tmp, path)

    assert json.loads(path.read_text()) == obj

def freeze_json(path, obj):
    if path.exists():
        assert json.loads(path.read_text()) == obj
    else:
        save_json(path, obj)

def stamp():
    return datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

assert sha(PREP) == PREP_SHA
assert sha(AUDIT) == AUDIT_SHA
assert sha(PROTO) == PSHA

prep = json.loads(PREP.read_text())
audit = json.loads(AUDIT.read_text())
protocol = json.loads(PROTO.read_text())

assert prep["checkpoint_selection_frozen"]
assert prep["scientific_audit_sha256"] == AUDIT_SHA
assert audit["cpu_scientific_audit_passed"]

assert prep["test_data_accessed"] is False
assert audit["test_data_accessed"] is False

tasks = prep["selected_checkpoint_tasks"]

assert len(tasks) == 60

assert len({
    (t["run_id"], t["policy"])
    for t in tasks
}) == 60

assert len({
    t["run_id"] for t in tasks
}) == 30

assert torch.cuda.is_available(), (
    "GPU runtime required. Select T4 GPU."
)

device = torch.device("cuda:0")

runtime = {
    "gpu": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),
    "torchvision": str(torchvision.__version__),
    "numpy": str(np.__version__),
    "cuda": str(torch.version.cuda)
}

print("Frozen scientific evidence: PASS")
print("Selected checkpoint policies: 60/60")
print("GPU:", runtime["gpu"])
print("Runtime:", runtime)

# ------------------------------------------------------------
# 2. Freeze comparison criteria before inference
# ------------------------------------------------------------

P_TOL = 1e-4
NLL_TOL = 1e-3

settings = {
    "protocol_sha256": PSHA,
    "preparation_sha256": PREP_SHA,
    "scientific_audit_sha256": AUDIT_SHA,
    "probability_max_absolute_error": P_TOL,
    "nll_max_absolute_error": NLL_TOL,
    "image_level_argmax_exact_match_required": True,
    "batch_size": 16,
    "precision": "float32",
    "autocast": False,
    "fresh_selection_inference": True,
    "refresh_all_fusion_predictions": True,
    "additional_training": False,
    "test_data_accessed": False
}

SETTINGS = OUT / "frozen_inference_audit_settings.json"

freeze_json(SETTINGS, settings)

SETTINGS_SHA = sha(SETTINGS)

print("Inference comparison criteria: FROZEN")
print("Settings SHA256:", SETTINGS_SHA)

# ------------------------------------------------------------
# 3. Load original verified trainer
# ------------------------------------------------------------

TRAINER = (
    ROOT / "trainer_preparation"
    / "20261130T123617_356696Z"
    / "trainer_core.py"
)

assert sha(TRAINER) == (
    protocol["input_artifacts"]["trainer"]["sha256"]
)

spec = importlib.util.spec_from_file_location(
    "verified_trainer174", TRAINER
)

trainer = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = trainer
spec.loader.exec_module(trainer)

WEIGHT_MANIFEST = (
    TRAINER.parent / "pretrained_model_manifest.csv"
)

assert sha(WEIGHT_MANIFEST) == (
    protocol["input_artifacts"]
    ["pretrained_model_manifest"]["sha256"]
)

weight_frame = pd.read_csv(WEIGHT_MANIFEST)

weights = {}

for backbone in sorted({
    t["backbone"] for t in tasks
}):

    rows = weight_frame.loc[
        weight_frame.backbone == backbone
    ]

    assert len(rows) == 1

    row = rows.iloc[0]

    weight_path = (
        ROOT / "pretrained_weights/checkpoints"
        / Path(row["weight_path"]).name
    )

    assert sha(weight_path) == row["weight_sha256"]

    weights[backbone] = (
        weight_path,
        row["weight_sha256"]
    )

    print("Pretrained weight:", backbone, "| PASS")

print("Original trainer: VERIFIED")

# ------------------------------------------------------------
# 4. Recover exact selection caches
# ------------------------------------------------------------

cache_specs = {
    item["name"]: item
    for item in prep["cache_manifest"]["datasets"]
}

assert set(cache_specs) == {
    "selection_clean",
    "selection_challenge"
}

OLD_CACHE_ROOT = Path(
    prep["cache_manifest"]["cache_root"]
)

SELECTION_DOWNLOAD = LOCAL / "selection_download"

def selection_cache_valid(folder, name):

    images = folder / "images.npy"
    metadata = folder / "metadata.json"

    if not images.is_file() or not metadata.is_file():
        return False

    expected = cache_specs[name]

    return (
        sha(metadata) == expected["metadata_sha256"]
        and sha(images) == expected["images_sha256"]
    )

def locate_selection_cache(name):

    candidates = [
        OLD_CACHE_ROOT / name,
        LOCAL / name
    ]

    if SELECTION_DOWNLOAD.exists():

        candidates.extend(
            p.parent
            for p in SELECTION_DOWNLOAD.rglob(
                "metadata.json"
            )
            if p.parent.name == name
        )

    for folder in candidates:

        if selection_cache_valid(folder, name):
            return folder

    return None

selection_paths = {
    name: locate_selection_cache(name)
    for name in cache_specs
}

if not all(selection_paths.values()):

    if shutil.which("kaggle") is None:

        subprocess.run(
            [
                sys.executable, "-m", "pip",
                "install", "-q", "kaggle"
            ],
            check=True
        )

    env = os.environ.copy()

    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_KEY", None)

    env["KAGGLE_API_TOKEN"] = userdata.get(
        "KAGGLE_API_TOKEN"
    )

    assert env["KAGGLE_API_TOKEN"]

    SELECTION_DOWNLOAD.mkdir(exist_ok=True)

    response = subprocess.run(
        [
            "kaggle", "datasets", "download",
            "mdmahamudulhanhv/bi-ede-exact-validation-cache",
            "-p", str(SELECTION_DOWNLOAD),
            "--unzip", "-o", "-q"
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800
    )

    env.pop("KAGGLE_API_TOKEN", None)

    assert response.returncode == 0, (
        response.stderr[-1500:]
    )

    print("Exact selection cache download: SUCCESS")

    # Support either direct cache folders or ZIP/BIN archives.

    for name in cache_specs:

        selection_paths[name] = (
            locate_selection_cache(name)
        )

        if selection_paths[name] is not None:
            continue

        candidates = [
            p for p in SELECTION_DOWNLOAD.rglob("*")
            if p.is_file()
            and p.suffix in {".zip", ".bin"}
        ]

        for archive in candidates:

            if not zipfile.is_zipfile(archive):
                continue

            with zipfile.ZipFile(archive) as z:

                members = {}

                for filename in [
                    "images.npy", "metadata.json"
                ]:

                    matches = [
                        x for x in z.namelist()
                        if x.endswith(
                            f"{name}/{filename}"
                        )
                    ]

                    if len(matches) == 1:
                        members[filename] = matches[0]

                if len(members) != 2:
                    continue

                folder = LOCAL / name
                folder.mkdir(exist_ok=True)

                for filename, member in members.items():

                    destination = folder / filename
                    partial = destination.with_suffix(
                        ".partial"
                    )

                    with z.open(member) as src:

                        with open(partial, "wb") as dst:

                            shutil.copyfileobj(src, dst)

                    os.replace(partial, destination)

                assert selection_cache_valid(folder, name)

                selection_paths[name] = folder
                break

assert all(selection_paths.values())

for name, folder in selection_paths.items():

    assert selection_cache_valid(folder, name)

    print(name, "| EXACT CACHE PASS")

# ------------------------------------------------------------
# 5. Recover original verified fusion cache
# ------------------------------------------------------------

FUSION_ARCHIVE = (
    ROOT
    / "BI-EDE_Common_Fusion_Cache_20261201T001909_402242Z.zip"
)

assert sha(FUSION_ARCHIVE) == FUSION_ARCHIVE_SHA

fusion_paths = {}
fusion_cache_hashes = {}

with zipfile.ZipFile(FUSION_ARCHIVE) as z:

    assert len(z.namelist()) == len(
        set(z.namelist())
    )

    for name in [
        "fusion_clean",
        "fusion_challenge"
    ]:

        folder = LOCAL / name
        folder.mkdir(exist_ok=True)

        fusion_cache_hashes[name] = {}

        for filename in [
            "images.npy", "metadata.json"
        ]:

            member = f"{name}/{filename}"

            with z.open(member) as f:
                expected = stream_sha(f)

            destination = folder / filename

            if not destination.exists():

                partial = destination.with_suffix(
                    ".partial"
                )

                with z.open(member) as src:

                    with open(partial, "wb") as dst:

                        shutil.copyfileobj(src, dst)

                assert sha(partial) == expected

                os.replace(partial, destination)

            assert sha(destination) == expected

            fusion_cache_hashes[name][filename] = expected

        fusion_paths[name] = folder

        print(name, "| EXACT CACHE PASS")

cache_paths = {
    **selection_paths,
    **fusion_paths
}

cache_hashes = {}

for name, folder in cache_paths.items():

    cache_hashes[name] = {

        "images_sha256":
            sha(folder / "images.npy"),

        "metadata_sha256":
            sha(folder / "metadata.json")
    }

CACHE_RECEIPT = OUT / "verified_cache_receipt.json"

freeze_json(
    CACHE_RECEIPT,
    {
        "cache_hashes": cache_hashes,
        "fusion_archive_sha256": FUSION_ARCHIVE_SHA,
        "test_data_accessed": False
    }
)

CACHE_SHA = sha(CACHE_RECEIPT)

print("Selection and fusion caches: 4/4 VERIFIED")

# ------------------------------------------------------------
# 6. Verify source-only cohort identities
# ------------------------------------------------------------

MASK = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_mask_manifest.csv"
)

SCHEDULE = (
    ROOT / "revised_mask_policy"
    / "20261130T125129_459589Z"
    / "revised_challenge_schedule.csv"
)

assert sha(MASK) == (
    protocol["input_artifacts"]
    ["revised_mask_manifest"]["sha256"]
)

assert sha(SCHEDULE) == (
    protocol["input_artifacts"]
    ["revised_challenge_schedule"]["sha256"]
)

manifest = pd.read_csv(MASK)
schedule = pd.read_csv(SCHEDULE)

cohorts = {}

for partition in ["selection", "fusion"]:

    clean = manifest.loc[
        manifest.proposed_split == partition
    ].copy()

    challenge = schedule.loc[
        schedule.file_id.isin(clean.file_id)
    ].copy()

    assert clean.file_id.is_unique
    assert challenge.variant_id.is_unique

    labels = dict(zip(
        clean.file_id.astype(str),
        clean.class_id.astype(int)
    ))

    cohorts[f"{partition}_clean"] = {

        "labels": labels,
        "variants": None,
        "rows": len(clean)
    }

    cohorts[f"{partition}_challenge"] = {

        "labels": labels,

        "variants": set(zip(
            challenge.file_id.astype(str),
            challenge.variant_id.astype(str)
        )),

        "rows": len(challenge)
    }

assert set(
    cohorts["selection_clean"]["labels"]
).isdisjoint(
    cohorts["fusion_clean"]["labels"]
)

expected_rows = {

    "selection_clean": 445,

    "selection_challenge": 1179,

    "fusion_clean": 236,

    "fusion_challenge": 636
}

assert {
    key: value["rows"]
    for key, value in cohorts.items()
} == expected_rows

class VerifiedCache(Dataset):

    def __init__(self, folder, name):

        self.folder = Path(folder)
        self.name = name

        meta = json.loads(
            (self.folder / "metadata.json").read_text()
        )

        # Existing selection metadata uses a dictionary.
        # Fusion metadata may use a list directly.

        self.rows = (
            meta["rows"]
            if isinstance(meta, dict)
            else meta
        )

        self.array = np.load(
            self.folder / "images.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        assert len(self.rows) == expected_rows[name]

        assert self.array.shape == (
            len(self.rows), 3, 384, 384
        )

        assert self.array.dtype == np.float32

        cohort = cohorts[name]

        for row in self.rows:

            fid = str(row["file_id"])

            assert int(row["label"]) == (
                cohort["labels"][fid]
            )

        if name.endswith("_challenge"):

            actual = set(
                (
                    str(row["file_id"]),
                    str(row["variant_id"])
                )
                for row in self.rows
            )

            assert len(actual) == len(self.rows)

            assert actual == cohort["variants"]

        else:

            actual = {
                str(row["file_id"])
                for row in self.rows
            }

            assert actual == set(cohort["labels"])
            assert len(actual) == len(self.rows)

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        source = self.rows[index]

        row = {

            "image": torch.from_numpy(
                self.array[index].copy()
            ),

            "label": int(source["label"]),

            "file_id": str(source["file_id"])
        }

        if self.name.endswith("_challenge"):

            row["variant_id"] = str(
                source["variant_id"]
            )

        return row

datasets = {
    name: VerifiedCache(folder, name)
    for name, folder in cache_paths.items()
}

loaders = {
    name: DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    for name, dataset in datasets.items()
}

print("Development cohort identities: PASS")

# ------------------------------------------------------------
# 7. Prediction validation and comparison
# ------------------------------------------------------------

PCOLS = ["p_0", "p_1", "p_2"]

def validate_predictions(frame, name):

    cohort = cohorts[name]

    assert len(frame) == cohort["rows"]

    labels = frame.file_id.astype(str).map(
        cohort["labels"]
    )

    assert labels.notna().all()

    assert np.array_equal(
        labels.to_numpy(dtype=int),
        frame.label.to_numpy(dtype=int)
    )

    if name.endswith("_challenge"):

        assert frame.variant_id.is_unique

        actual = set(zip(
            frame.file_id.astype(str),
            frame.variant_id.astype(str)
        ))

        assert actual == cohort["variants"]

        assert frame.groupby(
            "file_id"
        ).size().eq(3).all()

    else:

        assert frame.file_id.is_unique

        assert set(frame.file_id.astype(str)) == (
            set(cohort["labels"])
        )

    p = frame[PCOLS].to_numpy(dtype=float)
    nll = frame.nll.to_numpy(dtype=float)

    assert np.isfinite(p).all()
    assert np.isfinite(nll).all()

    assert (p >= 0).all()
    assert (p <= 1).all()

    assert (nll >= -1e-7).all()

    assert np.max(
        np.abs(p.sum(axis=1) - 1)
    ) < 1e-5

def grouped_classes(frame):

    grouped = frame.groupby(
        "file_id"
    )[PCOLS].mean()

    return grouped.index.tolist(), (
        grouped.to_numpy().argmax(axis=1)
    )

def compare_predictions(original, fresh, name):

    validate_predictions(original, name)
    validate_predictions(fresh, name)

    keys = ["file_id"]

    if name.endswith("_challenge"):
        keys.append("variant_id")

    a = original.sort_values(
        keys
    ).reset_index(drop=True)

    b = fresh.sort_values(
        keys
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        a[keys + ["label"]],
        b[keys + ["label"]],
        check_dtype=False
    )

    p_error = np.abs(
        a[PCOLS].to_numpy(dtype=float)
        - b[PCOLS].to_numpy(dtype=float)
    )

    nll_error = np.abs(
        a.nll.to_numpy(dtype=float)
        - b.nll.to_numpy(dtype=float)
    )

    a_ids, a_classes = grouped_classes(a)
    b_ids, b_classes = grouped_classes(b)

    assert a_ids == b_ids

    changed = int(
        (a_classes != b_classes).sum()
    )

    result = {

        "rows": len(a),

        "original_images": len(a_ids),

        "max_probability_absolute_error":
            float(p_error.max()),

        "mean_probability_absolute_error":
            float(p_error.mean()),

        "max_nll_absolute_error":
            float(nll_error.max()),

        "changed_image_level_predictions":
            changed
    }

    result["passed"] = bool(

        result[
            "max_probability_absolute_error"
        ] <= P_TOL

        and result[
            "max_nll_absolute_error"
        ] <= NLL_TOL

        and changed == 0
    )

    return result

# ------------------------------------------------------------
# 8. Recover selected checkpoint and original predictions
# ------------------------------------------------------------

verified_archives = {}

def read_task_inputs(task, temp):

    filename = task["checkpoint_filename"]

    epoch = task["selected_epoch"] - 1

    prediction_names = {

        "selection_clean":
            f"selection_predictions/epoch_{epoch:04d}_clean.csv",

        "selection_challenge":
            f"selection_predictions/epoch_{epoch:04d}_challenge.csv"
    }

    originals = {}
    reference_hashes = {}

    if task["archive"]:

        archive = Path(task["archive"])

        if str(archive) not in verified_archives:

            assert sha(archive) == (
                task["archive_sha256"]
            )

            verified_archives[str(archive)] = (
                task["archive_sha256"]
            )

        with zipfile.ZipFile(archive) as z:

            assert len(z.namelist()) == len(
                set(z.namelist())
            )

            configs = [
                name for name in z.namelist()
                if Path(name).name == "run_config.json"
            ]

            assert len(configs) == 1

            prefix = configs[0][:-len(
                "run_config.json"
            )]

            archived_config = json.loads(
                z.read(configs[0])
            )

            assert archived_config == json.loads(
                Path(task["config_path"]).read_text()
            )

            checkpoint_path = temp / filename

            with z.open(prefix + filename) as src:

                with open(checkpoint_path, "wb") as dst:

                    shutil.copyfileobj(src, dst)

            for name, relative in prediction_names.items():

                raw = z.read(prefix + relative)

                originals[name] = pd.read_csv(
                    io.BytesIO(raw)
                )

                reference_hashes[name] = (
                    hashlib.sha256(raw).hexdigest()
                )

    else:

        run_dir = Path(task["run_directory"])

        checkpoint_path = run_dir / filename

        for name, relative in prediction_names.items():

            path = run_dir / relative

            originals[name] = pd.read_csv(path)

            reference_hashes[name] = sha(path)

    assert sha(checkpoint_path) == (
        task["checkpoint_sha256"]
    )

    return (
        checkpoint_path,
        originals,
        reference_hashes
    )

# ------------------------------------------------------------
# 9. Verify and reuse completed inference receipts
# ------------------------------------------------------------

def validate_receipt(receipt_path, task):

    folder = receipt_path.parent

    receipt = json.loads(
        receipt_path.read_text()
    )

    assert receipt["run_id"] == task["run_id"]
    assert receipt["policy"] == task["policy"]

    assert receipt["checkpoint_sha256"] == (
        task["checkpoint_sha256"]
    )

    assert receipt["selected_epoch"] == (
        task["selected_epoch"]
    )

    assert receipt["settings_sha256"] == SETTINGS_SHA

    assert receipt["cache_receipt_sha256"] == CACHE_SHA

    assert receipt["test_data_accessed"] is False

    assert set(receipt["artifact_hashes"]) == {

        name + "_predictions.csv"
        for name in expected_rows
    }

    for filename, expected in (
        receipt["artifact_hashes"].items()
    ):

        assert sha(folder / filename) == expected

    for name in expected_rows:

        frame = pd.read_csv(
            folder / (name + "_predictions.csv")
        )

        validate_predictions(frame, name)

    assert receipt["fresh_inference_audit_passed"]

    assert receipt["fusion_prediction_rows"] == 872

    return receipt

results = []
failures = []

# ------------------------------------------------------------
# 10. Fresh inference over all 60 checkpoint policies
# ------------------------------------------------------------

for number, task in enumerate(tasks, 1):

    run_id = task["run_id"]
    policy = task["policy"]

    task_dir = OUT / "runs" / run_id / policy
    task_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"POLICY {number}/60:", run_id, "|", policy)

    model = None
    payload = None

    try:

        previous_receipts = sorted(

            task_dir.glob(
                "attempt_*/prediction_receipt.json"
            ),

            reverse=True
        )

        recovered = False

        for previous in previous_receipts:

            candidate = json.loads(
                previous.read_text()
            )

            if not candidate.get(
                "fresh_inference_audit_passed"
            ):
                continue

            receipt = validate_receipt(
                previous, task
            )

            results.append({

                **receipt,

                "receipt_path": str(previous),

                "receipt_sha256": sha(previous)
            })

            print("Previously verified inference: REUSED")

            recovered = True
            break

        if recovered:
            continue

        folder = task_dir / (
            "attempt_" + stamp()
        )

        folder.mkdir(exist_ok=False)

        cfg_path = Path(task["config_path"])

        assert sha(cfg_path) == task["config_sha256"]

        cfg = json.loads(cfg_path.read_text())

        assert cfg["run_id"] == run_id

        with tempfile.TemporaryDirectory(
            dir="/content"
        ) as tmp:

            checkpoint, originals, ref_hashes = (
                read_task_inputs(
                    task, Path(tmp)
                )
            )

            payload = torch.load(

                checkpoint,

                map_location="cpu",

                weights_only=True
            )

            assert payload["epoch"] == (
                task["selected_epoch"] - 1
            )

            assert payload["config_sha256"] == (
                trainer.config_sha(cfg)
            )

            weight_path, weight_sha = weights[
                task["backbone"]
            ]

            model = trainer.make_model(

                task["backbone"],

                int(task["seed"]),

                weight_path,

                weight_sha
            )

            model.load_state_dict(

                payload["model_state"],

                strict=True
            )

            # Explicitly prohibit optimization.

            model.requires_grad_(False)

            model = model.to(device)
            model.eval()

            del payload
            payload = None

            print("Checkpoint SHA256: PASS")
            print("Strict model-state loading: PASS")

            comparisons = {}
            metrics = {}
            artifacts = {}

            for name in [

                "selection_clean",
                "selection_challenge",
                "fusion_clean",
                "fusion_challenge"
            ]:

                with torch.inference_mode():

                    with torch.autocast(
                        device_type="cuda",
                        enabled=False
                    ):

                        current_metrics, pred = (
                            trainer.evaluate(

                                model,

                                loaders[name],

                                device,

                                challenge=name.endswith(
                                    "_challenge"
                                )
                            )
                        )

                validate_predictions(pred, name)

                destination = folder / (
                    name + "_predictions.csv"
                )

                partial = destination.with_suffix(
                    ".partial"
                )

                pred.to_csv(partial, index=False)

                os.replace(partial, destination)

                saved_pred = pd.read_csv(
                    destination
                )

                validate_predictions(
                    saved_pred, name
                )

                artifacts[destination.name] = (
                    sha(destination)
                )

                metrics[name] = current_metrics

                if name.startswith("selection"):

                    comparison = compare_predictions(

                        originals[name],

                        saved_pred,

                        name
                    )

                    comparisons[name] = comparison

                    print(

                        name,

                        "| Probability delta:",

                        comparison[
                            "max_probability_absolute_error"
                        ],

                        "| Changed images:",

                        comparison[
                            "changed_image_level_predictions"
                        ],

                        "|",

                        "PASS" if comparison["passed"]
                        else "REVIEW REQUIRED"
                    )

                else:

                    print(
                        name,
                        "|", len(saved_pred),
                        "predictions SAVED"
                    )

            passed = bool(

                len(comparisons) == 2

                and all(
                    x["passed"]
                    for x in comparisons.values()
                )
            )

            assert sha(checkpoint) == (
                task["checkpoint_sha256"]
            )

            receipt = {

                "run_id": run_id,

                "regime": task["regime"],

                "backbone": task["backbone"],

                "seed": int(task["seed"]),

                "policy": policy,

                "selected_epoch":
                    task["selected_epoch"],

                "checkpoint_sha256":
                    task["checkpoint_sha256"],

                "config_sha256":
                    task["config_sha256"],

                "protocol_sha256": PSHA,

                "settings_sha256": SETTINGS_SHA,

                "cache_receipt_sha256": CACHE_SHA,

                "original_prediction_hashes":
                    ref_hashes,

                "selection_comparisons":
                    comparisons,

                "metrics": metrics,

                "runtime": runtime,

                "artifact_hashes": artifacts,

                "fresh_selection_rows": 1624,

                "fusion_prediction_rows": 872,

                "strict_model_load_passed": True,

                "fresh_inference_audit_passed":
                    passed,

                "optimizer_updates": 0,

                "original_checkpoint_modified":
                    False,

                "test_data_accessed": False
            }

            # Normalize numeric values for JSON.

            receipt = json.loads(
                json.dumps(
                    receipt,
                    default=lambda x: x.item(),
                    allow_nan=False
                )
            )

            receipt_path = (
                folder / "prediction_receipt.json"
            )

            save_json(receipt_path, receipt)

            if passed:

                validate_receipt(
                    receipt_path, task
                )

                results.append({

                    **receipt,

                    "receipt_path":
                        str(receipt_path),

                    "receipt_sha256":
                        sha(receipt_path)
                })

                print("FRESH INFERENCE AUDIT: PASS")

                print("FUSION RECEIPT: VERIFIED")

            else:

                failures.append({

                    "run_id": run_id,

                    "policy": policy,

                    "reason":
                        "Numerical comparison mismatch",

                    "receipt_path":
                        str(receipt_path)
                })

                print(
                    "FRESH INFERENCE AUDIT: REVIEW REQUIRED"
                )

    except Exception as exc:

        failures.append({

            "run_id": run_id,

            "policy": policy,

            "error": repr(exc)
        })

        print("POLICY FAILED:", repr(exc))

    finally:

        if model is not None:
            del model

        if payload is not None:
            del payload

        gc.collect()
        torch.cuda.empty_cache()

    print(
        "VERIFIED POLICIES:",
        len(results),
        "/ 60"
    )

# ------------------------------------------------------------
# 11. Consolidate permanent inference evidence
# ------------------------------------------------------------

assert len({
    (r["run_id"], r["policy"])
    for r in results
}) == len(results)

completed_runs = []

for run_id in sorted({
    t["run_id"] for t in tasks
}):

    policies = {
        r["policy"] for r in results
        if r["run_id"] == run_id
    }

    if policies == {"clean", "challenge"}:
        completed_runs.append(run_id)

selection_rows = sum(
    r["fresh_selection_rows"]
    for r in results
)

fusion_rows = sum(
    r["fusion_prediction_rows"]
    for r in results
)

complete = bool(

    len(results) == 60

    and len(completed_runs) == 30

    and selection_rows == 97440

    and fusion_rows == 52320

    and not failures
)

RELEASE = OUT / ("release_" + stamp())
RELEASE.mkdir(exist_ok=False)

ledger = pd.DataFrame([

    {

        "run_id": r["run_id"],

        "policy": r["policy"],

        "selected_epoch": r["selected_epoch"],

        "checkpoint_sha256": r["checkpoint_sha256"],

        "receipt_path": r["receipt_path"],

        "receipt_sha256": r["receipt_sha256"],

        "fresh_selection_rows":
            r["fresh_selection_rows"],

        "fusion_prediction_rows":
            r["fusion_prediction_rows"],

        "fresh_inference_audit_passed":
            r["fresh_inference_audit_passed"]
    }

    for r in results
])

LEDGER = RELEASE / "fusion_prediction_ledger.csv"

ledger.to_csv(LEDGER, index=False)

report = {

    "protocol_sha256": PSHA,

    "preparation_sha256": PREP_SHA,

    "scientific_audit_sha256": AUDIT_SHA,

    "settings_sha256": SETTINGS_SHA,

    "cache_receipt_sha256": CACHE_SHA,

    "verified_checkpoint_policies":
        len(results),

    "verified_complete_runs":
        len(completed_runs),

    "fresh_selection_prediction_rows":
        selection_rows,

    "fusion_prediction_rows":
        fusion_rows,

    "completed_run_ids":
        completed_runs,

    "results": results,

    "failures": failures,

    "fresh_inference_audit_complete":
        complete,

    "fusion_refresh_complete":
        complete,

    "optimized_ensemble_weights_frozen":
        False,

    "formal_stage04_gate_passed":
        False,

    "additional_training":
        False,

    "test_data_accessed":
        False,

    "ledger_sha256": sha(LEDGER)
}

REPORT = RELEASE / "fresh_inference_report.json"

save_json(REPORT, report)

assert sha(PREP) == PREP_SHA
assert sha(AUDIT) == AUDIT_SHA
assert sha(PROTO) == PSHA

print("\n" + "=" * 70)

print(
    "STATUS:",
    "CELL 174G COMPLETE"
    if complete else
    "CELL 174G REVIEW REQUIRED"
)

print("FRESH INFERENCE RUNS:",
      len(completed_runs), "/ 30")

print("VERIFIED POLICIES:",
      len(results), "/ 60")

print("SELECTION PREDICTION ROWS:",
      selection_rows)

print("FUSION PREDICTION ROWS:",
      fusion_rows)

print("FAILURES:", len(failures))

for failure in failures:
    print(failure)

print("OPTIMIZED WEIGHTS: PENDING")
print("STAGE 04 FULL GATE: PENDING")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("REPORT:", REPORT)
print("REPORT SHA256:", sha(REPORT))
print("LEDGER:", LEDGER)
print("LEDGER SHA256:", sha(LEDGER))
print("=" * 70)
