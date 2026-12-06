# ============================================================
# BI-EDE | Cell 110C-R
# Exact Validation Cache Recovery for Kaggle
# CPU only | No training | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import importlib.util
import zipfile
import shutil
import kagglehub
import numpy as np
import pandas as pd
import torch
import PIL

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

assert ROOT.is_dir()
assert not torch.cuda.is_available(), "Use CPU notebook."

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)

    sys.modules[name] = mod

    spec.loader.exec_module(mod)

    return mod

# 1. Verify frozen protocol

PROTO = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

assert sha(PROTO) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol = json.loads(PROTO.read_text())

print("Frozen protocol: PASS")

print("NumPy:", np.__version__)
print("Pillow:", PIL.__version__)
print("PyTorch:", torch.__version__)

# 2. Restore development datasets

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

owner = "mdmahamudulhanhv"

DATA = Path(kagglehub.dataset_download(
    f"{owner}/bi-ede-source-development"
))

MASK_RUN = Path(kagglehub.dataset_download(
    f"{owner}/bi-ede-stage02-mask-recovery"
)) / "development_masks/20261130T044749_526056Z"

BUNDLE = Path(kagglehub.dataset_download(
    f"{owner}/bi-ede-stage02-development-release"
))

assert DATA.name == "1"
assert BUNDLE.name == "1"
assert MASK_RUN.parents[1].name == "1"

BG = BUNDLE / "backgrounds"
POLICY = BUNDLE / "policy"

print("Development datasets: RECOVERED")

# 3. Verify executable inputs

inputs = {}

for name, item in protocol["input_artifacts"].items():

    path = Path(item["path"])

    assert path.is_file(), path
    assert sha(path) == item["sha256"], name

    inputs[name] = path

print("Frozen input integrity: PASS")

paired = load_module(
    "cache_recovery_paired",
    inputs["paired_pipeline"]
)

compositor = load_module(
    "cache_recovery_compositor",
    inputs["challenge_pipeline"]
)

adapter = load_module(
    "cache_recovery_adapter",
    inputs["challenge_dataset"]
)

# 4. Prepare selection datasets only

manifest = pd.read_csv(
    inputs["revised_mask_manifest"]
)

selection = manifest[
    manifest.proposed_split == "selection"
].copy()

eligible = selection[
    selection.background_randomization_eligible
    .astype(str)
    .str.lower()
    .isin(["true", "1"])
].copy()

banks = pd.read_csv(
    inputs["background_bank_manifest"]
)

schedule = pd.read_csv(
    inputs["revised_challenge_schedule"]
)

schedule = schedule[
    schedule.file_id.isin(eligible.file_id)
].copy()

assert len(selection) == 445
assert len(eligible) == 393
assert len(schedule) == 1179

clean = paired.CleanDevelopmentDataset(
    selection,
    DATA,
    size=384
)

challenge = adapter.FixedChallengeDataset(
    eligible,
    schedule,
    banks,
    DATA,
    MASK_RUN,
    POLICY,
    BG,
    paired,
    compositor,
    size=384,
    verify_files=True
)

print("Selection datasets: PASS")

# 5. Recover original cache manifest

FREEZE = (
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
)

cache_manifest = json.loads(
    inputs["cache_manifest"].read_text()
)

CACHE = Path(
    "/content/BI-EDE_Exact_Cache_Transfer"
)

CACHE.mkdir(exist_ok=True)

assert shutil.disk_usage(
    "/content"
).free > 6 * 1024**3

def get_record(name):

    records = cache_manifest["datasets"]

    if isinstance(records, dict):

        return records[name]

    return next(
        r for r in records
        if r["name"] == name
    )

# 6. Rebuild exact float32 cache

verified = {}

for name, dataset in [
    ("selection_clean", clean),
    ("selection_challenge", challenge)
]:

    record = get_record(name)

    metadata_path = (
        FREEZE / f"{name}_metadata.json"
    )

    assert sha(metadata_path) == (
        record["metadata_sha256"]
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    if isinstance(metadata, dict):

        metadata = next(
            metadata[k]
            for k in [
                "rows", "records", "items", "samples"
            ]
            if isinstance(metadata.get(k), list)
        )

    assert len(metadata) == len(dataset)

    id_key = (
        "variant_id"
        if name == "selection_challenge"
        else "file_id"
    )

    index_map = {
        str(row[id_key]): i
        for i, row in enumerate(metadata)
    }

    assert len(index_map) == len(dataset)

    folder = CACHE / name
    folder.mkdir(exist_ok=True)

    target = folder / "images.npy"

    print("\nRebuilding:", name)

    if (
        target.exists()
        and sha(target) == record["images_sha256"]
    ):

        print("Existing exact cache: VERIFIED")

    else:

        temporary = folder / "images_building.npy"

        array = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float32,
            shape=(len(dataset), 3, 384, 384)
        )

        written = set()

        for i in range(len(dataset)):

            item = dataset[i]

            j = index_map[str(item[id_key])]

            assert j not in written

            assert str(item["file_id"]) == (
                str(metadata[j]["file_id"])
            )

            if "label" in metadata[j]:

                assert int(item["label"]) == (
                    int(metadata[j]["label"])
                )

            image = item["image"]

            if isinstance(image, torch.Tensor):

                image = image.detach().cpu().numpy()

            image = np.asarray(
                image, dtype=np.float32
            )

            assert image.shape == (3, 384, 384)
            assert np.isfinite(image).all()

            array[j] = image

            written.add(j)

            if (i + 1) % 160 == 0:

                print(i + 1, "/", len(dataset))

        assert len(written) == len(dataset)

        array.flush()
        del array

        actual = sha(temporary)

        print("Original SHA256:",
              record["images_sha256"])

        print("Rebuilt SHA256:", actual)

        assert actual == record["images_sha256"], (
            "Original cache mismatch. Stop."
        )

        temporary.replace(target)

    shutil.copy2(
        metadata_path,
        folder / "metadata.json"
    )

    assert sha(target) == record["images_sha256"]

    assert sha(folder / "metadata.json") == (
        record["metadata_sha256"]
    )

    verified[name] = {
        "images_sha256": sha(target),
        "metadata_sha256": sha(
            folder / "metadata.json"
        ),
        "samples": len(dataset)
    }

    print(name, "| EXACT MATCH: PASS")

# 7. Export verified caches

assert len(verified) == 2

(CACHE / "cache_transfer_manifest.json").write_text(
    json.dumps(verified, indent=2)
)

stamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

archive = ROOT / (
    f"BI-EDE_Exact_Validation_Cache_{stamp}.zip"
)

with zipfile.ZipFile(
    archive,
    "x",
    zipfile.ZIP_DEFLATED,
    compresslevel=1
) as z:

    for path in sorted(CACHE.rglob("*")):

        if path.is_file() and (
            path.name != "images_building.npy"
        ):

            z.write(
                path,
                path.relative_to(CACHE)
            )

# 8. Verify archive contents

with zipfile.ZipFile(archive) as z:

    assert z.testzip() is None

    for name, record in verified.items():

        for filename, expected in [
            ("images.npy", record["images_sha256"]),
            ("metadata.json", record["metadata_sha256"])
        ]:

            h = hashlib.sha256()

            with z.open(f"{name}/{filename}") as f:

                for chunk in iter(
                    lambda: f.read(1024 * 1024), b""
                ):
                    h.update(chunk)

            assert h.hexdigest() == expected

print("\nTransfer archive:", archive)

print("Archive size GiB:",
      round(archive.stat().st_size / 1024**3, 3))

print("Archive SHA256:", sha(archive))

print("\nSTATUS: CELL 110C-R COMPLETE")
print("ORIGINAL VALIDATION CACHE: 2/2 EXACT MATCH")
print("TRANSFER ARCHIVE INTEGRITY: PASS")
print("COLAB TRAINING: UNCHANGED")
print("TEST DATA: LOCKED")
