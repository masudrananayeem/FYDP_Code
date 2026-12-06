# BI-EDE | Cell 142C
# EfficientNet automated baseline transfer

from pathlib import Path
from google.colab import userdata

import os, json, hashlib, zipfile, ast
import subprocess, tempfile, time
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
PROTO = ROOT / "definitive_protocol_v1"

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(chunk)
    return h.hexdigest()

protocol_path = PROTO / "frozen_training_protocol.json"

assert sha(protocol_path) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol = json.loads(protocol_path.read_text())

allocation_path = (
    ROOT / "platform_allocation_v2"
    / "exclusive_platform_allocation.json"
)

ALLOCATION_SHA = (
    "a31fc429454842ec3f3a9f92d841a2f00"
    "ec2476549c1a85f7e54b8177cf4c6f5"
)

assert sha(allocation_path) == ALLOCATION_SHA

allocation = json.loads(
    allocation_path.read_text()
)

registry = pd.read_csv(PROTO / "run_registry.csv")

# Reconfirm no EfficientNet training in Colab.

for run_id in registry.loc[
    registry.backbone == "efficientnet_b0",
    "run_id"
]:

    folder = ROOT / "definitive_runs" / run_id

    assert not (folder / "latest.json").exists()
    assert not (folder / "history.csv").exists()
    assert not (folder / "run_config.json").exists()
    assert not list(folder.rglob("*.pth"))

print("EfficientNet migration guard: 12/12 PASS")

# Recover previously successful Kaggle worker.

original_archive = (
    ROOT / "kaggle_baseline_recovery_v1"
    / "T1__convnext_tiny__seed42.zip"
)

assert sha(original_archive) == (
    "2b48d4389fbe6369013221b7c965721bb"
    "861ef51a3d6d9a89d1aa08f32022d7a"
)

with zipfile.ZipFile(original_archive) as z:

    worker = z.read(
        "recovery/worker116.py"
    ).decode()

    settings = json.loads(
        z.read("recovery/worker_settings.json")
    )

assert hashlib.sha256(
    worker.encode()
).hexdigest() == (
    "c89668988e5badd9817053505d2384837"
    "f0a2b0dac5062b3c1f7db7205fca182"
)

# Recover official EfficientNet pretrained weight.

entry = protocol["input_artifacts"][
    "pretrained_model_manifest"
]

manifest_path = Path(entry["path"])

assert sha(manifest_path) == entry["sha256"]

manifest = pd.read_csv(manifest_path)

row = manifest.loc[
    manifest.backbone == "efficientnet_b0"
]

assert len(row) == 1

row = row.iloc[0]

weight = Path(row.weight_path)

assert sha(weight) == row.weight_sha256

settings["weight_path"] = str(
    Path(settings["research_root"])
    / "pretrained_weights/checkpoints"
    / weight.name
)

settings["weight_sha256"] = str(row.weight_sha256)

# Build three exclusive EfficientNet assignments.

assignments = []

for seed in [42, 123, 2026]:

    run_id = f"T1__efficientnet_b0__seed{seed}"

    assert run_id in allocation["kaggle_run_ids"]
    assert run_id not in allocation["colab_run_ids"]

    row = registry.loc[
        registry.run_id == run_id
    ].iloc[0]

    assert sha(
        PROTO / row.config_path
    ) == row.config_sha256

    assignments.append({
        "seed": seed,
        "run_id": run_id,
        "worker_dir": run_id,
        "remote": (
            "mdmahamudulhanhv/"
            f"bi-ede-effnet-t1-s{seed}-definitive-v2"
        )
    })

queue = {
    "assignments": assignments,
    "remote_backup_interval_epochs": 3,
    "verified_local_retention": True,
    "protocol_sha256": sha(protocol_path)
}

# Adapt backbone-specific restrictions only.

def replace_once(old, new):
    global worker
    assert worker.count(old) == 1, old
    worker = worker.replace(old, new, 1)

replace_once(
    'assert cfg["backbone"] == "convnext_tiny"',
    '''assert cfg["backbone"] == "efficientnet_b0"
assert cfg["stage"] == 3
assert cfg["lambda_js"] == 0.0

allocation_path = BASE / "exclusive_platform_allocation.json"

assert sha(allocation_path) == (
    "a31fc429454842ec3f3a9f92d841a2f00"
    "ec2476549c1a85f7e54b8177cf4c6f5"
)

allocation = json.loads(allocation_path.read_text())

assert RUN_ID in allocation["kaggle_run_ids"]
assert RUN_ID not in allocation["colab_run_ids"]
'''
)

replace_once(
    "BI-EDE ConvNeXt T1 Seed",
    "BI-EDE EfficientNet T1 Seed"
)

# Maintain runtime compatibility with existing Kaggle experiments.

replace_once(
    "assert torch.cuda.device_count() == 1",
    '''assert torch.cuda.device_count() == 1
assert torch.__version__ == "2.11.0+cu130"
assert torchvision.__version__ == "0.26.0+cu130"
assert np.__version__ == "2.1.3"
assert PIL.__version__ == "13.0.0"
assert "T4" in torch.cuda.get_device_name(0)
'''
)

# Verify exact validation arrays before training.

replace_once(
    "clean = cachelib.FixedEvaluationCache(",
    '''for cache_name, expected in {
    "selection_clean":
        "a34d08c062abf06b198a06ae8c60d5f8b7155374ad00b9fb060852712f29b657",
    "selection_challenge":
        "5b901a4b75e30bdedca7932cc45e54a24231b8f3f2160edf3c60a12664a65618"
}.items():
    assert sha(
        Path(S["cache_root"]) / cache_name / "images.npy"
    ) == expected

clean = cachelib.FixedEvaluationCache('''
)

ast.parse(worker)

compile(worker, "worker116.py", "exec")

# Assemble small transfer package.

package = {
    "worker116.py": worker.encode(),
    "worker_settings.json":
        json.dumps(settings, indent=2).encode(),
    "queue116.json":
        json.dumps(queue, indent=2).encode(),
    "exclusive_platform_allocation.json":
        allocation_path.read_bytes()
}

integrity = {
    name: hashlib.sha256(content).hexdigest()
    for name, content in package.items()
}

package["integrity.json"] = json.dumps(
    integrity, indent=2
).encode()

ARCHIVE = ROOT / (
    "BI-EDE_EfficientNet_Baseline_Transfer_V2.zip"
)

if not ARCHIVE.exists():

    with zipfile.ZipFile(
        ARCHIVE, "x", zipfile.ZIP_DEFLATED
    ) as z:

        for name, content in package.items():
            z.writestr(name, content)

with zipfile.ZipFile(ARCHIVE) as z:

    assert z.testzip() is None
    assert set(z.namelist()) == set(package)

    for name, content in package.items():
        assert z.read(name) == content

expected_sha = sha(ARCHIVE)

print("EfficientNet automated worker: PREPARED")
print("Official pretrained weights: VERIFIED")
print("Transfer archive SHA256:", expected_sha)

# Upload privately and verify by independent download.

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

HANDLE = (
    "mdmahamudulhanhv/"
    "bi-ede-efficientnet-baseline-transfer-v2"
)

with tempfile.TemporaryDirectory() as tmp:

    upload = Path(tmp)

    (upload / "transfer_bundle.bin").write_bytes(
        ARCHIVE.read_bytes()
    )

    (upload / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "BI-EDE EfficientNet Baseline Transfer V2",
            "id": HANDLE,
            "licenses": [{"name": "other"}]
        }, indent=2)
    )

    result = subprocess.run(
        [
            "kaggle", "datasets", "create",
            "-p", str(upload)
        ],
        capture_output=True,
        text=True,
        timeout=120
    )

    print(result.stdout)
    print(result.stderr)

verified = False

for attempt in range(6):

    with tempfile.TemporaryDirectory() as tmp:

        result = subprocess.run(
            [
                "kaggle", "datasets", "download",
                HANDLE,
                "-p", tmp, "--unzip", "-o", "-q"
            ],
            capture_output=True,
            text=True,
            timeout=60
        )

        matches = list(
            Path(tmp).rglob("transfer_bundle.bin")
        )

        if result.returncode == 0 and len(matches) == 1:

            assert sha(matches[0]) == expected_sha

            verified = True
            break

    time.sleep(5)

assert verified, "Remote transfer verification failed"

print("\nSTATUS: CELL 142C COMPLETE")
print("EFFICIENTNET BASELINE QUEUE: 3/3")
print("PRIVATE KAGGLE TRANSFER: VERIFIED")
print("ARCHIVE SHA256:", expected_sha)
print("DATASET:", HANDLE)
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
