# ============================================================
# BI-EDE | Cell 147K
# Final master training GPU preflight
# 7 regime/backbone combinations
# No definitive training | No test access
# ============================================================

from pathlib import Path

import json, os, sys, hashlib
import importlib.util, gc, ast
import subprocess, platform

import numpy as np
import pandas as pd
import torch
import torchvision
import PIL
import kagglehub

BASE = Path("/kaggle/working/BI-EDE_Master_V3")
MASTER = BASE / "master"

assert MASTER.is_dir()
assert torch.cuda.device_count() == 2

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def readj(p):
    return json.loads(Path(p).read_text())

def savej(p, obj):
    Path(p).write_text(
        json.dumps(obj, indent=2, default=str)
    )

def load(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

PSHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

assert sha(
    BASE / "fresh_gpu_recovery_report.json"
) == (
    "e0b1c123a1073c95cb662b1958a5619e"
    "2ba367b605128318347913ccac2fded5"
)

print("Fresh GPU recovery evidence: PASS")

# ------------------------------------------------------------
# 1. Locate only authorized development datasets
# ------------------------------------------------------------

owner = "mdmahamudulhanhv"

slugs = [
    "bi-ede-definitive-training-transfer",
    "bi-ede-source-development",
    "bi-ede-stage02-mask-recovery",
    "bi-ede-stage02-development-release",
    "bi-ede-exact-validation-cache"
]

roots = {}

for slug in slugs:

    path = Path(
        f"/kaggle/input/datasets/{owner}/{slug}"
    )

    if not path.is_dir():

        path = Path(
            kagglehub.dataset_download(
                f"{owner}/{slug}/versions/1"
            )
        )

    assert path.is_dir()

    roots[slug] = path

    print(slug, "| FOUND")

def remap(obj):

    if isinstance(obj, dict):
        return {
            k: remap(v) for k, v in obj.items()
        }

    if isinstance(obj, list):
        return [remap(v) for v in obj]

    if isinstance(obj, str):

        for slug, root in roots.items():

            prefix = (
                f"/kaggle/input/datasets/{owner}/{slug}"
            )

            if obj == prefix or obj.startswith(prefix + "/"):
                return str(root) + obj[len(prefix):]

    return obj

S = remap(
    readj(MASTER / "worker_settings_template.json")
)

ROOT = Path(S["research_root"])
PROTO = Path(S["protocol_root"])

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = readj(
    PROTO / "frozen_training_protocol.json"
)

registry = pd.read_csv(PROTO / "run_registry.csv")

inputs = {
    k: Path(v)
    for k, v in S["inputs"].items()
}

for name, p in inputs.items():

    assert sha(p) == (
        protocol["input_artifacts"][name]["sha256"]
    ), name

for backbone, entry in S[
    "weights_by_backbone"
].items():

    assert sha(Path(entry["path"])) == entry["sha256"]

print("Frozen training inputs and pretrained weights: PASS")

# ------------------------------------------------------------
# 2. Exact validation cache verification
# ------------------------------------------------------------

CACHE = Path(S["cache_root"])

expected_cache = {
    "selection_clean": (
        "a34d08c062abf06b198a06ae8c60d5f8b"
        "7155374ad00b9fb060852712f29b657"
    ),
    "selection_challenge": (
        "5b901a4b75e30bdedca7932cc45e54a"
        "24231b8f3f2160edf3c60a12664a65618"
    )
}

cm = readj(inputs["cache_manifest"])

cache_records = cm["datasets"]

if isinstance(cache_records, dict):

    cache_records = [
        {"name": k, **v}
        for k, v in cache_records.items()
    ]

for name, expected in expected_cache.items():

    folder = CACHE / name

    assert sha(folder / "images.npy") == expected

    row = next(
        x for x in cache_records
        if x["name"] == name
    )

    assert sha(folder / "metadata.json") == (
        row["metadata_sha256"]
    )

    print(name, "| Exact cache: PASS")

# ------------------------------------------------------------
# 3. Master queue integrity
# ------------------------------------------------------------

queue = readj(MASTER / "queue133.json")

assignments = queue["assignments"]

expected_ids = set(
    registry.loc[
        registry.regime.isin(["T2", "T3", "T4"]),
        "run_id"
    ]
)

assert len(assignments) == 21

assert {
    x["run_id"] for x in assignments
} == expected_ids

for a in assignments:

    row = registry.loc[
        registry.run_id == a["run_id"]
    ].iloc[0]

    assert sha(
        PROTO / row.config_path
    ) == row.config_sha256

    cfg = readj(PROTO / row.config_path)

    assert cfg["regime"] == a["regime"]
    assert cfg["backbone"] == a["backbone"]
    assert cfg["seed"] == a["seed"]

    assert cfg["resolution"] == 384
    assert cfg["batch_size"] == 16
    assert cfg["epochs"] == 25

    assert cfg["lambda_js"] == (
        0.1 if a["regime"] == "T3" else 0.0
    )

worker = MASTER / "worker133.py"

assert sha(worker) == (
    "03697727eab92df08f710f042f8b7182d"
    "8b304f805f322d5c408cdd617ed30fc"
)

source = worker.read_text()

ast.parse(source)

print("Master worker and all 21 configs: PASS")

# ------------------------------------------------------------
# 4. Prepare GPU smoke tests
# ------------------------------------------------------------

trainer = load(
    "trainer147",
    inputs["trainer"]
)

paired = load(
    "paired147",
    inputs["paired_pipeline"]
)

t4 = load(
    "t4147",
    inputs["t4_pipeline"]
)

manifest = pd.read_csv(
    inputs["revised_mask_manifest"]
)

train = manifest[
    manifest.proposed_split == "train"
].copy()

assert len(train) == 1823

eligible = train[
    train.background_randomization_eligible == True
]

fallback = train[
    train.background_randomization_eligible == False
]

assert len(eligible) == 1594
assert len(fallback) == 229

sample = pd.concat([
    eligible.sample(12, random_state=42),
    fallback.sample(4, random_state=42)
], ignore_index=True)

banks = pd.read_csv(
    inputs["background_bank_manifest"]
)

train_bg = banks[banks.bank == "train"].copy()

assert len(train_bg) == 192

def dataset_for(regime):

    if regime == "T4":

        ds = t4.T4PairedDataset(
            sample,
            Path(S["data_root"]),
            size=384,
            seed=42,
            verify_files=True
        )

    else:

        ds = paired.FallbackPairedDataset(
            sample,
            train_bg,
            Path(S["data_root"]),
            Path(S["mask_root"]),
            Path(S["policy_root"]),
            Path(S["background_root"]),
            regime=regime,
            size=384,
            seed=42,
            verify_files=True
        )

    ds.set_epoch(0)

    return ds

ds2 = dataset_for("T2")
ds3 = dataset_for("T3")

for i in range(16):

    a = ds2[i]
    b = ds3[i]

    assert a["file_id"] == b["file_id"]
    assert int(a["label"]) == int(b["label"])

    assert torch.equal(a["view_a"], b["view_a"])
    assert torch.equal(a["view_b"], b["view_b"])

    assert (
        a["background_randomized"]
        == b["background_randomized"]
    )

print("T2/T3 identical paired inputs: PASS")

# ------------------------------------------------------------
# 5. All 7 GPU smoke cases
# ------------------------------------------------------------

cases = [
    (backbone, regime)
    for backbone in [
        "mobilenet_v3_small",
        "efficientnet_b0",
        "convnext_tiny"
    ]
    for regime in ["T2", "T3"]
] + [
    ("efficientnet_b0", "T4")
]

results = []

for i, (backbone, regime) in enumerate(cases):

    device = torch.device(f"cuda:{i % 2}")

    torch.cuda.set_device(device)

    trainer.set_seed(42)

    rid = f"{regime}__{backbone}__seed42"

    row = registry.loc[
        registry.run_id == rid
    ].iloc[0]

    cfg = readj(PROTO / row.config_path)

    entry = S["weights_by_backbone"][backbone]

    model = trainer.make_model(
        backbone,
        42,
        Path(entry["path"]),
        entry["sha256"]
    ).to(device)

    optimizer = trainer.make_optimizer(
        model,
        backbone_lr=cfg["backbone_lr"],
        head_lr=cfg["head_lr"],
        weight_decay=cfg["weight_decay"]
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    dataset = dataset_for(regime)

    loader = trainer.make_loader(
        dataset,
        seed=42,
        epoch=0,
        batch_size=16,
        workers=0,
        shuffle=False,
        pin_memory=False
    )

    weights = torch.tensor(
        protocol["class_weights"],
        dtype=torch.float32,
        device=device
    )

    metrics = trainer.train_epoch(
        model,
        loader,
        optimizer,
        scaler,
        paired.paired_objective,
        weights,
        regime,
        cfg["lambda_js"],
        device
    )

    assert metrics["images_seen"] == 16
    assert metrics["optimizer_updates"] == 1
    assert metrics["amp_skipped_updates"] == 0

    assert metrics["randomized_images"] == (
        0 if regime == "T4" else 12
    )

    assert np.isfinite(metrics["mean_batch_loss"])

    if regime == "T3":
        assert metrics["consistency_loss"] >= 0
    else:
        assert metrics["consistency_loss"] == 0

    results.append({
        "backbone": backbone,
        "regime": regime,
        "gpu": str(device),
        **metrics,
        "smoke_only": True
    })

    print(
        rid,
        "| GPU:", device,
        "| Loss:", round(metrics["mean_batch_loss"], 6),
        "| JS:", round(metrics["consistency_loss"], 6),
        "| Randomized:", metrics["randomized_images"],
        "| GiB:", round(metrics["peak_gpu_gib"], 3),
        "| PASS",
        flush=True
    )

    del model, optimizer, scaler, loader, dataset

    gc.collect()
    torch.cuda.empty_cache()

assert len(results) == 7

# ------------------------------------------------------------
# 6. Save preflight evidence and resolved settings
# ------------------------------------------------------------

report = {
    "protocol_sha256": PSHA,
    "master_worker_sha256": sha(worker),
    "verified_queue_configs": 21,
    "gpu_smoke_cases_passed": 7,
    "matched_t2_t3_inputs": True,
    "runtime": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "gpu_count": torch.cuda.device_count(),
        "cuda": torch.version.cuda
    },
    "results": results,
    "definitive_training_epochs": 0,
    "stage03_release_pending": True,
    "test_data_accessed": False
}

savej(BASE / "master_preflight_report.json", report)

savej(BASE / "resolved_worker_settings.json", S)

print("\nSTATUS: CELL 147K COMPLETE")
print("MASTER GPU PREFLIGHT: 7/7 PASS")
print("QUEUE CONFIGS: 21/21 PASS")
print("T2/T3 INPUT MATCH: PASS")
print("REPORT SHA256:", sha(
    BASE / "master_preflight_report.json"
))
print("DEFINITIVE TRAINING EPOCHS: 0")
print("TEST DATA: LOCKED")

# Master launcher interface inspection.

print("\n===== MASTER WORKER SETTINGS =====")
print(json.dumps(S, indent=2))

print("\n===== MASTER WORKER SOURCE =====")
print(source)
