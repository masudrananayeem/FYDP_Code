# BI-EDE | Cell 136K
# Parallel T2/T3 GPU integration preflight
# Smoke test only - not definitive training

from pathlib import Path
from kaggle_secrets import UserSecretsClient
import os, sys, json, hashlib, subprocess
import kagglehub

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
)

BASE = Path("/kaggle/working/BI-EDE_Stage04_Preflight")
BASE.mkdir(exist_ok=True)

def locate(slug):

    mounted = Path(
        "/kaggle/input/datasets/mdmahamudulhanhv"
    ) / slug

    if mounted.is_dir():
        return mounted

    return Path(
        kagglehub.dataset_download(
            f"mdmahamudulhanhv/{slug}/versions/1"
        )
    )

ROOT = locate("bi-ede-definitive-training-transfer")
DATA = locate("bi-ede-source-development")
BUNDLE = locate("bi-ede-stage02-development-release")

MASK = (
    locate("bi-ede-stage02-mask-recovery")
    / "development_masks"
    / "20261130T044749_526056Z"
)

settings = {
    "root": str(ROOT),
    "data": str(DATA),
    "bundle": str(BUNDLE),
    "mask": str(MASK),
    "output": str(BASE)
}

(BASE / "settings.json").write_text(
    json.dumps(settings, indent=2)
)

worker = r'''
from pathlib import Path
from torch.utils.data import DataLoader, Subset

import sys, json, hashlib, importlib.util
import torch, torchvision
import pandas as pd
import numpy as np
import PIL

S = json.loads(Path(sys.argv[1]).read_text())
regime = sys.argv[2]

ROOT = Path(S["root"])
DATA = Path(S["data"])
BUNDLE = Path(S["bundle"])
MASK = Path(S["mask"])
OUT = Path(S["output"])

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def load(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
assert torch.__version__ == "2.11.0+cu130"
assert torchvision.__version__ == "0.26.0+cu130"
assert np.__version__ == "2.1.3"
assert PIL.__version__ == "13.0.0"

device = torch.device("cuda:0")

assert "T4" in torch.cuda.get_device_name(0)

protocol_path = (
    ROOT / "definitive_protocol_v1"
    / "frozen_training_protocol.json"
)

assert sha(protocol_path) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol = json.loads(protocol_path.read_text())

inputs = {
    "trainer": (
        ROOT / "trainer_preparation"
        / "20261130T123617_356696Z"
        / "trainer_core.py"
    ),
    "paired_pipeline": (
        BUNDLE / "pipeline"
        / "fallback_dataset_pipeline.py"
    ),
    "revised_mask_manifest": (
        ROOT / "revised_mask_policy"
        / "20261130T125129_459589Z"
        / "revised_mask_manifest.csv"
    ),
    "background_bank_manifest": (
        BUNDLE / "backgrounds"
        / "background_bank_manifest.csv"
    )
}

for name, path in inputs.items():
    assert sha(path) == (
        protocol["input_artifacts"][name]["sha256"]
    ), name

trainer = load("trainer136", inputs["trainer"])
paired = load("paired136", inputs["paired_pipeline"])

manifest = pd.read_csv(inputs["revised_mask_manifest"])

train = manifest[
    manifest.proposed_split == "train"
].reset_index(drop=True)

banks = pd.read_csv(inputs["background_bank_manifest"])
train_bg = banks[banks.bank == "train"].copy()

assert len(train) == 1823
assert len(train_bg) == 192

eligible = (
    train.background_randomization_eligible
    .astype(str).str.lower().isin(["true", "1"])
)

assert eligible.sum() == 1594
assert (~eligible).sum() == 229

dataset = paired.FallbackPairedDataset(
    train,
    train_bg,
    DATA,
    MASK,
    BUNDLE / "policy",
    BUNDLE / "backgrounds",
    regime=regime,
    size=384,
    seed=42,
    verify_files=True
)

dataset.set_epoch(0)

# Fixed test batch:
# 12 eligible images + 4 fallback images.
# All three classes represented.

indices = []

for cls in [0, 1, 2]:
    indices.extend(
        train.index[
            eligible & (train.class_id == cls)
        ][:4].tolist()
    )

indices.extend(
    train.index[~eligible][:4].tolist()
)

assert len(indices) == 16
assert len(set(indices)) == 16

loader = DataLoader(
    Subset(dataset, indices),
    batch_size=16,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

batch = next(iter(loader))

assert batch["view_a"].shape == (16, 3, 384, 384)
assert batch["view_b"].shape == (16, 3, 384, 384)
assert batch["background_randomized"].sum().item() == 12

assert torch.isfinite(batch["view_a"]).all()
assert torch.isfinite(batch["view_b"]).all()

# T2 and T3 must receive identical paired inputs.

pair_hash = hashlib.sha256()

for key in ["view_a", "view_b", "label"]:
    pair_hash.update(
        batch[key].contiguous().numpy().tobytes()
    )

weight_path = (
    ROOT / "pretrained_weights/checkpoints"
    / "convnext_tiny-983f1562.pth"
)

weight_sha = (
    "983f1562536e84ff750a1576fb08e54de"
    "751dbf2e17c0d8a4a13704341fdcd3d"
)

assert sha(weight_path) == weight_sha

trainer.set_seed(42)

model = trainer.make_model(
    "convnext_tiny",
    42,
    weight_path,
    weight_sha
).to(device)

optimizer = trainer.make_optimizer(
    model,
    backbone_lr=1e-4,
    head_lr=1e-3,
    weight_decay=1e-4
)

scaler = torch.amp.GradScaler(
    "cuda",
    init_scale=1024
)

weights = torch.tensor(
    protocol["class_weights"],
    dtype=torch.float32,
    device=device
)

lam = 0.1 if regime == "T3" else 0.0

def checked_objective(a, b, y, w, active, r, l):

    result = paired.paired_objective(
        a, b, y, w, active, r, l
    )

    expected = 12 if r == "T3" else 0

    assert result["active_js_images"].item() == expected

    assert torch.all(
        result["js_contribution"][~active.bool()] == 0
    )

    assert torch.isfinite(result["total"])

    assert torch.allclose(
        result["total"],
        result["classification"] + l * result["consistency"]
    )

    return result

metrics = trainer.train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    checked_objective,
    weights,
    regime,
    lam,
    device
)

assert metrics["images_seen"] == 16
assert metrics["randomized_images"] == 12
assert metrics["optimizer_updates"] == 1
assert metrics["amp_skipped_updates"] == 0

if regime == "T2":
    assert abs(metrics["consistency_loss"]) < 1e-8
else:
    assert metrics["consistency_loss"] > 0

report = {
    "regime": regime,
    "gpu": torch.cuda.get_device_name(0),
    "pair_sha256": pair_hash.hexdigest(),
    "lambda_js": lam,
    "metrics": metrics,
    "smoke_test_passed": True,
    "definitive_training_started": False,
    "test_data_accessed": False
}

(OUT / f"{regime}_preflight.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2), flush=True)
print(regime, "GPU PREFLIGHT: PASS", flush=True)
'''

script = BASE / "preflight136.py"
script.write_text(worker)

processes = []

for gpu, regime in [(0, "T2"), (1, "T3")]:

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    log = open(BASE / f"{regime}.log", "w")

    process = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(script),
            str(BASE / "settings.json"),
            regime
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT
    )

    processes.append((process, regime, log))

    print("Started", regime, "on GPU", gpu)

failures = []

for process, regime, log in processes:

    code = process.wait()
    log.close()

    print((BASE / f"{regime}.log").read_text())

    if code != 0:
        failures.append((regime, code))

assert not failures, failures

t2 = json.loads(
    (BASE / "T2_preflight.json").read_text()
)

t3 = json.loads(
    (BASE / "T3_preflight.json").read_text()
)

assert t2["pair_sha256"] == t3["pair_sha256"]

report = {
    "T2": t2,
    "T3": t3,
    "identical_paired_inputs_verified": True,
    "definitive_training_started": False,
    "test_data_accessed": False
}

(BASE / "combined_preflight.json").write_text(
    json.dumps(report, indent=2)
)

print("\nSTATUS: CELL 136K COMPLETE")
print("T2 GPU TRAINING STEP: PASS")
print("T3 GPU TRAINING STEP: PASS")
print("IDENTICAL T2/T3 INPUTS: PASS")
print("JS FALLBACK EXCLUSION: PASS")
print("DEFINITIVE TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
