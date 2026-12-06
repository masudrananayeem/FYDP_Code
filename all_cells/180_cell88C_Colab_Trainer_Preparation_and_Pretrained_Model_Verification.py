# ============================================================
# BI-EDE | Stage 03 | Cell 88C
# Colab Trainer Preparation and Pretrained Model Verification
# ============================================================

import os
import gc
import re
import json
import math
import time
import random
import hashlib
import zipfile
import platform
import importlib.util

import numpy as np
import pandas as pd
import torch
import torchvision

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse

torch.set_num_threads(2)

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

MIGRATION = PERMANENT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)
    return h.hexdigest()

assert sha(MIGRATION) == (
    "c29eb0b34af79d6c043da896cdf7071c"
    "591d3ff2d48bd89dc926ce4f11719c86"
)

migration = json.loads(MIGRATION.read_text())

DATA = Path(migration["source_root"])
MASK_RUN = Path(migration["original_mask_root"])
BUNDLE = Path(migration["stage02_bundle"])
BG = Path(migration["background_root"])

POLICY = BUNDLE / "policy"

assert torch.cuda.is_available()

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = PERMANENT / "trainer_preparation" / RUN
OUT.mkdir(parents=True, exist_ok=False)

integrity = json.loads(
    (BUNDLE / "release/bundle_integrity.json").read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():
    assert sha(BUNDLE / name) == expected

assert sha(DATA / "manifest.csv") == (
    migration["source_manifest_sha256"]
)

assert sha(POLICY / "mask_fallback_manifest.csv") == (
    migration["policy_manifest_sha256"]
)

print("Previous migration evidence: PASS")
print("Stage 02 artifact integrity: PASS")
print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# 1. Load verified augmentation and loss module
# ============================================================

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

pipeline = load_module(
    "bi_ede_pipeline",
    BUNDLE / "pipeline/fallback_dataset_pipeline.py"
)

class_weights = torch.tensor([
    1823 / (3 * 802),
    1823 / (3 * 258),
    1823 / (3 * 763)
], dtype=torch.float32)

print("Class weights:", class_weights.tolist())

# ============================================================
# 2. Reusable trainer implementation
# ============================================================

trainer_code = r'''

import os
import math
import time
import json
import random
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from torchvision import models
from torch.utils.data import DataLoader

BACKBONES = {
    "mobilenet_v3_small": (
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.DEFAULT
    ),
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.DEFAULT
    ),
    "convnext_tiny": (
        models.convnext_tiny,
        models.ConvNeXt_Tiny_Weights.DEFAULT
    )
}

def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def config_sha(config):
    return hashlib.sha256(
        json.dumps(
            config, sort_keys=True,
            separators=(",", ":")
        ).encode()
    ).hexdigest()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(
        True, warn_only=True
    )

def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)

def make_model(backbone, seed, weight_path, expected_sha):
    set_seed(seed)

    constructor, weights = BACKBONES[backbone]

    assert file_sha(weight_path) == expected_sha

    model = constructor(weights=None)

    state = torch.load(
        weight_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)

    old = model.classifier[-1]
    assert isinstance(old, nn.Linear)

    model.classifier[-1] = nn.Linear(
        old.in_features, 3
    )

    for p in model.parameters():
        p.requires_grad = True

    return model

def make_optimizer(
    model, backbone_lr=1e-4,
    head_lr=1e-3, weight_decay=1e-4
):
    head = list(model.classifier[-1].parameters())
    ids = {id(p) for p in head}

    body = [
        p for p in model.parameters()
        if p.requires_grad and id(p) not in ids
    ]

    return torch.optim.AdamW([
        {
            "params": body,
            "lr": backbone_lr,
            "name": "backbone"
        },
        {
            "params": head,
            "lr": head_lr,
            "name": "head"
        }
    ], weight_decay=weight_decay)

def make_loader(
    dataset, seed, epoch,
    batch_size, workers=0, shuffle=True,
    pin_memory=False
):
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)

    g = torch.Generator()
    g.manual_seed(seed * 1000003 + epoch)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        generator=g,
        worker_init_fn=seed_worker,
        persistent_workers=False,
        pin_memory=pin_memory,
        drop_last=False
    )

def train_epoch(
    model, loader, optimizer, scaler,
    objective, weights, regime,
    lambda_js, device
):
    assert regime in {"T1", "T2", "T3", "T4"}
    assert regime == "T3" or lambda_js == 0

    device = torch.device(device)
    model.train()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    seen = randomized = correct = updates = skipped = 0

    total = classification = consistency = 0.0

    for batch in loader:

        a = batch["view_a"].to(device)
        b = batch["view_b"].to(device)
        y = batch["label"].long().to(device)
        active = batch["background_randomized"].to(device)

        n = len(y)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=scaler.is_enabled()
        ):
            logits = model(torch.cat([a, b], dim=0))

            assert logits.shape == (2*n, 3)

            result = objective(
                logits[:n], logits[n:], y,
                weights, active, regime, lambda_js
            )

        loss = result["total"]

        assert torch.isfinite(loss).item()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        if not scaler.is_enabled():
            assert all(
                torch.isfinite(p.grad).all().item()
                for p in model.parameters()
                if p.grad is not None
            )

        previous_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() < previous_scale:
            skipped += 1
        else:
            updates += 1

        total += loss.item() * n

        classification += (
            result["classification"].item() * n
        )

        consistency += (
            result["consistency"].item() * n
        )

        correct += int(
            logits[:n].argmax(1).eq(y).sum().item()
        )

        randomized += int(active.sum().item())
        seen += n

    assert seen == len(loader.dataset)
    assert updates > 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    seconds = time.perf_counter() - start

    return {
        "mean_batch_loss": total / seen,
        "mean_batch_classification": classification / seen,
        "consistency_loss": consistency / seen,
        "view_a_accuracy": correct / seen,
        "images_seen": seen,
        "randomized_images": randomized,
        "optimizer_updates": updates,
        "amp_skipped_updates": skipped,
        "seconds": seconds,
        "images_per_second": seen / max(seconds, 1e-9),
        "peak_gpu_gib": (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
            if device.type == "cuda" else None
        )
    }

@torch.inference_mode()
def evaluate(model, loader, device, challenge=False):

    model.eval()
    rows = []

    for batch in loader:

        x = batch["image"].to(device)
        y = batch["label"].long().to(device)

        logits = model(x).float()

        assert logits.shape == (len(y), 3)
        assert torch.isfinite(logits).all()

        probs = logits.softmax(1).cpu().numpy()

        losses = F.cross_entropy(
            logits, y, reduction="none"
        ).cpu().numpy()

        for i, fid in enumerate(batch["file_id"]):

            row = {
                "file_id": str(fid),
                "label": int(y[i].item()),
                "nll": float(losses[i]),
                "p_0": float(probs[i, 0]),
                "p_1": float(probs[i, 1]),
                "p_2": float(probs[i, 2])
            }

            if challenge:
                row["variant_id"] = str(
                    batch["variant_id"][i]
                )

            rows.append(row)

    frame = pd.DataFrame(rows)

    assert len(frame) == len(loader.dataset)

    assert frame.groupby(
        "file_id"
    )["label"].nunique().eq(1).all()

    if challenge:
        assert frame["variant_id"].is_unique
        assert frame.groupby(
            "file_id"
        ).size().eq(3).all()
    else:
        assert frame["file_id"].is_unique

    grouped = frame.groupby("file_id").agg({
        "label": "first",
        "nll": "mean",
        "p_0": "mean",
        "p_1": "mean",
        "p_2": "mean"
    })

    y = grouped["label"].to_numpy(dtype=int)

    pred = grouped[
        ["p_0", "p_1", "p_2"]
    ].to_numpy().argmax(1)

    assert set(y) == {0, 1, 2}

    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, pred), 1)

    tp = np.diag(cm)

    recall = tp / cm.sum(1)

    precision = np.divide(
        tp, cm.sum(0),
        out=np.zeros(3, dtype=float),
        where=cm.sum(0) > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(3),
        where=(precision + recall) > 0
    )

    return {
        "nll": float(grouped["nll"].mean()),
        "macro_f1": float(f1.mean()),
        "accuracy": float(np.mean(y == pred)),
        "balanced_accuracy": float(recall.mean()),
        "class_recall": recall.tolist(),
        "original_images": len(grouped),
        "variants": len(frame)
    }, frame

def initial_selection():
    return {
        "best_clean_nll": float("inf"),
        "best_challenge_nll": float("inf"),
        "best_clean_epoch": None,
        "best_challenge_epoch": None,
        "reference_clean": float("inf"),
        "reference_challenge": float("inf"),
        "plateau_epochs": 0
    }

def update_selection(
    state, epoch, clean, challenge,
    min_delta=1e-4, patience=7
):
    assert math.isfinite(clean)
    assert math.isfinite(challenge)

    state = dict(state)
    actions = {}
    progressed = False

    for key, value in [
        ("clean", clean),
        ("challenge", challenge)
    ]:
        best = f"best_{key}_nll"
        ref = f"reference_{key}"

        actions[key] = value < state[best]

        if actions[key]:
            state[best] = value
            state[f"best_{key}_epoch"] = epoch

        if state[ref] - value > min_delta:
            state[ref] = value
            progressed = True

    state["plateau_epochs"] = (
        0 if progressed
        else state["plateau_epochs"] + 1
    )

    actions["early_stop"] = (
        state["plateau_epochs"] >= patience
    )

    return state, actions

def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        )
    }

def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None:
        assert torch.cuda.is_available()
        assert len(state["cuda"]) == torch.cuda.device_count()
        torch.cuda.set_rng_state_all(state["cuda"])

def atomic_save(payload, path):

    path = Path(path)
    temp = path.with_suffix(".tmp")

    torch.save(payload, temp)
    os.replace(temp, path)

    return file_sha(path)

def save_checkpoint(
    run_dir, model, optimizer,
    scheduler, scaler, config,
    epoch, state, actions, history,
    best_refs
):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    refs = dict(best_refs)

    for key in ["clean", "challenge"]:

        if actions[key]:

            path = run_dir / (
                f"best_{key}_epoch_{epoch:04d}.pth"
            )

            digest = atomic_save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "config_sha256": config_sha(config)
            }, path)

            refs[key] = {
                "filename": path.name,
                "sha256": digest,
                "epoch": epoch
            }

    latest = run_dir / f"resume_epoch_{epoch:04d}.pth"

    digest = atomic_save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": config,
        "config_sha256": config_sha(config),
        "epoch": epoch,
        "selection_state": state,
        "best_refs": refs,
        "history": history,
        "rng": capture_rng(),
        "resume_boundary": "epoch_end"
    }, latest)

    pointer = {
        "filename": latest.name,
        "sha256": digest
    }

    temp = run_dir / "latest.json.tmp"

    temp.write_text(json.dumps(pointer, indent=2))
    os.replace(temp, run_dir / "latest.json")

    temp_csv = run_dir / "history.csv.tmp"

    pd.DataFrame(history).to_csv(
        temp_csv, index=False
    )

    os.replace(temp_csv, run_dir / "history.csv")

    return refs

def resume_checkpoint(
    run_dir, model, optimizer,
    scheduler, scaler, config
):
    run_dir = Path(run_dir)

    pointer = json.loads(
        (run_dir / "latest.json").read_text()
    )

    path = run_dir / pointer["filename"]

    assert path.resolve().is_relative_to(
        run_dir.resolve()
    )

    assert file_sha(path) == pointer["sha256"]

    # Only trusted, self-generated checkpoints.

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    assert ckpt["config_sha256"] == config_sha(config)
    assert ckpt["config"] == config
    assert ckpt["resume_boundary"] == "epoch_end"

    for ref in ckpt["best_refs"].values():

        best = run_dir / ref["filename"]

        assert best.resolve().is_relative_to(
            run_dir.resolve()
        )

        assert file_sha(best) == ref["sha256"]

    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])
    scaler.load_state_dict(ckpt["scaler_state"])

    restore_rng(ckpt["rng"])

    return ckpt

'''

trainer_path = OUT / "trainer_core.py"
trainer_path.write_text(trainer_code)

trainer = load_module(
    "bi_ede_trainer", trainer_path
)

print("\nReusable trainer: CREATED")

# ============================================================
# 3. Download and preserve official pretrained weights
# ============================================================

WEIGHT_ROOT = PERMANENT / "pretrained_weights"

WEIGHT_ROOT.mkdir(exist_ok=True)

torch.hub.set_dir(str(WEIGHT_ROOT))

model_records = []

for backbone, (constructor, official) in (
    trainer.BACKBONES.items()
):

    print("\nVerifying:", backbone)

    filename = Path(
        urlparse(official.url).path
    ).name

    path = WEIGHT_ROOT / "checkpoints" / filename

    match = re.search(
        r"-([a-f0-9]{8,64})\.pth$", filename
    )

    assert match is not None

    if not path.exists():

        path.parent.mkdir(
            parents=True, exist_ok=True
        )

        torch.hub.download_url_to_file(
            official.url,
            str(path),
            hash_prefix=match.group(1),
            progress=True
        )

    digest = sha(path)

    assert digest.startswith(match.group(1))

    model = trainer.make_model(
        backbone,
        seed=42,
        weight_path=path,
        expected_sha=digest
    ).cuda()

    model.eval()

    # Synthetic input, not a research image.

    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():

        logits = model(
            torch.zeros(
                2, 3, 224, 224,
                device="cuda"
            )
        )

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()

    opt = trainer.make_optimizer(model)

    assigned = [
        id(p)
        for group in opt.param_groups
        for p in group["params"]
    ]

    assert len(assigned) == len(set(assigned))

    assert set(assigned) == {
        id(p) for p in model.parameters()
        if p.requires_grad
    }

    row = {
        "backbone": backbone,
        "official_weight_enum": str(official),
        "official_url": official.url,
        "weight_path": str(path),
        "weight_sha256": digest,
        "weight_size_mib": path.stat().st_size / 1024**2,
        "total_parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        ),
        "synthetic_forward_pass": True,
        "peak_gpu_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )
    }

    model_records.append(row)

    print("Pretrained weight integrity: PASS")
    print("Strict state loading: PASS")
    print("Three-class GPU output: PASS")
    print("Parameters:", row["total_parameters"])
    print("Optimizer coverage: PASS")

    del model, opt, logits

    gc.collect()
    torch.cuda.empty_cache()

pd.DataFrame(model_records).to_csv(
    OUT / "pretrained_model_manifest.csv",
    index=False
)

# ============================================================
# 4. Dual checkpoint selection unit tests
# ============================================================

state = trainer.initial_selection()

state, action = trainer.update_selection(
    state, 0, 1.0, 1.2
)

assert action["clean"] and action["challenge"]

state, action = trainer.update_selection(
    state, 1, 0.8, 1.3
)

assert action["clean"]
assert not action["challenge"]

state, action = trainer.update_selection(
    state, 2, 0.9, 0.7
)

assert not action["clean"]
assert action["challenge"]

state, action = trainer.update_selection(
    state, 3, 0.8, 0.7
)

assert not action["clean"]
assert not action["challenge"]

for epoch in range(4, 10):

    state, action = trainer.update_selection(
        state, epoch, 0.9, 0.8
    )

assert action["early_stop"]

assert state["best_clean_epoch"] == 1
assert state["best_challenge_epoch"] == 2

print("\nIndependent checkpoint selection: PASS")
print("Earlier-epoch tie breaking: PASS")
print("Dual-metric early stopping: PASS")

# ============================================================
# 5. Synthetic trainer and checkpoint recovery test
# ============================================================

from torch.utils.data import Dataset, DataLoader

class SyntheticPairs(Dataset):

    def __init__(self):

        g = torch.Generator().manual_seed(187)

        self.x = torch.randn(
            12, 3, 8, 8, generator=g
        )

        self.b = self.x + 0.1 * torch.randn(
            12, 3, 8, 8, generator=g
        )

    def __len__(self):
        return 12

    def __getitem__(self, i):

        return {
            "file_id": f"SYNTHETIC_{i}",
            "view_a": self.x[i],
            "view_b": self.b[i],
            "label": i % 3,
            "background_randomized": i % 2 == 0
        }

class SyntheticValidation(Dataset):

    def __init__(self, challenge=False):
        self.challenge = challenge
        self.base = SyntheticPairs()

    def __len__(self):
        return 36 if self.challenge else 12

    def __getitem__(self, i):

        j = i // 3 if self.challenge else i

        row = {
            "file_id": f"SYNTHETIC_{j}",
            "label": j % 3,
            "image": self.base.x[j]
        }

        if self.challenge:
            row["variant_id"] = f"VARIANT_{i}"
            row["image"] = row["image"] + (i % 3) * 0.05

        return row

toy_config = {
    "synthetic_test_only": True,
    "seed": 42,
    "regime": "T3",
    "lambda_js": 0.5,
    "batch_size": 4,
    "trainer_sha256": sha(trainer_path)
}

def components():

    trainer.set_seed(42)

    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(192, 16),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(16, 3)
    )

    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-3
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=3
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=False
    )

    return model, opt, scheduler, scaler

def run_epoch(model, opt, sched, scaler, epoch):

    loader = trainer.make_loader(
        SyntheticPairs(),
        seed=42,
        epoch=epoch,
        batch_size=4
    )

    train_metrics = trainer.train_epoch(
        model, loader, opt, scaler,
        pipeline.paired_objective,
        class_weights,
        "T3", 0.5, "cpu"
    )

    clean, _ = trainer.evaluate(
        model,
        DataLoader(
            SyntheticValidation(False),
            batch_size=4
        ),
        "cpu", False
    )

    challenge, _ = trainer.evaluate(
        model,
        DataLoader(
            SyntheticValidation(True),
            batch_size=4
        ),
        "cpu", True
    )

    assert clean["original_images"] == 12
    assert challenge["original_images"] == 12
    assert challenge["variants"] == 36

    sched.step()

    return {
        "epoch": epoch,
        **train_metrics,
        "clean_nll": clean["nll"],
        "challenge_nll": challenge["nll"]
    }

model, opt, sched, scaler = components()

first = run_epoch(model, opt, sched, scaler, 0)

state, actions = trainer.update_selection(
    trainer.initial_selection(),
    0,
    first["clean_nll"],
    first["challenge_nll"]
)

toy_dir = OUT / "synthetic_checkpoint"

refs = trainer.save_checkpoint(
    toy_dir,
    model, opt, sched, scaler,
    toy_config, 0,
    state, actions, [first], {}
)

assert set(refs) == {"clean", "challenge"}

continuous = run_epoch(
    model, opt, sched, scaler, 1
)

expected_state = {
    k: v.detach().clone()
    for k, v in model.state_dict().items()
}

model2, opt2, sched2, scaler2 = components()

recovered = trainer.resume_checkpoint(
    toy_dir,
    model2, opt2, sched2, scaler2,
    toy_config
)

assert recovered["epoch"] == 0

resumed = run_epoch(
    model2, opt2, sched2, scaler2, 1
)

for name, value in model2.state_dict().items():

    assert torch.equal(
        value, expected_state[name]
    ), name

for key in [
    "mean_batch_loss",
    "mean_batch_classification",
    "consistency_loss",
    "clean_nll",
    "challenge_nll"
]:

    assert resumed[key] == continuous[key]

assert sched2.state_dict() == sched.state_dict()

wrong_config = dict(toy_config)
wrong_config["seed"] = 123

try:

    trainer.resume_checkpoint(
        toy_dir,
        model2, opt2, sched2, scaler2,
        wrong_config
    )

except AssertionError:

    print("Mismatched configuration rejected: PASS")

else:

    raise RuntimeError(
        "Invalid checkpoint configuration accepted"
    )

print("Synthetic forward/backward: PASS")
print("Clean and challenge evaluation: PASS")
print("Dual best checkpoint creation: PASS")
print("Google Drive checkpoint readback: PASS")
print("Exact synthetic CPU resume: PASS")

# ============================================================
# 6. Candidate training configuration
# ============================================================

candidate = {
    "status": "provisional_not_frozen",
    "execution_platform": "Google Colab",
    "backbones": list(trainer.BACKBONES),
    "seeds": [42, 123, 2026],
    "resolution_candidates": [224, 320, 384],
    "batch_size_candidate": 16,
    "optimizer": "AdamW",
    "backbone_lr_candidate": 1e-4,
    "head_lr_candidate": 1e-3,
    "weight_decay_candidate": 1e-4,
    "max_epochs_candidate": 30,
    "scheduler_candidate": "cosine_annealing",
    "patience_candidate": 7,
    "min_delta": 1e-4,
    "lambda_js_candidates": [0.1, 0.5, 1.0],
    "class_weights": class_weights.tolist(),
    "primary_checkpoint": "best_challenge_nll",
    "secondary_checkpoint": "best_clean_nll",
    "checkpoint_tie_break": "earlier_epoch",
    "js_reduction": "masked_full_batch_mean",
    "source_manifest_sha256": migration[
        "source_manifest_sha256"
    ],
    "policy_manifest_sha256": migration[
        "policy_manifest_sha256"
    ],
    "trainer_sha256": sha(trainer_path),
    "final_resolution_frozen": False,
    "final_hyperparameters_frozen": False,
    "definitive_training_authorized": False
}

(OUT / "candidate_training_config.json").write_text(
    json.dumps(candidate, indent=4)
)

# ============================================================
# 7. Permanent research report
# ============================================================

report = {
    "cell": "88C",
    "run_id": RUN,
    "pretrained_backbones_verified": 3,
    "synthetic_gpu_forward_passes": 3,
    "synthetic_cpu_training_passed": True,
    "checkpoint_selection_passed": True,
    "synthetic_resume_passed": True,
    "research_images_used_for_training": 0,
    "gpu_amp_training_tested": False,
    "real_data_integration_tested": False,
    "fresh_runtime_restore_tested": False,
    "platform": "Google Colab",
    "gpu": torch.cuda.get_device_name(0),
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "torchvision": str(torchvision.__version__),
    "cuda": torch.version.cuda,
    "model_weights": model_records,
    "definitive_runs_completed": 0,
    "definitive_training_authorized": False,
    "test_data_access": "locked"
}

(OUT / "trainer_report.json").write_text(
    json.dumps(report, indent=4)
)

artifacts = {
    str(p.relative_to(OUT)): sha(p)
    for p in OUT.rglob("*")
    if p.is_file()
}

(OUT / "checkpoint.json").write_text(
    json.dumps({"artifacts": artifacts}, indent=4)
)

backup = PERMANENT / f"BI-EDE_Cell88C_{RUN}.zip"

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():

            z.write(
                p, str(p.relative_to(OUT))
            )

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for name, expected in artifacts.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\nOutput directory:", OUT)
print("Pretrained weights:", WEIGHT_ROOT)
print("Permanent backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 88C COMPLETE")
print("PRETRAINED MODELS: 3/3 PASS")
print("GPU ARCHITECTURE FORWARD TEST: PASS")
print("REUSABLE TRAINER: READY")
print("DUAL CHECKPOINT SYSTEM: PASS")
print("SYNTHETIC RESUME: PASS")
print("REAL DATA INTEGRATION: PENDING")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
