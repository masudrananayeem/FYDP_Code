# ============================================================
# BI-EDE | Stage 03 | Scientific Cell 87
# Reusable Trainer and Checkpoint Recovery
# CPU implementation and synthetic unit testing only
# ============================================================

import json
import hashlib
import zipfile
import importlib.util
import platform
import gc

import numpy as np
import pandas as pd
import torch
import torchvision

from pathlib import Path
from datetime import datetime, timezone
from torch.utils.data import Dataset, DataLoader

torch.set_num_threads(2)

WORK = Path("/kaggle/working")
BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"
REL = BASE / "bi-ede-stage02-development-release"

ROOT = WORK / "BI-EDE_Stage03"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "trainer_preparation" / RUN

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Verify development inputs
# ============================================================

for path in [DATA, REC, REL]:

    assert path.is_dir(), (
        f"Missing dataset: {path}"
    )

assert all(
    any(
        p.is_relative_to(root)
        for root in [DATA, REC, REL]
    )
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted input"

matches = list(
    REL.rglob("bundle_integrity.json")
)

assert len(matches) == 1, (
    "Extracted Stage 02 release missing"
)

BUNDLE = matches[0].parent.parent

integrity = json.loads(
    matches[0].read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():

    path = BUNDLE / name

    assert path.resolve().is_relative_to(
        BUNDLE.resolve()
    )

    assert sha(path) == expected, name

config = json.loads(
    (
        BUNDLE / "release/recovery_config.json"
    ).read_text()
)

assert sha(DATA / "manifest.csv") == (
    config["source_manifest_sha256"]
)

policy_path = (
    BUNDLE / "policy/mask_fallback_manifest.csv"
)

assert sha(policy_path) == (
    config["policy_manifest_sha256"]
)

source = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

policy = pd.read_csv(
    policy_path,
    keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns],
    source
)

assert len(source) == 2504

assert source["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert source.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

print("Stage 02 artifact integrity: 465/465 PASS")
print("Development-only isolation: PASS")
print("Source manifest integrity: PASS")
print("Source group isolation: PASS")
print("CPU trainer preparation: ACTIVE")

OUT.mkdir(parents=True, exist_ok=False)

# ============================================================
# 2. Import verified paired loss implementation
# ============================================================

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module

paired_path = (
    BUNDLE / "pipeline/fallback_dataset_pipeline.py"
)

pipeline = load_module(
    "bi_ede_paired_pipeline",
    paired_path
)

weights = torch.tensor([
    1823 / (3 * 802),
    1823 / (3 * 258),
    1823 / (3 * 763)
], dtype=torch.float32)

print("Class weights:", weights.tolist())

# ============================================================
# 3. Reusable trainer module
# ============================================================

trainer_code = r'''

import os
import gc
import json
import math
import time
import random
import hashlib
import tempfile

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

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def config_sha(config):

    return hashlib.sha256(
        json.dumps(
            config,
            sort_keys=True,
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

    np.random.seed(seed)
    random.seed(seed)

def make_model(
    backbone,
    seed,
    architecture_test_only=False
):

    assert backbone in BACKBONES

    set_seed(seed)

    constructor, official_weights = (
        BACKBONES[backbone]
    )

    if architecture_test_only:

        # Explicit random-weight architecture test.
        # Never use this branch for research training.

        model = constructor(weights=None)

    else:

        # No random-weight fallback.
        # Download/load must succeed.

        model = constructor(
            weights=official_weights
        )

    old_head = model.classifier[-1]

    assert isinstance(
        old_head, nn.Linear
    )

    model.classifier[-1] = nn.Linear(
        old_head.in_features,
        3
    )

    for param in model.parameters():

        param.requires_grad = True

    return model, {

        "backbone": backbone,

        "official_weight_enum": str(
            official_weights
        ),

        "pretrained_loaded": (
            not architecture_test_only
        ),

        "output_classes": 3,

        "total_parameters": sum(
            p.numel()
            for p in model.parameters()
        ),

        "trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    }

def make_optimizer(
    model,
    backbone_lr=1e-4,
    head_lr=1e-3,
    weight_decay=1e-4
):

    head = list(
        model.classifier[-1].parameters()
    )

    head_ids = {
        id(p) for p in head
    }

    backbone_params = [
        p for p in model.parameters()
        if p.requires_grad
        and id(p) not in head_ids
    ]

    assert head
    assert backbone_params

    return torch.optim.AdamW(

        [
            {
                "params": backbone_params,
                "lr": backbone_lr,
                "name": "backbone"
            },
            {
                "params": head,
                "lr": head_lr,
                "name": "head"
            }
        ],

        weight_decay=weight_decay
    )

def make_scheduler(optimizer, max_epochs):

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs
    )

def make_epoch_loader(
    dataset,
    seed,
    epoch,
    batch_size,
    workers=0,
    shuffle=True,
    pin_memory=False
):

    if hasattr(dataset, "set_epoch"):

        dataset.set_epoch(epoch)

    generator = torch.Generator()

    generator.manual_seed(
        int(seed) * 1000003 + int(epoch)
    )

    return DataLoader(

        dataset,

        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,

        generator=generator,

        worker_init_fn=seed_worker,

        persistent_workers=False,

        pin_memory=pin_memory,

        drop_last=False
    )

def train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    objective,
    class_weights,
    regime,
    lambda_js,
    device
):

    assert regime in {
        "T1", "T2", "T3", "T4"
    }

    if regime != "T3":

        assert lambda_js == 0.0

    device = torch.device(device)

    amp_enabled = scaler.is_enabled()

    model.train()

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    started = time.perf_counter()

    totals = {
        "loss": 0.,
        "classification_loss": 0.,
        "consistency_loss": 0.
    }

    seen = 0
    correct = 0
    randomized = 0
    updates = 0
    skipped_amp_updates = 0

    for batch in loader:

        a = batch["view_a"].to(
            device, non_blocking=True
        )

        b = batch["view_b"].to(
            device, non_blocking=True
        )

        y = batch["label"].to(
            device, non_blocking=True
        ).long()

        active = batch[
            "background_randomized"
        ].to(device)

        n = len(y)

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled
        ):

            combined = model(
                torch.cat([a, b], dim=0)
            )

        assert combined.shape == (2*n, 3)

        la = combined[:n]
        lb = combined[n:]

        result = objective(
            la,
            lb,
            y,
            class_weights,
            active,
            regime,
            lambda_js
        )

        loss = result["total"]

        assert torch.isfinite(loss), (
            "Nonfinite training loss"
        )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        if not amp_enabled:

            assert all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            ), "Nonfinite gradients"

        old_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() < old_scale:

            skipped_amp_updates += 1

        else:

            updates += 1

        totals["loss"] += (
            loss.detach().item() * n
        )

        totals["classification_loss"] += (
            result["classification"]
            .detach().item() * n
        )

        totals["consistency_loss"] += (
            result["consistency"]
            .detach().item() * n
        )

        predictions = (
            la.detach().argmax(dim=1)
        )

        correct += int(
            predictions.eq(y).sum().item()
        )

        randomized += int(
            active.sum().item()
        )

        seen += n

    assert seen == len(loader.dataset)
    assert updates > 0

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    seconds = time.perf_counter() - started

    peak_memory = (

        torch.cuda.max_memory_allocated(
            device
        ) / 1024**3

        if device.type == "cuda"

        else None
    )

    return {

        **{
            k: v / seen
            for k, v in totals.items()
        },

        "view_a_accuracy": correct / seen,

        "source_images_seen": seen,

        "model_views_seen": 2 * seen,

        "randomized_images_seen": randomized,

        "optimizer_updates": updates,

        "amp_skipped_updates": (
            skipped_amp_updates
        ),

        "epoch_seconds": seconds,

        "source_images_per_second": (
            seen / max(seconds, 1e-9)
        ),

        "peak_gpu_memory_gib": peak_memory
    }

@torch.inference_mode()
def evaluate(
    model,
    loader,
    device,
    challenge=False
):

    model.eval()

    rows = []

    for batch in loader:

        x = batch["image"].to(device)

        y = batch["label"].to(
            device
        ).long()

        logits = model(x).float()

        assert logits.shape == (
            len(y), 3
        )

        assert torch.isfinite(logits).all()

        probabilities = (
            logits.softmax(dim=1)
            .cpu().numpy()
        )

        losses = F.cross_entropy(
            logits,
            y,
            reduction="none"
        ).cpu().numpy()

        labels = y.cpu().numpy()

        for i, fid in enumerate(
            batch["file_id"]
        ):

            row = {
                "file_id": str(fid),

                "label": int(labels[i]),

                "nll": float(losses[i]),

                "p_0": float(probabilities[i, 0]),

                "p_1": float(probabilities[i, 1]),

                "p_2": float(probabilities[i, 2])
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

    # NLL averaged across variants within each
    # original image, then across original images.

    grouped = frame.groupby(
        "file_id", sort=False
    ).agg({

        "label": "first",

        "nll": "mean",

        "p_0": "mean",
        "p_1": "mean",
        "p_2": "mean"
    })

    y_true = grouped[
        "label"
    ].to_numpy(dtype=int)

    y_pred = grouped[
        ["p_0", "p_1", "p_2"]
    ].to_numpy().argmax(axis=1)

    assert set(y_true) == {0, 1, 2}

    confusion = np.zeros(
        (3, 3), dtype=np.int64
    )

    np.add.at(
        confusion, (y_true, y_pred), 1
    )

    tp = np.diag(confusion)

    recall = np.divide(
        tp,
        confusion.sum(axis=1),
        out=np.zeros(3, dtype=float),
        where=confusion.sum(axis=1) > 0
    )

    precision = np.divide(
        tp,
        confusion.sum(axis=0),
        out=np.zeros(3, dtype=float),
        where=confusion.sum(axis=0) > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(3, dtype=float),
        where=(precision + recall) > 0
    )

    metrics = {

        "nll": float(
            grouped["nll"].mean()
        ),

        "accuracy": float(
            np.mean(y_true == y_pred)
        ),

        "macro_f1": float(f1.mean()),

        "balanced_accuracy": float(
            recall.mean()
        ),

        "class_recall": recall.tolist(),

        "original_images": len(grouped),

        "variants": len(frame)
    }

    return metrics, frame

# --------------------------------------------
# Independent checkpoint selection
# --------------------------------------------

def initial_selection_state():

    return {

        "best_clean_nll": float("inf"),

        "best_challenge_nll": float("inf"),

        "best_clean_epoch": None,

        "best_challenge_epoch": None,

        "early_clean_reference": float("inf"),

        "early_challenge_reference": float("inf"),

        "plateau_epochs": 0
    }

def update_selection(
    state,
    epoch,
    clean_nll,
    challenge_nll,
    min_delta=1e-4,
    patience=7
):

    assert math.isfinite(clean_nll)
    assert math.isfinite(challenge_nll)

    state = dict(state)

    # Strict comparison retains earlier epoch
    # on exactly equal NLL.

    best_clean = (
        clean_nll < state["best_clean_nll"]
    )

    best_challenge = (
        challenge_nll
        < state["best_challenge_nll"]
    )

    if best_clean:

        state["best_clean_nll"] = clean_nll

        state["best_clean_epoch"] = epoch

    if best_challenge:

        state["best_challenge_nll"] = (
            challenge_nll
        )

        state["best_challenge_epoch"] = (
            epoch
        )

    # Early stopping uses a separate min_delta
    # reference for each metric.

    clean_progress = (

        state["early_clean_reference"]
        - clean_nll

    ) > min_delta

    challenge_progress = (

        state["early_challenge_reference"]
        - challenge_nll

    ) > min_delta

    if clean_progress:

        state["early_clean_reference"] = (
            clean_nll
        )

    if challenge_progress:

        state["early_challenge_reference"] = (
            challenge_nll
        )

    if clean_progress or challenge_progress:

        state["plateau_epochs"] = 0

    else:

        state["plateau_epochs"] += 1

    return state, {

        "save_best_clean": best_clean,

        "save_best_challenge": best_challenge,

        "early_stop": (
            state["plateau_epochs"] >= patience
        )
    }

# --------------------------------------------
# RNG and checkpoint recovery
# --------------------------------------------

def capture_rng():

    return {

        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state(),

        "cuda": (

            torch.cuda.get_rng_state_all()

            if torch.cuda.is_available()

            else None
        )
    }

def restore_rng(state):

    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None:

        assert torch.cuda.is_available()

        assert len(state["cuda"]) == (
            torch.cuda.device_count()
        )

        torch.cuda.set_rng_state_all(
            state["cuda"]
        )

def atomic_torch_save(payload, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fd, temporary = tempfile.mkstemp(
        dir=path.parent,
        suffix=".tmp"
    )

    os.close(fd)

    try:

        torch.save(
            payload, temporary
        )

        with open(temporary, "rb") as f:

            os.fsync(f.fileno())

        os.replace(
            temporary, path
        )

    finally:

        if os.path.exists(temporary):

            os.remove(temporary)

    return file_sha(path)

def atomic_csv(frame, path):

    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary, index=False
    )

    os.replace(temporary, path)

def save_epoch_checkpoint(
    run_dir,
    model,
    optimizer,
    scheduler,
    scaler,
    config,
    epoch,
    selection_state,
    selection_actions,
    history,
    best_refs
):

    run_dir = Path(run_dir)

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_refs = dict(best_refs)

    # Immutable epoch-specific best checkpoints
    # protect the previous latest checkpoint
    # if a write is interrupted.

    for policy in ["clean", "challenge"]:

        if selection_actions[
            f"save_best_{policy}"
        ]:

            name = (
                f"best_{policy}_epoch_"
                f"{epoch:04d}.pth"
            )

            path = run_dir / name

            assert not path.exists(), (
                f"Existing checkpoint: {path}"
            )

            digest = atomic_torch_save(

                {

                    "model_state": (
                        model.state_dict()
                    ),

                    "epoch": epoch,

                    "selection_policy": policy,

                    "config_sha256": config_sha(
                        config
                    )
                },

                path
            )

            best_refs[policy] = {

                "filename": name,

                "sha256": digest,

                "epoch": epoch
            }

    latest = {

        "epoch": epoch,

        "model_state": model.state_dict(),

        "optimizer_state": (
            optimizer.state_dict()
        ),

        "scheduler_state": (
            scheduler.state_dict()
        ),

        "scaler_state": scaler.state_dict(),

        "selection_state": selection_state,

        "best_refs": best_refs,

        "history": history,

        "config": config,

        "config_sha256": config_sha(config),

        "rng_state": capture_rng(),

        "resume_boundary": "epoch_end"
    }

    atomic_torch_save(

        latest,

        run_dir / "latest.pth"
    )

    # History is recoverable from latest.pth
    # even if this CSV write is interrupted.

    atomic_csv(

        pd.DataFrame(history),

        run_dir / "training_history.csv"
    )

    return best_refs

def resume_checkpoint(
    run_dir,
    model,
    optimizer,
    scheduler,
    scaler,
    config
):

    run_dir = Path(run_dir)

    # Trusted, locally created research checkpoint.
    # Never load an untrusted external pickle.

    checkpoint = torch.load(

        run_dir / "latest.pth",

        map_location="cpu",

        weights_only=False
    )

    assert checkpoint[
        "config_sha256"
    ] == config_sha(config), (
        "Checkpoint configuration mismatch"
    )

    assert checkpoint["config"] == config

    assert checkpoint[
        "resume_boundary"
    ] == "epoch_end"

    for ref in checkpoint[
        "best_refs"
    ].values():

        path = run_dir / ref["filename"]

        assert path.resolve().is_relative_to(
            run_dir.resolve()
        )

        assert file_sha(path) == ref["sha256"]

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state"]
    )

    restore_rng(
        checkpoint["rng_state"]
    )

    return checkpoint

'''

trainer_path = OUT / "trainer_core.py"

trainer_path.write_text(trainer_code)

trainer = load_module(
    "bi_ede_trainer_core",
    trainer_path
)

print("\nReusable trainer module: CREATED")

# ============================================================
# 4. Architecture initialization tests
# No pretrained downloads or real-image training here
# ============================================================

architecture_records = []

for backbone in trainer.BACKBONES:

    model, metadata = trainer.make_model(

        backbone,

        seed=42,

        architecture_test_only=True
    )

    model.eval()

    with torch.inference_mode():

        logits = model(
            torch.zeros(1, 3, 224, 224)
        )

    assert logits.shape == (1, 3)

    assert torch.isfinite(logits).all()

    optimizer = trainer.make_optimizer(model)

    assert len(
        optimizer.param_groups
    ) == 2

    assigned_ids = [

        id(p)

        for group in optimizer.param_groups

        for p in group["params"]
    ]

    assert len(assigned_ids) == len(
        set(assigned_ids)
    )

    assert set(assigned_ids) == {

        id(p)

        for p in model.parameters()

        if p.requires_grad
    }

    metadata["forward_shape"] = list(
        logits.shape
    )

    metadata[
        "optimizer_parameter_coverage"
    ] = "PASS"

    metadata[
        "test_type"
    ] = "random_weight_architecture_test_only"

    architecture_records.append(metadata)

    print(

        backbone,

        "| Parameters:",
        metadata["total_parameters"],

        "| 3-logit output: PASS"
    )

    del model, optimizer, logits

    gc.collect()

pd.DataFrame(
    architecture_records
).to_csv(

    OUT / "architecture_tests.csv",

    index=False
)

# ============================================================
# 5. Independent best checkpoint selection tests
# ============================================================

state = trainer.initial_selection_state()

state, actions = trainer.update_selection(

    state, 0, 1.0, 1.2
)

assert actions["save_best_clean"]
assert actions["save_best_challenge"]

state, actions = trainer.update_selection(

    state, 1, 0.8, 1.3
)

assert actions["save_best_clean"]
assert not actions["save_best_challenge"]

state, actions = trainer.update_selection(

    state, 2, 0.9, 0.7
)

assert not actions["save_best_clean"]
assert actions["save_best_challenge"]

state, actions = trainer.update_selection(

    state, 3, 0.8, 0.7
)

assert not actions["save_best_clean"]
assert not actions["save_best_challenge"]

assert state["best_clean_epoch"] == 1

assert state["best_challenge_epoch"] == 2

for epoch in range(4, 10):

    state, actions = trainer.update_selection(

        state, epoch, 0.9, 0.8
    )

assert actions["early_stop"]

# Improvement in either metric resets patience.

state, actions = trainer.update_selection(

    state, 10, 0.6, 0.8
)

assert state["plateau_epochs"] == 0

assert not actions["early_stop"]

print("\nIndependent best-clean selection: PASS")
print("Independent best-challenge selection: PASS")
print("Earlier epoch tie-breaking: PASS")
print("Dual-metric early stopping: PASS")

# ============================================================
# 6. Synthetic training dataset
# NOT real research images
# ============================================================

class SyntheticPairs(Dataset):

    def __init__(self):

        generator = torch.Generator()

        generator.manual_seed(187)

        self.a = torch.randn(

            12, 3, 8, 8,

            generator=generator
        )

        self.b = self.a + (

            0.1 * torch.randn(

                12, 3, 8, 8,

                generator=generator
            )
        )

        self.labels = torch.tensor(
            [0, 1, 2] * 4
        )

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, i):

        return {

            "file_id": f"SYNTHETIC_{i}",

            "view_a": self.a[i],

            "view_b": self.b[i],

            "label": self.labels[i],

            "background_randomized": (
                i % 2 == 0
            )
        }

class SyntheticValidation(Dataset):

    def __init__(self, challenge=False):

        self.challenge = challenge

        self.base = SyntheticPairs()

    def __len__(self):

        return 36 if self.challenge else 12

    def __getitem__(self, i):

        base_id = i // 3 if self.challenge else i

        result = {

            "file_id": (
                f"SYNTHETIC_{base_id}"
            ),

            "image": (
                self.base.a[base_id]
            ),

            "label": (
                self.base.labels[base_id]
            )
        }

        if self.challenge:

            result["variant_id"] = (
                f"SYNTHETIC_VARIANT_{i}"
            )

            result["image"] = (

                result["image"] + (i % 3) * 0.05
            )

        return result

def toy_model():

    return torch.nn.Sequential(

        torch.nn.Flatten(),

        torch.nn.Linear(192, 16),

        torch.nn.ReLU(),

        torch.nn.Dropout(0.2),

        torch.nn.Linear(16, 3)
    )

def toy_components():

    trainer.set_seed(42)

    model = toy_model()

    opt = torch.optim.AdamW(

        model.parameters(),

        lr=1e-3
    )

    sched = trainer.make_scheduler(

        opt,

        max_epochs=3
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=False
    )

    return model, opt, sched, scaler

synthetic_train = SyntheticPairs()

clean_loader = DataLoader(

    SyntheticValidation(False),

    batch_size=4,

    shuffle=False
)

challenge_loader = DataLoader(

    SyntheticValidation(True),

    batch_size=4,

    shuffle=False
)

toy_config = {

    "test_type": "synthetic_only",

    "seed": 42,

    "regime": "T3",

    "lambda_js": 0.5,

    "epochs": 3,

    "batch_size": 4,

    "device": "cpu",

    "trainer_sha256": sha(trainer_path),

    "source_manifest_sha256": sha(
        DATA / "manifest.csv"
    ),

    "policy_manifest_sha256": sha(
        policy_path
    )
}

toy_dir = OUT / "synthetic_checkpoint_test"

toy_dir.mkdir()

model, opt, sched, scaler = toy_components()

selection = trainer.initial_selection_state()

history = []

best_refs = {}

def run_toy_epoch(
    model,
    opt,
    sched,
    scaler,
    epoch
):

    loader = trainer.make_epoch_loader(

        synthetic_train,

        seed=42,

        epoch=epoch,

        batch_size=4
    )

    train_metrics = trainer.train_epoch(

        model=model,

        loader=loader,

        optimizer=opt,

        scaler=scaler,

        objective=pipeline.paired_objective,

        class_weights=weights,

        regime="T3",

        lambda_js=0.5,

        device="cpu"
    )

    clean_metrics, clean_predictions = (

        trainer.evaluate(

            model,

            clean_loader,

            "cpu",

            challenge=False
        )
    )

    challenge_metrics, challenge_predictions = (

        trainer.evaluate(

            model,

            challenge_loader,

            "cpu",

            challenge=True
        )
    )

    assert clean_metrics[
        "original_images"
    ] == 12

    assert challenge_metrics[
        "original_images"
    ] == 12

    assert challenge_metrics[
        "variants"
    ] == 36

    sched.step()

    return {

        "epoch": epoch,

        **train_metrics,

        "clean_nll": clean_metrics["nll"],

        "challenge_nll": (
            challenge_metrics["nll"]
        ),

        "clean_macro_f1": (
            clean_metrics["macro_f1"]
        ),

        "challenge_macro_f1": (
            challenge_metrics["macro_f1"]
        )
    }

first = run_toy_epoch(

    model, opt, sched, scaler, 0
)

history.append(first)

selection, actions = trainer.update_selection(

    selection,

    0,

    first["clean_nll"],

    first["challenge_nll"]
)

best_refs = trainer.save_epoch_checkpoint(

    toy_dir,

    model,

    opt,

    sched,

    scaler,

    toy_config,

    0,

    selection,

    actions,

    history,

    best_refs
)

assert (toy_dir / "latest.pth").exists()

assert set(best_refs) == {

    "clean", "challenge"
}

print("\nSynthetic forward/backward training: PASS")
print("Synthetic optimizer updates: PASS")
print("Clean validation metrics: PASS")
print("Equal-image challenge validation: PASS")
print("Dual best checkpoint creation: PASS")
print("Latest resume checkpoint creation: PASS")

# ============================================================
# 7. Uninterrupted vs resumed epoch comparison
# ============================================================

continuous = run_toy_epoch(

    model, opt, sched, scaler, 1
)

continuous_state = {

    k: v.detach().clone()

    for k, v in model.state_dict().items()
}

model2, opt2, sched2, scaler2 = (

    toy_components()
)

resumed = trainer.resume_checkpoint(

    toy_dir,

    model2,

    opt2,

    sched2,

    scaler2,

    toy_config
)

assert resumed["epoch"] == 0

assert resumed["history"] == history

assert resumed["best_refs"] == best_refs

second = run_toy_epoch(

    model2,

    opt2,

    sched2,

    scaler2,

    resumed["epoch"] + 1
)

for key, value in model2.state_dict().items():

    assert torch.equal(

        value,

        continuous_state[key]

    ), key

for key in [

    "loss",

    "classification_loss",

    "consistency_loss",

    "clean_nll",

    "challenge_nll"
]:

    assert second[key] == continuous[key]

assert opt2.param_groups[0]["lr"] == (

    opt.param_groups[0]["lr"]
)

assert sched2.state_dict() == (

    sched.state_dict()
)

print("Model state recovery: PASS")
print("Optimizer state recovery: PASS")
print("Scheduler state recovery: PASS")
print("RNG state recovery: PASS")
print("Exact synthetic CPU epoch replay: PASS")

# ============================================================
# 8. Reject mismatched resume configuration
# ============================================================

wrong_config = dict(toy_config)

wrong_config["seed"] = 123

rejected = False

try:

    trainer.resume_checkpoint(

        toy_dir,

        model2,

        opt2,

        sched2,

        scaler2,

        wrong_config
    )

except AssertionError:

    rejected = True

assert rejected

print("Mismatched checkpoint configuration rejected: PASS")

# ============================================================
# 9. Provisional experimental configuration
# ============================================================

candidate_config = {

    "project": "BI-EDE",

    "status": "provisional_not_frozen",

    "backbones": list(
        trainer.BACKBONES
    ),

    "seeds": [42, 123, 2026],

    "optimizer": "AdamW",

    "backbone_lr_candidate": 1e-4,

    "head_lr_candidate": 1e-3,

    "weight_decay_candidate": 1e-4,

    "scheduler_candidate": "cosine_annealing",

    "max_epochs_candidate": 30,

    "patience_candidate": 7,

    "min_delta_candidate": 1e-4,

    "batch_size_candidate": 16,

    "resolution_candidates": [

        224, 320, 384
    ],

    "lambda_js_candidates": [

        0.1, 0.5, 1.0
    ],

    "class_weights": weights.tolist(),

    "early_stop_monitor": (

        "clean_and_challenge_selection_nll"
    ),

    "checkpoint_selection": {

        "primary": "minimum_challenge_nll",

        "sensitivity": "minimum_clean_nll",

        "ties": "earlier_epoch"
    },

    "js_reduction": "masked_full_batch_mean",

    "source_manifest_sha256": sha(
        DATA / "manifest.csv"
    ),

    "policy_manifest_sha256": sha(
        policy_path
    ),

    "paired_pipeline_sha256": sha(
        paired_path
    ),

    "trainer_sha256": sha(
        trainer_path
    ),

    "definitive_training_authorized": False,

    "final_resolution_frozen": False,

    "final_hyperparameters_frozen": False
}

(OUT / "candidate_training_config.json").write_text(

    json.dumps(
        candidate_config,
        indent=4
    )
)

# ============================================================
# 10. Execution report
# ============================================================

report = {

    "cell": 87,

    "run_id": RUN,

    "architecture_tests_passed": 3,

    "architecture_test_weights": "random_only",

    "pretrained_weight_loading_tested": False,

    "synthetic_training_test_passed": True,

    "dual_checkpoint_selection_passed": True,

    "early_stopping_test_passed": True,

    "synthetic_epoch_resume_passed": True,

    "configuration_mismatch_rejection_passed": True,

    "clean_validation_unit_test_passed": True,

    "challenge_validation_unit_test_passed": True,

    "actual_gpu_training_tested": False,

    "amp_gpu_tested": False,

    "real_data_trainer_integration_tested": False,

    "research_training_images_used": 0,

    "definitive_runs_completed": 0,

    "supervisor_approval_amendment10_verified": False,

    "definitive_training_authorized": False,

    "test_data_access": "locked",

    "python": platform.python_version(),

    "torch": str(torch.__version__),

    "torchvision": str(torchvision.__version__),

    "device": "cpu"
}

(OUT / "trainer_preparation_report.json").write_text(

    json.dumps(report, indent=4)
)

# ============================================================
# 11. Verified portable backup
# ============================================================

artifacts = {

    str(p.relative_to(OUT)): sha(p)

    for p in OUT.rglob("*")

    if p.is_file()
}

(OUT / "checkpoint.json").write_text(

    json.dumps(
        {"artifacts": artifacts},
        indent=4
    )
)

backup = WORK / (

    f"BI-EDE_Cell87_Trainer_{RUN}.zip"
)

with zipfile.ZipFile(

    backup,

    "x",

    zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():

            z.write(

                p,

                str(p.relative_to(OUT))
            )

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for name, expected in artifacts.items():

        assert hashlib.sha256(

            z.read(name)

        ).hexdigest() == expected

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 87 COMPLETE")
print("REUSABLE TRAINER CORE: READY")
print("MODEL ARCHITECTURE TESTS: PASS")
print("SYNTHETIC TRAINING TEST: PASS")
print("DUAL CHECKPOINT SYSTEM: PASS")
print("SYNTHETIC RESUME VERIFICATION: PASS")
print("GPU INTEGRATION: PENDING")
print("DEFINITIVE RUNS COMPLETED: 0/30")
print("TEST DATA: LOCKED")
