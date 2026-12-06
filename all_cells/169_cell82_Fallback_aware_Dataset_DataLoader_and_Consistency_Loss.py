# ============================================================
# BI-EDE | Stage 02 | Scientific Cell 82
# Fallback-aware Dataset, DataLoader and Consistency Loss
# ============================================================

import json
import math
import hashlib
import zipfile
import importlib.util
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import DataLoader
from datetime import datetime, timezone

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")
DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Stage02"

POLICY = ROOT / (
    "fallback_policy/20261130T090116_556878Z"
)

BG = ROOT / (
    "background_banks/20261130T065405_677016Z/development"
)

AUG = ROOT / (
    "augmentation_pilot/20261130T070954_016438Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "fallback_dataset_pipeline" / RUN

SIZE = 320
SEED = 42

def sha(p):
    h = hashlib.sha256()

    with open(p, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Verify existing evidence and data isolation
# ============================================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted input"

backup81 = WORK / (
    "BI-EDE_Cell81_20261130T090116_556878Z.zip"
)

assert sha(backup81) == (
    "1c7d409e669ace820f853e2db7927ff67bd120a65deddd680a4f3179c88ec364"
)

checkpoint = json.loads(
    (POLICY / "checkpoint.json").read_text()
)

for name, expected in checkpoint["artifacts"].items():

    assert sha(POLICY / name) == expected, name

aug_backup = WORK / (
    "BI-EDE_Cell68_20261130T070954_016438Z.zip"
)

assert sha(aug_backup) == (
    "9868daded5ee78d3517f122adfe6e0631ccff9d3e85e4cc1facbe37a67abc1ec"
)

aug_config = json.loads(
    (AUG / "augmentation_candidate_config.json").read_text()
)

aug_path = AUG / "augmentation_candidate.py"

assert sha(aug_path) == aug_config["module_sha256"]

bg_backup = WORK / (
    "BI-EDE_Development_BG_20261130T065405_677016Z.zip"
)

assert sha(bg_backup) == (
    "2ee26dac7ff09f9bdb88e3c2370a5ee3b3bccc4f11e1129fe0513a6a268e5dcd"
)

bg_manifest = BG / "background_bank_manifest.csv"

with zipfile.ZipFile(bg_backup) as z:

    matches = [
        n for n in z.namelist()
        if Path(n).name == bg_manifest.name
    ]

    assert len(matches) == 1

    assert hashlib.sha256(
        z.read(matches[0])
    ).hexdigest() == sha(bg_manifest)

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

# ============================================================
# 2. Prepare complete training population
# ============================================================

policy = pd.read_csv(
    POLICY / "mask_fallback_manifest.csv",
    keep_default_na=False
)

assert len(policy) == 2504
assert policy["file_id"].is_unique

original = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[original.columns],
    original
)

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

assert policy[
    "background_randomization_eligible"
].isin([True, False]).all()

train = policy.loc[
    policy["proposed_split"].eq("train")
].copy().reset_index(drop=True)

assert len(train) == 1823

assert train["class_id"].value_counts().to_dict() == {
    0: 802,
    1: 258,
    2: 763
}

assert train[
    "background_randomization_eligible"
].sum() == 1641

assert (
    ~train["background_randomization_eligible"]
).sum() == 182

assert policy.loc[
    ~policy["background_randomization_eligible"],
    "selected_mask_relative_path"
].eq("").all()

weights = torch.tensor(
    [
        len(train) / (
            3 * train["class_id"].eq(c).sum()
        )
        for c in range(3)
    ],
    dtype=torch.float32
)

banks = pd.read_csv(bg_manifest)

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values("asset_id").reset_index(drop=True)

assert len(train_bg) == 192
assert train_bg["asset_id"].is_unique
assert train_bg["class_assignment"].eq("none").all()

assert train_bg["family"].value_counts().to_dict() == {
    "neutral": 64,
    "soil": 64,
    "vegetation": 64
}

for r in train_bg.itertuples(index=False):

    assert sha(BG / r.relative_path) == r.sha256

print("Source group isolation: PASS")
print("Training population: 1823")
print("Randomization eligible: 1641")
print("Standard fallback: 182")
print("Training backgrounds: 192/192 PASS")
print("Class weights:", weights.tolist())

OUT.mkdir(parents=True, exist_ok=False)

# ============================================================
# 3. Reusable fallback-aware pipeline
# ============================================================

pipeline_code = r'''

import hashlib
import math
import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset

def file_sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def stable_seed(seed, epoch, file_id, stream):

    raw = f"{seed}|{epoch}|{file_id}|{stream}".encode()

    return int.from_bytes(
        hashlib.sha256(raw).digest()[:8],
        "little"
    )

def load_rgb(path):

    with Image.open(path) as im:
        return ImageOps.exif_transpose(
            im
        ).convert("RGB")

def standard_view(image, mask, rng, size):

    rgb, transformed_mask, _ = shared_geometry(
        image, mask, rng, size
    )

    brightness = float(rng.uniform(0.90, 1.10))
    contrast = float(rng.uniform(0.90, 1.10))

    rgb = shared_photometric(
        rgb, brightness, contrast
    )

    return rgb, transformed_mask, brightness, contrast

def clean_view(image, size):

    ratio = size / max(image.size)

    shape = tuple(
        max(1, round(v * ratio))
        for v in image.size
    )

    resized = image.resize(
        shape, Image.Resampling.BILINEAR
    )

    canvas = Image.new(
        "RGB", (size, size), "white"
    )

    canvas.paste(
        resized,
        (
            (size - shape[0]) // 2,
            (size - shape[1]) // 2
        )
    )

    return normalize_imagenet(np.asarray(canvas))

class FallbackPairedDataset(Dataset):

    def __init__(
        self,
        frame,
        backgrounds,
        data_root,
        original_mask_root,
        policy_root,
        bg_root,
        regime,
        size=320,
        seed=42,
        verify_files=True
    ):

        assert regime in {"T1", "T2", "T3"}

        assert frame["proposed_split"].eq(
            "train"
        ).all()

        assert frame["file_id"].is_unique

        self.frame = frame.reset_index(drop=True)

        self.backgrounds = backgrounds.reset_index(
            drop=True
        )

        self.data_root = Path(data_root)
        self.original_mask_root = Path(original_mask_root)
        self.policy_root = Path(policy_root)
        self.bg_root = Path(bg_root)

        self.regime = regime
        self.size = size
        self.seed = seed
        self.epoch = 0

        self.verify_files = verify_files

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):

        r = self.frame.iloc[idx]

        fid = r["file_id"]

        src = self.data_root / r["relative_path"]

        if self.verify_files:
            assert file_sha(src) == r["sha256"]

        image = load_rgb(src)

        eligible = bool(
            r["background_randomization_eligible"]
        )

        randomized = (
            self.regime in {"T2", "T3"}
            and eligible
        )

        # Only randomized views may open a real mask.

        if randomized:

            if r["mask_storage"] == "cell81_bundle":

                mp = (
                    self.policy_root
                    / r["selected_mask_relative_path"]
                )

            elif r["mask_storage"] == "original_mask_recovery":

                mp = (
                    self.original_mask_root
                    / r["selected_mask_relative_path"]
                )

            else:
                raise RuntimeError("Invalid mask storage")

            if self.verify_files:

                assert file_sha(mp) == (
                    r["selected_mask_sha256"]
                )

            with Image.open(mp) as im:

                mask = im.convert("L")

            assert image.size == mask.size

        else:

            # Dummy mask solely for the geometry interface.
            # No segmentation is loaded or used.

            mask = Image.new("L", image.size, 0)

        # Identical View A across T1, T2 and T3.

        rng_a = np.random.default_rng(
            stable_seed(
                self.seed,
                self.epoch,
                fid,
                "view_a"
            )
        )

        a, m, brightness, contrast = standard_view(
            image, mask, rng_a, self.size
        )

        asset_id = "none"

        if randomized:

            assert m.any()
            assert not m.all()

            rng_bg = np.random.default_rng(
                stable_seed(
                    self.seed,
                    self.epoch,
                    fid,
                    "background"
                )
            )

            bg = self.backgrounds.iloc[
                int(rng_bg.integers(len(self.backgrounds)))
            ]

            assert bg["bank"] == "train"

            asset_id = bg["asset_id"]

            bp = self.bg_root / bg["relative_path"]

            if self.verify_files:
                assert file_sha(bp) == bg["sha256"]

            with Image.open(bp) as im:

                b = np.array(
                    ImageOps.fit(
                        im.convert("RGB"),
                        (self.size, self.size),
                        method=Image.Resampling.BILINEAR
                    )
                )

            b = shared_photometric(
                b, brightness, contrast
            )

            # Preserve transformed foreground exactly.

            b[m] = a[m]

            assert np.array_equal(a[m], b[m])

        else:

            # Standard View B is independent of View A.
            # Same policy as T1 for uncertain masks.

            rng_b = np.random.default_rng(
                stable_seed(
                    self.seed,
                    self.epoch,
                    fid,
                    "standard_view_b"
                )
            )

            b, _, _, _ = standard_view(
                image, mask, rng_b, self.size
            )

        return {

            "file_id": fid,
            "label": int(r["class_id"]),

            "view_a": torch.from_numpy(
                normalize_imagenet(a)
            ),

            "view_b": torch.from_numpy(
                normalize_imagenet(b)
            ),

            "mask_a": torch.from_numpy(m.copy()),

            "randomization_eligible": eligible,

            "background_randomized": randomized,

            "background_asset_id": asset_id,

            "fallback_used": (
                self.regime in {"T2", "T3"}
                and not eligible
            )
        }

class CleanDevelopmentDataset(Dataset):

    def __init__(self, frame, data_root, size=320):

        assert frame["proposed_split"].isin(
            ["selection", "fusion"]
        ).all()

        self.frame = frame.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.size = size

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):

        r = self.frame.iloc[idx]

        src = self.data_root / r["relative_path"]

        assert file_sha(src) == r["sha256"]

        return {
            "file_id": r["file_id"],
            "label": int(r["class_id"]),

            "image": torch.from_numpy(
                clean_view(load_rgb(src), self.size)
            )
        }

def js_per_image(logits_a, logits_b):

    # Explicit FP32, including when using AMP.

    assert logits_a.shape == logits_b.shape
    assert logits_a.ndim == 2

    log_a = F.log_softmax(
        logits_a.float(), dim=1
    )

    log_b = F.log_softmax(
        logits_b.float(), dim=1
    )

    log_m = torch.logaddexp(
        log_a, log_b
    ) - math.log(2.0)

    p_a = log_a.exp()
    p_b = log_b.exp()

    kl_a = (
        p_a * (log_a - log_m)
    ).sum(dim=1)

    kl_b = (
        p_b * (log_b - log_m)
    ).sum(dim=1)

    return 0.5 * (kl_a + kl_b)

def paired_forward(model, view_a, view_b):

    assert view_a.shape == view_b.shape

    n = view_a.shape[0]

    logits = model(
        torch.cat([view_a, view_b], dim=0)
    )

    assert logits.shape == (2 * n, 3)

    return logits[:n], logits[n:]

def paired_objective(
    logits_a,
    logits_b,
    labels,
    class_weights,
    background_randomized,
    regime,
    lambda_js=0.0
):

    assert regime in {"T1", "T2", "T3", "T4"}

    assert logits_a.shape == logits_b.shape

    assert labels.shape == (
        logits_a.shape[0],
    )

    assert lambda_js >= 0

    assert background_randomized.shape == labels.shape

    device = logits_a.device

    weights = class_weights.to(
        device=device,
        dtype=torch.float32
    )

    labels = labels.to(
        device=device,
        dtype=torch.long
    )

    ce_a = F.cross_entropy(
        logits_a.float(),
        labels,
        weight=weights
    )

    ce_b = F.cross_entropy(
        logits_b.float(),
        labels,
        weight=weights
    )

    classification = 0.5 * (ce_a + ce_b)

    js_vector = js_per_image(
        logits_a, logits_b
    )

    active = background_randomized.to(
        device=device,
        dtype=torch.bool
    )

    if regime != "T3":

        active = torch.zeros_like(active)

    # Amendment 10:
    # Zero JS contribution for fallback images.
    # Divide by full original-image batch size.

    js_masked = torch.where(
        active,
        js_vector,
        torch.zeros_like(js_vector)
    )

    consistency = js_masked.mean()

    total = classification + (
        lambda_js * consistency
        if regime == "T3"
        else 0.0
    )

    return {
        "total": total,
        "classification": classification,
        "ce_a": ce_a,
        "ce_b": ce_b,
        "consistency": consistency,
        "js_per_image": js_vector,
        "js_contribution": js_masked,
        "active_js_images": active.sum()
    }

'''

module_path = OUT / "fallback_dataset_pipeline.py"

module_path.write_text(
    aug_path.read_text() + "\n" + pipeline_code
)

spec = importlib.util.spec_from_file_location(
    "bi_ede_fallback_pipeline",
    module_path
)

pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)

# ============================================================
# 4. Build full datasets without starting training
# ============================================================

def make_dataset(frame, regime):

    return pipeline.FallbackPairedDataset(
        frame=frame,
        backgrounds=train_bg,
        data_root=DATA,
        original_mask_root=MASK_RUN,
        policy_root=POLICY,
        bg_root=BG,
        regime=regime,
        size=SIZE,
        seed=SEED
    )

full_datasets = {
    regime: make_dataset(train, regime)
    for regime in ["T1", "T2", "T3"]
}

assert all(
    len(ds) == 1823
    for ds in full_datasets.values()
)

print("\nFull training population retained: PASS")

# ============================================================
# 5. Stratified smoke-test sample
# ============================================================

sample_parts = []

for (cls, status), frame in train.groupby(
    ["class_id", "mask_qa_status"]
):

    # Prioritize corrected masks when available.

    part = frame.sort_values(
        ["selected_mask_version", "file_id"],
        ascending=[False, True]
    ).head(2)

    assert len(part) == 2

    sample_parts.append(part)

sample = pd.concat(
    sample_parts,
    ignore_index=True
)

assert len(sample) == 18
assert sample["file_id"].is_unique

assert sample["class_id"].value_counts().to_dict() == {
    0: 6,
    1: 6,
    2: 6
}

assert sample[
    "background_randomization_eligible"
].sum() == 12

print("\nSMOKE TEST SAMPLE")

print(
    sample.groupby(
        ["canonical_label", "mask_qa_status"]
    ).size().to_string()
)

datasets = {
    regime: make_dataset(sample, regime)
    for regime in ["T1", "T2", "T3"]
}

loaders = {
    regime: DataLoader(
        ds,
        batch_size=6,
        shuffle=False,
        num_workers=0
    )
    for regime, ds in datasets.items()
}

records = []

for b1, b2, b3 in zip(
    loaders["T1"],
    loaders["T2"],
    loaders["T3"]
):

    assert (
        b1["file_id"]
        == b2["file_id"]
        == b3["file_id"]
    )

    assert torch.equal(
        b1["label"], b2["label"]
    )

    assert torch.equal(
        b2["label"], b3["label"]
    )

    assert torch.equal(
        b1["view_a"], b2["view_a"]
    )

    assert torch.equal(
        b2["view_a"], b3["view_a"]
    )

    assert torch.equal(
        b2["view_b"], b3["view_b"]
    )

    assert not b1["background_randomized"].any()

    assert torch.equal(
        b2["background_randomized"],
        b2["randomization_eligible"]
    )

    assert torch.equal(
        b2["background_randomized"],
        b3["background_randomized"]
    )

    assert (
        b2["background_asset_id"]
        == b3["background_asset_id"]
    )

    for batch in [b1, b2, b3]:

        for key in ["view_a", "view_b"]:

            assert batch[key].shape == (
                6, 3, SIZE, SIZE
            )

            assert batch[key].dtype == torch.float32

            assert torch.isfinite(batch[key]).all()

    for i, fid in enumerate(b2["file_id"]):

        eligible = bool(
            b2["randomization_eligible"][i]
        )

        if eligible:

            m = b2["mask_a"][i]

            assert m.any()
            assert not m.all()

            assert torch.equal(
                b2["view_a"][i][:, m],
                b2["view_b"][i][:, m]
            )

            assert b2[
                "background_asset_id"
            ][i] != "none"

            assert not b2["fallback_used"][i]

        else:

            assert b2["fallback_used"][i]

            assert not b2["mask_a"][i].any()

            assert b2[
                "background_asset_id"
            ][i] == "none"

            assert torch.equal(
                b1["view_b"][i],
                b2["view_b"][i]
            )

        records.append({
            "file_id": fid,
            "class_id": int(b2["label"][i]),
            "randomization_eligible": eligible,
            "shared_view_a_pass": True,
            "t2_t3_identical_pass": True,
            "foreground_or_fallback_pass": True
        })

assert len(records) == 18

print("\nDATALOADER QA")
print("Cross-regime View A equality: 18/18 PASS")
print("T2/T3 identical paired policy: 18/18 PASS")
print("Eligible foreground preservation: 12/12 PASS")
print("Uncertain standard fallback: 6/6 PASS")
print("Mask-free fallback: 6/6 PASS")
print("Label alignment: PASS")
print("Tensor shapes and finite values: PASS")

# ============================================================
# 6. Reproducibility
# ============================================================

ds = datasets["T2"]

for i in range(len(ds)):

    first = ds[i]
    repeated = ds[i]

    assert torch.equal(
        first["view_a"],
        repeated["view_a"]
    )

    assert torch.equal(
        first["view_b"],
        repeated["view_b"]
    )

    assert (
        first["background_asset_id"]
        == repeated["background_asset_id"]
    )

ds.set_epoch(1)

changed = 0

for i in range(len(ds)):

    newer = ds[i]

    ds.set_epoch(0)
    older = ds[i]
    ds.set_epoch(1)

    changed += int(
        not torch.equal(
            newer["view_a"],
            older["view_a"]
        )
    )

ds.set_epoch(0)

assert changed > 0

print("Deterministic replay: 18/18 PASS")
print("Epoch-dependent View A:", changed, "/18")

# ============================================================
# 7. Complete clean validation datasets
# ============================================================

clean_results = []

for partition, expected_count in [
    ("selection", 445),
    ("fusion", 236)
]:

    frame = policy.loc[
        policy["proposed_split"].eq(partition)
    ]

    assert len(frame) == expected_count

    full_clean = pipeline.CleanDevelopmentDataset(
        frame, DATA, SIZE
    )

    assert len(full_clean) == expected_count

    # Test both eligible and fallback images.

    selected = frame.groupby(
        [
            "class_id",
            "background_randomization_eligible"
        ],
        group_keys=False
    ).head(1)

    assert len(selected) == 6

    clean_ds = pipeline.CleanDevelopmentDataset(
        selected, DATA, SIZE
    )

    loader = DataLoader(
        clean_ds,
        batch_size=6,
        shuffle=False,
        num_workers=0
    )

    first = next(iter(loader))
    repeated = next(iter(loader))

    assert torch.equal(
        first["image"], repeated["image"]
    )

    assert first["image"].shape == (
        6, 3, SIZE, SIZE
    )

    assert torch.isfinite(first["image"]).all()

    clean_results.append({
        "partition": partition,
        "population": expected_count,
        "tested_images": 6,
        "deterministic": True,
        "mask_free": True
    })

    print(
        f"Clean {partition}: "
        f"{expected_count} retained; smoke test PASS"
    )

# ============================================================
# 8. Synthetic JS and classification loss tests
# ============================================================

# Synthetic logits are mathematical unit-test inputs.
# They are NOT trained model predictions.

a = torch.tensor([
    [2.0, 0.0, -1.0],
    [1.0, -1.0, 2.0],
    [-2.0, 2.0, 0.5],
    [3.0, 0.0, -1.0]
], requires_grad=True)

b = torch.tensor([
    [-1.0, 2.0, 0.0],
    [1.0, -1.0, 2.0],
    [2.0, -2.0, 0.5],
    [-1.0, 3.0, 0.0]
], requires_grad=True)

labels = torch.tensor(
    [0, 2, 1, 0],
    dtype=torch.long
)

active = torch.tensor([
    True, False, True, False
])

js_same = pipeline.js_per_image(a, a)
js_ab = pipeline.js_per_image(a, b)
js_ba = pipeline.js_per_image(b, a)

assert torch.allclose(
    js_same,
    torch.zeros_like(js_same),
    atol=1e-6
)

assert torch.allclose(
    js_ab, js_ba,
    atol=1e-6
)

assert (js_ab >= -1e-6).all()

assert (
    js_ab <= math.log(2.0) + 1e-6
).all()

assert js_ab[0] > 0
assert js_ab[2] > 0

# Lambda 0.5 is used ONLY for the numerical test.
# It is not the final experimental hyperparameter.

t1 = pipeline.paired_objective(
    a, b, labels, weights,
    active, "T1", 0.5
)

t2 = pipeline.paired_objective(
    a, b, labels, weights,
    active, "T2", 0.5
)

t3 = pipeline.paired_objective(
    a, b, labels, weights,
    active, "T3", 0.5
)

t4 = pipeline.paired_objective(
    a, b, labels, weights,
    active, "T4", 0.5
)

expected_ce = 0.5 * (
    F.cross_entropy(a, labels, weight=weights)
    + F.cross_entropy(b, labels, weight=weights)
)

assert torch.allclose(
    t3["classification"],
    expected_ce
)

for result in [t1, t2, t4]:

    assert result["consistency"].item() == 0

    assert torch.allclose(
        result["total"], expected_ce
    )

assert t3["active_js_images"].item() == 2

assert torch.equal(
    t3["js_contribution"][~active],
    torch.zeros(2)
)

expected_js = js_ab[active].sum() / len(labels)

assert torch.allclose(
    t3["consistency"], expected_js
)

assert torch.allclose(
    t3["total"],
    expected_ce + 0.5 * expected_js
)

# Test JS-only gradient masking.

grad_js_a, grad_js_b = torch.autograd.grad(
    t3["consistency"],
    [a, b],
    retain_graph=True
)

assert torch.equal(
    grad_js_a[~active],
    torch.zeros_like(grad_js_a[~active])
)

assert torch.equal(
    grad_js_b[~active],
    torch.zeros_like(grad_js_b[~active])
)

assert grad_js_a[active].abs().sum() > 0
assert grad_js_b[active].abs().sum() > 0

# All-fallback batches must have zero consistency loss.

all_fallback = pipeline.paired_objective(
    a, b, labels, weights,
    torch.zeros_like(active),
    "T3", 0.5
)

assert all_fallback[
    "consistency"
].item() == 0.0

assert torch.allclose(
    all_fallback["total"],
    expected_ce
)

# Both views retain classification supervision.

t3["total"].backward()

assert torch.isfinite(a.grad).all()
assert torch.isfinite(b.grad).all()

assert a.grad.abs().sum(dim=1).gt(0).all()
assert b.grad.abs().sum(dim=1).gt(0).all()

# Check concatenated forward split.

x, y = pipeline.paired_forward(
    torch.nn.Identity(),
    a.detach(),
    b.detach()
)

assert torch.equal(x, a.detach())
assert torch.equal(y, b.detach())

print("\nLOSS UNIT TESTS")
print("Identical distributions JS = 0: PASS")
print("JS symmetry: PASS")
print("JS nonnegative and bounded: PASS")
print("Weighted CE on both views: PASS")
print("T1/T2/T4 consistency disabled: PASS")
print("T3 eligible-only JS: PASS")
print("Full-batch JS reduction: PASS")
print("Fallback JS gradients zero: PASS")
print("All-fallback batch: PASS")
print("Both-view classification gradients: PASS")
print("Concatenated forward policy: PASS")
print("Finite gradients: PASS")

print("\nSYNTHETIC LOSS VALUES")
print("Mean weighted CE:", expected_ce.item())
print("Masked JS:", expected_js.item())
print("T2 total:", t2["total"].item())
print("T3 total:", t3["total"].item())

# ============================================================
# 9. Record scientific limitations
# ============================================================

coverage = pd.read_csv(
    POLICY / "validation_coverage.csv"
)

below_previous_minimum = coverage.loc[
    (
        coverage["proposed_split"].eq("selection")
        & coverage["challenge_images"].lt(60)
    )
    |
    (
        coverage["proposed_split"].eq("fusion")
        & coverage["challenge_images"].lt(30)
    )
]

print("\nCHALLENGE COVERAGE LIMITATIONS")

print(
    below_previous_minimum.to_string(index=False)
)

pd.DataFrame(records).to_csv(
    OUT / "fallback_dataloader_tests.csv",
    index=False
)

pd.DataFrame(clean_results).to_csv(
    OUT / "clean_validation_tests.csv",
    index=False
)

below_previous_minimum.to_csv(
    OUT / "challenge_coverage_limitations.csv",
    index=False
)

config = {
    "cell": 82,
    "run_id": RUN,

    "training_population": 1823,
    "training_randomization_eligible": 1641,
    "training_fallback": 182,

    "paired_smoke_test_images": 18,
    "randomized_smoke_test_images": 12,
    "fallback_smoke_test_images": 6,
    "clean_smoke_test_images": 12,

    "resolution_tested": SIZE,
    "final_resolution_frozen": False,

    "class_weights": weights.tolist(),

    "js_reduction": "masked_full_batch_mean",
    "lambda_used_for_unit_test": 0.5,
    "final_lambda_selected": False,

    "paired_dataloader_smoke_test_passed": True,
    "loss_unit_tests_passed": True,

    "full_population_iteration_completed": False,
    "full_challenge_pipeline_validation_pending": True,

    "residual_mask_halo_limitation": True,
    "ground_truth_segmentation_available": False,

    "original_scientific_quality_gate_passed": False,
    "definitive_training_authorized": False,

    "model_training_performed": False,
    "test_images_opened": 0,

    "parent_policy_sha256": sha(
        POLICY / "mask_fallback_manifest.csv"
    ),

    "augmentation_module_sha256": sha(aug_path),
    "background_manifest_sha256": sha(bg_manifest),
    "pipeline_module_sha256": sha(module_path)
}

(OUT / "pipeline_tests.json").write_text(
    json.dumps(config, indent=4)
)

# ============================================================
# 10. Immediate recovery backup
# ============================================================

artifacts = {
    p.name: sha(p)
    for p in OUT.iterdir()
    if p.is_file()
}

(OUT / "checkpoint.json").write_text(
    json.dumps(
        {"artifacts": artifacts},
        indent=4
    )
)

backup = WORK / f"BI-EDE_Cell82_{RUN}.zip"

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):

        if p.is_file():

            z.write(p, p.name)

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

print("\nSTATUS: CELL 82 COMPLETE")
print("FALLBACK DATALOADER SMOKE TEST: PASS")
print("PAIRED CLASSIFICATION LOSS: PASS")
print("MASKED JS CONSISTENCY LOSS: PASS")
print("CLEAN VALIDATION: PASS")
print("FULL CHALLENGE VALIDATION: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
