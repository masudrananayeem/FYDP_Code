
# BI-EDE | Stage 02 | Scientific Cell 69
# PyTorch Dataset and DataLoader Smoke Test

import json
import hashlib
import zipfile
import importlib.util
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from datetime import datetime, timezone

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
QA = ROOT / "visual_mask_qa"

BG = ROOT / (
    "background_banks/"
    "20261130T065405_677016Z/development"
)

AUG = ROOT / (
    "augmentation_pilot/20261130T070954_016438Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "dataset_pipeline" / RUN

SIZE = 320
SEED = 42
BATCH_SIZE = 3

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Verify existing evidence
# ==========================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted dataset"

config = json.loads(
    (AUG / "augmentation_candidate_config.json")
    .read_text()
)

aug_path = AUG / "augmentation_candidate.py"
pilot_path = AUG / "augmentation_pilot_results.csv"
weights_path = AUG / "class_weights.csv"

assert sha(aug_path) == config["module_sha256"]
assert sha(pilot_path) == config["results_sha256"]
assert sha(weights_path) == config["class_weights_sha256"]

qa_config = json.loads(
    (QA / "cell64_checkpoint.json").read_text()
)

decision_path = QA / "mask_review_decisions.csv"

assert sha(decision_path) == qa_config["decision_sha256"]

report = json.loads(
    (MASK_RUN / "mask_generation_report.json")
    .read_text()
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

assert sha(DATA / "manifest.csv") == report[
    "development_manifest_sha256"
]

manifest = pd.read_csv(DATA / "manifest.csv")
queue = pd.read_csv(queue_path)
decisions = pd.read_csv(decision_path)
pilot = pd.read_csv(pilot_path)

assert len(manifest) == 2504
assert manifest["file_id"].is_unique
assert queue["file_id"].is_unique
assert decisions["file_id"].is_unique

assert set(manifest["proposed_split"]) == {
    "train", "selection", "fusion"
}

assert manifest.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

print("Previous evidence: PASS")
print("Source group isolation: PASS")
print("Development-only isolation: PASS")
print("PyTorch:", torch.__version__)

OUT.mkdir(parents=True, exist_ok=False)

# ==========================================
# 2. Prepare pilot and background metadata
# ==========================================

sample = manifest.merge(
    queue[["file_id", "mask_path", "mask_sha256"]],
    on="file_id",
    validate="one_to_one"
).merge(
    decisions[["file_id", "decision"]],
    on="file_id",
    validate="one_to_one"
)

sample = sample.loc[
    sample["file_id"].isin(pilot["file_id"])
].sort_values(
    ["class_id", "file_id"]
).reset_index(drop=True)

assert len(sample) == 9
assert sample["decision"].eq("A").all()
assert sample["proposed_split"].eq("train").all()

assert sample["class_id"].value_counts().to_dict() == {
    0: 3, 1: 3, 2: 3
}

banks = pd.read_csv(
    BG / "background_bank_manifest.csv"
)

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values("asset_id").reset_index(drop=True)

assert len(train_bg) == 192
assert train_bg["asset_id"].is_unique
assert train_bg["class_assignment"].eq("none").all()

for r in train_bg.itertuples(index=False):
    assert sha(BG / r.relative_path) == r.sha256

print("Approved pilot images: 9")
print("Training background assets: 192/192 verified")

# ==========================================
# 3. Reusable provisional Dataset module
# ==========================================

pipeline_code = r'''

import hashlib
import torch

from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image, ImageOps

def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stable_seed(seed, epoch, file_id, stream):

    raw = (
        f"{seed}|{epoch}|{file_id}|{stream}"
    ).encode()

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

class PilotPairedDataset(Dataset):

    # Deliberately restricted to accepted pilot masks.
    # Not authorized for definitive training.

    def __init__(
        self, frame, backgrounds,
        data_root, mask_root, bg_root,
        regime, size=320, seed=42
    ):

        assert regime in {"T1", "T2", "T3"}
        assert frame["proposed_split"].eq("train").all()
        assert frame["decision"].eq("A").all()

        self.frame = frame.reset_index(drop=True)
        self.backgrounds = backgrounds.reset_index(drop=True)

        self.data_root = Path(data_root)
        self.mask_root = Path(mask_root)
        self.bg_root = Path(bg_root)

        self.regime = regime
        self.size = size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):

        r = self.frame.iloc[idx]
        fid = r["file_id"]

        src = self.data_root / r["relative_path"]
        mp = self.mask_root / r["mask_path"]

        assert file_sha(src) == r["sha256"]
        assert file_sha(mp) == r["mask_sha256"]

        image = load_rgb(src)

        with Image.open(mp) as im:
            mask = im.convert("L")

        assert image.size == mask.size

        # View A shared across all regimes.

        rng_a = np.random.default_rng(
            stable_seed(
                self.seed, self.epoch, fid, "view_a"
            )
        )

        a, m, brightness, contrast = standard_view(
            image, mask, rng_a, self.size
        )

        assert m.any() and not m.all()

        asset_id = "none"

        if self.regime == "T1":

            # Second independently augmented standard view.

            rng_b = np.random.default_rng(
                stable_seed(
                    self.seed, self.epoch, fid,
                    "standard_view_b"
                )
            )

            b, _, _, _ = standard_view(
                image, mask, rng_b, self.size
            )

        else:

            # Identical background policy for T2 and T3.
            # Neither label nor regime enters the seed.

            rng_bg = np.random.default_rng(
                stable_seed(
                    self.seed, self.epoch, fid,
                    "background"
                )
            )

            bg = self.backgrounds.iloc[
                int(rng_bg.integers(len(self.backgrounds)))
            ]

            asset_id = bg["asset_id"]

            bp = self.bg_root / bg["relative_path"]

            assert file_sha(bp) == bg["sha256"]
            assert bg["bank"] == "train"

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

            # Copy the transformed foreground exactly.
            b[m] = a[m]

            assert np.array_equal(a[m], b[m])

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
            "background_asset_id": asset_id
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
'''

module_path = OUT / "dataset_pipeline.py"

module_path.write_text(
    aug_path.read_text() + "\n" + pipeline_code
)

spec = importlib.util.spec_from_file_location(
    "bi_ede_pipeline", module_path
)

pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)

# ==========================================
# 4. Test actual paired DataLoader batches
# ==========================================

datasets = {}

for regime in ["T1", "T2", "T3"]:

    datasets[regime] = pipeline.PilotPairedDataset(
        sample,
        train_bg,
        DATA,
        MASK_RUN,
        BG,
        regime=regime,
        size=SIZE,
        seed=SEED
    )

loaders = {
    k: DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    for k, ds in datasets.items()
}

records = []

for b1, b2, b3 in zip(
    loaders["T1"],
    loaders["T2"],
    loaders["T3"]
):

    assert b1["file_id"] == b2["file_id"] == b3["file_id"]

    assert torch.equal(b1["label"], b2["label"])
    assert torch.equal(b2["label"], b3["label"])

    assert torch.equal(b1["view_a"], b2["view_a"])
    assert torch.equal(b2["view_a"], b3["view_a"])
    assert torch.equal(b2["view_b"], b3["view_b"])

    assert (
        b2["background_asset_id"]
        == b3["background_asset_id"]
    )

    for regime, batch in [
        ("T1", b1), ("T2", b2), ("T3", b3)
    ]:

        for key in ["view_a", "view_b"]:

            tensor = batch[key]

            assert tuple(tensor.shape) == (
                BATCH_SIZE, 3, SIZE, SIZE
            )

            assert tensor.dtype == torch.float32
            assert torch.isfinite(tensor).all()

        assert batch["label"].dtype == torch.int64

        assert batch["mask_a"].dtype == torch.bool

        assert tuple(batch["mask_a"].shape) == (
            BATCH_SIZE, SIZE, SIZE
        )

        mask = batch["mask_a"].unsqueeze(1).expand_as(
            batch["view_a"]
        )

        if regime in ["T2", "T3"]:

            assert torch.equal(
                batch["view_a"][mask],
                batch["view_b"][mask]
            )

            assert torch.any(
                batch["view_a"][~mask]
                != batch["view_b"][~mask]
            )

        else:
            assert all(
                x == "none"
                for x in batch["background_asset_id"]
            )

        records.append({
            "regime": regime,
            "batch_images": len(batch["file_id"]),
            "tensor_shape": str(
                tuple(batch["view_a"].shape)
            ),
            "labels": batch["label"].tolist(),
            "finite": True,
            "class_alignment": True
        })

assert len(records) == 9

print("\nPAIRED DATALOADER QA")
print("Batch shape:", (3, 3, SIZE, SIZE))
print("T1 standard views: PASS")
print("T2 foreground equality: PASS")
print("T3 foreground equality: PASS")
print("T2/T3 identical data policy: PASS")
print("Cross-regime View A equality: PASS")
print("Canonical labels aligned: PASS")
print("Finite tensors: PASS")

# ==========================================
# 5. Reproducibility and epoch variation
# ==========================================

ds = datasets["T2"]

ds.set_epoch(0)

first = ds[0]
repeat = ds[0]

assert torch.equal(
    first["view_a"], repeat["view_a"]
)

assert torch.equal(
    first["view_b"], repeat["view_b"]
)

ds.set_epoch(1)

next_epoch = ds[0]

assert not torch.equal(
    first["view_a"], next_epoch["view_a"]
)

ds.set_epoch(0)

assert torch.equal(
    first["view_b"], ds[0]["view_b"]
)

print("Same seed/epoch reproducibility: PASS")
print("Epoch-dependent augmentation: PASS")

# ==========================================
# 6. Clean validation smoke test
# ==========================================

clean_records = []

for partition in ["selection", "fusion"]:

    clean_sample = (
        manifest.loc[
            manifest["proposed_split"].eq(partition)
        ].sort_values("file_id")
        .groupby("class_id", group_keys=False)
        .head(1)
    )

    assert len(clean_sample) == 3

    clean_ds = pipeline.CleanDevelopmentDataset(
        clean_sample, DATA, SIZE
    )

    loader = DataLoader(
        clean_ds,
        batch_size=3,
        shuffle=False,
        num_workers=0
    )

    batch = next(iter(loader))
    repeat = next(iter(loader))

    assert tuple(batch["image"].shape) == (
        3, 3, SIZE, SIZE
    )

    assert torch.isfinite(batch["image"]).all()

    assert torch.equal(
        batch["image"], repeat["image"]
    )

    assert sorted(batch["label"].tolist()) == [
        0, 1, 2
    ]

    clean_records.append({
        "partition": partition,
        "images": 3,
        "deterministic": True,
        "finite": True,
        "mask_required": False
    })

    print(f"Clean {partition}: PASS")

# ==========================================
# 7. Actual batch preview
# ==========================================

def tensor_to_image(tensor):

    x = tensor.detach().cpu().numpy()

    x = (
        x.transpose(1, 2, 0)
        * pipeline.IMAGENET_STD
        + pipeline.IMAGENET_MEAN
    )

    return Image.fromarray(
        np.clip(
            np.rint(x * 255), 0, 255
        ).astype(np.uint8)
    )

sheet = Image.new(
    "RGB", (990, 1050), "#eeeeee"
)

draw = ImageDraw.Draw(sheet)

# One training example per class.

for row, idx in enumerate([0, 3, 6]):

    t1 = datasets["T1"][idx]
    t2 = datasets["T2"][idx]

    draw.text(
        (5, row * 350 + 5),
        f"{t1['file_id']} | Label {t1['label']}",
        fill="black"
    )

    for col, (tensor, name) in enumerate([
        (t1["view_a"], "Shared view A"),
        (t1["view_b"], "T1 standard B"),
        (t2["view_b"], "T2/T3 randomized B")
    ]):

        x = col * 330 + 5
        y = row * 350

        draw.text(
            (x, y + 20), name, fill="black"
        )

        sheet.paste(
            tensor_to_image(tensor),
            (x, y + 30)
        )

sheet.save(OUT / "actual_batch_preview.png")

# ==========================================
# 8. Save tests and recovery backup
# ==========================================

pd.DataFrame(records).to_csv(
    OUT / "paired_loader_tests.csv", index=False
)

pd.DataFrame(clean_records).to_csv(
    OUT / "clean_loader_tests.csv", index=False
)

summary = {
    "cell": 69,
    "run_id": RUN,
    "pilot_only": True,
    "paired_training_images": 9,
    "clean_validation_images": 6,
    "regimes_tested": ["T1", "T2", "T3"],
    "t4_tested": False,
    "resolution": SIZE,
    "batch_size": BATCH_SIZE,
    "num_workers": 0,
    "paired_loader_tests_pass": True,
    "clean_loader_tests_pass": True,
    "reproducibility_pass": True,
    "epoch_variation_pass": True,
    "class_weights": config["ce_class_weights"],
    "pipeline_sha256": sha(module_path),
    "mask_qa_complete": False,
    "boundary_artifacts_unresolved": True,
    "final_pipeline_frozen": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "models_trained": 0,
    "target_images_opened": 0,
    "internal_test_images_opened": 0,
    "diagnostic_backgrounds_opened": 0,
    "torch_version": str(torch.__version__)
}

(OUT / "pipeline_tests.json").write_text(
    json.dumps(summary, indent=4)
)

(OUT / "class_weights.csv").write_bytes(
    weights_path.read_bytes()
)

backup = Path(
    f"/kaggle/working/BI-EDE_Cell69_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):
        if p.is_file():
            z.write(p, p.name)

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in OUT.iterdir():
        if p.is_file():

            assert hashlib.sha256(
                z.read(p.name)
            ).hexdigest() == sha(p)

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 69 COMPLETE")
print("PAIRED DATASET SMOKE TEST: PASS")
print("CLEAN VALIDATION SMOKE TEST: PASS")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
