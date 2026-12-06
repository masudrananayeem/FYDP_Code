# BI-EDE | Stage 02 | Scientific Cell 84
# Full Training Pipeline Verification + T4 Dataset

import json
import hashlib
import zipfile
import importlib.util
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from datetime import datetime, timezone

torch.set_num_threads(1)

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Stage02"

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")
DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

POLICY = ROOT / (
    "fallback_policy/20261130T090116_556878Z"
)

PIPE = ROOT / (
    "fallback_dataset_pipeline/20261130T090746_884525Z"
)

CHALLENGE = ROOT / (
    "full_challenge_validation/20261130T091419_110399Z"
)

T4 = ROOT / (
    "t4_strong_augmentation/20261130T072345_088431Z"
)

BG = ROOT / (
    "background_banks/20261130T065405_677016Z/development"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "full_training_verification" / RUN

SIZE = 320
SEED = 42
BATCH_SIZE = 16

def sha(p):

    h = hashlib.sha256()

    with open(p, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# ==========================================
# 1. Verify existing evidence
# ==========================================

backups = {
    "BI-EDE_Cell81_20261130T090116_556878Z.zip":
    "1c7d409e669ace820f853e2db7927ff67bd120a65deddd680a4f3179c88ec364",

    "BI-EDE_Cell82_20261130T090746_884525Z.zip":
    "41de9e8bb66ab4f258411c191f64ff4a0d2dcb5c00556a076c11c61284042c2d",

    "BI-EDE_Cell83_20261130T091419_110399Z.zip":
    "f36a4d9343f20a758b70bcbb1d8efb6f4ad2b80a674817a9c1a9e5d5f027802c",

    "BI-EDE_Cell71_20261130T072345_088431Z.zip":
    "4dd681c9f01640be98e9c47d31dcf1e3c087abad40f218fa851c8e2d0a4cdeae"
}

for name, expected in backups.items():

    assert sha(WORK / name) == expected, name

for folder in [POLICY, PIPE, CHALLENGE]:

    config = json.loads(
        (folder / "checkpoint.json").read_text()
    )

    for name, expected in config["artifacts"].items():

        assert sha(folder / name) == expected, name

t4_config = json.loads(
    (T4 / "t4_candidate_config.json").read_text()
)

t4_path = T4 / "t4_augmentation_candidate.py"

assert sha(t4_path) == t4_config["module_sha256"]

assert all(
    p.is_relative_to(DATA)
    or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted input"

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

# ==========================================
# 2. Import existing verified pipeline
# ==========================================

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module

pipeline = load_module(
    "bi_ede_fallback",
    PIPE / "fallback_dataset_pipeline.py"
)

policy = pd.read_csv(
    POLICY / "mask_fallback_manifest.csv",
    keep_default_na=False
)

source = pd.read_csv(
    DATA / "manifest.csv",
    keep_default_na=False
)

pd.testing.assert_frame_equal(
    policy[source.columns],
    source
)

assert len(policy) == 2504

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

train = policy.loc[
    policy["proposed_split"].eq("train")
].sort_values("file_id").reset_index(drop=True)

assert len(train) == 1823

assert train["class_id"].value_counts().to_dict() == {
    0: 802,
    1: 258,
    2: 763
}

assert train[
    "background_randomization_eligible"
].sum() == 1641

banks = pd.read_csv(
    BG / "background_bank_manifest.csv"
)

train_bg = banks.loc[
    banks["bank"].eq("train")
].sort_values("asset_id").reset_index(drop=True)

assert len(train_bg) == 192

for r in train_bg.itertuples(index=False):

    assert sha(BG / r.relative_path) == r.sha256

print("Source group isolation: PASS")
print("Training population:", len(train))

OUT.mkdir(parents=True, exist_ok=False)

# ==========================================
# 3. Implement reusable T4 Dataset
# ==========================================

adapter_code = r'''

import torch

from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset

class T4PairedDataset(Dataset):

    def __init__(
        self, frame, data_root,
        size=320, seed=42,
        verify_files=True
    ):

        assert frame["proposed_split"].eq(
            "train"
        ).all()

        assert frame["file_id"].is_unique

        self.frame = frame.reset_index(drop=True)
        self.data_root = Path(data_root)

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

        path = self.data_root / r["relative_path"]

        if self.verify_files:

            assert hashlib.sha256(
                path.read_bytes()
            ).hexdigest() == r["sha256"]

        with Image.open(path) as im:

            image = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        outputs = []
        params = []

        for view in ["A", "B"]:

            rng = np.random.default_rng(
                stable_seed(
                    self.seed,
                    self.epoch,
                    fid,
                    view
                )
            )

            rgb, p = strong_view(
                image, rng, self.size
            )

            outputs.append(
                torch.from_numpy(normalize(rgb))
            )

            params.append(p)

        return {

            "file_id": fid,

            "label": int(r["class_id"]),

            "view_a": outputs[0],
            "view_b": outputs[1],

            "background_randomized": False,

            "background_asset_id": "none",

            "fallback_used": False,

            "operations_a": (
                params[0]["selected_operations"]
            ),

            "operations_b": (
                params[1]["selected_operations"]
            ),

            "clipping_a": (
                params[0]["clipped_channel_fraction"]
            ),

            "clipping_b": (
                params[1]["clipped_channel_fraction"]
            )
        }

'''

t4_module_path = OUT / "t4_dataset_pipeline.py"

t4_module_path.write_text(
    t4_path.read_text() + "\n" + adapter_code
)

t4 = load_module(
    "bi_ede_t4_dataset",
    t4_module_path
)

def paired_dataset(frame, regime):

    return pipeline.FallbackPairedDataset(
        frame=frame,
        backgrounds=train_bg,
        data_root=DATA,
        original_mask_root=MASK_RUN,
        policy_root=POLICY,
        bg_root=BG,
        regime=regime,
        size=SIZE,
        seed=SEED,
        verify_files=True
    )

# ==========================================
# 4. Exhaustive T2 iteration
# T3 shares the same data-generation policy
# ==========================================

ds = paired_dataset(train, "T2")

loader = DataLoader(
    ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

records = []

seen = set()

print("\nFULL T2 PIPELINE VERIFICATION")

for batch in loader:

    a = batch["view_a"]
    b = batch["view_b"]

    n = len(batch["file_id"])

    assert a.shape == b.shape == (
        n, 3, SIZE, SIZE
    )

    assert a.dtype == b.dtype == torch.float32

    assert torch.isfinite(a).all()
    assert torch.isfinite(b).all()

    for i, fid in enumerate(batch["file_id"]):

        assert fid not in seen
        seen.add(fid)

        active = bool(
            batch["background_randomized"][i]
        )

        fallback = bool(
            batch["fallback_used"][i]
        )

        m = batch["mask_a"][i]

        assert active != fallback

        if active:

            assert m.any()
            assert not m.all()

            assert torch.equal(
                a[i][:, m],
                b[i][:, m]
            ), fid

            assert torch.any(
                a[i][:, ~m] != b[i][:, ~m]
            ), fid

            assert batch[
                "background_asset_id"
            ][i] != "none"

        else:

            assert not m.any()

            assert batch[
                "background_asset_id"
            ][i] == "none"

        records.append({

            "file_id": fid,

            "class_id": int(
                batch["label"][i]
            ),

            "background_randomized": active,

            "fallback_used": fallback,

            "background_asset_id": batch[
                "background_asset_id"
            ][i],

            "finite_tensors": True,

            "foreground_or_fallback_pass": True
        })

    if len(seen) % 256 == 0 or len(seen) == 1823:

        print(
            f"Verified T2 images: {len(seen)}/1823",
            flush=True
        )

results = pd.DataFrame(records)

assert len(results) == 1823

assert seen == set(train["file_id"])

assert results[
    "background_randomized"
].sum() == 1641

assert results[
    "fallback_used"
].sum() == 182

aligned = results.merge(
    train[[
        "file_id",
        "class_id",
        "background_randomization_eligible"
    ]],
    on="file_id",
    validate="one_to_one",
    suffixes=("_observed", "_expected")
)

assert aligned["class_id_observed"].eq(
    aligned["class_id_expected"]
).all()

assert aligned["background_randomized"].eq(
    aligned["background_randomization_eligible"]
).all()

results.to_csv(
    OUT / "full_t2_training_qa.csv",
    index=False
)

print("Full T2 image coverage: PASS")
print("Eligible foreground equality: 1641/1641 PASS")
print("Fallback execution: 182/182 PASS")
print("Training labels: PASS")

# ==========================================
# 5. Exhaustive T4 iteration
# ==========================================

# Source hashes were verified during the full T2 pass.

ds4 = t4.T4PairedDataset(
    train,
    DATA,
    size=SIZE,
    seed=SEED,
    verify_files=False
)

loader4 = DataLoader(
    ds4,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

t4_records = []
seen4 = set()

print("\nFULL T4 PIPELINE VERIFICATION")

for batch in loader4:

    a = batch["view_a"]
    b = batch["view_b"]

    n = len(batch["file_id"])

    assert a.shape == b.shape == (
        n, 3, SIZE, SIZE
    )

    assert a.dtype == b.dtype == torch.float32

    assert torch.isfinite(a).all()
    assert torch.isfinite(b).all()

    assert not batch[
        "background_randomized"
    ].any()

    assert all(
        x == "none"
        for x in batch["background_asset_id"]
    )

    for i, fid in enumerate(batch["file_id"]):

        assert fid not in seen4
        seen4.add(fid)

        for key in [
            "operations_a",
            "operations_b"
        ]:

            ops = batch[key][i].split("|")

            assert len(set(ops)) == 2

            assert set(ops).issubset(
                t4.OPERATIONS
            )

        t4_records.append({

            "file_id": fid,

            "class_id": int(
                batch["label"][i]
            ),

            "operations_a": batch[
                "operations_a"
            ][i],

            "operations_b": batch[
                "operations_b"
            ][i],

            "clipping_a": float(
                batch["clipping_a"][i]
            ),

            "clipping_b": float(
                batch["clipping_b"][i]
            ),

            "distinct_views": not torch.equal(
                a[i], b[i]
            ),

            "finite_tensors": True,

            "background_randomized": False
        })

    if len(seen4) % 256 == 0 or len(seen4) == 1823:

        print(
            f"Verified T4 images: {len(seen4)}/1823",
            flush=True
        )

t4_results = pd.DataFrame(t4_records)

assert len(t4_results) == 1823
assert seen4 == set(train["file_id"])

assert t4_results.set_index(
    "file_id"
)["class_id"].sort_index().equals(
    train.set_index(
        "file_id"
    )["class_id"].sort_index()
)

t4_results.to_csv(
    OUT / "full_t4_training_qa.csv",
    index=False
)

print("Full T4 image coverage: PASS")
print("T4 finite tensors: 3646/3646 PASS")
print("T4 background replacement: NONE")

print(
    "T4 distinct paired views:",
    int(t4_results["distinct_views"].sum()),
    "/1823"
)

# ==========================================
# 6. Cross-regime reproducibility
# ==========================================

sample = train.groupby(
    ["class_id", "mask_qa_status"],
    group_keys=False
).head(2).reset_index(drop=True)

assert len(sample) == 18

d1 = paired_dataset(sample, "T1")
d2 = paired_dataset(sample, "T2")
d3 = paired_dataset(sample, "T3")

d4 = t4.T4PairedDataset(
    sample,
    DATA,
    size=SIZE,
    seed=SEED
)

for i in range(len(sample)):

    x = d1[i]
    y = d2[i]
    z = d3[i]

    assert x["file_id"] == y["file_id"] == z["file_id"]

    assert torch.equal(
        x["view_a"], y["view_a"]
    )

    assert torch.equal(
        y["view_a"], z["view_a"]
    )

    assert torch.equal(
        y["view_b"], z["view_b"]
    )

    if y["fallback_used"]:

        assert torch.equal(
            x["view_b"], y["view_b"]
        )

    first = d4[i]
    repeat = d4[i]

    assert torch.equal(
        first["view_a"], repeat["view_a"]
    )

    assert torch.equal(
        first["view_b"], repeat["view_b"]
    )

print("\nCROSS-REGIME SMOKE TEST")

print("T1/T2/T3 common View A: 18/18 PASS")
print("T2/T3 identical data policy: 18/18 PASS")
print("T4 deterministic replay: 18/18 PASS")

# ==========================================
# 7. Verify remaining clean validation cases
# ==========================================

fallback_val = policy.loc[
    policy["proposed_split"].isin(
        ["selection", "fusion"]
    )
    & ~policy["background_randomization_eligible"]
].copy()

assert len(fallback_val) == 58

clean_ds = pipeline.CleanDevelopmentDataset(
    fallback_val,
    DATA,
    SIZE
)

clean_loader = DataLoader(
    clean_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

clean_seen = []

for batch in clean_loader:

    assert torch.isfinite(
        batch["image"]
    ).all()

    assert batch["image"].shape == (
        len(batch["file_id"]),
        3, SIZE, SIZE
    )

    clean_seen.extend(batch["file_id"])

assert len(clean_seen) == len(set(clean_seen)) == 58

assert set(clean_seen) == set(
    fallback_val["file_id"]
)

print("\nRemaining clean fallback validation: 58/58 PASS")

# ==========================================
# 8. Record complete technical evidence
# ==========================================

print("\nTRAINING PIPELINE SUMMARY")

print(pd.crosstab(
    results["class_id"],
    results["background_randomized"]
).rename(columns={
    False: "fallback",
    True: "randomized"
}).to_string())

report = {

    "cell": 84,
    "run_id": RUN,

    "resolution_tested": SIZE,

    "full_t2_training_images_verified": 1823,

    "full_t4_training_images_verified": 1823,

    "t1_t2_t3_cross_regime_smoke_images": 18,

    "full_t1_iteration_performed": False,

    "full_t3_iteration_performed": False,

    "randomized_training_images": 1641,

    "fallback_training_images": 182,

    "remaining_clean_validation_images_verified": 58,

    "full_challenge_variants_previously_verified": 1869,

    "full_training_t2_verification_passed": True,

    "full_training_t4_verification_passed": True,

    "cross_regime_smoke_test_passed": True,

    "t4_visual_safety_scope": (
        "Previous 24-view pilot only"
    ),

    "training_epoch_tested": 0,

    "model_training_performed": False,

    "final_resolution_frozen": False,

    "mask_halo_limitation_retained": True,

    "original_scientific_quality_gate_passed": False,

    "definitive_training_authorized": False,

    "internal_test_images_opened": 0,

    "external_target_images_opened": 0,

    "test_data_access": "locked",

    "t4_module_sha256": sha(t4_module_path),

    "parent_pipeline_sha256": sha(
        PIPE / "fallback_dataset_pipeline.py"
    ),

    "parent_policy_sha256": sha(
        POLICY / "mask_fallback_manifest.csv"
    )
}

(OUT / "full_pipeline_verification.json").write_text(
    json.dumps(report, indent=4)
)

# Include previously verified reusable modules.

for path in [
    PIPE / "fallback_dataset_pipeline.py",
    CHALLENGE / "challenge_pipeline.py"
]:

    (OUT / path.name).write_bytes(
        path.read_bytes()
    )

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

# ==========================================
# 9. Immediate verified backup
# ==========================================

backup = WORK / f"BI-EDE_Cell84_{RUN}.zip"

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

print("\nSTATUS: CELL 84 COMPLETE")
print("FULL T2 TRAINING PIPELINE: PASS")
print("FULL T4 TRAINING PIPELINE: PASS")
print("CROSS-REGIME SMOKE TEST: PASS")
print("STAGE 02 RELEASE REVIEW: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
