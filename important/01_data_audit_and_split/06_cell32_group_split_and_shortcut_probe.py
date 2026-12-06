
# BI-EDE | Stage 01 | Scientific Cell 32
# Provisional Split and Source Shortcut Probe

import io
import json
import hashlib
import numpy as np
import pandas as pd
import cv2

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Research"

SOURCE = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-dataset-raw/Public dataset"
)

C27 = (
    ROOT / "manifests/duplicate_audit/"
    "source_conservative_resolution/"
    "20261129T183914_671891Z"
)

C31 = (
    WORK / "BI-EDE_Eligibility_Audit/"
    "20261129T201827_031284Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = WORK / "BI-EDE_Provisional_Split" / RUN

SEED = 42
N_PERMUTATIONS = 19
N_BOOTSTRAP = 500

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# 1. Verify earlier artifacts

for folder, filename in [
    (C27, "conservative_resolution_report.json"),
    (C31, "eligibility_feasibility_report.json")
]:
    report = json.loads(
        (folder / filename).read_text()
    )

    for name, meta in report["artifacts"].items():
        assert sha(folder / name) == meta["sha256"]

source = pd.read_csv(
    C27 / "source_provisionally_eligible.csv"
)

assert len(source) == 2947

source["class_id"] = source["original_label"].map({
    "Healthy Leaf": 0,
    "Leaf Spot Disease": 1,
    "Mosaic Virus Disease": 2
})

source["canonical_label"] = source["class_id"].map({
    0: "Healthy",
    1: "Fungal",
    2: "Mosaic Virus"
})

GROUP = "conservative_split_group"

assert source["class_id"].notna().all()
assert source["file_id"].is_unique
assert source["pixel_hash"].is_unique
assert source.groupby(GROUP)["class_id"].nunique().max() == 1

print("Previous artifact integrity: PASS")

# 2. Reproduce Cell 31 group allocation

rng = np.random.default_rng(SEED)
assignment = {}

for class_id, frame in source.groupby("class_id"):

    sizes = frame.groupby(GROUP).size().sort_index()

    groups = list(sizes.index)
    rng.shuffle(groups)

    n = len(frame)

    goals = {
        "selection": max(60, round(n * 0.15)),
        "fusion": max(30, round(n * 0.08)),
        "internal_test": round(n * 0.15)
    }

    for partition, goal in goals.items():

        count = 0

        while count < goal and groups:

            gid = groups.pop()

            assert gid not in assignment

            assignment[gid] = partition
            count += int(sizes[gid])

    for gid in groups:
        assert gid not in assignment
        assignment[gid] = "train"

source["proposed_split"] = source[GROUP].map(assignment)

assert source["proposed_split"].notna().all()

counts = pd.crosstab(
    source["canonical_label"],
    source["proposed_split"]
)

assert counts["selection"].ge(60).all()
assert counts["fusion"].ge(30).all()

assert source.groupby(
    GROUP
)["proposed_split"].nunique().max() == 1

assert source.groupby(
    "pixel_hash"
)["proposed_split"].nunique().max() == 1

assert source.groupby(
    "sha256"
)["proposed_split"].nunique().max() == 1

assert source["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236,
    "internal_test": 443
}

for relative in source["relative_path"]:
    assert (SOURCE / relative).is_file()

print("\nPROVISIONAL SPLIT")
print(counts.to_string())

print("\nGroup isolation: PASS")
print("Pixel hash isolation: PASS")
print("File hash isolation: PASS")
print("Class coverage: PASS")
print("Path verification: PASS")

# 3. Development-only nuisance feature extraction

# Fusion and internal test images are not opened.

dev = source.loc[
    source["proposed_split"].isin([
        "train", "selection"
    ])
].copy()

assert len(dev) == 2268

records = []

for i, r in enumerate(
    dev.itertuples(index=False), start=1
):

    path = SOURCE / r.relative_path
    raw = path.read_bytes()

    assert hashlib.sha256(raw).hexdigest() == r.sha256

    with Image.open(io.BytesIO(raw)) as im:

        quantization = getattr(im, "quantization", {})

        q_values = [
            value
            for table in quantization.values()
            for value in table
        ]

        q_mean = (
            float(np.mean(q_values))
            if q_values else np.nan
        )

        im = ImageOps.exif_transpose(im).convert("RGB")

        w, h = im.size

        im.thumbnail(
            (512, 512),
            Image.Resampling.LANCZOS
        )

        rgb = np.asarray(im)

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    ph = max(1, round(rgb.shape[0] * 0.05))
    pw = max(1, round(rgb.shape[1] * 0.05))

    patches = [
        rgb[:ph, :pw],
        rgb[:ph, -pw:],
        rgb[-ph:, :pw],
        rgb[-ph:, -pw:]
    ]

    # Only uniformly near-white corner patches
    # qualify for the background probe.
    # This is a conservative proxy, not a
    # manually validated segmentation mask.

    clean_patches = [
        p.reshape(-1, 3)
        for p in patches
        if p.min() >= 235
    ]

    background = (
        np.concatenate(clean_patches, axis=0)
        if clean_patches else None
    )

    records.append({

        "file_id": r.file_id,
        "group_id": getattr(r, GROUP),
        "class_id": r.class_id,
        "split": r.proposed_split,

        # Nuisance features
        "log_file_bytes": np.log1p(len(raw)),
        "width": w,
        "height": h,
        "aspect_ratio": w / h,
        "jpeg_quantization_mean": q_mean,

        "valid_corner_count": len(clean_patches),

        "background_mean": (
            float(background.mean())
            if background is not None
            else np.nan
        ),

        "background_std": (
            float(background.std())
            if background is not None
            else np.nan
        ),

        # Source EDA only, excluded from probe
        "eda_brightness": float(gray.mean()),
        "eda_contrast": float(gray.std()),

        "eda_blur_proxy": float(
            cv2.Laplacian(
                gray, cv2.CV_64F
            ).var()
        ),

        "eda_nonwhite_fraction": float(
            (rgb.min(axis=2) < 235).mean()
        )
    })

    if i % 400 == 0 or i == len(dev):
        print(
            f"Development features: {i}/{len(dev)}"
        )

features = pd.DataFrame(records)

assert len(features) == 2268

train = features.loc[
    features["split"].eq("train")
].reset_index(drop=True)

val = features.loc[
    features["split"].eq("selection")
].reset_index(drop=True)

assert len(train) == 1823
assert len(val) == 445

assert set(train["group_id"]).isdisjoint(
    val["group_id"]
)

# 4. Fixed nuisance models

FEATURES = [
    "log_file_bytes",
    "width",
    "height",
    "aspect_ratio",
    "jpeg_quantization_mean",
    "valid_corner_count",
    "background_mean",
    "background_std"
]

X_train = train[FEATURES]
X_val = val[FEATURES]

y_train = train["class_id"].to_numpy()
y_val = val["class_id"].to_numpy()

def build_model(name):

    if name == "Majority":
        return DummyClassifier(
            strategy="most_frequent"
        )

    if name == "Stratified":
        return DummyClassifier(
            strategy="stratified",
            random_state=SEED
        )

    if name == "LogisticRegression":

        return make_pipeline(
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True
            ),
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=SEED
            )
        )

    return make_pipeline(
        SimpleImputer(
            strategy="median",
            add_indicator=True,
            keep_empty_features=True
        ),
        RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=2
        )
    )

# 5. Group-aware bootstrap uncertainty

val_group_indices = val.groupby(
    "group_id"
).indices

groups_by_class = {
    c: val.loc[
        val["class_id"].eq(c),
        "group_id"
    ].unique()
    for c in [0, 1, 2]
}

bootstrap_rng = np.random.default_rng(SEED)

bootstrap_indices = []

for _ in range(N_BOOTSTRAP):

    sampled = []

    for c, groups in groups_by_class.items():

        chosen = bootstrap_rng.choice(
            groups,
            size=len(groups),
            replace=True
        )

        sampled.extend(
            val_group_indices[g]
            for g in chosen
        )

    bootstrap_indices.append(
        np.concatenate(sampled)
    )

# 6. Train and evaluate shortcut probes

metrics = []
predictions = val[
    ["file_id", "group_id", "class_id"]
].copy()

group_labels = train.groupby(
    "group_id"
)["class_id"].first()

permutation_rng = np.random.default_rng(SEED)

permuted_labels = []

for _ in range(N_PERMUTATIONS):

    perm_map = dict(zip(
        group_labels.index,
        permutation_rng.permutation(
            group_labels.to_numpy()
        )
    ))

    permuted_labels.append(
        train["group_id"].map(perm_map).to_numpy()
    )

permutation_results = []

for name in [
    "Majority",
    "Stratified",
    "LogisticRegression",
    "RandomForest"
]:

    model = build_model(name)
    model.fit(X_train, y_train)

    pred = model.predict(X_val)

    predictions[name] = pred

    ba = balanced_accuracy_score(
        y_val, pred
    )

    macro_f1 = f1_score(
        y_val, pred,
        average="macro",
        zero_division=0
    )

    boot_ba = []
    boot_f1 = []

    for idx in bootstrap_indices:

        boot_ba.append(
            balanced_accuracy_score(
                y_val[idx], pred[idx]
            )
        )

        boot_f1.append(
            f1_score(
                y_val[idx], pred[idx],
                average="macro",
                zero_division=0
            )
        )

    p_value = np.nan

    if name in [
        "LogisticRegression", "RandomForest"
    ]:

        null_scores = []

        for j, shuffled_y in enumerate(
            permuted_labels, start=1
        ):

            null_model = build_model(name)

            null_model.fit(
                X_train, shuffled_y
            )

            null_pred = null_model.predict(
                X_val
            )

            score = balanced_accuracy_score(
                y_val, null_pred
            )

            null_scores.append(score)

            permutation_results.append({
                "model": name,
                "permutation": j,
                "balanced_accuracy": score
            })

        p_value = (
            1 + np.sum(
                np.asarray(null_scores) >= ba
            )
        ) / (N_PERMUTATIONS + 1)

    metrics.append({

        "model": name,
        "balanced_accuracy": ba,
        "macro_f1": macro_f1,

        "ba_ci_low": np.quantile(
            boot_ba, 0.025
        ),

        "ba_ci_high": np.quantile(
            boot_ba, 0.975
        ),

        "f1_ci_low": np.quantile(
            boot_f1, 0.025
        ),

        "f1_ci_high": np.quantile(
            boot_f1, 0.975
        ),

        "group_permutation_p": p_value
    })

    print("Probe completed:", name)

results = pd.DataFrame(metrics)

print("\nSOURCE NUISANCE PROBE RESULTS")
print(
    results.round(4).to_string(index=False)
)

print("\nBACKGROUND FEATURE MISSINGNESS")

print(
    features[FEATURES]
    .isna().sum().to_string()
)

eda = features.groupby("class_id").agg({
    "eda_brightness": ["mean", "std"],
    "eda_contrast": ["mean", "std"],
    "eda_blur_proxy": ["median"],
    "eda_nonwhite_fraction": ["mean"]
})

eda.columns = [
    "_".join(c)
    for c in eda.columns
]

print("\nSOURCE DEVELOPMENT EDA")
print(eda.round(4).to_string())

# 7. Save provisional research artifacts

OUT.mkdir(parents=True, exist_ok=False)

tables = {

    "source_provisional_split.csv":
        source,

    "source_provisional_split_counts.csv":
        counts.reset_index(),

    "source_development_features.csv":
        features,

    "source_shortcut_probe.csv":
        results,

    "source_shortcut_predictions.csv":
        predictions,

    "source_shortcut_permutations.csv":
        pd.DataFrame(permutation_results),

    "source_development_eda.csv":
        eda.reset_index()
}

artifacts = {}

for name, table in tables.items():

    path = OUT / name

    table.to_csv(path, index=False)

    assert len(pd.read_csv(path)) == len(table)

    artifacts[name] = {
        "rows": len(table),
        "sha256": sha(path)
    }

report = {

    "cell": "32",
    "stage": "01",
    "run_id": RUN,

    "source_images": 2947,
    "train_images": 1823,
    "selection_images": 445,
    "fusion_images": 236,
    "internal_test_images": 443,

    "split_seed": SEED,

    "group_overlap": False,
    "pixel_hash_overlap": False,
    "file_hash_overlap": False,

    "nuisance_features": FEATURES,
    "bootstrap_iterations": N_BOOTSTRAP,
    "group_permutations": N_PERMUTATIONS,

    "probe_status":
        "provisional_pending_final_eligibility",

    "background_proxy_manually_validated": False,

    "fusion_images_opened": 0,
    "internal_test_images_opened": 0,
    "target_images_opened": 0,

    "actual_split_frozen": False,
    "physical_test_isolation_completed": False,
    "stage01_quality_gate_passed": False,

    "artifacts": artifacts
}

(OUT / "provisional_split_probe_report.json").write_text(
    json.dumps(report, indent=4)
)

print("\nSaved artifact verification: PASS")
print("Output directory:", OUT)

print("\nSTATUS: CELL 32 COMPLETE")
print("STATUS: PROVISIONAL SPLIT AND PROBE SAVED")
print("QUALITY GATE: Final Stage 01 approval pending")
