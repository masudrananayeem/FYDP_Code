# ============================================================
# BI-EDE | Cell 149C
# Baseline publication figures and thesis result tables
# Colab CPU only | Parallel with Kaggle training
# No test access | No additional training
# ============================================================

from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import zipfile
import json
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

ARCHIVE = ROOT / "BI-EDE_Kaggle_Master_Stage04_V3.zip"

EXPECTED_SHA = (
    "b7adaaff8966ba05b306ccff1bcee0d73"
    "a001901e591031ab0eec999b7c0d66c"
)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

assert sha(ARCHIVE) == EXPECTED_SHA

print("Verified baseline evidence archive: PASS")

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "thesis_results" / STAMP

OUT.mkdir(parents=True, exist_ok=False)

# ------------------------------------------------------------
# 1. Read verified baseline evidence
# ------------------------------------------------------------

with zipfile.ZipFile(ARCHIVE) as z:

    integrity = json.loads(
        z.read("integrity.json")
    )

    def read_verified(name):

        raw = z.read(name)

        assert hashlib.sha256(
            raw
        ).hexdigest() == integrity[name]

        return raw

    review = pd.read_csv(io.BytesIO(
        read_verified("baseline_scientific_review.csv")
    ))

    curves = pd.read_csv(io.BytesIO(
        read_verified("baseline_learning_curves.csv")
    ))

    fusion = json.loads(
        read_verified("T1_fusion_weights.json")
    )

assert len(review) == 9
assert review.run_id.is_unique
assert review.epochs.sum() == 94
assert len(curves) == 94
assert len(fusion) == 6

print("Baseline records: 9/9 PASS")
print("Learning curve epochs: 94/94 PASS")
print("Fusion weight sets: 6/6 PASS")

names = {
    "mobilenet_v3_small": "MobileNetV3-Small",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny"
}

order = list(names)

colors = ["#4477AA", "#EE7733", "#228833"]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

def save_figure(fig, name):

    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

# ------------------------------------------------------------
# 2. Baseline summary table
# ------------------------------------------------------------

summary = review.groupby("backbone").agg(
    mean_macro_f1=("challenge_macro_f1", "mean"),
    sd_macro_f1=("challenge_macro_f1", "std"),
    mean_challenge_nll=("best_challenge_nll", "mean"),
    healthy_recall=("healthy_recall", "mean"),
    fungal_recall=("fungal_recall", "mean"),
    mosaic_recall=("mosaic_recall", "mean"),
    completed_epochs=("epochs", "sum")
).reindex(order)

summary.index = [names[x] for x in summary.index]

summary.to_csv(
    OUT / "Table_01_Baseline_Comparison.csv"
)

review.to_csv(
    OUT / "Table_02_Seed_Wise_Baseline_Results.csv",
    index=False
)

print("\nBASELINE SUMMARY")
print(summary.round(4).to_string())

# ------------------------------------------------------------
# 3. Macro-F1 comparison with seed variability
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(3)

means = summary.mean_macro_f1.to_numpy() * 100
sd = summary.sd_macro_f1.to_numpy() * 100

ax.bar(
    x,
    means,
    yerr=sd,
    capsize=6,
    color=colors,
    alpha=0.85
)

for i, backbone in enumerate(order):

    values = review.loc[
        review.backbone == backbone,
        "challenge_macro_f1"
    ].to_numpy() * 100

    ax.scatter(
        i + np.array([-0.08, 0, 0.08]),
        values,
        color="black",
        s=25,
        zorder=4
    )

ax.set_xticks(x, list(names.values()))
ax.set_ylabel("Challenge Macro-F1 (%)")
ax.set_ylim(0, 105)
ax.set_title("T1 baseline performance across three seeds")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

save_figure(
    fig,
    "Figure_01_Baseline_MacroF1"
)

# ------------------------------------------------------------
# 4. Class-wise recall comparison
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

classes = ["Healthy", "Fungal", "Mosaic Virus"]

columns = [
    "healthy_recall",
    "fungal_recall",
    "mosaic_recall"
]

width = 0.24

for i, name in enumerate(summary.index):

    values = (
        summary.loc[name, columns]
        .astype(float)
        .to_numpy() * 100
    )

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width=width,
        color=colors[i],
        label=name
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=8,
        padding=3
    )

ax.set_xticks(x, classes)
ax.set_ylim(0, 115)
ax.set_ylabel("Mean challenge recall (%)")
ax.set_title("T1 baseline class-wise sensitivity")
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

save_figure(
    fig,
    "Figure_02_Classwise_Recall"
)

# ------------------------------------------------------------
# 5. Learning curves of all nine baseline runs
# ------------------------------------------------------------

fig, axes = plt.subplots(
    3, 3,
    figsize=(15, 11)
)

for i, backbone in enumerate(order):

    for j, seed in enumerate([42, 123, 2026]):

        rid = f"T1__{backbone}__seed{seed}"

        h = curves[
            curves.run_id == rid
        ].sort_values("epoch")

        r = review[
            review.run_id == rid
        ].iloc[0]

        assert len(h) == r.epochs

        ax = axes[i, j]

        ax.plot(
            h.epoch,
            h.mean_batch_loss,
            label="Training loss",
            color=colors[0]
        )

        ax.plot(
            h.epoch,
            h.clean_nll,
            label="Clean NLL",
            color=colors[1]
        )

        ax.plot(
            h.epoch,
            h.challenge_nll,
            label="Challenge NLL",
            color=colors[2]
        )

        ax.axvline(
            r.best_challenge_epoch,
            linestyle="--",
            color="gray",
            alpha=0.7
        )

        ax.set_title(
            f"{names[backbone]} | Seed {seed}"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss / NLL")
        ax.grid(alpha=0.15)

        if i == 0 and j == 0:
            ax.legend(fontsize=8, frameon=False)

fig.suptitle(
    "T1 baseline learning curves",
    fontsize=16
)

fig.tight_layout()

save_figure(
    fig,
    "Figure_03_All_Baseline_Learning_Curves"
)

# ------------------------------------------------------------
# 6. Baseline fusion weight visualization
# ------------------------------------------------------------

fusion_rows = []

for r in fusion:

    weight_map = dict(zip(
        r["backbone_order"],
        r["secondary_weights"]
    ))

    assert np.isclose(
        sum(weight_map.values()), 1.0
    )

    fusion_rows.append({
        "seed": r["seed"],
        "checkpoint_policy": r["checkpoint_policy"],
        **weight_map,
        "uniform_nll": r["uniform_fusion_nll"],
        "weighted_nll": r["weighted_fusion_nll"]
    })

f = pd.DataFrame(fusion_rows)

f.to_csv(
    OUT / "Table_03_Baseline_Fusion_Weights.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(9, 5))

labels = [
    f"{r.seed} | {r.checkpoint_policy}"
    for r in f.itertuples()
]

left = np.zeros(len(f))

for i, backbone in enumerate(order):

    values = f[backbone].to_numpy()

    ax.barh(
        labels,
        values,
        left=left,
        color=colors[i],
        label=names[backbone]
    )

    left += values

ax.set_xlim(0, 1)
ax.set_xlabel("Optimized fusion weight")
ax.set_title("Secondary T1 weighted ensemble")
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=3,
    frameon=False,
    fontsize=9
)

fig.tight_layout()

save_figure(
    fig,
    "Figure_04_Baseline_Fusion_Weights"
)

# ------------------------------------------------------------
# 7. Research interpretation record
# ------------------------------------------------------------

notes = {
    "scope": "T1 source-development validation only",
    "baseline_runs": 9,
    "baseline_epochs": 94,
    "seeds": [42, 123, 2026],
    "error_bars": "Sample standard deviation across three seeds",
    "primary_checkpoint_policy": "Minimum challenge NLL",
    "primary_ensemble": "Uniform soft voting",
    "secondary_ensemble": "Source-fusion optimized weights",
    "limitations": [
        "Validation performance is not final test accuracy.",
        "Synthetic backgrounds are not independent field data.",
        "All baselines showed an overfitting signal.",
        "MobileNet showed poor fungal recall and high seed variability.",
        "MobileNet baseline and subsequent regimes use different runtimes.",
        "Training objective and unweighted validation NLL are distinct.",
        "No statistical significance claim is made."
    ],
    "source_archive_sha256": EXPECTED_SHA,
    "additional_training": False,
    "test_data_accessed": False
}

(OUT / "interpretation_and_limitations.json").write_text(
    json.dumps(notes, indent=2)
)

# ------------------------------------------------------------
# 8. Permanent backup
# ------------------------------------------------------------

integrity = {
    p.name: sha(p)
    for p in OUT.iterdir()
    if p.is_file()
}

(OUT / "integrity.json").write_text(
    json.dumps(integrity, indent=2)
)

BACKUP = ROOT / f"BI-EDE_Baseline_Thesis_Results_{STAMP}.zip"

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for name, expected in integrity.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\n" + "=" * 60)
print("STATUS: CELL 149C COMPLETE")
print("BASELINE RUNS: 9/9")
print("PUBLICATION FIGURES: 4")
print("FIGURE FORMATS: PDF + 300 DPI PNG")
print("RESULT TABLES: 3")
print("PERMANENT BACKUP: PASS")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("OUTPUT:", OUT)
print("BACKUP:", BACKUP)
print("SHA256:", sha(BACKUP))
print("=" * 60)
