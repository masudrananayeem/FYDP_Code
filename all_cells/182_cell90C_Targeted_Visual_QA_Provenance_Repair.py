# ============================================================
# BI-EDE | Stage 03 | Cell 90C
# Targeted Visual QA Provenance Repair
# and Resolution Visibility Review
# ============================================================

import json
import hashlib
import zipfile
import shutil
import pandas as pd
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from datetime import datetime, timezone
from IPython.display import display, FileLink

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

MIGRATION = PERMANENT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

PREV = PERMANENT / (
    "gpu_integration/20261130T124016_249552Z"
)

BACKUP89 = PERMANENT / (
    "BI-EDE_Cell89C_20261130T124016_249552Z.zip"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = Path("/content/BI-EDE") / "targeted_qa" / RUN

MASK_SHEETS = OUT / "mask_review"
RES_SHEETS = OUT / "resolution_review"

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Verify previous evidence
# ============================================================

assert sha(BACKUP89) == (
    "5afcad215ccd7a7c516bda01a484256e7"
    "343b05b05b4bf99297facbf72a43452"
)

assert sha(MIGRATION) == (
    "c29eb0b34af79d6c043da896cdf7071c"
    "591d3ff2d48bd89dc926ce4f11719c86"
)

checkpoint = json.loads(
    (PREV / "checkpoint.json").read_text()
)

for name, expected in checkpoint["artifacts"].items():

    assert sha(PREV / name) == expected, name

migration = json.loads(
    MIGRATION.read_text()
)

DATA = Path(migration["source_root"])
MASK_RUN = Path(migration["original_mask_root"])
BUNDLE = Path(migration["stage02_bundle"])

POLICY = BUNDLE / "policy"

integrity = json.loads(
    (BUNDLE / "release/bundle_integrity.json")
    .read_text()
)

assert len(integrity) == 465

for name, expected in integrity.items():

    assert sha(BUNDLE / name) == expected

policy_path = POLICY / "mask_fallback_manifest.csv"

assert sha(policy_path) == (
    migration["policy_manifest_sha256"]
)

assert sha(DATA / "manifest.csv") == (
    migration["source_manifest_sha256"]
)

policy = pd.read_csv(
    policy_path, keep_default_na=False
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

assert policy["file_id"].is_unique

assert policy.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

assert policy[
    "background_randomization_eligible"
].sum() == 2264

print("Previous evidence: PASS")
print("Stage 02 artifact integrity: PASS")
print("Source group isolation: PASS")

MASK_SHEETS.mkdir(
    parents=True, exist_ok=False
)

RES_SHEETS.mkdir()

# ============================================================
# 2. Recover earlier affected review IDs
# ============================================================

# Cell 76 corrected candidates: 21 cases

cell76_corrected = """
0001 0050 0187 0201 0384 0408 0411
0117 0455 0460 0541 0909 1032 1104
0155 0199 0211 0453 0629 1037 1041
""".split()

# Cell 76 uncertain reinspection: 117 cases

cell76_uncertain = """
0133 0134 0044 0137 0140 0147
0154 0179 0184 0189 0200 0210
0064 0220 0222 0224 0008 0230
0235 0258 0015 0271 0080 0082

0283 0294 0295 0304 0019 0332
0350 0353 0365 0369 0382 0031
0412 0103 0417 0419 0422 0424
0427 0429 0437 0451 0462 0466

0471 0473 0043 0127 0493 0547
0527 0586 0591 0593 0595 0599
0608 0627 0631 0632 0641 0653
0654 0538 0515 0673 0695 0896

0917 0918 0928 0955 0963 0964
0986 0991 0779 0782 1005 1008
0710 1040 0717 1080 1088 1099
1103 0808 1115 0813 1131 0819

0823 1156 0827 1183 1191 1199
1201 1209 1217 1218 0847 1238
0741 0746 1280 1288 1290 1291
1315 1320 1327
""".split()

# Cell 77 initial inspection: 120 cases

cell77_pending = """
0143 0048 0144 0145 0146 0148
0049 0149 0150 0152 0156 0157
0051 0052 0002 0159 0160 0161
0162 0163 0164 0165 0166 0167

0168 0003 0169 0171 0172 0004
0173 0174 0175 0176 0177 0053
0178 0180 0181 0182 0054 0183
0185 0186 0188 0055 0190 0191

0192 0194 0195 0005 0196 0197
0198 0202 0203 0204 0056 0205
0057 0206 0058 0006 0059 0207
0208 0060 0061 0209 0062 0063

0212 0213 0215 0065 0217 0218
0219 0066 0067 0221 0007 0223
0068 0225 0226 0227 0228 0229
0231 0232 0233 0234 0236 0237

0238 0009 0010 0239 0069 0070
0011 0240 0241 0242 0071 0243
0244 0246 0247 0072 0248 0249
0250 0251 0012 0252 0073 0253
""".split()

assert len(cell76_corrected) == 21
assert len(cell76_uncertain) == 117
assert len(cell77_pending) == 120

affected_ids = {
    "MASKQA_" + x
    for x in (
        cell76_corrected
        + cell76_uncertain
        + cell77_pending
    )
}

assert len(affected_ids) == 258

# Validate against original review queue.

queue_path = (
    MASK_RUN / "prioritized_review_queue.csv"
)

mask_report = json.loads(
    (MASK_RUN / "mask_generation_report.json")
    .read_text()
)

assert sha(queue_path) == (
    mask_report["prioritized_review_queue_sha256"]
)

queue = pd.read_csv(
    queue_path, keep_default_na=False
)

assert len(queue) == 1327
assert queue["review_id"].is_unique

assert affected_ids.issubset(
    set(queue["review_id"])
)

affected = policy.loc[
    policy["review_id"].isin(affected_ids)
].copy()

assert len(affected) == 258

mapping = affected[
    ["review_id", "file_id"]
].merge(
    queue[["review_id", "file_id"]],
    on="review_id",
    validate="one_to_one",
    suffixes=("_current", "_original")
)

assert mapping["file_id_current"].eq(
    mapping["file_id_original"]
).all()

affected["original_review_batch"] = (
    affected["review_id"].map({
        **{
            "MASKQA_" + x: "cell76_corrected"
            for x in cell76_corrected
        },
        **{
            "MASKQA_" + x: "cell76_uncertain"
            for x in cell76_uncertain
        },
        **{
            "MASKQA_" + x: "cell77_pending"
            for x in cell77_pending
        }
    })
)

affected.to_csv(
    OUT / "affected_review_population.csv",
    index=False
)

cases = affected.loc[
    affected[
        "background_randomization_eligible"
    ].eq(True)
].sort_values(
    ["canonical_label", "review_id"]
).reset_index(drop=True)

already_fallback = affected.loc[
    ~affected["background_randomization_eligible"]
]

assert len(cases) + len(already_fallback) == 258

print("\nTARGETED REVIEW SCOPE")

print("Affected prior decisions:", len(affected))

print(
    "Currently eligible; reinspection required:",
    len(cases)
)

print(
    "Already fallback; no mask used:",
    len(already_fallback)
)

print("\nClass-wise review scope")

print(pd.crosstab(
    affected["canonical_label"],
    affected["background_randomization_eligible"]
).to_string())

# ============================================================
# 3. Image and selected-mask loading
# ============================================================

def load_source(row):

    path = DATA / row.relative_path

    assert path.resolve().is_relative_to(
        DATA.resolve()
    )

    assert sha(path) == row.sha256

    with Image.open(path) as im:

        return ImageOps.exif_transpose(
            im
        ).convert("RGB")

def load_selected_mask(row):

    assert row.background_randomization_eligible

    if row.mask_storage == "cell81_bundle":

        root = POLICY

    elif row.mask_storage == "original_mask_recovery":

        root = MASK_RUN

    else:

        raise RuntimeError("Invalid mask storage")

    path = root / row.selected_mask_relative_path

    assert path.resolve().is_relative_to(
        root.resolve()
    )

    assert sha(path) == row.selected_mask_sha256

    with Image.open(path) as im:

        return im.convert("L")

def paired_preview(image, mask, size=(300, 220)):

    assert image.size == mask.size

    rgb = image.copy()

    rgb.thumbnail(
        size, Image.Resampling.LANCZOS
    )

    m = mask.resize(
        rgb.size, Image.Resampling.NEAREST
    )

    fg = np.array(m) > 0

    arr = np.array(rgb)

    # Magenta background makes retained regions
    # and deleted foreground visually distinguishable.

    overlay = arr.copy()

    overlay[~fg] = [210, 135, 210]

    return rgb, Image.fromarray(overlay)

# ============================================================
# 4. Current-mask contact sheets
# ============================================================

PER_SHEET = 12

CELL_W = 620
CELL_H = 280

records = []

for start in range(0, len(cases), PER_SHEET):

    batch = cases.iloc[
        start:start + PER_SHEET
    ]

    number = start // PER_SHEET + 1

    filename = (
        f"Provenance_QA_{number:03d}.png"
    )

    height = (
        (len(batch) + 1) // 2
    ) * CELL_H

    sheet = Image.new(
        "RGB",
        (2 * CELL_W, height),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        batch.itertuples(index=False)
    ):

        image = load_source(r)
        mask = load_selected_mask(r)

        original, overlay = paired_preview(
            image, mask
        )

        x = (i % 2) * CELL_W
        y = (i // 2) * CELL_H

        draw.rectangle(
            [
                x, y,
                x + CELL_W - 1,
                y + CELL_H - 1
            ],
            outline="#888888"
        )

        draw.text(
            (x + 7, y + 5),

            (
                f"{i+1:02d} | {r.review_id} | "
                f"{r.file_id}"
            ),

            fill="black"
        )

        draw.text(
            (x + 7, y + 20),

            (
                f"{r.canonical_label} | "
                f"{r.proposed_split} | "
                f"{r.selected_mask_version}"
            ),

            fill="black"
        )

        draw.text(
            (x + 7, y + 36),
            "Original image",
            fill="black"
        )

        draw.text(
            (x + 312, y + 36),
            "Selected mask overlay",
            fill="black"
        )

        sheet.paste(
            original,
            (x + 7, y + 51)
        )

        sheet.paste(
            overlay,
            (x + 312, y + 51)
        )

        records.append({

            "review_id": r.review_id,

            "file_id": r.file_id,

            "canonical_label": r.canonical_label,

            "partition": r.proposed_split,

            "previous_review_batch": (
                r.original_review_batch
            ),

            "sheet": filename,

            "position": i + 1,

            "selected_mask_version": (
                r.selected_mask_version
            ),

            "selected_mask_sha256": (
                r.selected_mask_sha256
            ),

            "visual_decision": "pending"
        })

    sheet.save(
        MASK_SHEETS / filename
    )

    print(
        "Saved:", filename,
        "|", len(records), "/", len(cases),
        flush=True
    )

worksheet = pd.DataFrame(
    records,
    columns=[
        "review_id",
        "file_id",
        "canonical_label",
        "partition",
        "previous_review_batch",
        "sheet",
        "position",
        "selected_mask_version",
        "selected_mask_sha256",
        "visual_decision"
    ]
)

assert len(worksheet) == len(cases)

assert worksheet["review_id"].is_unique

assert set(worksheet["review_id"]) == set(
    cases["review_id"]
)

sheet_hashes = {
    p.name: sha(p)
    for p in MASK_SHEETS.glob("*.png")
}

worksheet["sheet_sha256"] = (
    worksheet["sheet"].map(sheet_hashes)
)

worksheet.to_csv(
    OUT / "targeted_mask_review_worksheet.csv",
    index=False
)

# ============================================================
# 5. Source-training-only resolution sample
# ============================================================

quality_path = MASK_RUN / (
    "mask_quality_report.csv"
)

assert sha(quality_path) == (
    mask_report["mask_quality_report_sha256"]
)

quality = pd.read_csv(
    quality_path,
    keep_default_na=False
)

assert len(quality) == 2504

train = policy.loc[
    policy["proposed_split"].eq("train")
].copy()

assert len(train) == 1823

train = train.merge(

    quality[[
        "file_id",
        "foreground_fraction"
    ]],

    on="file_id",
    validate="one_to_one"
)

assert len(train) == 1823

# Per class:
# 3 small-foreground cases
# 3 deterministic random cases
#
# Foreground fraction is not lesion size.

parts = []

for cls, frame in train.groupby("class_id"):

    small = frame.sort_values(
        ["foreground_fraction", "file_id"]
    ).head(3).copy()

    small["sample_reason"] = (
        "small_mask_foreground_proxy"
    )

    pool = frame.loc[
        ~frame["file_id"].isin(
            small["file_id"]
        )
    ]

    random_sample = pool.sample(
        n=3,
        random_state=42
    ).copy()

    random_sample["sample_reason"] = (
        "class_stratified_random"
    )

    parts.extend([
        small,
        random_sample
    ])

resolution_sample = pd.concat(
    parts,
    ignore_index=True
)

assert len(resolution_sample) == 18

assert resolution_sample[
    "file_id"
].is_unique

assert resolution_sample[
    "proposed_split"
].eq("train").all()

assert resolution_sample[
    "class_id"
].value_counts().to_dict() == {
    0: 6,
    1: 6,
    2: 6
}

print("\nRESOLUTION VISIBILITY SAMPLE")

print(
    resolution_sample.groupby([
        "canonical_label",
        "sample_reason"
    ]).size().to_string()
)

# ============================================================
# 6. Aspect-preserving resolution comparison
# ============================================================

RESOLUTIONS = [224, 320, 384]

def letterbox(image, size):

    ratio = size / max(image.size)

    shape = tuple(
        max(1, round(v * ratio))
        for v in image.size
    )

    resized = image.resize(
        shape,
        Image.Resampling.BILINEAR
    )

    canvas = Image.new(
        "RGB",
        (size, size),
        "white"
    )

    canvas.paste(
        resized,
        (
            (size - shape[0]) // 2,
            (size - shape[1]) // 2
        )
    )

    return canvas

resolution_records = []

for start in range(
    0, len(resolution_sample), 3
):

    batch = resolution_sample.iloc[
        start:start + 3
    ]

    number = start // 3 + 1

    filename = (
        f"Resolution_Comparison_{number:02d}.png"
    )

    sheet = Image.new(
        "RGB",
        (1020, 450 * len(batch)),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        batch.itertuples(index=False)
    ):

        image = load_source(r)

        y = i * 450

        draw.text(
            (8, y + 5),

            (
                f"{r.file_id} | "
                f"{r.canonical_label} | "
                f"{r.sample_reason}"
            ),

            fill="black"
        )

        draw.text(
            (8, y + 20),

            (
                f"Native size: {image.width} x "
                f"{image.height}"
            ),

            fill="black"
        )

        x = 10

        for size in RESOLUTIONS:

            view = letterbox(image, size)

            draw.text(
                (x, y + 38),

                f"{size} x {size}",

                fill="black"
            )

            # Display at actual generated resolution.

            sheet.paste(
                view,
                (x, y + 55)
            )

            x += size + 24

        resolution_records.append({

            "file_id": r.file_id,

            "canonical_label": r.canonical_label,

            "partition": r.proposed_split,

            "sample_reason": r.sample_reason,

            "native_width": image.width,

            "native_height": image.height,

            "sheet": filename,

            "position": i + 1,

            "visual_resolution_decision": "pending"
        })

    sheet.save(
        RES_SHEETS / filename
    )

    print("Saved:", filename)

res_review = pd.DataFrame(
    resolution_records
)

assert len(res_review) == 18

res_review["sheet_sha256"] = (
    res_review["sheet"].map({
        p.name: sha(p)
        for p in RES_SHEETS.glob("*.png")
    })
)

res_review.to_csv(
    OUT / "resolution_review_worksheet.csv",
    index=False
)

# ============================================================
# 7. Provenance limitation record
# ============================================================

report = {

    "cell": "90C",

    "run_id": RUN,

    "affected_previous_review_ids": 258,

    "affected_currently_eligible": len(cases),

    "affected_already_fallback": len(
        already_fallback
    ),

    "mask_review_sheets": len(sheet_hashes),

    "targeted_visual_review_completed": False,

    "reason": (
        "Earlier Cell 76-77 visual evidence "
        "was incompletely verified. "
        "Review current selected mask versions "
        "before definitive training."
    ),

    "resolution_sample_images": 18,

    "resolution_candidates": RESOLUTIONS,

    "resolution_comparison_sheets": 6,

    "resolution_sample_partition": "train",

    "visual_sample_is_population_validation": False,

    "mask_policy_changed": False,

    "original_masks_modified": False,

    "source_images_excluded": 0,

    "model_training_performed": False,

    "final_resolution_frozen": False,

    "supervisor_approval_verified": False,

    "definitive_training_authorized": False,

    "test_data_access": "locked",

    "parent_policy_sha256": sha(policy_path)
}

(OUT / "targeted_qa_report.json").write_text(
    json.dumps(report, indent=4)
)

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

# ============================================================
# 8. Single combined review ZIP
# ============================================================

backup = PERMANENT / (
    f"BI-EDE_Cell90C_Review_{RUN}.zip"
)

with zipfile.ZipFile(
    backup,
    "x",
    zipfile.ZIP_STORED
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

report_copy = PERMANENT / (
    f"Cell90C_Report_{RUN}.json"
)

shutil.copy2(
    OUT / "targeted_qa_report.json",
    report_copy
)

assert sha(report_copy) == sha(
    OUT / "targeted_qa_report.json"
)

print("\nOutput directory:", OUT)

print("Permanent review ZIP:", backup)

print(
    "ZIP size MiB:",
    round(backup.stat().st_size / 1024**2, 2)
)

print("SHA256:", sha(backup))

print("Backup integrity: PASS")

print("\nSTATUS: CELL 90C COMPLETE")

print("AFFECTED PRIOR DECISIONS: 258")

print(
    "ELIGIBLE MASKS REQUIRING REVIEW:",
    len(cases)
)

print(
    "ALREADY SAFE FALLBACK:",
    len(already_fallback)
)

print("RESOLUTION REVIEW IMAGES: 18")
print("RESOLUTION REVIEW SHEETS: 6")
print("MASK POLICY: UNCHANGED")
print("MODEL TRAINING PERFORMED: NO")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
