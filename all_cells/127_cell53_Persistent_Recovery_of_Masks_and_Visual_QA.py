
# BI-EDE | Stage 02 | Scientific Cell 53
# Persistent Recovery of Masks and Visual QA

import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from PIL import Image
from IPython.display import display

BASE = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv"
)

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Stage02"
QA = ROOT / "visual_mask_qa"
SHEETS = QA / "contact_sheets"

RUN_ID = "20261130T044749_526056Z"

EXPECTED_BACKUP_SHA = (
    "977ee6cdbba18c0d417418a3f0bbc8589"
    "10bc15a2f2075aeb09bca1ea26b4807"
)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# =================================================
# 1. VERIFY INPUT ISOLATION
# =================================================

assert DATA.is_dir()
assert REC.is_dir()

mounted = [
    p for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
]

assert all(
    p.is_relative_to(DATA)
    or p.is_relative_to(REC)
    for p in mounted
), "Unexpected mounted dataset"

manifest_path = DATA / "manifest.csv"

manifest = pd.read_csv(manifest_path)

assert len(manifest) == 2504
assert manifest["file_id"].is_unique

assert manifest["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

expected_source = {
    DATA / p for p in manifest["relative_path"]
} | {
    manifest_path,
    DATA / "release_info.json"
}

assert {
    p for p in DATA.rglob("*") if p.is_file()
} == expected_source

print("Development input isolation: PASS")

# =================================================
# 2. LOCATE RECOVERY ARTIFACTS
# =================================================

ROOT.mkdir(parents=True, exist_ok=True)
SHEETS.mkdir(parents=True, exist_ok=True)

archives = list(REC.rglob(
    f"BI-EDE_Stage02_Recovery_Cell48_{RUN_ID}.zip"
))

archive_verified = False

if archives:

    assert len(archives) == 1

    archive = archives[0]

    assert sha(archive) == EXPECTED_BACKUP_SHA

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        for member in z.namelist():

            destination = (ROOT / member).resolve()

            assert destination.is_relative_to(
                ROOT.resolve()
            )

        z.extractall(ROOT)

    archive_verified = True

    MASK_RUN = ROOT / "development_masks" / RUN_ID

    print("Original ZIP checksum: PASS")
    print("ZIP extraction: PASS")

else:

    reports = [
        p for p in REC.rglob(
            "mask_generation_report.json"
        )
        if p.parent.name == RUN_ID
    ]

    assert len(reports) == 1, (
        "Expected recovery report not found"
    )

    MASK_RUN = reports[0].parent

    print("Kaggle extracted recovery artifacts detected")
    print("Original ZIP checksum: unavailable")

print("Mask directory:", MASK_RUN)

# =================================================
# 3. VERIFY RECOVERED ARTIFACTS
# =================================================

report_path = MASK_RUN / "mask_generation_report.json"

report = json.loads(report_path.read_text())

assert report["run_id"] == RUN_ID

assert report["numerical_reproduction_pass"]

assert report["development_manifest_sha256"] == (
    sha(manifest_path)
)

quality_path = MASK_RUN / "mask_quality_report.csv"

queue_path = MASK_RUN / "prioritized_review_queue.csv"

original_queue_path = MASK_RUN / (
    "mask_visual_review_queue.csv"
)

assert sha(quality_path) == report[
    "mask_quality_report_sha256"
]

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

assert sha(original_queue_path) == report[
    "visual_review_queue_sha256"
]

quality = pd.read_csv(quality_path)

queue = pd.read_csv(
    queue_path,
    keep_default_na=False
)

assert len(quality) == 2504
assert len(queue) == 1327

assert quality["file_id"].is_unique
assert queue["review_id"].is_unique
assert queue["file_id"].is_unique

assert set(quality["file_id"]) == set(
    manifest["file_id"]
)

assert set(queue["file_id"]).issubset(
    set(quality["file_id"])
)

assert quality["flagged"].sum() == 1274
assert quality["random_qa_sample"].sum() == 90

assert queue["review_priority"].value_counts().to_dict() == {
    "P1_focused_quality_review": 153,
    "P2_border_contact_review": 1121,
    "P3_random_sample_review": 53
}

print("Recovered reports: PASS")
print("Recovered review queue: PASS")

for i, r in enumerate(
    quality.itertuples(index=False), start=1
):

    mask_path = MASK_RUN / r.mask_path

    assert mask_path.is_file()
    assert sha(mask_path) == r.mask_sha256

    if i % 500 == 0:
        print(f"Masks verified: {i}/2504")

print("Mask checksum verification: 2504/2504 PASS")

# =================================================
# 4. RECONSTRUCT PREVIOUS REVIEW DECISIONS
# =================================================

reviews = {

    # P1 Batch 01

    "MASKQA_0001": (
        "B", "Detached background remnants"
    ),
    "MASKQA_0044": (
        "D", "Pale fragments near left stem"
    ),
    "MASKQA_0137": (
        "D", "Uncertain lower stem boundary"
    ),
    "MASKQA_0140": (
        "D", "Residual region near stem base"
    ),
    "MASKQA_0147": (
        "D", "Stem versus background ambiguity"
    ),
    "MASKQA_0050": (
        "B", "Detached background remnant above leaf"
    ),
    "MASKQA_0151": (
        "A", "Leaf shape and pale regions preserved"
    ),
    "MASKQA_0154": (
        "D", "Pale detached region above stem"
    ),

    # P1 Batch 02

    "MASKQA_0155": (
        "B", "Residual background below leaf"
    ),
    "MASKQA_0179": (
        "D", "Stem and detached fragment ambiguity"
    ),
    "MASKQA_0184": (
        "D", "Detached brown fragment may be plant tissue"
    ),
    "MASKQA_0187": (
        "B", "Detached background remnant above leaf"
    ),
    "MASKQA_0199": (
        "B", "Detached pale fragment above leaf"
    ),
    "MASKQA_0200": (
        "D", "Uncertain stem boundary"
    ),
    "MASKQA_0201": (
        "B", "Small detached remnants beside stem"
    ),
    "MASKQA_0210": (
        "D", "Uncertain pale upper boundary"
    ),

    # P1 Batch 03

    "MASKQA_0211": (
        "B", "Detached remnant above leaf"
    ),
    "MASKQA_0064": (
        "D", "Detached fragments near stem"
    ),
    "MASKQA_0214": (
        "A", "Leaf shape and pale regions preserved"
    ),
    "MASKQA_0216": (
        "A", "Leaf structure and thin stem preserved"
    ),
    "MASKQA_0220": (
        "D", "Uncertain upper stem boundary"
    ),
    "MASKQA_0222": (
        "D", "Left stem and background ambiguity"
    ),
    "MASKQA_0224": (
        "D", "Uncertain lower stem fragments"
    ),
    "MASKQA_0008": (
        "D", "Detached pale fragment near right stem"
    )
}

assert len(reviews) == 24

p1 = queue.loc[
    queue["review_priority"].str.startswith("P1_")
].sort_values("review_order")

assert set(reviews) == set(
    p1.iloc[:24]["review_id"]
)

decision_path = QA / "mask_review_decisions.csv"

if decision_path.exists():

    decisions = pd.read_csv(
        decision_path,
        keep_default_na=False
    )

else:

    decisions = queue[[
        "review_id",
        "file_id",
        "canonical_label",
        "partition",
        "review_priority",
        "flags"
    ]].copy()

    decisions["decision"] = "pending"
    decisions["review_notes"] = ""
    decisions["reviewer"] = ""
    decisions["reviewed_utc"] = ""
    decisions["recorded_utc"] = ""
    decisions["record_origin"] = ""

timestamp = datetime.now(timezone.utc)

assert len(decisions) == 1327
assert decisions["review_id"].is_unique

for review_id, (decision, note) in reviews.items():

    idx = decisions["review_id"].eq(review_id)

    assert idx.sum() == 1

    existing = decisions.loc[idx, "decision"].iloc[0]

    assert existing in ["pending", decision]

    if existing == "pending":

        decisions.loc[idx, "decision"] = decision
        decisions.loc[idx, "review_notes"] = note

        decisions.loc[idx, "reviewer"] = (
            "AI_assisted_contact_sheet_review"
        )

        decisions.loc[idx, "record_origin"] = (
            "reconstructed_from_conversation"
        )

        decisions.loc[idx, "recorded_utc"] = (
            timestamp.isoformat()
        )

counts = decisions["decision"].value_counts().to_dict()

assert counts == {
    "pending": 1303,
    "D": 14,
    "B": 7,
    "A": 3
}

temp = decision_path.with_suffix(".tmp")

decisions.to_csv(temp, index=False)
temp.replace(decision_path)

print("\nPrevious visual decisions recovered: PASS")

print(
    decisions["decision"]
    .value_counts()
    .to_string()
)

# =================================================
# 5. SAVE ACCEPTANCE RULES AND CONFIGURATION
# =================================================

rules = {
    "A": "Accept: no visible damaging errors",
    "B": "Repair: background remnants or halo",
    "C": "Critical: incorrect loss of leaf or disease features",
    "D": "Uncertain: higher-resolution review required"
}

(QA / "mask_acceptance_rules.json").write_text(
    json.dumps(rules, indent=4)
)

config = {
    "data": str(DATA),
    "mask_run": str(MASK_RUN),
    "queue_path": str(queue_path),
    "decision_path": str(decision_path),
    "sheet_directory": str(SHEETS),
    "queue_sha256": sha(queue_path),
    "development_manifest_sha256": sha(manifest_path),
    "batch_size": 8
}

(QA / "review_config.json").write_text(
    json.dumps(config, indent=4)
)

# =================================================
# 6. SAVE REUSABLE PYTHON REVIEW MODULE
# =================================================

module_code = '''
import json
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from IPython.display import display

QA = Path(__file__).resolve().parent

CONFIG = json.loads(
    (QA / "review_config.json").read_text()
)

DATA = Path(CONFIG["data"])
MASK_RUN = Path(CONFIG["mask_run"])
SHEETS = Path(CONFIG["sheet_directory"])

queue_path = Path(CONFIG["queue_path"])

assert hashlib.sha256(
    queue_path.read_bytes()
).hexdigest() == CONFIG["queue_sha256"]

queue = pd.read_csv(
    queue_path, keep_default_na=False
)

def show_mask_batch(priority="P1", batch=1,
                    batch_size=8, show=True):

    subset = queue.loc[
        queue["review_priority"]
        .str.startswith(priority + "_")
    ].sort_values("review_order")

    total = int(np.ceil(len(subset) / batch_size))

    assert 1 <= batch <= total

    frame = subset.iloc[
        (batch-1)*batch_size:batch*batch_size
    ]

    sheet = Image.new(
        "RGB",
        (1280, int(np.ceil(len(frame)/2))*285),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for i, r in enumerate(
        frame.itertuples(index=False)
    ):

        source_path = DATA / r.relative_path
        mask_path = MASK_RUN / r.mask_path

        assert hashlib.sha256(
            mask_path.read_bytes()
        ).hexdigest() == r.mask_sha256

        with Image.open(source_path) as im:
            original = ImageOps.exif_transpose(im).convert("RGB")

        with Image.open(mask_path) as m:
            mask = np.asarray(m.convert("L")) > 0

        rgb = np.asarray(original)

        assert mask.shape == rgb.shape[:2]

        overlay = rgb.copy()

        overlay[~mask] = (
            0.25 * overlay[~mask]
            + 0.75 * np.array([210, 100, 210])
        ).astype(np.uint8)

        original.thumbnail((305, 220))

        overlay_img = Image.fromarray(overlay)
        overlay_img.thumbnail((305, 220))

        x = (i % 2) * 640
        y = (i // 2) * 285

        draw.rectangle(
            (x+2, y+2, x+637, y+282),
            outline="#999999"
        )

        draw.text(
            (x+8, y+6),
            f"{r.review_id} | {r.file_id} | {r.canonical_label}",
            fill="black"
        )

        draw.text(
            (x+8, y+22),
            f"Original | Overlay | FG={r.foreground_fraction:.3f}",
            fill="black"
        )

        sheet.paste(original, (x+8, y+42))
        sheet.paste(overlay_img, (x+325, y+42))

        draw.text(
            (x+8, y+266),
            str(r.flags)[:105],
            fill="black"
        )

    path = SHEETS / f"{priority}_batch_{batch:03d}.png"

    sheet.save(path)

    print(f"{priority} | Batch {batch}/{total}")
    print(frame[["review_id", "file_id", "flags"]].to_string(index=False))

    if show:
        display(sheet)

    return path
'''

module_path = QA / "mask_review_tools.py"

module_path.write_text(module_code)

# Verify that the saved module compiles

compile(module_code, str(module_path), "exec")

import sys
import importlib

sys.path.insert(0, str(QA))

import mask_review_tools

importlib.reload(mask_review_tools)

show_mask_batch = mask_review_tools.show_mask_batch

print("\nReusable review module saved: PASS")

# =================================================
# 7. GENERATE NEXT THREE BATCHES
# =================================================

next_sheets = []

for batch in [4, 5, 6]:

    path = show_mask_batch(
        priority="P1",
        batch=batch,
        batch_size=8,
        show=False
    )

    next_sheets.append(path)

# =================================================
# 8. SAVE RECOVERY CHECKPOINT
# =================================================

checkpoint = {
    "cell": 53,
    "recorded_utc": timestamp.isoformat(),

    "mask_generation_run": RUN_ID,

    "original_zip_checksum_verified":
        archive_verified,

    "mask_checksums_verified": 2504,

    "review_queue_size": 1327,

    "conversation_reconstructed_decisions": 24,

    "original_review_timestamps_recovered": False,

    "accepted": 3,
    "repair_required": 7,
    "critical": 0,
    "uncertain": 14,
    "pending": 1303,

    "decision_file_sha256": sha(decision_path),

    "review_module_sha256": sha(module_path),

    "next_batches": [4, 5, 6],

    "full_visual_qa_complete": False,

    "stage02_quality_gate_passed": False,

    "internal_test_images_opened": 0,
    "target_images_opened": 0
}

checkpoint_path = QA / "cell53_recovery_checkpoint.json"

checkpoint_path.write_text(
    json.dumps(checkpoint, indent=4)
)

# =================================================
# 9. IMMEDIATE COMPACT BACKUP
# =================================================

run = timestamp.strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

BACKUP = WORK / (
    f"BI-EDE_VisualQA_Cell53_{run}.zip"
)

with zipfile.ZipFile(
    BACKUP, "x", zipfile.ZIP_DEFLATED
) as z:

    for path in sorted(QA.rglob("*")):

        if path.is_file() and path.suffix != ".pyc":

            z.write(path, path.relative_to(QA))

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

checksum = sha(BACKUP)

Path(str(BACKUP) + ".sha256").write_text(
    f"{checksum}  {BACKUP.name}\\n"
)

print("\nRECOVERY BACKUP")

print("Backup:", BACKUP)
print("SHA256:", checksum)
print("ZIP integrity: PASS")

print("\nSTATUS: CELL 53 COMPLETE")
print("MASK RECOVERY: PASS")
print("VISUAL DECISIONS RECOVERED: 24")
print("PENDING INITIAL REVIEWS: 1303")
print("TEST DATA: LOCKED")

# =================================================
# 10. DISPLAY REVIEW SHEETS AFTER BACKUP
# =================================================

for path in next_sheets:

    print("\n", path.name)

    with Image.open(path) as im:
        display(im.copy())
