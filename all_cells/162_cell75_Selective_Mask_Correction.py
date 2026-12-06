# BI-EDE | Stage 02 | Scientific Cell 75
# Selective Mask Correction

import cv2
import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from datetime import datetime, timezone

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

PREV = ROOT / (
    "bulk_qa_completion/20261130T073436_226258Z"
)

FOCUSED = ROOT / (
    "targeted_repair_qa/20261130T074557_807903Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "selective_mask_correction" / RUN

cv2.setNumThreads(1)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Evidence integrity
# ==========================================

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

config = json.loads(
    (FOCUSED / "checkpoint.json").read_text()
)

for name, checksum in config["artifacts"].items():
    assert sha(FOCUSED / name) == checksum

previous = json.loads(
    (PREV / "bulk_qa_config.json").read_text()
)

assert sha(PREV / "repair_candidates.csv") == (
    previous["artifacts"]["repair_candidates.csv"]
)

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

assert sha(DATA / "manifest.csv") == (
    report["development_manifest_sha256"]
)

queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(queue_path) == (
    report["prioritized_review_queue_sha256"]
)

manifest = pd.read_csv(
    DATA / "manifest.csv"
).set_index("file_id")

queue = pd.read_csv(
    queue_path
).set_index("file_id")

repairs = pd.read_csv(
    PREV / "repair_candidates.csv"
)

components = pd.read_csv(
    FOCUSED / "remaining_components.csv"
)

assert len(repairs) == 21
assert len(components) == 10

print("Previous evidence: PASS")
print("Development-only isolation: PASS")

OUT.mkdir(parents=True, exist_ok=False)

MASKS = OUT / "corrected_candidates"
MASKS.mkdir()

# ==========================================
# 2. Explicit component decisions
# ==========================================

remove = {
    "MASKQA_0001": [1],
    "MASKQA_0384": [2],
    "MASKQA_0117": [1],
    "MASKQA_0453": [2],
    "MASKQA_0629": [3],
    "MASKQA_0909": [2],
    "MASKQA_1032": [2]
}

preserve = {
    "MASKQA_0199": [1],
    "MASKQA_0211": [2],
    "MASKQA_0629": [2]
}

remove_pairs = {
    (rid, cid)
    for rid, ids in remove.items()
    for cid in ids
}

preserve_pairs = {
    (rid, cid)
    for rid, ids in preserve.items()
    for cid in ids
}

expected_pairs = set(zip(
    components["review_id"],
    components["component_id"]
))

assert len(remove_pairs) == 7
assert len(preserve_pairs) == 3

assert not remove_pairs & preserve_pairs

assert remove_pairs | preserve_pairs == expected_pairs

components["proposed_action"] = [
    "remove_candidate"
    if (r.review_id, r.component_id) in remove_pairs
    else "preserve_possible_tissue"
    for r in components.itertuples(index=False)
]

components["reviewer"] = (
    "AI_assisted_focused_visual_review"
)

components.to_csv(
    OUT / "component_decisions.csv",
    index=False
)

# Prior candidates with satisfactory
# contact-sheet-level appearance.

preview_accepted = {
    "MASKQA_0050",
    "MASKQA_0187",
    "MASKQA_0201",
    "MASKQA_0408",
    "MASKQA_0411",
    "MASKQA_0455",
    "MASKQA_0460",
    "MASKQA_0541",
    "MASKQA_1104"
}

uncertain = {
    "MASKQA_0155",
    "MASKQA_0199",
    "MASKQA_0211",
    "MASKQA_1041"
}

blue_case = "MASKQA_1037"

assert (
    preview_accepted
    | uncertain
    | set(remove)
    | {blue_case}
) == set(repairs["review_id"])

# ==========================================
# 3. Selective correction
# ==========================================

records = []

def overlay(rgb, mask):

    arr = rgb.copy()
    arr[~mask] = [220, 140, 220]

    return Image.fromarray(arr)

def append_preview(sheet, row, rid, fid,
                   rgb, old, new):

    y = row * 315

    draw = ImageDraw.Draw(sheet)

    removed = old & ~new

    draw.text(
        (8, y+5),
        f"{rid} | {fid} | "
        f"Newly removed: {removed.sum()}",
        fill="black"
    )

    diff = rgb.copy()
    diff[removed] = [255, 0, 0]

    views = [
        Image.fromarray(rgb),
        overlay(rgb, old),
        overlay(rgb, new),
        Image.fromarray(diff)
    ]

    titles = [
        "Original",
        "Previous candidate",
        "New candidate",
        "Newly removed pixels"
    ]

    for j, (im, title) in enumerate(
        zip(views, titles)
    ):

        x = j*335 + 5

        draw.text(
            (x, y+23),
            title,
            fill="black"
        )

        im.thumbnail((320, 275))

        sheet.paste(im, (x, y+40))

    return sheet

sheet = Image.new(
    "RGB", (1350, 1260), "#eeeeee"
)

sheet_pos = 0
sheet_num = 1

for r in repairs.itertuples(index=False):

    rid = r.review_id
    fid = r.file_id

    source = manifest.loc[fid]
    q = queue.loc[fid]

    source_path = DATA / source["relative_path"]
    original_mask_path = MASK_RUN / q["mask_path"]
    previous_path = PREV / r.candidate_path

    assert sha(source_path) == source["sha256"]

    assert sha(original_mask_path) == (
        r.original_mask_sha256
    )

    assert sha(previous_path) == (
        r.candidate_sha256
    )

    with Image.open(source_path) as im:
        rgb = np.array(
            ImageOps.exif_transpose(im).convert("RGB")
        )

    with Image.open(original_mask_path) as im:
        original_mask = np.asarray(
            im.convert("L")
        ) > 0

    with Image.open(previous_path) as im:
        old = np.asarray(im.convert("L")) > 0

    assert old.shape == original_mask.shape
    assert old.shape == rgb.shape[:2]
    assert not np.any(old & ~original_mask)

    new = old.copy()

    method = "retain_previous_candidate"

    # --------------------------------------
    # A. Remove specified detached components
    # --------------------------------------

    if rid in remove:

        n, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                old.astype(np.uint8),
                connectivity=8
            )
        )

        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        for cid in remove[rid]:

            assert 0 < cid < n
            assert cid != largest

            expected = components.loc[
                components["review_id"].eq(rid)
                & components["component_id"].eq(cid)
            ]

            assert len(expected) == 1

            e = expected.iloc[0]

            assert stats[cid].tolist() == [
                int(e["x"]),
                int(e["y"]),
                int(e["width"]),
                int(e["height"]),
                int(e["area"])
            ]

            new[labels == cid] = False

        assert np.array_equal(
            new[labels == largest],
            old[labels == largest]
        )

        for cid in preserve.get(rid, []):

            assert np.array_equal(
                new[labels == cid],
                old[labels == cid]
            )

        method = "explicit_component_removal"

        del labels

    # --------------------------------------
    # B. Connected blue background candidate
    # --------------------------------------

    elif rid == blue_case:

        assert fid == "SRC_002610"

        red = rgb[:, :, 0].astype(np.int16)
        green = rgb[:, :, 1].astype(np.int16)
        blue = rgb[:, :, 2].astype(np.int16)

        # Conservative blue-dominance criterion.
        # Restricted to this specific image.

        possible_blue = (
            old
            & (blue - green >= 5)
            & (blue - red >= 12)
        )

        h, w = old.shape

        # Restrict to the observed left/lower region.

        possible_blue[:int(h*0.30), :] = False
        possible_blue[:, int(w*0.72):] = False

        n, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                possible_blue.astype(np.uint8),
                connectivity=8
            )
        )

        if n > 1:

            largest_blue = 1 + np.argmax(
                stats[1:, cv2.CC_STAT_AREA]
            )

            new[labels == largest_blue] = False

        method = "image_specific_blue_region_candidate"

        del red, green, blue, labels, possible_blue

    # --------------------------------------
    # C. Preservation checks
    # --------------------------------------

    assert new.any()
    assert not np.any(new & ~old)
    assert not np.any(new & ~original_mask)

    newly_removed = int((old & ~new).sum())

    total_removed = int(
        (original_mask & ~new).sum()
    )

    mask_path = MASKS / f"{fid}.png"

    Image.fromarray(
        new.astype(np.uint8)*255
    ).save(
        mask_path,
        compress_level=1
    )

    with Image.open(mask_path) as im:

        restored = np.asarray(
            im.convert("L")
        ) > 0

    assert np.array_equal(restored, new)

    if rid in preview_accepted:

        review_status = "provisional_preview_acceptance"

    elif rid in uncertain:

        review_status = "uncertain_preserved"

    else:

        review_status = "new_candidate_pending_review"

    records.append({
        "review_id": rid,
        "file_id": fid,
        "canonical_label": r.canonical_label,
        "method": method,
        "newly_removed_pixels": newly_removed,
        "total_removed_pixels": total_removed,
        "newly_removed_fraction":
            newly_removed / int(old.sum()),
        "original_mask_sha256":
            r.original_mask_sha256,
        "previous_candidate_sha256":
            r.candidate_sha256,
        "corrected_candidate_sha256":
            sha(mask_path),
        "corrected_candidate_path":
            str(mask_path.relative_to(OUT)),
        "review_status": review_status
    })

    # Preview only the eight new correction cases.

    if rid in remove or rid == blue_case:

        sheet = append_preview(
            sheet,
            sheet_pos,
            rid,
            fid,
            rgb,
            old,
            new
        )

        sheet_pos += 1

        if sheet_pos == 4:

            name = (
                f"Selective_Correction_{sheet_num:02d}.png"
            )

            sheet.save(OUT / name)

            print("Saved:", name, flush=True)

            sheet_num += 1
            sheet_pos = 0

            sheet = Image.new(
                "RGB", (1350, 1260), "#eeeeee"
            )

    del rgb, original_mask, old, new, restored

# ==========================================
# 4. Correction summary
# ==========================================

results = pd.DataFrame(records)

assert len(results) == 21
assert results["file_id"].is_unique

assert results["review_status"].value_counts().to_dict() == {
    "provisional_preview_acceptance": 9,
    "new_candidate_pending_review": 8,
    "uncertain_preserved": 4
}

assert results.loc[
    results["method"].eq("explicit_component_removal"),
    "newly_removed_pixels"
].gt(0).all()

results_path = OUT / "selective_correction_results.csv"

results.to_csv(results_path, index=False)

print("\nCOMPONENT DECISIONS")

print(
    components["proposed_action"].value_counts()
)

print("\nNEW CORRECTION RESULTS")

print(
    results.loc[
        results["method"].ne(
            "retain_previous_candidate"
        ),
        [
            "review_id",
            "file_id",
            "newly_removed_pixels",
            "newly_removed_fraction"
        ]
    ].to_string(index=False)
)

print("\nCANDIDATE REVIEW STATUS")

print(
    results["review_status"].value_counts()
)

print("\nBLUE REGION CORRECTION")

print(
    results.loc[
        results["review_id"].eq(blue_case),
        [
            "file_id",
            "newly_removed_pixels",
            "newly_removed_fraction"
        ]
    ].to_string(index=False)
)

# ==========================================
# 5. Save and verify evidence
# ==========================================

checkpoint = {
    "cell": 75,
    "run_id": RUN,
    "candidate_masks_saved": 21,
    "explicit_removal_components": 7,
    "preserved_components": 3,
    "provisional_preview_acceptance": 9,
    "uncertain_candidates": 4,
    "new_candidates_pending_review": 8,
    "blue_region_final_acceptance": False,
    "original_masks_modified": False,
    "master_review_decisions_modified": False,
    "full_mask_qa_complete": False,
    "definitive_training_authorized": False,
    "test_data_access": "locked",
    "artifacts": {
        str(p.relative_to(OUT)): sha(p)
        for p in OUT.rglob("*")
        if p.is_file()
    }
}

(OUT / "checkpoint.json").write_text(
    json.dumps(checkpoint, indent=4)
)

backup = Path(
    f"/kaggle/working/BI-EDE_Cell75_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED,
    compresslevel=1
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():

            z.write(p, p.relative_to(OUT))

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in OUT.rglob("*"):

        if p.is_file():

            assert hashlib.sha256(
                z.read(str(p.relative_to(OUT)))
            ).hexdigest() == sha(p)

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 75 COMPLETE")
print("SELECTIVE CORRECTION: GENERATED")
print("ORIGINAL MASKS: UNCHANGED")
print("FINAL VISUAL QA: PENDING")
print("TEST DATA: LOCKED")
