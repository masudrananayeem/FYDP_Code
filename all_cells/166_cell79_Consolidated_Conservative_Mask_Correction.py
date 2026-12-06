# BI-EDE | Stage 02 | Scientific Cell 79
# Consolidated Conservative Mask Correction

import cv2
import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from datetime import datetime, timezone
from IPython.display import FileLink, display

ROOT = Path("/kaggle/working/BI-EDE_Stage02")
BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

PREV = ROOT / (
    "bulk_mask_qa_complete/20261130T082515_521995Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "final_mask_correction_candidates" / RUN
SHEETS = OUT / "contact_sheets"
CANDIDATES = OUT / "corrected_masks"

cv2.setNumThreads(1)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

# ==========================================
# 1. Verify previous evidence
# ==========================================

assert DATA.is_dir() and REC.is_dir()

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected input dataset"

previous = json.loads(
    (PREV / "checkpoint.json").read_text()
)

for name, checksum in previous["artifacts"].items():
    assert sha(PREV / name) == checksum, name

ledger_path = PREV / "version_aware_mask_qa.csv"

ledger = pd.read_csv(
    ledger_path, keep_default_na=False
)

assert len(ledger) == 1327
assert ledger["file_id"].is_unique

assert ledger["candidate_decision"].value_counts().to_dict() == {
    "A": 980,
    "D": 347
}

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

manifest_path = DATA / "manifest.csv"
queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(manifest_path) == report[
    "development_manifest_sha256"
]

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

manifest = pd.read_csv(manifest_path)
queue = pd.read_csv(queue_path)

assert len(manifest) == 2504
assert len(queue) == 1327

assert manifest["file_id"].is_unique
assert queue["file_id"].is_unique

assert set(queue["file_id"]) == set(ledger["file_id"])

assert set(manifest["proposed_split"]) == {
    "train", "selection", "fusion"
}

assert manifest.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

source_lookup = manifest.set_index("file_id")
queue_lookup = queue.set_index("file_id")

cases = ledger.loc[
    ledger["candidate_decision"].eq("D")
].copy()

assert len(cases) == 347

priority_order = {
    "substantial_residual_review": 0,
    "focused_followup": 1,
    "bulk_uncertain_followup": 2,
    "conservative_preservation": 3
}

cases["priority_order"] = cases[
    "correction_priority"
].map(priority_order)

assert cases["priority_order"].notna().all()

cases = cases.sort_values(
    ["priority_order", "canonical_label", "file_id"]
).reset_index(drop=True)

print("Previous QA evidence: PASS")
print("Development-only isolation: PASS")
print("Source group isolation: PASS")
print("Uncertain cases:", len(cases))

SHEETS.mkdir(parents=True)
CANDIDATES.mkdir()

# ==========================================
# 2. Conservative correction function
# ==========================================

def propose_correction(rgb, mask):

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8
        )
    )

    assert n >= 2

    largest = 1 + int(
        np.argmax(stats[1:, cv2.CC_STAT_AREA])
    )

    candidate = mask.copy()
    foreground = int(mask.sum())

    removed = []

    for component in range(1, n):

        # Never remove the largest leaf component.

        if component == largest:
            continue

        x, y, w, h, area = (
            stats[component].tolist()
        )

        # Large components require focused inspection.

        if area > 0.10 * foreground:
            continue

        region = (
            labels[y:y+h, x:x+w] == component
        )

        pixels = rgb[y:y+h, x:x+w][region]

        low = pixels.min(axis=1)
        chroma = pixels.max(axis=1) - low

        # Previously used restrictive candidate rule.

        strict = (
            area <= 0.02 * foreground
            and np.all(low >= 200)
            and np.all(chroma <= 20)
        )

        # Additional neutral-remnant candidate rule.
        # Requires visual review before acceptance.

        neutral = (
            np.median(low) >= 200
            and np.quantile(low, 0.10) >= 170
            and np.all(chroma <= 25)
        )

        if not (strict or neutral):
            continue

        candidate[y:y+h, x:x+w][region] = False

        removed.append({
            "component_id": int(component),
            "area": int(area),
            "bbox": [x, y, w, h],
            "rule": (
                "strict" if strict
                else "neutral_candidate"
            )
        })

    # No added foreground pixels.
    assert not np.any(candidate & ~mask)

    # Main connected foreground remains intact.
    assert np.array_equal(
        candidate[labels == largest],
        mask[labels == largest]
    )

    assert candidate.any()

    removed_pixels = int(
        np.count_nonzero(mask & ~candidate)
    )

    assert removed_pixels == sum(
        x["area"] for x in removed
    )

    # Limit cumulative removal to 10% of foreground.
    if removed_pixels > 0.10 * foreground:
        return mask.copy(), [], True

    return candidate, removed, False

# ==========================================
# 3. Compact review visualization
# ==========================================

def preview_views(original, old, new):

    small = original.copy()
    small.thumbnail((155, 155))

    rgb = np.array(small)

    old_small = np.asarray(
        Image.fromarray(
            old.astype(np.uint8) * 255
        ).resize(
            small.size,
            Image.Resampling.NEAREST
        )
    ) > 0

    new_small = np.asarray(
        Image.fromarray(
            new.astype(np.uint8) * 255
        ).resize(
            small.size,
            Image.Resampling.NEAREST
        )
    ) > 0

    overlay = rgb.copy()
    overlay[~new_small] = [220, 140, 220]

    difference = rgb.copy()

    changed = (
        old_small & ~new_small
    )

    # Enlarge only the red visualization marker.
    # This does not modify the actual mask.

    marked = cv2.dilate(
        changed.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        iterations=1
    ) > 0

    difference[marked] = [255, 0, 0]

    return [
        small,
        Image.fromarray(overlay),
        Image.fromarray(difference)
    ]

# ==========================================
# 4. Process all 347 uncertain masks
# ==========================================

records = []

PER_SHEET = 24
CELL_W = 490
CELL_H = 205

for start in range(0, len(cases), PER_SHEET):

    batch = cases.iloc[start:start + PER_SHEET]

    sheet_no = start // PER_SHEET + 1

    sheet_name = (
        f"Final_Correction_{sheet_no:03d}.png"
    )

    rows = int(np.ceil(len(batch) / 3))

    sheet = Image.new(
        "RGB",
        (CELL_W * 3, CELL_H * rows),
        "#eeeeee"
    )

    draw = ImageDraw.Draw(sheet)

    for pos, r in enumerate(
        batch.itertuples(index=False)
    ):

        s = source_lookup.loc[r.file_id]
        q = queue_lookup.loc[r.file_id]

        assert q["review_id"] == r.review_id
        assert s["canonical_label"] == r.canonical_label

        source_path = DATA / s["relative_path"]

        assert source_path.resolve().is_relative_to(
            DATA.resolve()
        )

        assert sha(source_path) == s["sha256"]

        # Resolve the actual current mask version.

        if r.candidate_mask_version == "original":

            mask_path = MASK_RUN / q["mask_path"]
            expected_hash = q["mask_sha256"]

        else:

            assert r.candidate_mask_path
            assert r.candidate_mask_sha256

            mask_path = Path(r.candidate_mask_path)
            expected_hash = r.candidate_mask_sha256

        assert (
            mask_path.resolve().is_relative_to(
                MASK_RUN.resolve()
            )
            or mask_path.resolve().is_relative_to(
                ROOT.resolve()
            )
        )

        assert sha(mask_path) == expected_hash

        with Image.open(source_path) as im:
            original = ImageOps.exif_transpose(
                im
            ).convert("RGB")

        rgb = np.asarray(original)

        with Image.open(mask_path) as im:
            mask = np.asarray(
                im.convert("L")
            ) > 0

        assert mask.shape == rgb.shape[:2]

        assert mask.any()
        assert not mask.all()

        candidate, removed, capped = propose_correction(
            rgb, mask
        )

        removed_pixels = int(
            np.count_nonzero(mask & ~candidate)
        )

        fraction = (
            removed_pixels / int(mask.sum())
        )

        assert fraction <= 0.10

        # Save only changed masks.

        if removed_pixels > 0:

            candidate_path = (
                CANDIDATES / f"{r.file_id}.png"
            )

            Image.fromarray(
                candidate.astype(np.uint8) * 255
            ).save(
                candidate_path,
                compress_level=1
            )

            candidate_hash = sha(candidate_path)

            with Image.open(candidate_path) as im:
                saved = np.asarray(
                    im.convert("L")
                ) > 0

            assert np.array_equal(saved, candidate)

            status = "changed_pending_review"

        else:

            candidate_path = mask_path
            candidate_hash = expected_hash

            status = "unchanged_pending_review"

        # Prepare contact sheet.

        x = (pos % 3) * CELL_W
        y = (pos // 3) * CELL_H

        draw.rectangle(
            (
                x, y,
                x + CELL_W - 1,
                y + CELL_H - 1
            ),
            outline="#aaaaaa"
        )

        draw.text(
            (x + 5, y + 3),
            f"{pos+1:02d} | {r.review_id} | {r.file_id}",
            fill="black"
        )

        draw.text(
            (x + 5, y + 17),
            (
                f"{r.canonical_label} | "
                f"Removed: {removed_pixels} | "
                f"{fraction:.2%}"
            ),
            fill="black"
        )

        views = preview_views(
            original, mask, candidate
        )

        for j, (view, title) in enumerate(zip(
            views,
            ["Original", "Candidate", "Removed: red"]
        )):

            xx = x + 5 + j * 161

            draw.text(
                (xx, y + 31),
                title,
                fill="black"
            )

            sheet.paste(view, (xx, y + 45))

        records.append({
            "review_id": r.review_id,
            "file_id": r.file_id,
            "canonical_label": r.canonical_label,
            "partition": s["proposed_split"],
            "previous_priority": r.correction_priority,
            "sheet": sheet_name,
            "position": pos + 1,
            "parent_mask_path": str(mask_path),
            "parent_mask_sha256": expected_hash,
            "candidate_mask_path": str(candidate_path),
            "candidate_mask_sha256": candidate_hash,
            "removed_pixels": removed_pixels,
            "removed_foreground_fraction": fraction,
            "removed_components": len(removed),
            "component_details": json.dumps(removed),
            "cumulative_removal_cap_triggered": capped,
            "main_component_preserved": True,
            "candidate_status": status,
            "visual_decision": "pending"
        })

        del original, rgb, mask, candidate, views

    sheet.save(SHEETS / sheet_name)

    print(
        "Saved:", sheet_name,
        "| Processed:",
        len(records), "/ 347",
        flush=True
    )

# ==========================================
# 5. Verify correction coverage
# ==========================================

results = pd.DataFrame(records)

assert len(results) == 347
assert results["review_id"].is_unique

assert set(results["review_id"]) == set(
    cases["review_id"]
)

assert results["main_component_preserved"].all()

assert results[
    "removed_foreground_fraction"
].le(0.10).all()

results["sheet_sha256"] = results["sheet"].map({
    p.name: sha(p)
    for p in SHEETS.glob("*.png")
})

assert results["sheet_sha256"].notna().all()

results.to_csv(
    OUT / "correction_candidates.csv",
    index=False
)

summary = results.groupby(
    "canonical_label"
).agg(
    inspected=("file_id", "count"),
    changed=(
        "removed_pixels",
        lambda x: int((x > 0).sum())
    ),
    removed_pixels=("removed_pixels", "sum"),
    removed_components=("removed_components", "sum"),
    max_removed_fraction=(
        "removed_foreground_fraction", "max"
    )
)

summary["unchanged"] = (
    summary["inspected"] - summary["changed"]
)

print("\nCORRECTION SUMMARY")
print(summary.round(4).to_string())

summary.to_csv(
    OUT / "correction_summary.csv"
)

print("\nCANDIDATE STATUS")
print(results["candidate_status"].value_counts())

# ==========================================
# 6. Development coverage audit
# ==========================================

coverage = manifest[
    ["file_id", "canonical_label", "proposed_split"]
].merge(
    ledger[["file_id", "candidate_decision"]],
    on="file_id",
    how="left",
    validate="one_to_one"
)

coverage["candidate_decision"] = coverage[
    "candidate_decision"
].fillna("outside_review_queue")

assert len(coverage) == 2504

assert coverage["candidate_decision"].value_counts().to_dict() == {
    "outside_review_queue": 1177,
    "A": 980,
    "D": 347
}

coverage_summary = pd.crosstab(
    [
        coverage["proposed_split"],
        coverage["canonical_label"]
    ],
    coverage["candidate_decision"]
)

print("\nDEVELOPMENT MASK COVERAGE")
print(coverage_summary.to_string())

coverage_summary.to_csv(
    OUT / "development_mask_coverage.csv"
)

# Existing decisions must remain unchanged.

assert sha(ledger_path) == previous["artifacts"][
    "version_aware_mask_qa.csv"
]

print("\nPrevious decisions preserved: PASS")
print("Main component preservation: PASS")
print("Original masks overwritten: 0")

# ==========================================
# 7. Checkpoint
# ==========================================

checkpoint = {
    "cell": 79,
    "run_id": RUN,
    "uncertain_cases_processed": 347,
    "changed_candidates": int(
        results["removed_pixels"].gt(0).sum()
    ),
    "unchanged_candidates": int(
        results["removed_pixels"].eq(0).sum()
    ),
    "contact_sheets": len(list(SHEETS.glob("*.png"))),
    "parent_ledger_sha256": sha(ledger_path),
    "previous_acceptance_count": 980,
    "new_visual_acceptances": 0,
    "main_component_preservation_pass": True,
    "original_masks_modified": False,
    "final_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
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

# ==========================================
# 8. Review ZIP and research backup
# ==========================================

review_zip = Path(
    f"/kaggle/working/BI-EDE_Cell79_Review_{RUN}.zip"
)

with zipfile.ZipFile(
    review_zip, "x", zipfile.ZIP_STORED
) as z:

    for p in sorted(SHEETS.glob("*.png")):
        z.write(p, p.name)

    z.write(
        OUT / "correction_candidates.csv",
        "correction_candidates.csv"
    )

    z.write(
        OUT / "checkpoint.json",
        "checkpoint.json"
    )

with zipfile.ZipFile(review_zip) as z:
    assert z.testzip() is None

backup = Path(
    f"/kaggle/working/BI-EDE_Cell79_Backup_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_STORED
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():
            z.write(
                p, str(p.relative_to(OUT))
            )

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for name, checksum in checkpoint["artifacts"].items():
        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == checksum

backup.with_suffix(".zip.sha256").write_text(
    f"{sha(backup)}  {backup.name}\n"
)

print("\nOutput directory:", OUT)
print("Review ZIP:", review_zip)
print("Review ZIP SHA256:", sha(review_zip))

print("Backup:", backup)
print("Backup SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 79 COMPLETE")
print("UNCERTAIN CASES PROCESSED: 347")
print("CORRECTION CANDIDATES:",
      checkpoint["changed_candidates"])
print("UNCHANGED:",
      checkpoint["unchanged_candidates"])
print("REVIEW SHEETS:",
      checkpoint["contact_sheets"])
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")

display(FileLink(review_zip.name))
