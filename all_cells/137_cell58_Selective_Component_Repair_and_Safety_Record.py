# BI-EDE | Scientific Cell 58
# Selective Component Repair and Safety Record

import cv2
import json
import hashlib
import zipfile
import pandas as pd
import numpy as np

from pathlib import Path
from PIL import Image
from datetime import datetime, timezone

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

MASK_RUN = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-stage02-mask-recovery/"
    "development_masks/20261130T044749_526056Z"
)

PILOT = ROOT / (
    "mask_repair_pilot/20261130T061242_489765Z"
)

QA = ROOT / "repair_component_qa"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "selective_repair" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

cv2.setNumThreads(1)

# 1. Verify existing evidence

review_path = QA / "component_safety_review.csv"

checkpoint = json.loads(
    (QA / "checkpoint.json").read_text()
)

assert sha(review_path) == checkpoint[
    "component_review_sha256"
]

components = pd.read_csv(review_path)

assert len(components) == 67
assert components["component_id"].is_unique

assert set(components["component_id"]) == {
    f"RC_{i:03d}" for i in range(1, 68)
}

pilot = pd.read_csv(
    PILOT / "repair_pilot_results.csv"
)

changed = pilot.loc[pilot["mask_changed"]]

assert len(changed) == 13
assert changed["partition"].eq("train").all()

quality_path = MASK_RUN / "mask_quality_report.csv"

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

assert sha(quality_path) == report[
    "mask_quality_report_sha256"
]

quality = pd.read_csv(
    quality_path
).set_index("file_id")

print("Existing evidence integrity: PASS")

# 2. Record component safety decisions

preserve = {
    "RC_032": ("U", "Faint elongated structure"),
    "RC_037": ("U", "Possible stem remnant"),
    "RC_045": ("U", "Blurred elongated structure"),
    "RC_046": ("U", "Possible thin plant structure"),
    "RC_047": ("P", "Possible stem tissue"),
    "RC_048": ("P", "Possible branching stem"),
    "RC_055": ("U", "Ambiguous region near leaf edge"),
    "RC_064": ("U", "Faint linear structure"),
    "RC_066": ("P", "Possible detached stem tissue")
}

components["safety_decision"] = (
    components["component_id"].map(
        lambda x: preserve.get(x, ("S", ""))[0]
    )
)

components["review_notes"] = (
    components["component_id"].map(
        lambda x: preserve.get(
            x,
            ("S", "No visible plant tissue in reviewed crop")
        )[1]
    )
)

components["reviewer"] = (
    "AI_assisted_component_crop_review"
)

components["recorded_utc"] = (
    datetime.now(timezone.utc).isoformat()
)

counts = components[
    "safety_decision"
].value_counts().to_dict()

assert counts == {
    "S": 58,
    "U": 6,
    "P": 3
}

print("\nCOMPONENT SAFETY DECISIONS")
print(components["safety_decision"].value_counts())

# 3. Generate selectively repaired pilot masks

MASKS = OUT / "selectively_repaired_masks"

MASKS.mkdir(parents=True, exist_ok=False)

records = []

for r in changed.itertuples(index=False):

    q = quality.loc[r.file_id]

    old_path = MASK_RUN / q["mask_path"]

    candidate_path = (
        PILOT / "candidate_masks" /
        f"{r.file_id}.png"
    )

    assert sha(old_path) == r.original_mask_sha256
    assert sha(candidate_path) == r.candidate_mask_sha256

    with Image.open(old_path) as im:
        old = np.asarray(im.convert("L")) > 0

    with Image.open(candidate_path) as im:
        candidate = np.asarray(im.convert("L")) > 0

    assert old.shape == candidate.shape
    assert not np.any(candidate & ~old)

    removed = old & ~candidate

    assert int(removed.sum()) == r.removed_pixels

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            removed.astype(np.uint8),
            connectivity=8
        )
    )

    frame = components.loc[
        components["file_id"].eq(r.file_id)
    ]

    assert len(frame) == n - 1

    keep_removed = np.zeros(n, dtype=bool)

    matched = set()

    for c in frame.itertuples(index=False):

        expected = (
            int(c.bbox_x),
            int(c.bbox_y),
            int(c.bbox_width),
            int(c.bbox_height),
            int(c.removed_pixels)
        )

        matches = [
            i for i in range(1, n)
            if tuple(map(int, stats[i])) == expected
        ]

        assert len(matches) == 1

        i = matches[0]

        assert i not in matched
        matched.add(i)

        if c.safety_decision == "S":
            keep_removed[i] = True

    assert len(matched) == n - 1

    approved_removed = keep_removed[labels]

    selective = old & ~approved_removed

    # Verify preservation of ambiguous components

    restored_pixels = int(
        (selective & ~candidate).sum()
    )

    retained_removal = int(
        approved_removed.sum()
    )

    assert retained_removal + restored_pixels == (
        r.removed_pixels
    )

    assert not np.any(candidate & ~selective)
    assert not np.any(selective & ~old)

    path = MASKS / f"{r.file_id}.png"

    Image.fromarray(
        selective.astype(np.uint8) * 255
    ).save(path)

    records.append({
        "file_id": r.file_id,
        "canonical_label": r.canonical_label,
        "original_mask_sha256": sha(old_path),
        "selective_mask_sha256": sha(path),
        "approved_removed_components": int(
            frame["safety_decision"].eq("S").sum()
        ),
        "preserved_components": int(
            frame["safety_decision"].ne("S").sum()
        ),
        "removed_pixels": retained_removal,
        "restored_pixels": restored_pixels,
        "final_mask_qa": "pending"
    })

results = pd.DataFrame(records)

assert len(results) == 13

assert results[
    "approved_removed_components"
].sum() == 58

assert results[
    "preserved_components"
].sum() == 9

# 4. Save evidence

component_path = OUT / "component_safety_decisions.csv"
results_path = OUT / "selective_repair_results.csv"

components.to_csv(component_path, index=False)
results.to_csv(results_path, index=False)

summary = {
    "cell": 58,
    "run_id": RUN,
    "reviewed_components": 67,
    "safe_removal_candidates": 58,
    "possible_plant_tissue": 3,
    "uncertain_components": 6,
    "preserved_components": 9,
    "selective_pilot_masks": 13,
    "removed_pixels": int(
        results["removed_pixels"].sum()
    ),
    "restored_pixels": int(
        results["restored_pixels"].sum()
    ),
    "original_masks_modified": False,
    "automatic_global_repair_authorized": False,
    "full_mask_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "component_decisions_sha256": sha(component_path),
    "results_sha256": sha(results_path)
}

(OUT / "selective_repair_report.json").write_text(
    json.dumps(summary, indent=4)
)

print("\nSELECTIVE REPAIR SUMMARY")

print(
    results[[
        "file_id",
        "approved_removed_components",
        "preserved_components",
        "removed_pixels",
        "restored_pixels"
    ]].to_string(index=False)
)

print("\nTotal removed pixels:", summary["removed_pixels"])
print("Total restored pixels:", summary["restored_pixels"])

# 5. Immediate backup

backup = Path(
    f"/kaggle/working/BI-EDE_Cell58_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

with zipfile.ZipFile(backup) as z:
    assert z.testzip() is None

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 58 COMPLETE")
print("SELECTIVE PILOT REPAIR: PASS")
print("AMBIGUOUS COMPONENTS: PRESERVED")
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")
