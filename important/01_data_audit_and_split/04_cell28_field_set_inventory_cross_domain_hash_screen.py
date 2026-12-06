
# ============================================================
# BI-EDE | Stage 01 | Scientific Cell 28
# Target Inventory and Cross-Domain Hash Screening
# ============================================================

import hashlib
import json
import time
import io
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime, timezone

START = time.perf_counter()

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Research"
M = ROOT / "manifests"

SOURCE = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-source-dataset-raw/Public dataset"
)

TARGET = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-target-dataset-raw/primary dataset"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

# Target audit artifacts remain separate from
# source training artifacts.

OUT = WORK / "BI-EDE_Target_Audit" / RUN

PHASH_REVIEW_THRESHOLD = 6

assert SOURCE.is_dir()
assert TARGET.is_dir()

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

# ------------------------------------------------------------
# 1. Previous artifact verification
# ------------------------------------------------------------

assert sha(M / "archive_inventory.csv") == (
    "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce"
)

HASH_PATH = (
    M / "duplicate_audit/source_image_hashes.csv"
)

assert sha(HASH_PATH) == (
    "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da"
)

C27 = (
    M / "duplicate_audit/source_conservative_resolution"
    / "20261129T183914_671891Z"
)

report27 = json.loads(
    (C27 / "conservative_resolution_report.json").read_text()
)

for name, meta in report27["artifacts"].items():
    assert sha(C27 / name) == meta["sha256"], name

inv = pd.read_csv(M / "archive_inventory.csv")
old_hashes = pd.read_csv(HASH_PATH)

assert len(inv) == len(old_hashes) == 3415

source_reps = (
    old_hashes.sort_values("file_id")
    .drop_duplicates("pixel_hash")
)

assert len(source_reps) == 3281

rep_lookup = (
    source_reps.set_index("pixel_hash")["file_id"]
    .to_dict()
)

file_rep = {
    r.file_id: rep_lookup[r.pixel_hash]
    for r in old_hashes.itertuples(index=False)
}

print("Previous artifact integrity: PASS")
print("Source original records:", len(inv))
print("Source unique pixel representatives:", len(source_reps))
print("Target dataset access: PASS")

# ------------------------------------------------------------
# 2. Common decoded-pixel hash and D4 pHash
# ------------------------------------------------------------

def image_hashes(raw):

    with Image.open(io.BytesIO(raw)) as im:

        fmt = im.format
        original_mode = im.mode
        frames = getattr(im, "n_frames", 1)

        rgb = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(rgb)
        w, h = rgb.size

        pixel = hashlib.sha256(
            f"{w}x{h}|RGB|".encode()
            + arr.tobytes()
        ).hexdigest()

        gray = np.asarray(
            rgb.convert("L").resize(
                (32, 32),
                Image.Resampling.LANCZOS
            ),
            dtype=np.float32
        )

    hashes = []

    for base in [gray, np.fliplr(gray)]:

        for rotation in range(4):

            transformed = np.ascontiguousarray(
                np.rot90(base, rotation)
            )

            coeff = (
                cv2.dct(transformed)[:8, :8]
                .flatten()[1:]
            )

            bits = coeff > np.median(coeff)

            packed = np.packbits(
                np.append(bits, False)
            ).tobytes()

            hashes.append(
                int.from_bytes(packed, "big")
            )

    return {
        "pixel_hash_common": pixel,
        "width": w,
        "height": h,
        "format": fmt,
        "original_mode": original_mode,
        "frames": frames
    }, hashes

# ------------------------------------------------------------
# 3. Target inventory and integrity
# ------------------------------------------------------------

target_files = sorted(
    p for p in TARGET.rglob("*")
    if p.is_file()
)

assert target_files, "Target folder is empty"

target_rows = []
target_hash_bank = []

print("\nTARGET INVENTORY")

for i, path in enumerate(target_files, start=1):

    relative = path.relative_to(TARGET)

    record = {
        "file_id": f"TGT_{i:06d}",
        "relative_path": str(relative),
        "original_label": (
            relative.parts[0]
            if len(relative.parts) > 1
            else "unclassified"
        ),
        "size_bytes": path.stat().st_size,
        "extension": path.suffix.lower(),
        "sha256": "",
        "decode_status": "failed",
        "error": "",
        "canonical_label": "pending",
        "class_id": "pending",
        "plant_id": "unknown",
        "leaf_id": "unknown",
        "subtype": "unknown",
        "final_eligibility": "pending",
        "split": "unassigned"
    }

    try:

        raw = path.read_bytes()

        record["sha256"] = (
            hashlib.sha256(raw).hexdigest()
        )

        metrics, phashes = image_hashes(raw)

        record.update(metrics)

        record["decode_status"] = "valid"

        target_hash_bank.append({
            "file_id": record["file_id"],
            "hashes": phashes
        })

    except Exception as e:

        record["error"] = str(e)

    target_rows.append(record)

target = pd.DataFrame(target_rows)

valid = target.loc[
    target["decode_status"].eq("valid")
].copy().reset_index(drop=True)

failed = target.loc[
    ~target["decode_status"].eq("valid")
].copy()

assert len(valid) > 0

print("Total files:", len(target))
print("Valid decoded images:", len(valid))
print("Files not decoded:", len(failed))

print("\nTARGET CLASS COUNTS")

print(
    valid["original_label"]
    .value_counts().to_string()
)

print("\nTARGET IMAGE FORMATS")

print(
    valid["format"]
    .value_counts().to_string()
)

# ------------------------------------------------------------
# 4. Reconstruct common source reference hashes
# ------------------------------------------------------------

# Recompute the same hash implementation on both domains.
# Include source representatives from excluded groups too.

lookup = inv.set_index(
    "file_id", verify_integrity=True
)

source_rows = []
source_hash_bank = []

print("\nBUILDING SOURCE HASH REFERENCE")

for i, fid in enumerate(
    source_reps["file_id"], start=1
):

    r = lookup.loc[fid]

    path = SOURCE / r["relative_path"]

    raw = path.read_bytes()

    assert hashlib.sha256(raw).hexdigest() == (
        r["sha256"]
    ), fid

    metrics, phashes = image_hashes(raw)

    source_rows.append({
        "file_id": fid,
        "relative_path": r["relative_path"],
        "original_label": r["original_label"],
        "sha256": r["sha256"],
        "pixel_hash_common": metrics[
            "pixel_hash_common"
        ]
    })

    source_hash_bank.append(phashes)

    if i % 500 == 0 or i == len(source_reps):

        print(
            f"Source references: {i}/{len(source_reps)}"
        )

source_ref = pd.DataFrame(source_rows)

assert len(source_ref) == 3281

assert source_ref[
    "pixel_hash_common"
].is_unique

S = np.asarray(
    source_hash_bank,
    dtype=np.uint64
)

T = np.asarray(
    [r["hashes"] for r in target_hash_bank],
    dtype=np.uint64
)

assert S.shape == (3281, 8)
assert T.shape == (len(valid), 8)

assert valid["file_id"].tolist() == [
    r["file_id"] for r in target_hash_bank
]

# Map exact file hashes across all original source records.

source_file_matches = {}

for r in inv.itertuples(index=False):

    source_file_matches.setdefault(
        r.sha256, set()
    ).add(file_rep[r.file_id])

source_rep_index = {
    fid: i
    for i, fid in enumerate(source_ref["file_id"])
}

# ------------------------------------------------------------
# 5. Minimum D4 Hamming distance
# ------------------------------------------------------------

def minimum_d4(query, bank):

    result = np.full(
        len(bank), 64, dtype=np.uint8
    )

    for q in query:

        distance = np.bitwise_count(
            np.bitwise_xor(bank, q)
        ).min(axis=1)

        result = np.minimum(result, distance)

    return result

# ------------------------------------------------------------
# 6. Cross-domain candidate screening
# ------------------------------------------------------------

cross = []

source_pixels = source_ref[
    "pixel_hash_common"
].to_numpy()

print("\nCROSS-DOMAIN HASH SCREENING")

for i, r in enumerate(
    valid.itertuples(index=False)
):

    distances = minimum_d4(T[i], S)

    exact_pixel = (
        source_pixels == r.pixel_hash_common
    )

    exact_file_indices = {
        source_rep_index[fid]
        for fid in source_file_matches.get(
            r.sha256, set()
        )
    }

    candidate_indices = set(
        np.flatnonzero(
            exact_pixel
            | (distances <= PHASH_REVIEW_THRESHOLD)
        ).tolist()
    ) | exact_file_indices

    for j in sorted(candidate_indices):

        sr = source_ref.iloc[j]

        cross.append({
            "target_id": r.file_id,
            "source_id": sr["file_id"],
            "target_path": r.relative_path,
            "source_path": sr["relative_path"],
            "target_label": r.original_label,
            "source_label": sr["original_label"],
            "exact_file_match": (
                j in exact_file_indices
            ),
            "exact_pixel_match": bool(exact_pixel[j]),
            "minimum_d4_distance": int(distances[j]),
            "review_decision": "pending"
        })

    if (i + 1) % 100 == 0:

        print(
            f"Target images compared: {i+1}/{len(valid)}"
        )

# ------------------------------------------------------------
# 7. Target internal duplicate screening
# ------------------------------------------------------------

internal = []

target_pixels = valid[
    "pixel_hash_common"
].to_numpy()

target_shas = valid["sha256"].to_numpy()

print("\nTARGET INTERNAL HASH SCREENING")

for i in range(len(valid)):

    if i == 0:
        continue

    distances = minimum_d4(
        T[i], T[:i]
    )

    exact_file = (
        target_shas[:i] == target_shas[i]
    )

    exact_pixel = (
        target_pixels[:i] == target_pixels[i]
    )

    indices = np.flatnonzero(

        exact_file
        | exact_pixel
        | (distances <= PHASH_REVIEW_THRESHOLD)
    )

    for j in indices:

        a = valid.iloc[j]
        b = valid.iloc[i]

        internal.append({
            "target_id_a": a["file_id"],
            "target_id_b": b["file_id"],
            "relative_path_a": a["relative_path"],
            "relative_path_b": b["relative_path"],
            "label_a": a["original_label"],
            "label_b": b["original_label"],
            "cross_class_candidate": (
                a["original_label"] != b["original_label"]
            ),
            "exact_file_match": bool(exact_file[j]),
            "exact_pixel_match": bool(exact_pixel[j]),
            "minimum_d4_distance": int(distances[j]),
            "review_decision": "pending"
        })

cross_columns = [
    "target_id", "source_id",
    "target_path", "source_path",
    "target_label", "source_label",
    "exact_file_match", "exact_pixel_match",
    "minimum_d4_distance", "review_decision"
]

internal_columns = [
    "target_id_a", "target_id_b",
    "relative_path_a", "relative_path_b",
    "label_a", "label_b",
    "cross_class_candidate",
    "exact_file_match", "exact_pixel_match",
    "minimum_d4_distance", "review_decision"
]

cross = pd.DataFrame(
    cross, columns=cross_columns
)

internal = pd.DataFrame(
    internal, columns=internal_columns
)

# ------------------------------------------------------------
# 8. Scientific audit summary
# ------------------------------------------------------------

summary = {
    "cell": "28",
    "stage": "01",
    "task": "S1.04-S1.09",
    "run_id": RUN,
    "target_total_files": len(target),
    "target_valid_images": len(valid),
    "target_decode_failures": len(failed),

    "target_class_counts": {
        str(k): int(v)
        for k, v in valid["original_label"]
        .value_counts().items()
    },

    "source_original_records": 3415,
    "source_reference_images": len(source_ref),

    "source_target_candidate_pairs": len(cross),
    "source_target_exact_file_pairs": int(
        cross["exact_file_match"].sum()
    ),
    "source_target_exact_pixel_pairs": int(
        cross["exact_pixel_match"].sum()
    ),

    "target_internal_candidate_pairs": len(internal),
    "target_internal_exact_file_pairs": int(
        internal["exact_file_match"].sum()
    ),
    "target_internal_exact_pixel_pairs": int(
        internal["exact_pixel_match"].sum()
    ),
    "target_internal_cross_class_candidates": int(
        internal["cross_class_candidate"].sum()
    ),

    "phash_candidate_threshold": PHASH_REVIEW_THRESHOLD,

    "target_descriptive_eda_performed": False,
    "target_model_tuning_performed": False,
    "target_visual_grids_generated": False,

    "class_compatibility_verified": False,
    "foreground_cross_domain_audit_completed": False,
    "final_leakage_gate_passed": False,
    "final_exclusions": 0
}

print("\n" + "=" * 65)
print("TARGET AND CROSS-DOMAIN AUDIT SUMMARY")
print("=" * 65)

print(json.dumps(summary, indent=4))

# ------------------------------------------------------------
# 9. Save separate private target audit artifacts
# ------------------------------------------------------------

OUT.mkdir(
    parents=True, exist_ok=False
)

tables = {
    "target_inventory.csv": target,
    "target_valid_images.csv": valid,
    "target_decode_failures.csv": failed,
    "source_hash_reference.csv": source_ref,
    "cross_domain_hash_candidates.csv": cross,
    "target_internal_hash_candidates.csv": internal
}

artifacts = {}

for name, frame in tables.items():

    path = OUT / name

    frame.to_csv(path, index=False)

    assert len(pd.read_csv(path)) == len(frame)

    artifacts[name] = {
        "rows": len(frame),
        "sha256": sha(path)
    }

for name, bank in [
    ("source_d4_hash_bank.npy", S),
    ("target_d4_hash_bank.npy", T)
]:

    path = OUT / name

    np.save(path, bank)

    assert np.array_equal(
        np.load(path), bank
    )

    artifacts[name] = {
        "sha256": sha(path)
    }

summary["artifacts"] = artifacts

summary["runtime_minutes"] = round(
    (time.perf_counter() - START) / 60, 3
)

report_path = OUT / "target_audit_report.json"

report_path.write_text(
    json.dumps(summary, indent=4)
)

assert json.loads(report_path.read_text()) == summary

print("\nSaved artifact verification: PASS")
print("Output directory:", OUT)
print("Runtime minutes:", summary["runtime_minutes"])

print("\nSTATUS: CELL 28 COMPLETE")
print("STATUS: TARGET INVENTORY AND HASH SCREENING PASS")
print("QUALITY GATE: Further cross-domain verification pending")
