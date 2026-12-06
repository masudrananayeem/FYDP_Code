# ============================================================
# BI-EDE | Stage 02 | Scientific Cell 81
# Amendment 10: Conservative Mask Fallback
# Eligibility Manifest and Challenge Cohort Audit
# ============================================================

import json
import hashlib
import zipfile
import shutil
import pandas as pd
import numpy as np

from pathlib import Path
from datetime import datetime, timezone

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

MASK_RUN = REC / (
    "development_masks/20261130T044749_526056Z"
)

WORK = Path("/kaggle/working")
ROOT = WORK / "BI-EDE_Stage02"

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "fallback_policy" / RUN

def sha(p):
    h = hashlib.sha256()

    with open(p, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

# ============================================================
# 1. Development-only isolation
# ============================================================

assert DATA.exists()
assert MASK_RUN.exists()

assert all(
    p.is_relative_to(DATA)
    or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
), "Unexpected mounted input"

print("Development-only isolation: PASS")

# ============================================================
# 2. Verify previous backup evidence
# ============================================================

backups = {
    70: (
        "BI-EDE_Cell70_20261130T072000_484563Z.zip",
        "85be6f3252ba5dd6d62fa3a672986996e80cf2b66d97ea2763ae5444a5de4b6b"
    ),
    78: (
        "BI-EDE_Cell78_20261130T082515_521995Z.zip",
        "4c40cf1dac08544ad7652cb18134adfd61b3eed321621116dd3a2a36e8bd6124"
    ),
    79: (
        "BI-EDE_Cell79_Review_20261130T082911_914579Z.zip",
        "0fa982211e48714c9d146c726e805319095636eeb1457369936f6573f908f355"
    ),
    80: (
        "BI-EDE_Cell80_20261130T085337_238907Z.zip",
        "6e25b004f58ae672fcca777c8af0dd9cba7632c70d2dfc54b3567d7df5c9b834"
    )
}

verified = {}

for cell, (name, expected_hash) in backups.items():

    p = WORK / name

    assert p.exists(), f"Missing Cell {cell} backup: {p}"
    assert sha(p) == expected_hash

    verified[cell] = p

print("Previous backup evidence: PASS")

# Locate the required CSV by its actual schema.
# Do not guess previous output filenames.

def read_verified_table(cell, required_columns, rows):

    matches = []

    with zipfile.ZipFile(verified[cell]) as z:

        for name in z.namelist():

            if not name.lower().endswith(".csv"):
                continue

            with z.open(name) as f:
                frame = pd.read_csv(
                    f, keep_default_na=False
                )

            if (
                set(required_columns).issubset(frame.columns)
                and len(frame) == rows
            ):
                matches.append((name, frame))

    assert matches, (
        f"Required table not found in Cell {cell}"
    )

    first_name, first = matches[0]

    for name, frame in matches[1:]:
        assert first.equals(frame), (
            f"Ambiguous tables: {first_name}, {name}"
        )

    print(f"Cell {cell} table: {first_name}")

    return first

# ============================================================
# 3. Recover authoritative QA records
# ============================================================

qa78 = read_verified_table(
    78,
    [
        "review_id",
        "file_id",
        "candidate_decision",
        "candidate_mask_path",
        "candidate_mask_sha256"
    ],
    1327
)

qa80 = read_verified_table(
    80,
    [
        "review_id",
        "file_id",
        "cell80_visual_decision"
    ],
    1327
)

repairs79 = read_verified_table(
    79,
    [
        "review_id",
        "file_id",
        "parent_mask_sha256",
        "candidate_mask_path",
        "candidate_mask_sha256"
    ],
    347
)

for frame in [qa78, qa80, repairs79]:
    assert frame["file_id"].is_unique
    assert frame["review_id"].is_unique

assert qa78["candidate_decision"].value_counts().to_dict() == {
    "A": 980,
    "D": 347
}

assert qa80["cell80_visual_decision"].value_counts().to_dict() == {
    "A": 1087,
    "D": 240
}

assert set(qa78["file_id"]) == set(qa80["file_id"])

assert set(repairs79["file_id"]) == set(
    qa78.loc[
        qa78["candidate_decision"].eq("D"),
        "file_id"
    ]
)

identity = qa78[
    ["file_id", "review_id"]
].merge(
    qa80[["file_id", "review_id"]],
    on="file_id",
    validate="one_to_one",
    suffixes=("_78", "_80")
)

assert identity["review_id_78"].eq(
    identity["review_id_80"]
).all()

print("QA decision recovery: PASS")

# ============================================================
# 4. Original manifest and automated mask QA
# ============================================================

report = json.loads(
    (MASK_RUN / "mask_generation_report.json").read_text()
)

manifest_path = DATA / "manifest.csv"
quality_path = MASK_RUN / "mask_quality_report.csv"
queue_path = MASK_RUN / "prioritized_review_queue.csv"

assert sha(manifest_path) == report[
    "development_manifest_sha256"
]

assert sha(quality_path) == report[
    "mask_quality_report_sha256"
]

assert sha(queue_path) == report[
    "prioritized_review_queue_sha256"
]

manifest = pd.read_csv(
    manifest_path, keep_default_na=False
)

quality = pd.read_csv(
    quality_path, keep_default_na=False
)

queue = pd.read_csv(
    queue_path, keep_default_na=False
)

assert len(manifest) == len(quality) == 2504
assert len(queue) == 1327

assert manifest["file_id"].is_unique
assert quality["file_id"].is_unique
assert queue["file_id"].is_unique

assert set(manifest["file_id"]) == set(quality["file_id"])
assert set(queue["file_id"]) == set(qa80["file_id"])

assert manifest["proposed_split"].value_counts().to_dict() == {
    "train": 1823,
    "selection": 445,
    "fusion": 236
}

assert manifest.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

outside = quality.loc[
    ~quality["file_id"].isin(queue["file_id"])
]

assert len(outside) == 1177
assert outside["flags"].eq("").all()

assert outside["flagged"].astype(str).str.lower().eq(
    "false"
).all()

assert outside["requires_visual_review"].astype(
    str
).str.lower().eq("false").all()

print("Source manifest integrity: PASS")
print("Automated QA eligibility: PASS")
print("Source group isolation: PASS")

# ============================================================
# 5. Build version-aware eligibility manifest
# ============================================================

OUT.mkdir(parents=True, exist_ok=False)

CORRECTED = OUT / "selected_corrected_masks"
CORRECTED.mkdir()

qmap = quality.set_index("file_id")
oldmap = qa78.set_index("file_id")
finalmap = qa80.set_index("file_id")
repairmap = repairs79.set_index("file_id")

records = []
copied = 0

for i, r in enumerate(
    manifest.itertuples(index=False),
    start=1
):

    fid = r.file_id
    q = qmap.loc[fid]

    original_path = MASK_RUN / q["mask_path"]
    original_hash = q["mask_sha256"]

    assert original_path.is_file()
    assert sha(original_path) == original_hash

    mask_path = original_path
    mask_hash = original_hash

    review_id = ""
    selected_version = "original"

    if fid not in finalmap.index:

        status = "automated_unflagged"
        eligible = True

    else:

        previous = oldmap.loc[fid]
        final = finalmap.loc[fid]

        review_id = final["review_id"]

        assert previous["review_id"] == review_id

        if final["cell80_visual_decision"] == "D":

            assert previous["candidate_decision"] == "D"

            status = "uncertain_fallback"
            eligible = False

        else:

            assert final["cell80_visual_decision"] == "A"

            status = "visual_provisional_acceptance"
            eligible = True

            parent_path = original_path
            parent_hash = original_hash

            if previous["candidate_mask_path"]:

                parent_path = Path(
                    previous["candidate_mask_path"]
                )

                parent_hash = previous[
                    "candidate_mask_sha256"
                ]

                assert parent_path.is_file()
                assert sha(parent_path) == parent_hash

            if previous["candidate_decision"] == "A":

                mask_path = parent_path
                mask_hash = parent_hash

            else:

                assert previous["candidate_decision"] == "D"

                repair = repairmap.loc[fid]

                assert repair["review_id"] == review_id

                assert repair[
                    "parent_mask_sha256"
                ] == parent_hash

                mask_path = Path(
                    repair["candidate_mask_path"]
                )

                mask_hash = repair[
                    "candidate_mask_sha256"
                ]

    if eligible:

        assert mask_path.is_file()
        assert sha(mask_path) == mask_hash

        if mask_hash != original_hash:

            destination = CORRECTED / f"{fid}.png"

            shutil.copy2(mask_path, destination)

            assert sha(destination) == mask_hash

            storage = "cell81_bundle"

            relative_mask_path = str(
                destination.relative_to(OUT)
            )

            selected_version = "reviewed_corrected"

            copied += 1

        else:

            storage = "original_mask_recovery"
            relative_mask_path = q["mask_path"]

    else:

        # No unreliable mask is passed to compositing.
        storage = ""
        relative_mask_path = ""
        mask_hash = ""
        selected_version = "not_used"

    records.append({

        "file_id": fid,
        "review_id": review_id,

        "mask_qa_status": status,

        "background_randomization_eligible": eligible,

        "mask_storage": storage,
        "selected_mask_relative_path": relative_mask_path,
        "selected_mask_sha256": mask_hash,
        "selected_mask_version": selected_version,

        "original_mask_sha256": original_hash,

        "training_view_b_policy": (
            "randomized_background"
            if eligible
            else "standard_view_fallback"
        ),

        "background_js_eligible": eligible,

        "original_mask_overwritten": False
    })

    if i % 500 == 0 or i == 2504:

        print(
            f"Verified masks: {i}/2504",
            flush=True
        )

policy = manifest.merge(
    pd.DataFrame(records),
    on="file_id",
    validate="one_to_one"
)

assert len(policy) == 2504

assert policy["mask_qa_status"].value_counts().to_dict() == {
    "automated_unflagged": 1177,
    "visual_provisional_acceptance": 1087,
    "uncertain_fallback": 240
}

assert policy[
    "background_randomization_eligible"
].sum() == 2264

assert policy.loc[
    ~policy["background_randomization_eligible"],
    "selected_mask_relative_path"
].eq("").all()

pd.testing.assert_frame_equal(
    policy[manifest.columns].reset_index(drop=True),
    manifest.reset_index(drop=True)
)

policy_path = OUT / "mask_fallback_manifest.csv"

policy.to_csv(policy_path, index=False)

print("\nMASK POLICY SUMMARY")
print(policy["mask_qa_status"].value_counts())

print("Copied corrected masks:", copied)

print("\nCLASS AND PARTITION COVERAGE")

coverage = pd.crosstab(
    [
        policy["proposed_split"],
        policy["canonical_label"]
    ],
    policy["mask_qa_status"]
)

print(coverage.to_string())

coverage.to_csv(
    OUT / "mask_policy_coverage.csv"
)

# ============================================================
# 6. Preserve training population and audit fallback rates
# ============================================================

train = policy.loc[
    policy["proposed_split"].eq("train")
].copy()

train_summary = train.groupby(
    ["class_id", "canonical_label"]
).agg(
    training_images=("file_id", "size"),
    randomized_eligible=(
        "background_randomization_eligible", "sum"
    )
).reset_index()

train_summary["fallback_images"] = (
    train_summary["training_images"]
    - train_summary["randomized_eligible"]
)

train_summary["fallback_fraction"] = (
    train_summary["fallback_images"]
    / train_summary["training_images"]
)

train_summary["ce_class_weight"] = (
    len(train)
    / (3 * train_summary["training_images"])
)

assert len(train) == 1823

assert train_summary[
    "training_images"
].tolist() == [802, 258, 763]

print("\nTRAINING FALLBACK AUDIT")

print(
    train_summary.to_string(
        index=False, float_format="%.6f"
    )
)

train_summary.to_csv(
    OUT / "training_fallback_audit.csv",
    index=False
)

# ============================================================
# 7. Revised common challenge cohort
# ============================================================

schedule = read_verified_table(
    70,
    [
        "variant_id",
        "file_id",
        "partition",
        "background_family",
        "within_image_weight"
    ],
    2043
)

assert schedule["variant_id"].is_unique

validation = policy.loc[
    policy["proposed_split"].isin(
        ["selection", "fusion"]
    )
].copy()

assert len(validation) == 681

assert set(schedule["file_id"]) == set(
    validation["file_id"]
)

eligible_validation = validation.loc[
    validation["background_randomization_eligible"]
]

challenge = schedule.loc[
    schedule["file_id"].isin(
        eligible_validation["file_id"]
    )
].copy()

assert challenge.groupby(
    "file_id"
).size().eq(3).all()

assert challenge.groupby(
    "file_id"
)["background_family"].nunique().eq(3).all()

assert np.allclose(
    challenge.groupby(
        "file_id"
    )["within_image_weight"].sum(),
    1.0
)

assert set(challenge["file_id"]) == set(
    eligible_validation["file_id"]
)

challenge.to_csv(
    OUT / "eligible_challenge_manifest.csv",
    index=False
)

validation_summary = validation.groupby(
    ["proposed_split", "canonical_label"]
).agg(
    clean_images=("file_id", "size"),
    challenge_images=(
        "background_randomization_eligible", "sum"
    )
).reset_index()

validation_summary["excluded_from_challenge_only"] = (
    validation_summary["clean_images"]
    - validation_summary["challenge_images"]
)

groups = eligible_validation.groupby(
    ["proposed_split", "canonical_label"]
)["conservative_split_group"].nunique()

validation_summary["challenge_groups"] = [
    int(groups.get((r.proposed_split, r.canonical_label), 0))
    for r in validation_summary.itertuples(index=False)
]

validation_summary["challenge_coverage"] = (
    validation_summary["challenge_images"]
    / validation_summary["clean_images"]
)

validation_summary.to_csv(
    OUT / "validation_coverage.csv",
    index=False
)

print("\nVALIDATION COVERAGE")

print(
    validation_summary.to_string(
        index=False, float_format="%.4f"
    )
)

print("\nClean validation images:", len(validation))
print("Challenge eligible images:", len(eligible_validation))
print("Challenge variants:", len(challenge))

print("Identical challenge cohort across regimes: CONFIGURED")
print("Source image exclusions: 0")

# ============================================================
# 8. Record Amendment 10
# ============================================================

amendment = {

    "amendment_id": "BI-EDE-V2.2-A10",

    "approval_status": "researcher_approved_in_chat",

    "independent_supervisor_confirmation_verified": False,

    "reason": (
        "Uncertain mask boundaries and residual regions "
        "cannot always be safely corrected without risking "
        "loss of disease-related tissue."
    ),

    "total_development_images": len(policy),

    "visually_provisionally_accepted": 1087,

    "automated_unflagged_not_individually_reviewed": 1177,

    "uncertain_mask_fallback": 240,

    "source_images_excluded": 0,

    "T1": (
        "Two standard augmented views for every image."
    ),

    "T2": (
        "Standard A and randomized B when eligible; "
        "two standard views otherwise."
    ),

    "T3": (
        "Identical data policy to T2. Background JS "
        "contribution is zero for fallback images."
    ),

    "T4": "Existing generic strong augmentation control.",

    "js_reduction": (
        "Mean over full source-image batch with "
        "ineligible JS contributions set to zero."
    ),

    "clean_validation": "All original validation images.",

    "challenge_validation": (
        "Common fixed eligible cohort for every regime; "
        "three equally weighted background variants."
    ),

    "class_weights_changed": False,

    "dataset_split_changed": False,

    "planned_definitive_runs": 30,

    "ground_truth_segmentation_available": False,

    "mask_halo_issue_fully_resolved": False,

    "original_scientific_quality_gate_passed": False,

    "fallback_policy_implementation_tested": False,

    "definitive_training_authorized": False,

    "test_data_unlocked": False,

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "input_manifest_sha256": sha(manifest_path),

    "previous_evidence_sha256": {
        str(cell): sha(path)
        for cell, path in verified.items()
    }
}

amendment_path = OUT / "amendment_10.json"

amendment_path.write_text(
    json.dumps(amendment, indent=4)
)

# ============================================================
# 9. Artifact integrity and immediate backup
# ============================================================

artifacts = {
    str(p.relative_to(OUT)): sha(p)
    for p in sorted(OUT.rglob("*"))
    if p.is_file()
}

checkpoint = {

    "cell": 81,
    "run_id": RUN,
    "artifacts": artifacts,

    "total_images": 2504,
    "randomization_eligible": 2264,
    "fallback_images": 240,

    "corrected_masks_packaged": copied,

    "challenge_images": len(eligible_validation),
    "challenge_variants": len(challenge),

    "manifest_integrity_pass": True,

    "original_masks_overwritten": 0,

    "policy_manifest_complete": True,

    "full_pipeline_validation_pending": True,

    "stage02_quality_gate_passed": False,

    "definitive_training_authorized": False
}

checkpoint_path = OUT / "checkpoint.json"

checkpoint_path.write_text(
    json.dumps(checkpoint, indent=4)
)

backup = WORK / f"BI-EDE_Cell81_{RUN}.zip"

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.rglob("*")):

        if p.is_file():

            z.write(
                p, str(p.relative_to(OUT))
            )

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for name, expected_hash in artifacts.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected_hash

print("\nBackup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nOutput directory:", OUT)

print("\nSTATUS: CELL 81 COMPLETE")
print("FALLBACK POLICY MANIFEST: READY")
print("SOURCE IMAGES RETAINED: 2504")
print("RANDOMIZATION ELIGIBLE: 2264")
print("UNCERTAIN MASK FALLBACK: 240")
print("CHALLENGE COHORT: PREPARED")
print("PIPELINE IMPLEMENTATION: PENDING")
print("DEFINITIVE TRAINING: NOT AUTHORIZED")
print("TEST DATA: LOCKED")
