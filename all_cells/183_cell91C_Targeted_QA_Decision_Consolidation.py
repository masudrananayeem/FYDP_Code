# ============================================================
# BI-EDE | Stage 03 | Cell 91C
# Targeted QA Decision Consolidation
# ============================================================

import json
import hashlib
import zipfile
import io
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

PERMANENT = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

MIGRATION = PERMANENT / (
    "Cell87C_Migration_20261130T123303_832972Z.json"
)

REVIEW = PERMANENT / (
    "BI-EDE_Cell90C_Review_20261130T124519_238509Z.zip"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = PERMANENT / "revised_mask_policy" / RUN

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)

    return h.hexdigest()

# 1. Verify reviewed evidence

assert sha(REVIEW) == (
    "01eac22f61eb112a6b2273946860ad861"
    "4c0f16d2a4dc771ebc4a65713496503"
)

assert sha(MIGRATION) == (
    "c29eb0b34af79d6c043da896cdf7071c"
    "591d3ff2d48bd89dc926ce4f11719c86"
)

with zipfile.ZipFile(REVIEW) as z:

    assert z.testzip() is None

    checkpoint = json.loads(
        z.read("checkpoint.json")
    )

    assert len(checkpoint["artifacts"]) == 21

    for name, expected in checkpoint["artifacts"].items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    worksheet_bytes = z.read(
        "targeted_mask_review_worksheet.csv"
    )

    assert hashlib.sha256(
        worksheet_bytes
    ).hexdigest() == (
        "28a7e7f32a50f96c83dac4026aadcae63"
        "3d7808ae85f9816d623406c09d32f26"
    )

    worksheet = pd.read_csv(
        io.BytesIO(worksheet_bytes),
        keep_default_na=False
    )

    affected = pd.read_csv(
        io.BytesIO(z.read(
            "affected_review_population.csv"
        )),
        keep_default_na=False
    )

    resolution = pd.read_csv(
        io.BytesIO(z.read(
            "resolution_review_worksheet.csv"
        )),
        keep_default_na=False
    )

    for r in worksheet.itertuples(index=False):

        assert hashlib.sha256(
            z.read("mask_review/" + r.sheet)
        ).hexdigest() == r.sheet_sha256

    for r in resolution.itertuples(index=False):

        assert hashlib.sha256(
            z.read("resolution_review/" + r.sheet)
        ).hexdigest() == r.sheet_sha256

assert len(worksheet) == 132
assert worksheet["review_id"].is_unique

assert len(affected) == 258
assert affected["review_id"].is_unique

assert len(resolution) == 18
assert resolution["partition"].eq("train").all()

print("Reviewed ZIP identity: PASS")
print("Visual evidence artifact integrity: 21/21 PASS")

# 2. Recover unchanged parent manifest

migration = json.loads(MIGRATION.read_text())

DATA = Path(migration["source_root"])
MASK_RUN = Path(migration["original_mask_root"])
BUNDLE = Path(migration["stage02_bundle"])

POLICY = BUNDLE / "policy"

parent_path = POLICY / "mask_fallback_manifest.csv"

assert sha(parent_path) == (
    migration["policy_manifest_sha256"]
)

integrity = json.loads(
    (BUNDLE / "release/bundle_integrity.json").read_text()
)

for name, expected in integrity.items():

    assert sha(BUNDLE / name) == expected, name

source_path = DATA / "manifest.csv"

assert sha(source_path) == (
    migration["source_manifest_sha256"]
)

source = pd.read_csv(
    source_path,
    keep_default_na=False
)

parent = pd.read_csv(
    parent_path,
    keep_default_na=False
)

pd.testing.assert_frame_equal(
    parent[source.columns],
    source
)

assert len(parent) == 2504
assert parent["file_id"].is_unique

assert parent[
    "background_randomization_eligible"
].sum() == 2264

assert parent.groupby(
    "conservative_split_group"
)["proposed_split"].nunique().max() == 1

print("Parent manifest integrity: PASS")
print("Source group isolation: PASS")

# 3. Exact visual decisions
# Position numbering is 1-based.
# D = conservative fallback.
# Other reviewed positions retain provisional A.

fallback_positions = {
    1: [1,4,6,7,10,12],
    2: [1,3,7,11,12],
    3: [4,5,7,8,10],
    4: [1,2,4,5,8,9,10,11],
    5: [3,7,8,10,11,12],
    6: [4,8,10,11],
    7: [1,2,3,8,9,11,12],
    8: [1,5,7,8,11],
    9: [1,2,3,10,12],
    10: [1,4,5,7,9,11,12],
    11: [2,4,5,6,8,10,12]
}

assert sum(
    len(x)
    for x in fallback_positions.values()
) == 65

decision_rows = []

parent_index = parent.set_index("file_id")

for sheet_no in range(1, 12):

    sheet = f"Provenance_QA_{sheet_no:03d}.png"

    frame = worksheet.loc[
        worksheet["sheet"].eq(sheet)
    ].sort_values("position")

    assert len(frame) == 12

    assert frame["position"].tolist() == list(
        range(1, 13)
    )

    for r in frame.itertuples(index=False):

        old = parent_index.loc[r.file_id]

        assert old["review_id"] == r.review_id

        assert old["canonical_label"] == (
            r.canonical_label
        )

        assert old["proposed_split"] == r.partition

        assert old["background_randomization_eligible"]

        assert old["selected_mask_sha256"] == (
            r.selected_mask_sha256
        )

        if old["mask_storage"] == "cell81_bundle":
            mask_root = POLICY

        elif old["mask_storage"] == "original_mask_recovery":
            mask_root = MASK_RUN

        else:
            raise RuntimeError("Unexpected mask storage")

        mask_path = (
            mask_root
            / old["selected_mask_relative_path"]
        )

        assert sha(mask_path) == r.selected_mask_sha256

        decision = (
            "D"
            if r.position in fallback_positions[sheet_no]
            else "A"
        )

        decision_rows.append({

            **r._asdict(),

            "new_decision": decision,

            "reviewer": (
                "AI_assisted_direct_contact_sheet_review"
            ),

            "review_notes": (
                "Uncertain stem, background remnant, "
                "hole or pale foreground boundary; "
                "disable background randomization."
                if decision == "D"
                else
                "Main visible leaf regions retained; "
                "no major issue detected at preview scale."
            )
        })

decisions = pd.DataFrame(decision_rows)

assert len(decisions) == 132

assert decisions["new_decision"].value_counts().to_dict() == {
    "A": 67,
    "D": 65
}

affected_parent = parent.loc[
    parent["review_id"].isin(
        affected["review_id"]
    )
]

assert len(affected_parent) == 258

assert set(decisions["file_id"]) == set(
    affected_parent.loc[
        affected_parent[
            "background_randomization_eligible"
        ],
        "file_id"
    ]
)

fallback_ids = set(
    decisions.loc[
        decisions["new_decision"].eq("D"),
        "file_id"
    ]
)

assert len(fallback_ids) == 65

print("Exact reviewed image mapping: PASS")
print("Selected mask version verification: PASS")

print("\nTARGETED VISUAL DECISIONS")

print(pd.crosstab(
    decisions["canonical_label"],
    decisions["new_decision"]
).to_string())

# 4. Create revised manifest, preserving parent

revised = parent.copy()

revised["previous_mask_qa_status"] = (
    parent["mask_qa_status"]
)

revised["previous_selected_mask_sha256"] = (
    parent["selected_mask_sha256"]
)

decision_map = decisions.set_index(
    "file_id"
)["new_decision"]

revised["cell91c_review_decision"] = (
    revised["file_id"]
    .map(decision_map)
    .fillna("not_in_current_reinspection")
)

change = revised["file_id"].isin(fallback_ids)

assert change.sum() == 65

assert revised.loc[
    change,
    "background_randomization_eligible"
].all()

revised.loc[
    change, "mask_qa_status"
] = "uncertain_fallback"

revised.loc[
    change,
    "background_randomization_eligible"
] = False

revised.loc[
    change,
    "background_js_eligible"
] = False

revised.loc[
    change,
    "training_view_b_policy"
] = "standard_view_fallback"

revised.loc[
    change,
    "selected_mask_version"
] = "not_used"

for col in [
    "mask_storage",
    "selected_mask_relative_path",
    "selected_mask_sha256"
]:

    revised.loc[change, col] = ""

assert len(revised) == 2504

pd.testing.assert_frame_equal(
    revised[source.columns],
    source
)

pd.testing.assert_frame_equal(
    revised.loc[~change, parent.columns],
    parent.loc[~change]
)

assert revised[
    "background_randomization_eligible"
].sum() == 2199

assert (
    ~revised["background_randomization_eligible"]
).sum() == 305

assert revised["mask_qa_status"].value_counts().to_dict() == {
    "automated_unflagged": 1177,
    "visual_provisional_acceptance": 1022,
    "uncertain_fallback": 305
}

assert revised[
    "background_js_eligible"
].equals(
    revised["background_randomization_eligible"]
)

print("\nREVISED MASK POLICY")

print(
    revised["mask_qa_status"].value_counts()
)

coverage = pd.crosstab(
    [
        revised["proposed_split"],
        revised["canonical_label"]
    ],
    revised["background_randomization_eligible"]
).rename(columns={
    False: "fallback",
    True: "randomization_eligible"
})

print("\nCLASS AND PARTITION COVERAGE")
print(coverage.to_string())

# 5. Revise common challenge schedule

schedule = pd.read_csv(
    BUNDLE / (
        "evidence/cell83/"
        "verified_challenge_schedule.csv"
    ),
    keep_default_na=False
)

assert len(schedule) == 1869

eligible_validation = revised.loc[
    revised["proposed_split"].isin(
        ["selection", "fusion"]
    )
    & revised["background_randomization_eligible"]
].copy()

assert len(eligible_validation) == 605

new_schedule = schedule.loc[
    schedule["file_id"].isin(
        eligible_validation["file_id"]
    )
].copy()

assert len(new_schedule) == 1815

assert new_schedule["variant_id"].is_unique

assert set(new_schedule["file_id"]) == set(
    eligible_validation["file_id"]
)

assert new_schedule.groupby(
    "file_id"
).size().eq(3).all()

assert new_schedule.groupby(
    "file_id"
)["validated_family"].apply(
    lambda x: set(x) == {
        "neutral", "soil", "vegetation"
    }
).all()

assert eligible_validation[
    "proposed_split"
].value_counts().to_dict() == {
    "selection": 393,
    "fusion": 212
}

train = revised.loc[
    revised["proposed_split"].eq("train")
]

assert len(train) == 1823

assert train[
    "background_randomization_eligible"
].sum() == 1594

assert (
    ~train["background_randomization_eligible"]
).sum() == 229

print("\nREVISED CHALLENGE COHORT")

print(pd.crosstab(
    eligible_validation["proposed_split"],
    eligible_validation["canonical_label"]
).to_string())

print("Challenge images:", len(eligible_validation))
print("Challenge variants:", len(new_schedule))

# 6. Resolution review findings

resolution["visual_review_completed"] = True

resolution["reviewer"] = (
    "AI_assisted_direct_resolution_comparison"
)

resolution["visual_resolution_decision"] = (
    "Retain for computational resolution pilot"
)

resolution_notes = {
    "sample_images": 18,
    "sample_partition": "train",
    "reviewed_resolutions": [224, 320, 384],

    "observations": {
        "224": (
            "Coarser fine texture and small visible spots "
            "in some small-foreground examples."
        ),
        "320": (
            "Improved visual detail and previously "
            "demonstrated GPU AMP feasibility."
        ),
        "384": (
            "Additional visible detail; classification "
            "benefit and resource cost remain untested."
        )
    },

    "preferred_provisional_candidate": 320,

    "final_resolution_selected": False,

    "pathology_confirmation_performed": False,

    "representative_population_validation": False
}

# 7. Save all revised evidence

OUT.mkdir(parents=True, exist_ok=False)

decisions.to_csv(
    OUT / "targeted_visual_decisions.csv",
    index=False
)

revised.to_csv(
    OUT / "revised_mask_manifest.csv",
    index=False
)

new_schedule.to_csv(
    OUT / "revised_challenge_schedule.csv",
    index=False
)

coverage.to_csv(
    OUT / "revised_policy_coverage.csv"
)

resolution.to_csv(
    OUT / "resolution_visual_review.csv",
    index=False
)

(OUT / "resolution_visual_findings.json").write_text(
    json.dumps(resolution_notes, indent=4)
)

# Mask assets remain in the original bundle.
# Do not resolve cell81_bundle masks relative to OUT.

report = {
    "cell": "91C",
    "run_id": RUN,

    "parent_policy_sha256": sha(parent_path),

    "review_archive_sha256": sha(REVIEW),

    "targeted_reinspection_completed": 132,

    "provisional_acceptance_retained": 67,

    "additional_fallback": 65,

    "already_fallback_in_targeted_scope": 126,

    "total_development_images": 2504,

    "randomization_eligible": 2199,

    "fallback_images": 305,

    "training_images": 1823,

    "training_randomization_eligible": 1594,

    "training_fallback": 229,

    "clean_validation_images": 681,

    "challenge_images": 605,

    "challenge_variants": 1815,

    "source_images_excluded": 0,

    "source_splits_changed": False,

    "class_weights_changed": False,

    "original_masks_modified": False,

    "parent_policy_overwritten": False,

    "mask_asset_resolution": {
        "cell81_bundle": str(POLICY),
        "original_mask_recovery": str(MASK_RUN)
    },

    "targeted_qa_scope_reinspected": True,

    "independent_segmentation_validation": False,

    "residual_halo_limitation": True,

    "revised_pipeline_integration_tested": False,

    "resolution_visual_review_completed": True,

    "resolution_model_pilot_completed": False,

    "supervisor_approval_verified": False,

    "original_scientific_gate_passed": False,

    "definitive_training_authorized": False,

    "definitive_runs_completed": 0,

    "test_data_access": "locked"
}

(OUT / "revised_policy_report.json").write_text(
    json.dumps(report, indent=4)
)

assert sha(parent_path) == (
    migration["policy_manifest_sha256"]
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

# 8. Permanent verified backup

backup = PERMANENT / f"BI-EDE_Cell91C_{RUN}.zip"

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

print("\nSource population preserved: PASS")
print("Original manifest unchanged: PASS")

print("Output directory:", OUT)
print("Permanent backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 91C COMPLETE")
print("TARGETED VISUAL REINSPECTION: RECORDED")
print("REVISED RANDOMIZATION ELIGIBILITY: 2199")
print("TOTAL FALLBACK: 305")
print("CHALLENGE IMAGES: 605")
print("CHALLENGE VARIANTS: 1815")
print("RESOLUTION VISUAL REVIEW: COMPLETE")
print("RESOLUTION MODEL PILOT: PENDING")
print("DEFINITIVE RUNS: 0/30")
print("TEST DATA: LOCKED")
