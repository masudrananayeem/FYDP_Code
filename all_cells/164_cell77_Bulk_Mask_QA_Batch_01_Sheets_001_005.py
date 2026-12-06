# BI-EDE | Stage 02 | Scientific Cell 77
# Bulk Mask QA - Batch 01 - Sheets 001-005

import json
import hashlib
import zipfile
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from IPython.display import display
from PIL import Image

ROOT = Path("/kaggle/working/BI-EDE_Stage02")

BASE = Path("/kaggle/input/datasets/mdmahamudulhanhv")

DATA = BASE / "bi-ede-source-development"
REC = BASE / "bi-ede-stage02-mask-recovery"

PREV = ROOT / (
    "consolidated_mask_qa/20261130T080240_460018Z"
)

BULK = ROOT / (
    "bulk_qa_completion/20261130T073436_226258Z"
)

RUN = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

OUT = ROOT / "bulk_mask_qa" / RUN

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# ==========================================
# 1. Verify previous evidence
# ==========================================

assert DATA.exists()
assert REC.exists()

assert all(
    p.is_relative_to(DATA) or p.is_relative_to(REC)
    for p in Path("/kaggle/input").rglob("*")
    if p.is_file()
)

checkpoint = json.loads(
    (PREV / "checkpoint.json").read_text()
)

for name, checksum in checkpoint["artifacts"].items():
    assert sha(PREV / name) == checksum, name

ledger_path = PREV / "version_aware_mask_qa.csv"

ledger = pd.read_csv(
    ledger_path,
    keep_default_na=False
)

assert len(ledger) == 1327
assert ledger["review_id"].is_unique

assert ledger["candidate_decision"].value_counts().to_dict() == {
    "pending": 1078,
    "A": 133,
    "D": 116
}

print("Previous QA evidence: PASS")
print("Development-only isolation: PASS")

# ==========================================
# 2. Exact visual review ID mapping
# ==========================================

sheet_ids = {
    1: """
    0143 0048 0144 0145 0146 0148
    0049 0149 0150 0152 0156 0157
    0051 0052 0002 0159 0160 0161
    0162 0163 0164 0165 0166 0167
    """,

    2: """
    0168 0003 0169 0171 0172 0004
    0173 0174 0175 0176 0177 0053
    0178 0180 0181 0182 0054 0183
    0185 0186 0188 0055 0190 0191
    """,

    3: """
    0192 0194 0195 0005 0196 0197
    0198 0202 0203 0204 0056 0205
    0057 0206 0058 0006 0059 0207
    0208 0060 0061 0209 0062 0063
    """,

    4: """
    0212 0213 0215 0065 0217 0218
    0219 0066 0067 0221 0007 0223
    0068 0225 0226 0227 0228 0229
    0231 0232 0233 0234 0236 0237
    """,

    5: """
    0238 0009 0010 0239 0069 0070
    0011 0240 0241 0242 0071 0243
    0244 0246 0247 0072 0248 0249
    0250 0251 0012 0252 0073 0253
    """
}

# File IDs in the same sheet-position order

sheet_file_ids = {
    1: """
    000057 000060 000061 000062 000067 000075
    000076 000080 000084 000110 000117 000118
    000119 000124 000127 000132 000137 000143
    000149 000151 000152 000154 000156 000158
    """,

    2: """
    000160 000161 000170 000173 000177 000179
    000181 000183 000184 000189 000191 000199
    000200 000204 000206 000209 000210 000213
    000221 000222 000237 000243 000254 000257
    """,

    3: """
    000262 000267 000268 000271 000274 000275
    000282 000320 000329 000331 000332 000333
    000338 000345 000350 000352 000356 000358
    000359 000373 000375 000378 000379 000388
    """,

    4: """
    000395 000399 000402 000405 000407 000408
    000410 000416 000417 000418 000427 000429
    000433 000437 000446 000451 000457 000461
    000464 000465 000467 000468 000474 000482
    """,

    5: """
    000483 000485 000486 000488 000489 000492
    000494 000497 000498 000506 000513 000514
    000517 000528 000529 000532 000535 000538
    000539 000546 000547 000548 000549 000553
    """
}

# ==========================================
# 3. Uncertain visual decisions
# ==========================================

uncertain = {

    # Sheet 001
    "0156": "Large gray region attached near stem",
    "0157": "Gray material near lower stem",
    "0163": "Substantial pale lower lateral remnants",
    "0165": "Pale material beneath folded leaf",

    # Sheet 002
    "0177": "Gray residual region near left boundary",
    "0054": "Stem-end boundary remains uncertain",
    "0188": "Visible pale upper-left remnants",
    "0055": "Small leaf and complex basal tissue",
    "0191": "Gray region near left stem boundary",

    # Sheet 003
    "0195": "Uncertain pale upper stem",
    "0196": "Additional upper plant-like material",
    "0198": "Pale lateral stem-end material",
    "0057": "Complex attached upper-left tissue",
    "0207": "Pale region near upper stem",
    "0209": "Complex pale lateral stem region",
    "0062": "Uncertain folded pale upper tissue",

    # Sheet 004
    "0215": "Additional pale tissue near lower stem",
    "0221": "Complex pale upper stem fragments",
    "0068": "Pale material near lower-right stem",
    "0225": "Large upper gray residual region",
    "0229": "Uncertain pale lateral boundary",

    # Sheet 005
    "0239": "Gray material near lower-right leaf edge",
    "0011": "Complex right-side stem material",
    "0242": "Pale right-side stem boundary",
    "0246": "Additional pale right-side fragments",
    "0247": "Uncertain pale lateral region"
}

assert len(uncertain) == 26

expected_d_counts = {
    1: 4,
    2: 5,
    3: 7,
    4: 5,
    5: 5
}

all_ids = [
    k
    for values in sheet_ids.values()
    for k in values.split()
]

assert len(all_ids) == 120
assert len(set(all_ids)) == 120
assert set(uncertain).issubset(set(all_ids))

# ==========================================
# 4. Validate all IDs before updating
# ==========================================

history = []

for sheet, values in sheet_ids.items():

    ids = values.split()
    files = sheet_file_ids[sheet].split()

    assert len(ids) == len(files) == 24

    assert sum(
        k in uncertain for k in ids
    ) == expected_d_counts[sheet]

    sheet_path = BULK / (
        f"contact_sheets/Pending_QA_{sheet:03d}.png"
    )

    assert sheet_path.is_file(), sheet_path

    sheet_hash = sha(sheet_path)

    for position, (key, fid) in enumerate(
        zip(ids, files), start=1
    ):

        rid = "MASKQA_" + key
        file_id = "SRC_" + fid

        idx = ledger["review_id"].eq(rid)

        assert idx.sum() == 1, rid

        row = ledger.loc[idx].iloc[0]

        assert row["file_id"] == file_id, (
            rid, row["file_id"], file_id
        )

        assert row["candidate_decision"] == "pending", rid

        assert row["canonical_label"] == "Healthy", rid

        if key in uncertain:

            code = "D"
            note = uncertain[key]

        else:

            code = "A"
            note = (
                "Main visible leaf structure retained; "
                "no major mask error apparent at "
                "contact-sheet resolution"
            )

        history.append({
            "review_id": rid,
            "file_id": file_id,
            "canonical_label": row["canonical_label"],
            "sheet": sheet,
            "position": position,
            "sheet_sha256": sheet_hash,
            "previous_decision": "pending",
            "new_decision": code,
            "review_notes": note,
            "mask_version": "original",
            "reviewer": "AI_assisted_contact_sheet_review",
            "recorded_utc": datetime.now(
                timezone.utc
            ).isoformat()
        })

history = pd.DataFrame(history)

assert len(history) == 120
assert history["review_id"].is_unique

assert history["new_decision"].value_counts().to_dict() == {
    "A": 94,
    "D": 26
}

print("Review ID mapping: PASS")
print("Source file ID mapping: PASS")
print("Previous pending status: PASS")

# ==========================================
# 5. Update version-aware ledger
# ==========================================

updated = ledger.copy()

updated["bulk_initial_review_batch"] = ""
updated["bulk_initial_review_notes"] = ""
updated["bulk_initial_review_reviewer"] = ""

for r in history.itertuples(index=False):

    idx = updated["review_id"].eq(r.review_id)

    updated.loc[idx, "candidate_decision"] = (
        r.new_decision
    )

    updated.loc[idx, "candidate_reviewer"] = (
        r.reviewer
    )

    updated.loc[idx, "bulk_initial_review_batch"] = (
        "cell77_batch01"
    )

    updated.loc[idx, "bulk_initial_review_notes"] = (
        r.review_notes
    )

    updated.loc[idx, "bulk_initial_review_reviewer"] = (
        r.reviewer
    )

    if r.new_decision == "D":

        updated.loc[idx, "correction_priority"] = (
            "bulk_uncertain_followup"
        )

# Verify previously inspected records remain unchanged

reviewed_now = set(history["review_id"])

unchanged = ~ledger["review_id"].isin(reviewed_now)

pd.testing.assert_frame_equal(
    ledger.loc[unchanged].reset_index(drop=True),
    updated.loc[
        unchanged, ledger.columns
    ].reset_index(drop=True)
)

assert updated["candidate_decision"].value_counts().to_dict() == {
    "pending": 958,
    "A": 227,
    "D": 142
}

assert sha(ledger_path) == checkpoint["artifacts"][
    "version_aware_mask_qa.csv"
]

print("Previous decisions preserved: PASS")

# ==========================================
# 6. Save review evidence
# ==========================================

OUT.mkdir(parents=True, exist_ok=False)

updated_path = OUT / "version_aware_mask_qa.csv"

updated.to_csv(updated_path, index=False)

history_path = OUT / "bulk_review_history_cell77.csv"

history.to_csv(history_path, index=False)

updated.loc[
    updated["candidate_decision"].eq("D")
].to_csv(
    OUT / "remaining_uncertain_masks.csv",
    index=False
)

updated.loc[
    updated["candidate_decision"].eq("pending")
].to_csv(
    OUT / "pending_initial_reviews.csv",
    index=False
)

batch_summary = pd.crosstab(
    history["sheet"],
    history["new_decision"]
).reindex(
    columns=["A", "D"],
    fill_value=0
)

batch_summary.to_csv(
    OUT / "batch_review_summary.csv"
)

print("\nBATCH 01 REVIEW SUMMARY")
print(batch_summary.to_string())

print("\nCUMULATIVE QA STATUS")
print(updated["candidate_decision"].value_counts())

print("\nCLASS-WISE QA STATUS")
print(pd.crosstab(
    updated["canonical_label"],
    updated["candidate_decision"]
).to_string())

# ==========================================
# 7. Checkpoint
# ==========================================

summary = {
    "cell": 77,
    "run_id": RUN,
    "batch": 1,
    "reviewed_sheets": [1, 2, 3, 4, 5],
    "batch_inspected": 120,
    "batch_provisionally_accepted": 94,
    "batch_uncertain": 26,
    "total_review_queue": 1327,
    "unique_initially_inspected": 369,
    "provisionally_accepted_total": 227,
    "uncertain_total": 142,
    "pending_initial_inspection": 958,
    "parent_ledger_sha256": sha(ledger_path),
    "original_masks_modified": False,
    "previous_ledger_modified": False,
    "ground_truth_segmentation_available": False,
    "review_method": "AI_assisted_contact_sheet_review",
    "full_visual_qa_complete": False,
    "stage02_quality_gate_passed": False,
    "definitive_training_authorized": False,
    "test_data_access": "locked",
    "artifacts": {
        p.name: sha(p)
        for p in OUT.iterdir()
        if p.is_file()
    }
}

(OUT / "checkpoint.json").write_text(
    json.dumps(summary, indent=4)
)

# ==========================================
# 8. Immediate verified backup
# ==========================================

backup = Path(
    f"/kaggle/working/BI-EDE_Cell77_{RUN}.zip"
)

with zipfile.ZipFile(
    backup, "x", zipfile.ZIP_DEFLATED
) as z:

    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)

with zipfile.ZipFile(backup) as z:

    assert z.testzip() is None

    for p in OUT.iterdir():

        assert hashlib.sha256(
            z.read(p.name)
        ).hexdigest() == sha(p)

checksum_path = backup.with_suffix(".zip.sha256")

checksum_path.write_text(
    f"{sha(backup)}  {backup.name}\n"
)

print("\nOutput directory:", OUT)
print("Backup:", backup)
print("SHA256:", sha(backup))
print("Backup integrity: PASS")

print("\nSTATUS: CELL 77 COMPLETE")
print("BATCH 01 INSPECTED: 120")
print("TOTAL INITIAL INSPECTION: 369/1327")
print("FINAL MASK QA: PENDING")
print("TEST DATA: LOCKED")

# ==========================================
# 9. Display next five contact sheets
# ==========================================

for i in range(6, 11):

    p = BULK / (
        f"contact_sheets/Pending_QA_{i:03d}.png"
    )

    assert p.is_file(), p

    print("\nNEXT REVIEW:", p.name)

    with Image.open(p) as im:
        display(im.copy())
