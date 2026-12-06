
# ============================================================
# BI-EDE RESEARCH PROJECT
# Architecture V2.1 | Stage 01 | Task S1.09
# Scientific Cell 22
# Supplementary Direct Local Feature Candidate Search
# ============================================================

import json
import hashlib
import zipfile
import time
import cv2
import numpy as np
import pandas as pd

from collections import defaultdict
from pathlib import Path
from datetime import datetime, timezone
from PIL import Image, ImageOps

START_TIME = time.perf_counter()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

WORK_DIR = Path("/kaggle/working")
PROJECT_DIR = WORK_DIR / "BI-EDE_Research"
MANIFEST_DIR = PROJECT_DIR / "manifests"
HASH_DIR = MANIFEST_DIR / "duplicate_audit"

CELL17_DIR = (
    HASH_DIR
    / "consolidated_evidence_audit"
    / "20261129T144104_688912Z"
)

CELL19_DIR = (
    HASH_DIR
    / "supplementary_foreground_retrieval"
    / "20261129T150454_495715Z"
)

CELL20_DIR = (
    HASH_DIR
    / "local_feature_retrieval_calibration"
    / "20261129T153345_611456Z"
)

CELL21_DIR = (
    HASH_DIR
    / "direct_descriptor_calibration"
    / "20261129T160049_814211Z"
)

INVENTORY_PATH = MANIFEST_DIR / "archive_inventory.csv"
HASH_PATH = HASH_DIR / "source_image_hashes.csv"

SEED = 42
QUERY_MAX_SIDE = 512
MAX_FEATURES = 350

FLANN_TREES = 4
FLANN_CHECKS = 96
NEIGHBORS_PER_DESCRIPTOR = 8

# Operational shortlist settings.
# These are not final duplicate classification thresholds.

AUDIT_TOP_K = 10
PRIORITY_TOP_K = 5

TIE_TOLERANCE = 1e-7

cv2.setNumThreads(2)
cv2.setRNGSeed(SEED)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

def sha256_file(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()

def read_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):

    with open(path, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def pair_key(a, b):

    return tuple(sorted([str(a), str(b)]))

print("=" * 70)
print("BI-EDE | SUPPLEMENTARY LOCAL FEATURE SEARCH")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify previous scientific artifacts
# ------------------------------------------------------------

report17 = read_json(
    CELL17_DIR / "consolidated_evidence_report.json"
)

report19 = read_json(
    CELL19_DIR / "foreground_retrieval_report.json"
)

report20 = read_json(
    CELL20_DIR / "local_feature_calibration_report.json"
)

report21 = read_json(
    CELL21_DIR / "direct_descriptor_calibration_report.json"
)

assert report17["cell"] == "17"
assert report19["cell"] == "19"
assert report20["cell"] == "20"
assert report21["cell"] == "21"

assert report21["sensitivity_gate_passed"] is True

assert report21["calibration_selected_top_k"] == 1

assert report21["domain"] == "source_only"

assert cv2.__version__ == report21["opencv_version"]

expected_hashes = {
    INVENTORY_PATH:
        "ba9936aead024fa096c6f3af9dbf83df26695e1873d707e744d01f07dd4a10ce",

    HASH_PATH:
        "ea056306f1ca65e3eb11d7544f30e24090f2d1fe3ddd945860ec5dca5dbb54da"
}

for folder, report in [
    (CELL17_DIR, report17),
    (CELL19_DIR, report19),
    (CELL20_DIR, report20),
    (CELL21_DIR, report21)
]:

    for name, metadata in report["artifacts"].items():

        digest = (
            metadata["sha256"]
            if isinstance(metadata, dict)
            else metadata
        )

        expected_hashes[folder / name] = digest

for path, digest in expected_hashes.items():

    assert path.is_file(), f"Missing artifact: {path}"

    assert sha256_file(path) == digest, (
        f"Checksum mismatch: {path}"
    )

BANK_PATH = (
    CELL21_DIR / "direct_descriptor_bank.npz"
)

assert sha256_file(BANK_PATH) == (
    "e4d42f0bde89056a8cf7f7e8bd0b07471d279a88349f36e6564a237038d73911"
)

print("Previous artifact integrity: PASS")

# ------------------------------------------------------------
# 3. Verified backup function
# ------------------------------------------------------------

def create_checkpoint(cell_number, quality_gate):

    backup_path = WORK_DIR / (
        f"BI-EDE_Stage01_Cell{cell_number}_{RUN_ID}.zip"
    )

    checksum_path = Path(
        str(backup_path) + ".sha256"
    )

    files = sorted(
        p for p in PROJECT_DIR.rglob("*")
        if p.is_file()
    )

    records = [
        {
            "relative_path": str(
                p.relative_to(WORK_DIR)
            ),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p)
        }
        for p in files
    ]

    backup_manifest = {
        "project": "BI-EDE",
        "architecture_version": "2.1",
        "stage": "01",
        "latest_scientific_cell": str(cell_number),
        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),
        "human_decisions_recorded": 450,
        "source_images_included": False,
        "total_research_files": len(files),
        "quality_gate": quality_gate,
        "files": records
    }

    with zipfile.ZipFile(
        backup_path,
        mode="x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=4
    ) as archive:

        for path in files:

            archive.write(
                path,
                arcname=str(
                    path.relative_to(WORK_DIR)
                )
            )

        archive.writestr(
            "backup_manifest.json",
            json.dumps(backup_manifest, indent=4)
        )

    with zipfile.ZipFile(backup_path) as archive:

        assert archive.testzip() is None

        assert json.loads(
            archive.read("backup_manifest.json")
        ) == backup_manifest

        expected_names = {
            r["relative_path"]
            for r in records
        } | {"backup_manifest.json"}

        assert set(archive.namelist()) == expected_names
        assert len(archive.namelist()) == len(files) + 1

        for record in records:

            digest = hashlib.sha256()
            size = 0

            with archive.open(
                record["relative_path"]
            ) as f:

                for chunk in iter(
                    lambda: f.read(1024 * 1024), b""
                ):

                    digest.update(chunk)
                    size += len(chunk)

            assert size == record["size_bytes"]

            assert digest.hexdigest() == record["sha256"]

    archive_hash = sha256_file(backup_path)

    with open(
        checksum_path, "x", encoding="utf-8"
    ) as f:

        f.write(
            f"{archive_hash}  {backup_path.name}\n"
        )

    print(f"\nCELL {cell_number} CHECKPOINT: PASS")

    print("Research files:", len(files))

    print(
        "Archive size (MiB):",
        round(
            backup_path.stat().st_size / 1024**2,
            3
        )
    )

    print("Archive SHA-256:", archive_hash)
    print("Backup file:", backup_path)
    print("Checksum file:", checksum_path)

    return backup_path

# Protect Cell 20 and Cell 21 before the longer search.

PRE_SEARCH_BACKUP = create_checkpoint(
    21,
    "pending_candidate_search_and_geometry"
)

# ------------------------------------------------------------
# 4. Load source records and descriptor bank
# ------------------------------------------------------------

inventory_report = read_json(
    MANIFEST_DIR / "inventory_summary.json"
)

SOURCE_DIR = Path(
    inventory_report["source_path"]
)

assert SOURCE_DIR.is_dir()

inventory = pd.read_csv(INVENTORY_PATH)
hashes = pd.read_csv(HASH_PATH)

membership = pd.read_csv(
    CELL17_DIR / "provisional_group_membership.csv"
)

human = pd.read_csv(
    CELL17_DIR / "consolidated_human_review.csv"
)

feature_manifest = pd.read_csv(
    CELL21_DIR / "direct_feature_manifest.csv"
)

with np.load(
    BANK_PATH, allow_pickle=False
) as saved:

    raw_bank = saved["raw_sift_descriptors"]

    offsets = saved["descriptor_offsets"]

    file_ids = saved["file_ids"].tolist()

assert len(inventory) == 3415
assert len(hashes) == 3415
assert len(human) == 450

assert len(file_ids) == 3281

assert raw_bank.shape == (1124950, 128)
assert raw_bank.dtype == np.uint8

assert len(offsets) == 3282
assert offsets[0] == 0
assert offsets[-1] == len(raw_bank)

assert np.all(np.diff(offsets) > 0)

assert file_ids == feature_manifest["file_id"].tolist()

assert np.array_equal(
    np.diff(offsets),
    feature_manifest["descriptor_count"].to_numpy()
)

lookup = inventory.set_index(
    "file_id",
    verify_integrity=True
)

group_lookup = membership.set_index(
    "file_id",
    verify_integrity=True
)["provisional_duplicate_group"].to_dict()

bank_index = {
    file_id: i
    for i, file_id in enumerate(file_ids)
}

group_array = np.array([
    group_lookup[fid]
    for fid in file_ids
])

print("\nDescriptor bank restoration: PASS")
print("Source references:", len(file_ids))
print("Indexed descriptors:", len(raw_bank))

# ------------------------------------------------------------
# 5. Map all images to decoded-pixel representatives
# ------------------------------------------------------------

hash_lookup = hashes.set_index(
    "file_id"
)["pixel_hash"].to_dict()

pixel_to_rep = {
    hash_lookup[fid]: fid
    for fid in file_ids
}

assert len(pixel_to_rep) == 3281

rep_lookup = {
    fid: pixel_to_rep[digest]
    for fid, digest in hash_lookup.items()
}

assert len(rep_lookup) == 3415

prior_reviews = defaultdict(list)

for row in human.itertuples(index=False):

    key = pair_key(
        rep_lookup[row.file_id_a],
        rep_lookup[row.file_id_b]
    )

    prior_reviews[key].append({
        "review_id": row.review_id,
        "relationship": row.human_relationship,
        "proposed_grouping": row.proposed_grouping
    })

# ------------------------------------------------------------
# 6. Derive provisional score floor from calibration only
# ------------------------------------------------------------

calibration_results = pd.read_csv(
    CELL21_DIR / "direct_retrieval_results.csv"
)

calibration = calibration_results.loc[
    calibration_results[
        "calibration_split"
    ].eq("calibration")
]

sensitivity = calibration_results.loc[
    calibration_results[
        "calibration_split"
    ].eq("sensitivity")
]

assert len(calibration) == 300
assert len(sensitivity) == 300

# Use the minimum observed true-match score across
# calibration transformations as a screening floor.

SCORE_FLOOR = float(
    calibration[
        "true_match_vote_score"
    ].min()
)

assert np.isfinite(SCORE_FLOOR)
assert SCORE_FLOOR > 0

sensitivity_floor_coverage = float(
    sensitivity[
        "true_match_vote_score"
    ].ge(
        SCORE_FLOOR - TIE_TOLERANCE
    ).mean()
)

print("\nSEARCH CONFIGURATION")

print("Synthetic calibration-selected Top-K: 1")

print("Operational priority Top-K:", PRIORITY_TOP_K)
print("Expanded audit Top-K:", AUDIT_TOP_K)

print("Calibration-derived score floor:", SCORE_FLOOR)

print(
    "Sensitivity positive-score coverage:",
    sensitivity_floor_coverage
)

# ------------------------------------------------------------
# 7. Reconstruct RootSIFT and FLANN index
# ------------------------------------------------------------

def rootsift(descriptors):

    result = descriptors.astype(
        np.float32,
        copy=True
    )

    result /= (
        result.sum(
            axis=1,
            keepdims=True
        ) + 1e-12
    )

    np.sqrt(
        result,
        out=result
    )

    return np.ascontiguousarray(result)

root_bank = rootsift(raw_bank)

owners = np.repeat(
    np.arange(
        len(file_ids),
        dtype=np.int32
    ),
    np.diff(offsets)
)

assert len(owners) == len(root_bank)

cv2.setRNGSeed(SEED)

flann = cv2.flann_Index(
    root_bank,
    dict(
        algorithm=1,
        trees=FLANN_TREES
    )
)

print("\nFLANN index reconstruction: PASS")

# ------------------------------------------------------------
# 8. Source image loader and query descriptor extraction
# ------------------------------------------------------------

sift = cv2.SIFT_create(
    nfeatures=MAX_FEATURES,
    contrastThreshold=0.02
)

def load_source(file_id):

    record = lookup.loc[file_id]

    path = SOURCE_DIR / record["relative_path"]

    assert path.is_file()

    assert sha256_file(path) == record["sha256"]

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        image.thumbnail(
            (
                QUERY_MAX_SIDE,
                QUERY_MAX_SIDE
            ),
            Image.Resampling.LANCZOS
        )

        return image

def extract_descriptors(image):

    gray = np.asarray(
        image.convert("L")
    )

    keypoints, descriptors = (
        sift.detectAndCompute(
            gray, None
        )
    )

    if descriptors is None:

        return np.empty(
            (0, 128),
            dtype=np.float32
        )

    if len(descriptors) > MAX_FEATURES:

        order = np.argsort(
            [-kp.response for kp in keypoints],
            kind="stable"
        )[:MAX_FEATURES]

        descriptors = descriptors[order]

    return np.ascontiguousarray(
        descriptors,
        dtype=np.float32
    )

# ------------------------------------------------------------
# 9. Direct descriptor voting
# ------------------------------------------------------------

def direct_scores(image):

    descriptors = extract_descriptors(
        image
    )

    n = len(descriptors)

    if n == 0:

        return np.zeros(
            len(file_ids),
            dtype=np.float64
        ), 0

    indices, distances = flann.knnSearch(

        rootsift(descriptors),

        NEIGHBORS_PER_DESCRIPTOR,

        params={
            "checks": FLANN_CHECKS
        }
    )

    query_ids = np.repeat(
        np.arange(n),
        indices.shape[1]
    )

    descriptor_ids = indices.ravel()
    distances = distances.ravel()

    valid = (
        (descriptor_ids >= 0)
        & (descriptor_ids < len(owners))
        & np.isfinite(distances)
        & (distances >= 0)
    )

    descriptor_ids = descriptor_ids[valid]
    distances = distances[valid]
    query_ids = query_ids[valid]

    image_owners = owners[descriptor_ids]

    keys = (
        query_ids.astype(np.int64)
        * len(file_ids)
        + image_owners
    )

    order = np.lexsort(
        (distances, keys)
    )

    _, first = np.unique(
        keys[order],
        return_index=True
    )

    chosen = order[first]

    scores = np.bincount(

        image_owners[chosen],

        weights=1.0 / (
            1.0 + distances[chosen]
        ),

        minlength=len(file_ids)

    ).astype(np.float64)

    scores /= n

    return scores, n

def query_with_flip(image):

    a, count_a = direct_scores(image)

    b, count_b = direct_scores(
        ImageOps.mirror(image)
    )

    return (
        np.maximum(a, b),
        count_a,
        count_b
    )

# ------------------------------------------------------------
# 10. Prepare known real duplicate controls
# ------------------------------------------------------------

positive_reviews = human.loc[
    human["human_relationship"].eq(
        "same_image_or_derivative"
    )
]

assert len(positive_reviews) == 24

control_partners = defaultdict(list)

collapsed_control_ids = []

for row in positive_reviews.itertuples(
    index=False
):

    a = rep_lookup[row.file_id_a]
    b = rep_lookup[row.file_id_b]

    if a == b:

        collapsed_control_ids.append(
            row.review_id
        )

        continue

    control_partners[a].append(
        (row.review_id, b)
    )

    control_partners[b].append(
        (row.review_id, a)
    )

# ------------------------------------------------------------
# 11. Search all source representatives
# ------------------------------------------------------------

query_records = []
ranked_records = []
control_records = []

print("\nStarting source-wide candidate search.")

for query_index, query_id in enumerate(
    file_ids
):

    image = load_source(query_id)

    scores, count_a, count_b = (
        query_with_flip(image)
    )

    assert np.isfinite(scores).all()

    self_score = float(
        scores[query_index]
    )

    # Remove self-match before real duplicate evaluation.

    scores[query_index] = -np.inf

    # Evaluate known human-reported links without
    # removing the existing duplicate component.

    for review_id, partner_id in (
        control_partners.get(query_id, [])
    ):

        partner_index = bank_index[
            partner_id
        ]

        partner_score = float(
            scores[partner_index]
        )

        worst_rank = int(
            np.sum(
                scores >= (
                    partner_score
                    - TIE_TOLERANCE
                )
            )
        )

        control_records.append({
            "review_id": review_id,
            "query_id": query_id,
            "known_partner_id": partner_id,
            "partner_vote_score": partner_score,
            "partner_rank_excluding_self": worst_rank,
            "passes_score_floor":
                partner_score >= (
                    SCORE_FLOOR
                    - TIE_TOLERANCE
                )
        })

    # New search: exclude members of the query's
    # existing provisional duplicate component.

    eligible_indices = np.flatnonzero(
        (group_array != group_array[query_index])
        & (scores > 0)
    )

    ranked = eligible_indices[
        np.argsort(
            -scores[eligible_indices],
            kind="stable"
        )
    ]

    if len(ranked) > AUDIT_TOP_K:

        cutoff = scores[
            ranked[AUDIT_TOP_K - 1]
        ]

        ranked = ranked[
            scores[ranked] >= (
                cutoff - TIE_TOLERANCE
            )
        ]

    priority_count = 0

    for partner_index in ranked:

        partner_id = file_ids[
            partner_index
        ]

        score = float(
            scores[partner_index]
        )

        rank = int(
            np.sum(
                scores[eligible_indices]
                >= score - TIE_TOLERANCE
            )
        )

        priority = (
            rank <= PRIORITY_TOP_K
            and score >= (
                SCORE_FLOOR - TIE_TOLERANCE
            )
        )

        priority_count += int(priority)

        ranked_records.append({
            "query_id": query_id,
            "candidate_id": partner_id,
            "vote_score": score,
            "rank_excluding_existing_group": rank,
            "priority_geometry_candidate": priority
        })

    query_records.append({
        "query_id": query_id,
        "original_query_features": count_a,
        "flipped_query_features": count_b,
        "self_vote_score": self_score,
        "query_without_features":
            (count_a + count_b) == 0,
        "retained_ranked_candidates":
            len(ranked),
        "priority_candidates":
            priority_count
    })

    if (
        (query_index + 1) % 250 == 0
        or query_index + 1 == len(file_ids)
    ):

        print(
            f"Source queries completed: "
            f"{query_index + 1}/{len(file_ids)}"
        )

query_audit = pd.DataFrame(query_records)

ranked_candidates = pd.DataFrame(
    ranked_records
)

known_controls = pd.DataFrame(
    control_records
)

assert len(query_audit) == 3281

assert len(known_controls) == (
    2 * (
        24 - len(collapsed_control_ids)
    )
)

assert ranked_candidates[
    "query_id"
].ne(
    ranked_candidates["candidate_id"]
).all()

print("\nSource-wide retrieval: PASS")

print(
    "Directed ranked candidate records:",
    len(ranked_candidates)
)

print(
    "Directed priority candidate records:",
    int(
        ranked_candidates[
            "priority_geometry_candidate"
        ].sum()
    )
)

# ------------------------------------------------------------
# 12. Audit known human-reported duplicate links
# ------------------------------------------------------------

known_controls["retrieved_at_1"] = (
    known_controls[
        "partner_rank_excluding_self"
    ].le(1)
)

known_controls["retrieved_at_5"] = (
    known_controls[
        "partner_rank_excluding_self"
    ].le(5)
)

known_controls["retrieved_at_10"] = (
    known_controls[
        "partner_rank_excluding_self"
    ].le(10)
)

known_controls["passes_priority_rule"] = (
    known_controls["retrieved_at_5"]
    & known_controls["passes_score_floor"]
)

known_pair_summary = (
    known_controls.groupby(
        "review_id",
        as_index=False
    ).agg(
        best_direction_rank=(
            "partner_rank_excluding_self",
            "min"
        ),
        maximum_vote_score=(
            "partner_vote_score",
            "max"
        ),
        retrieved_at_1=(
            "retrieved_at_1",
            "max"
        ),
        retrieved_at_5=(
            "retrieved_at_5",
            "max"
        ),
        retrieved_at_10=(
            "retrieved_at_10",
            "max"
        ),
        passes_priority_rule=(
            "passes_priority_rule",
            "max"
        )
    )
)

print("\nKNOWN DUPLICATE RELATIONSHIP AUDIT")

print(
    known_pair_summary.to_string(
        index=False
    )
)

print(
    "\nKnown pairs evaluated:",
    len(known_pair_summary)
)

print(
    "Known pairs retrieved at Top-5:",
    int(
        known_pair_summary[
            "retrieved_at_5"
        ].sum()
    )
)

# ------------------------------------------------------------
# 13. Consolidate unordered candidate pairs
# ------------------------------------------------------------

candidate_map = {}

for row in ranked_candidates.itertuples(
    index=False
):

    key = pair_key(
        row.query_id,
        row.candidate_id
    )

    item = candidate_map.setdefault(
        key,
        {
            "maximum_vote_score": 0.0,
            "best_rank": None,
            "priority_local": False,
            "foreground_candidate": False,
            "forced_reason": []
        }
    )

    item["maximum_vote_score"] = max(
        item["maximum_vote_score"],
        float(row.vote_score)
    )

    rank = int(
        row.rank_excluding_existing_group
    )

    item["best_rank"] = (
        rank
        if item["best_rank"] is None
        else min(
            rank,
            item["best_rank"]
        )
    )

    item["priority_local"] |= bool(
        row.priority_geometry_candidate
    )

# ------------------------------------------------------------
# 14. Include unresolved foreground candidates
# ------------------------------------------------------------

foreground_files = [

    (
        "new_foreground_candidates.csv",
        "new_foreground_collision"
    ),

    (
        "previous_unrelated_hash_collisions.csv",
        "previous_unrelated_foreground_collision"
    )
]

for filename, reason in foreground_files:

    frame = pd.read_csv(
        CELL19_DIR / filename
    )

    for row in frame.itertuples(index=False):

        key = pair_key(
            rep_lookup[row.file_id_a],
            rep_lookup[row.file_id_b]
        )

        item = candidate_map.setdefault(
            key,
            {
                "maximum_vote_score": 0.0,
                "best_rank": None,
                "priority_local": False,
                "foreground_candidate": False,
                "forced_reason": []
            }
        )

        item["foreground_candidate"] = True

        item["forced_reason"].append(reason)

# Preserve earlier conservative holds.

holds = human.loc[
    human["proposed_grouping"].eq(
        "conservative_hold"
    )
]

assert len(holds) == 2

for row in holds.itertuples(index=False):

    key = pair_key(
        rep_lookup[row.file_id_a],
        rep_lookup[row.file_id_b]
    )

    item = candidate_map.setdefault(
        key,
        {
            "maximum_vote_score": 0.0,
            "best_rank": None,
            "priority_local": False,
            "foreground_candidate": False,
            "forced_reason": []
        }
    )

    item["forced_reason"].append(
        f"existing_conservative_hold:{row.review_id}"
    )

# ------------------------------------------------------------
# 15. Create consolidated supplementary candidate manifest
# ------------------------------------------------------------

records = []

for number, (key, item) in enumerate(
    sorted(candidate_map.items()),
    start=1
):

    a, b = key

    prior = prior_reviews.get(
        key, []
    )

    relationships = sorted({
        x["relationship"]
        for x in prior
    })

    same_group = (
        group_lookup[a]
        == group_lookup[b]
    )

    if same_group:

        status = "already_linked_component"

    elif prior:

        status = "previously_reviewed"

    else:

        status = "new_candidate"

    priority = bool(
        item["priority_local"]
        or item["foreground_candidate"]
        or item["forced_reason"]
    )

    records.append({

        "candidate_id":
            f"SUP_{number:05d}",

        "file_id_a": a,
        "file_id_b": b,

        "relative_path_a":
            lookup.loc[a, "relative_path"],

        "relative_path_b":
            lookup.loc[b, "relative_path"],

        "label_a":
            lookup.loc[a, "original_label"],

        "label_b":
            lookup.loc[b, "original_label"],

        "group_a": group_lookup[a],
        "group_b": group_lookup[b],

        "cross_class_candidate":
            lookup.loc[a, "original_label"]
            != lookup.loc[b, "original_label"],

        "same_provisional_group": same_group,

        "maximum_local_vote_score":
            item["maximum_vote_score"],

        "best_local_rank":
            item["best_rank"],

        "local_priority":
            item["priority_local"],

        "foreground_candidate":
            item["foreground_candidate"],

        "forced_review_reason":
            " | ".join(
                item["forced_reason"]
            ),

        "previous_review_ids":
            " | ".join(
                x["review_id"] for x in prior
            ),

        "previous_relationships":
            " | ".join(relationships),

        "candidate_status": status,

        "priority_geometry_candidate":
            priority,

        "geometry_status": "pending",

        "final_duplicate_decision": "pending"
    })

candidates = pd.DataFrame(records)

assert candidates[
    "candidate_id"
].is_unique

assert not candidates.duplicated(
    ["file_id_a", "file_id_b"]
).any()

assert candidates[
    "file_id_a"
].ne(
    candidates["file_id_b"]
).all()

priority = candidates.loc[
    candidates[
        "priority_geometry_candidate"
    ]
].copy()

new_priority = priority.loc[
    priority[
        "candidate_status"
    ].eq("new_candidate")
].copy()

reserve = candidates.loc[
    ~candidates[
        "priority_geometry_candidate"
    ]
].copy()

print("\n" + "=" * 70)
print("SUPPLEMENTARY CANDIDATE SUMMARY")
print("=" * 70)

print(
    "Total unique supplementary candidates:",
    len(candidates)
)

print(
    "Priority geometry candidates:",
    len(priority)
)

print(
    "New priority candidates:",
    len(new_priority)
)

print(
    "New cross-class priority candidates:",
    int(
        new_priority[
            "cross_class_candidate"
        ].sum()
    )
)

print(
    "Reserve audit candidates:",
    len(reserve)
)

print("\nPRIORITY CANDIDATE STATUS")

print(
    priority[
        "candidate_status"
    ].value_counts().to_string()
)

# ------------------------------------------------------------
# 16. Save research artifacts
# ------------------------------------------------------------

OUTPUT_DIR = (
    HASH_DIR
    / "supplementary_local_feature_search"
    / RUN_ID
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

tables = {

    "source_query_audit.csv":
        query_audit,

    "directed_ranked_candidates.csv":
        ranked_candidates,

    "known_duplicate_directional_audit.csv":
        known_controls,

    "known_duplicate_pair_summary.csv":
        known_pair_summary,

    "all_supplementary_candidates.csv":
        candidates,

    "priority_geometry_candidates.csv":
        priority,

    "new_priority_candidates.csv":
        new_priority,

    "reserve_audit_candidates.csv":
        reserve
}

artifact_checksums = {}

for filename, table in tables.items():

    path = OUTPUT_DIR / filename

    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    assert len(
        pd.read_csv(path)
    ) == len(table)

    artifact_checksums[filename] = {
        "rows": len(table),
        "sha256": sha256_file(path)
    }

for path, digest in expected_hashes.items():

    assert sha256_file(path) == digest

print("\nSaved artifact verification: PASS")
print("Previous artifacts unchanged: PASS")

# ------------------------------------------------------------
# 17. Final execution report
# ------------------------------------------------------------

report = {

    "project": "BI-EDE",
    "architecture_version": "2.1",
    "stage": "01",
    "task": "S1.09",
    "cell": "22",
    "run_id": RUN_ID,

    "domain": "source_only",

    "method":
        "direct_RootSIFT_FLANN_image_voting",

    "reference_images": len(file_ids),

    "source_queries_completed":
        len(query_audit),

    "indexed_descriptors": len(raw_bank),

    "self_matches_excluded": True,

    "existing_groups_excluded_from_new_search":
        True,

    "query_max_side": QUERY_MAX_SIDE,

    "query_flip_search": True,

    "synthetic_calibration_selected_top_k": 1,

    "operational_priority_top_k":
        PRIORITY_TOP_K,

    "expanded_audit_top_k":
        AUDIT_TOP_K,

    "priority_score_floor":
        SCORE_FLOOR,

    "score_floor_origin":
        "minimum_calibration_true_match_score",

    "sensitivity_score_floor_coverage":
        sensitivity_floor_coverage,

    "known_human_duplicate_pairs": 24,

    "known_controls_collapsed_to_same_pixel":
        collapsed_control_ids,

    "known_pairs_evaluated":
        len(known_pair_summary),

    "known_pairs_retrieved_at_1":
        int(
            known_pair_summary[
                "retrieved_at_1"
            ].sum()
        ),

    "known_pairs_retrieved_at_5":
        int(
            known_pair_summary[
                "retrieved_at_5"
            ].sum()
        ),

    "known_pairs_retrieved_at_10":
        int(
            known_pair_summary[
                "retrieved_at_10"
            ].sum()
        ),

    "known_pairs_passing_priority_rule":
        int(
            known_pair_summary[
                "passes_priority_rule"
            ].sum()
        ),

    "directed_ranked_candidate_records":
        len(ranked_candidates),

    "total_unique_supplementary_candidates":
        len(candidates),

    "priority_geometry_candidates":
        len(priority),

    "new_priority_candidates":
        len(new_priority),

    "new_cross_class_priority_candidates":
        int(
            new_priority[
                "cross_class_candidate"
            ].sum()
        ),

    "reserve_audit_candidates":
        len(reserve),

    "new_confirmed_duplicate_links": 0,

    "geometry_verification_completed": False,

    "supplementary_duplicate_search_completed":
        False,

    "target_images_accessed": 0,

    "original_images_modified": 0,
    "original_images_deleted": 0,
    "labels_changed": 0,

    "runtime_minutes_before_final_backup":
        round(
            (time.perf_counter() - START_TIME) / 60,
            3
        ),

    "artifacts": artifact_checksums,

    "quality_gate":
        "pending_geometric_verification_and_adjudication"
}

REPORT_PATH = (
    OUTPUT_DIR / "supplementary_search_report.json"
)

save_json(
    REPORT_PATH,
    report
)

assert read_json(REPORT_PATH) == report

print("\n" + "=" * 70)
print("FINAL SUPPLEMENTARY SEARCH REPORT")
print("=" * 70)

print(
    json.dumps(
        report,
        indent=4,
        ensure_ascii=False
    )
)

print("\nOutput directory:", OUTPUT_DIR)

# ------------------------------------------------------------
# 18. Final verified research checkpoint
# ------------------------------------------------------------

FINAL_BACKUP = create_checkpoint(

    22,

    "pending_geometric_verification_and_adjudication"
)

print("\n" + "=" * 70)
print("STATUS: SUPPLEMENTARY LOCAL SEARCH COMPLETE")
print("STATUS: CELL 22 CHECKPOINT BACKUP PASS")
print("QUALITY GATE: Geometric verification pending.")
print("=" * 70)
