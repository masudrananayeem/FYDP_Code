# ============================================================
# BI-EDE | Cell 150C
# Parallel Colab GPU fusion inference
# Completed Stage 04 runs only
# No retraining | No test access
# ============================================================

from google.colab import drive, userdata
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

import os, sys, json, hashlib, zipfile
import shutil, tempfile, subprocess
import importlib.util, gc, time, csv, io, re

import torch
import torchvision
import numpy as np
import pandas as pd

START = time.monotonic()
TIME_BUDGET = 75 * 60

drive.mount("/content/drive")

assert torch.cuda.is_available()

DEVICE = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "stage04_fusion_completion_v3"
OUT.mkdir(exist_ok=True)

LOCAL = Path("/content/BI-EDE_Stage04_Fusion")
LOCAL.mkdir(exist_ok=True)

os.environ["KAGGLE_API_TOKEN"] = userdata.get(
    "KAGGLE_API_TOKEN"
)

OWNER = "mdmahamudulhanhv"

PSHA = "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"

MSHA = "b7adaaff8966ba05b306ccff1bcee0d73a001901e591031ab0eec999b7c0d66c"

FSHA = "6ab5b446f9971e3d1860e044368283fad5c78a4b0d189355852e7f4c928c804d"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def readj(p):
    return json.loads(Path(p).read_text())

def savej(p, obj):

    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2, default=str)
    )

    os.replace(tmp, p)

def load(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)

    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    return mod

def extract(z, member, path, expected):

    assert not member.startswith("/")
    assert ".." not in Path(member).parts

    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():

        temp = path.with_name(path.name + ".copying")

        with z.open(member) as src:
            with open(temp, "wb") as dst:
                shutil.copyfileobj(src, dst)

        assert sha(temp) == expected

        os.replace(temp, path)

    assert sha(path) == expected

def download(handle, folder):

    subprocess.run(
        [
            "kaggle", "datasets", "download",
            handle,
            "-p", str(folder),
            "--unzip", "-o", "-q"
        ],
        check=True,
        timeout=900
    )

# ------------------------------------------------------------
# 1. Frozen protocol and master queue
# ------------------------------------------------------------

PROTO = ROOT / "definitive_protocol_v1"

assert sha(
    PROTO / "frozen_training_protocol.json"
) == PSHA

protocol = readj(
    PROTO / "frozen_training_protocol.json"
)

registry = pd.read_csv(
    PROTO / "run_registry.csv"
)

master_archive = (
    ROOT / "BI-EDE_Kaggle_Master_Stage04_V3.zip"
)

assert sha(master_archive) == MSHA

with zipfile.ZipFile(master_archive) as z:

    queue = json.loads(
        z.read("queue133.json")
    )

assignments = queue["assignments"]

assert len(assignments) == 21

assert len({
    a["run_id"] for a in assignments
}) == 21

print("Frozen protocol and master queue: PASS")

# ------------------------------------------------------------
# 2. Verify Stage 03 release
# ------------------------------------------------------------

with tempfile.TemporaryDirectory() as tmp:

    download(
        f"{OWNER}/bi-ede-stage03-release-v3",
        tmp
    )

    gate_files = list(
        Path(tmp).rglob("stage03_release_gate.json")
    )

    assert len(gate_files) == 1

    gate = readj(gate_files[0])
    GATE_SHA = sha(gate_files[0])

    assert gate["protocol_sha256"] == PSHA
    assert gate["stage03_full_gate_passed"]
    assert gate["test_data_accessed"] is False

    assert gate["master_transfer_sha256"] == MSHA

    shutil.copy2(
        gate_files[0],
        OUT / "stage03_release_gate.json"
    )

print("Stage 03 release: PASS")

# ------------------------------------------------------------
# 3. Load original verified trainer
# ------------------------------------------------------------

def frozen_input(name):

    entry = protocol["input_artifacts"][name]
    p = Path(entry["path"])

    assert sha(p) == entry["sha256"]

    return p

trainer = load(
    "trainer150",
    frozen_input("trainer")
)

retention = load(
    "retention150",
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

runner_path = (
    ROOT / "definitive_runner_v1"
    / "definitive_runner.py"
)

assert sha(runner_path) == (
    "34192fec877d7ab82a3b930ae8157df8d"
    "3f72faebe36c0eee7b16283e329ee97"
)

runner = load("runner150", runner_path)

api = readj(
    ROOT / "definitive_runner_v1"
    / "selection_api.json"
)

wm = pd.read_csv(
    frozen_input("pretrained_model_manifest")
)

print("Original frozen trainer: PASS")

# ------------------------------------------------------------
# 4. Exact common fusion cache
# ------------------------------------------------------------

fusion_archive = (
    ROOT /
    "BI-EDE_Common_Fusion_Cache_20261201T001909_402242Z.zip"
)

assert sha(fusion_archive) == FSHA

expected = {
    "fusion_clean": {
        "images": (
            "c0d2fd693218e470ef140d919dff687e5"
            "cc857d2acc5b4b00b1f9793c2ecbad4"
        ),
        "metadata": (
            "595a947ab70fc4594157b146cd7114044"
            "e67148107c5058261888cde48c20603"
        ),
        "count": 236
    },
    "fusion_challenge": {
        "images": (
            "6ff9eab286fcbcb9e82a5f5a293790b0"
            "09fd7fbcdadb97d12d885aa7da91c0f1"
        ),
        "metadata": (
            "35dfe3c41bfe92dacfed94c3ee164a86"
            "82f6dc83e2e818957e02232a36eaface"
        ),
        "count": 636
    }
}

CACHE = LOCAL / "fusion_cache"

with zipfile.ZipFile(fusion_archive) as z:

    for name, entry in expected.items():

        folder = CACHE / name
        folder.mkdir(parents=True, exist_ok=True)

        for key, suffix, filename in [
            ("images", ".npy", "images.npy"),
            ("metadata", ".json", "metadata.json")
        ]:

            dest = folder / filename

            if dest.exists():

                assert sha(dest) == entry[key]
                continue

            candidates = [
                n for n in z.namelist()
                if name in n and n.endswith(suffix)
            ]

            matches = []

            for member in candidates:

                h = hashlib.sha256()

                with z.open(member) as f:

                    for b in iter(
                        lambda: f.read(1048576), b""
                    ):
                        h.update(b)

                if h.hexdigest() == entry[key]:
                    matches.append(member)

            assert len(matches) == 1, (
                name, key, candidates
            )

            extract(
                z, matches[0], dest, entry[key]
            )

        print(name, "| Exact cache: PASS")

class FusionDataset(Dataset):

    def __init__(self, name):

        folder = CACHE / name

        self.images = np.load(
            folder / "images.npy",
            mmap_mode="r"
        )

        metadata = readj(
            folder / "metadata.json"
        )

        self.rows = (
            metadata["rows"]
            if isinstance(metadata, dict)
            else metadata
        )

        assert len(self.rows) == expected[name]["count"]

        assert self.images.shape == (
            len(self.rows), 3, 384, 384
        )

        self.challenge = (
            name == "fusion_challenge"
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):

        r = self.rows[i]

        item = {
            "file_id": r["file_id"],
            "label": int(r["label"]),
            "image": torch.from_numpy(
                np.array(self.images[i], copy=True)
            )
        }

        if self.challenge:
            item["variant_id"] = r["variant_id"]

        return item

clean = FusionDataset("fusion_clean")
challenge = FusionDataset("fusion_challenge")

clean_loader = DataLoader(
    clean,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

challenge_loader = DataLoader(
    challenge,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

print("Fusion datasets: 236 clean + 636 challenge")

# ------------------------------------------------------------
# 5. Discover private Kaggle datasets
# ------------------------------------------------------------

def inventory():

    owned = set()
    seen = set()

    for page in range(1, 501):

        r = subprocess.run(
            [
                "kaggle", "datasets", "list",
                "--mine", "--csv",
                "--page", str(page)
            ],
            capture_output=True,
            text=True,
            timeout=120
        )

        assert r.returncode == 0, r.stderr

        lines = [
            x.strip()
            for x in r.stdout.lstrip(
                "\ufeff"
            ).splitlines()
            if x.strip()
            and not x.lower().startswith("warning:")
        ]

        if not lines:
            break

        if all(
            re.fullmatch(
                r"no datasets found[.!]?",
                x,
                re.IGNORECASE
            )
            for x in lines
        ):
            break

        reader = csv.DictReader(
            io.StringIO("\n".join(lines))
        )

        fields = {
            re.sub(r"[^a-z0-9]", "", k.lower()): k
            for k in (reader.fieldnames or [])
        }

        key = next(
            (
                fields[k]
                for k in [
                    "ref", "datasetref", "reference"
                ]
                if k in fields
            ),
            None
        )

        assert key is not None, lines[:3]

        rows = list(reader)

        if not rows:
            break

        refs = frozenset(
            x[key].strip() for x in rows
        )

        assert refs not in seen

        seen.add(refs)
        owned.update(refs)

    else:
        raise RuntimeError("Incomplete inventory")

    assert (
        f"{OWNER}/bi-ede-stage04-master-transfer-v3"
        in owned
    )

    return owned

owned = inventory()

available = [
    a for a in assignments
    if a["remote"] in owned
]

print("\nRemote checkpoint datasets:", len(available))

# ------------------------------------------------------------
# 6. Prediction validation
# ------------------------------------------------------------

def verify_predictions(df, dataset):

    assert len(df) == len(dataset)

    keys = ["file_id", "label"]

    if dataset.challenge:
        keys.append("variant_id")

    expected_rows = pd.DataFrame(dataset.rows)

    actual = df[keys].sort_values(
        keys
    ).reset_index(drop=True)

    reference = expected_rows[keys].sort_values(
        keys
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual, reference, check_dtype=False
    )

    p = df[
        ["p_0", "p_1", "p_2"]
    ].to_numpy()

    assert np.isfinite(p).all()
    assert (p >= 0).all()

    assert np.max(
        np.abs(p.sum(axis=1) - 1)
    ) < 1e-5

def checkpoint_weights(payload, model):

    expected_keys = set(model.state_dict())

    candidates = [payload]

    if isinstance(payload, dict):

        candidates.extend([
            v for v in payload.values()
            if isinstance(v, dict)
        ])

    matches = [
        v for v in candidates
        if isinstance(v, dict)
        and set(v) == expected_keys
        and all(torch.is_tensor(x) for x in v.values())
    ]

    assert len(matches) == 1, (
        "Unknown checkpoint structure"
    )

    return matches[0]

# Known final remote archive hashes from Cell 148K.

KNOWN_FINAL = {
    "T2__mobilenet_v3_small__seed42":
        "ada8f4e8221912a41104d4515ed8438fb3accddd0bac76332ff2938b46d75c16",

    "T2__mobilenet_v3_small__seed123":
        "c1e7be868865adaaea1b9565a2b98565ce8a361b5f9b85e3afb2abcf21560ce3"
}

completed = []
unfinished = []
failures = []

# ------------------------------------------------------------
# 7. Automatic completed-model inference queue
# ------------------------------------------------------------

for a in available:

    if time.monotonic() - START >= TIME_BUDGET:

        print("Soft time budget reached.")
        break

    rid = a["run_id"]

    print("\nPROCESSING:", rid, flush=True)

    try:

        with tempfile.TemporaryDirectory(
            dir=LOCAL
        ) as tmp:

            tmp = Path(tmp)

            download(a["remote"], tmp)

            archives = list(
                tmp.rglob("checkpoint_bundle.bin")
            )

            assert len(archives) == 1

            archive = archives[0]

            archive_sha = sha(archive)

            folder = tmp / "run"
            folder.mkdir()

            with zipfile.ZipFile(archive) as z:

                m = json.loads(
                    z.read("backup_manifest.json")
                )

                assert m["run_id"] == rid
                assert m["protocol_sha256"] == PSHA

                assert m["config_sha256"] == (
                    a["config_sha256"]
                )

                assert m["stage03_gate_sha256"] == GATE_SHA
                assert m["test_data_accessed"] is False

                if not m["training_finished"]:

                    unfinished.append(rid)

                    print(
                        rid,
                        "| Training ongoing - SKIPPED"
                    )

                    continue

                if rid in KNOWN_FINAL:

                    assert archive_sha == KNOWN_FINAL[rid]

                for name, checksum in m[
                    "artifact_hashes"
                ].items():

                    extract(
                        z,
                        f"run/{name}",
                        folder / name,
                        checksum
                    )

            row = registry.loc[
                registry.run_id == rid
            ].iloc[0]

            config_path = PROTO / row.config_path

            assert sha(config_path) == a["config_sha256"]

            cfg = readj(config_path)

            plan, ckpt = runner.checkpoint_state(
                folder,
                retention,
                cfg
            )

            assert plan["protected"] == (
                m["protected_checkpoints"]
            )

            assert plan["completed_epochs"] == (
                m["completed_epochs"]
            )

            # Replay frozen early stopping.

            state = trainer.initial_selection()

            stopped = False

            for i, h in enumerate(ckpt["history"]):

                assert not stopped
                assert h["epoch"] == i + 1

                state, actions = runner.update_adapter(
                    trainer,
                    state,
                    i,
                    h["clean_nll"],
                    h["challenge_nll"],
                    api["input_mode"]
                )

                stopped = bool(
                    actions[api["stop_key"]]
                )

            assert (
                stopped
                or plan["completed_epochs"] == cfg["epochs"]
            )

            print("Checkpoint and stopping audit: PASS")

            run_out = OUT / rid
            run_out.mkdir(exist_ok=True)

            wr = wm.loc[
                wm.backbone == cfg["backbone"]
            ].iloc[0]

            weight_path = Path(wr.weight_path)

            assert sha(weight_path) == wr.weight_sha256

            receipts = []

            for policy in [
                "best_clean",
                "best_challenge"
            ]:

                dest = run_out / policy
                dest.mkdir(exist_ok=True)

                names = [
                    name
                    for name in plan["protected"]
                    if name.startswith(policy + "_epoch_")
                ]

                assert len(names) == 1

                name = names[0]

                checkpoint = folder / name

                checkpoint_sha = plan["protected"][name]

                assert sha(checkpoint) == checkpoint_sha

                clean_path = (
                    dest / "fusion_clean_predictions.csv"
                )

                challenge_path = (
                    dest / "fusion_challenge_predictions.csv"
                )

                receipt_path = (
                    dest / "prediction_receipt.json"
                )

                # Reuse previously completed verified inference.

                if receipt_path.exists():

                    r = readj(receipt_path)

                    assert r["checkpoint_sha256"] == checkpoint_sha

                    assert r["remote_archive_sha256"] == archive_sha

                    assert r["fusion_cache_sha256"] == FSHA

                    assert sha(clean_path) == r["clean_sha256"]

                    assert sha(challenge_path) == (
                        r["challenge_sha256"]
                    )

                    verify_predictions(
                        pd.read_csv(clean_path), clean
                    )

                    verify_predictions(
                        pd.read_csv(challenge_path), challenge
                    )

                    receipts.append(r)

                    print(policy, "| Already verified")

                    continue

                # Load completed weights for inference only.

                model = trainer.make_model(
                    cfg["backbone"],
                    cfg["seed"],
                    weight_path,
                    wr.weight_sha256
                )

                payload = torch.load(
                    checkpoint,
                    map_location="cpu",
                    weights_only=False
                )

                model.load_state_dict(
                    checkpoint_weights(payload, model),
                    strict=True
                )

                model = model.to(DEVICE)
                model.eval()

                clean_metrics, clean_pred = trainer.evaluate(
                    model,
                    clean_loader,
                    DEVICE,
                    challenge=False
                )

                challenge_metrics, challenge_pred = (
                    trainer.evaluate(
                        model,
                        challenge_loader,
                        DEVICE,
                        challenge=True
                    )
                )

                verify_predictions(clean_pred, clean)

                verify_predictions(
                    challenge_pred, challenge
                )

                clean_pred.to_csv(
                    clean_path, index=False
                )

                challenge_pred.to_csv(
                    challenge_path, index=False
                )

                r = {
                    "run_id": rid,
                    "policy": policy,
                    "checkpoint_filename": name,
                    "checkpoint_sha256": checkpoint_sha,
                    "protocol_sha256": PSHA,
                    "stage03_gate_sha256": GATE_SHA,
                    "config_sha256": a["config_sha256"],
                    "remote_archive_sha256": archive_sha,
                    "fusion_cache_sha256": FSHA,
                    "clean_rows": len(clean_pred),
                    "challenge_rows": len(challenge_pred),
                    "clean_sha256": sha(clean_path),
                    "challenge_sha256": sha(challenge_path),
                    "clean_metrics": clean_metrics,
                    "challenge_metrics": challenge_metrics,
                    "inference_device": str(DEVICE),
                    "gpu": torch.cuda.get_device_name(0),
                    "torch_version": torch.__version__,
                    "torchvision_version": torchvision.__version__,
                    "additional_training": False,
                    "test_data_accessed": False
                }

                savej(receipt_path, r)

                receipts.append(r)

                print(
                    policy,
                    "| Predictions:",
                    len(clean_pred) + len(challenge_pred),
                    "| PASS",
                    flush=True
                )

                del model, payload
                gc.collect()
                torch.cuda.empty_cache()

            assert len(receipts) == 2

            # Permanent per-model evidence.

            record = {
                "run_id": rid,
                "backbone": a["backbone"],
                "regime": a["regime"],
                "seed": a["seed"],
                "completed_epochs": m["completed_epochs"],
                "remote_archive_sha256": archive_sha,
                "known_final_archive_hash_matched": (
                    rid in KNOWN_FINAL
                ),
                "checkpoint_policies": 2,
                "fusion_predictions": 1744,
                "checkpoint_audit_passed": True,
                "formal_stage04_completion_pending": True,
                "test_data_accessed": False,
                "receipts": receipts
            }

            savej(
                run_out / "fusion_completion.json",
                record
            )

            integrity = {
                str(p.relative_to(run_out)): sha(p)
                for p in run_out.rglob("*")
                if p.is_file()
                and p.name != "integrity.json"
            }

            savej(
                run_out / "integrity.json",
                integrity
            )

            backup = OUT / f"{rid}_fusion.zip"

            if not backup.exists():

                with zipfile.ZipFile(
                    backup,
                    "x",
                    zipfile.ZIP_DEFLATED
                ) as z:

                    for p in run_out.rglob("*"):

                        if p.is_file():

                            z.write(
                                p,
                                str(p.relative_to(run_out))
                            )

            with zipfile.ZipFile(backup) as z:

                assert z.testzip() is None

                for name, checksum in integrity.items():

                    assert hashlib.sha256(
                        z.read(name)
                    ).hexdigest() == checksum

            record["permanent_backup_sha256"] = sha(backup)

            completed.append(record)

            print(rid, "| PERMANENT FUSION BACKUP: PASS")

    except Exception as error:

        failures.append({
            "run_id": rid,
            "error": repr(error)
        })

        print("FAILED:", rid, repr(error))

        gc.collect()
        torch.cuda.empty_cache()

# ------------------------------------------------------------
# 8. Consolidated progress report
# ------------------------------------------------------------

report = {
    "completed_in_this_session": len(completed),
    "fusion_prediction_rows": sum(
        r["fusion_predictions"]
        for r in completed
    ),
    "completed_runs": completed,
    "unfinished_runs_skipped": unfinished,
    "failures": failures,
    "elapsed_minutes": (
        time.monotonic() - START
    ) / 60,
    "additional_training": False,
    "test_data_accessed": False
}

savej(
    OUT / "latest_fusion_session_report.json",
    report
)

print("\n" + "=" * 60)
print("STATUS: CELL 150C SESSION COMPLETE")
print("COMPLETED MODELS:", len(completed))
print("FUSION PREDICTIONS:", report["fusion_prediction_rows"])
print("UNFINISHED MODELS SKIPPED:", len(unfinished))
print("FAILURES:", len(failures))
print("ELAPSED MINUTES:", round(report["elapsed_minutes"], 2))
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("PERMANENT OUTPUT:", OUT)
print("=" * 60)

if failures:
    print(json.dumps(failures, indent=2))
