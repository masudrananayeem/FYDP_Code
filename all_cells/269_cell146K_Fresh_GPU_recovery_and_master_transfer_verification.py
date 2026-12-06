# ============================================================
# BI-EDE | Cell 146K
# Fresh GPU recovery and master transfer verification
# No training epochs | No test data
# ============================================================

from pathlib import Path
from kaggle_secrets import UserSecretsClient

import os, json, hashlib, zipfile, shutil
import subprocess, tempfile, sys
import kagglehub

os.environ["KAGGLE_API_TOKEN"] = (
    UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
)

BASE146 = Path("/kaggle/working/BI-EDE_Master_V3")
BASE146.mkdir(exist_ok=True)

MASTER146 = BASE146 / "master"
MASTER146.mkdir(exist_ok=True)

PSHA146 = "384a5b42a17042e2cb4ac55e58ea1bf114eebbe3ac51c6a4dff76e09eabe26d0"

ASHA146 = "767e190c1f848d5f9555c4e06b0d005ddc9cb7089af8ee41bf9c2e51ef94dd9e"

MSHA146 = "b7adaaff8966ba05b306ccff1bcee0d73a001901e591031ab0eec999b7c0d66c"

def sha146(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def read146(p):
    return json.loads(Path(p).read_text())

def download146(handle, filename, dest, expected):

    if dest.exists():
        assert sha146(dest) == expected
        return dest

    with tempfile.TemporaryDirectory() as tmp:

        subprocess.run(
            [
                "kaggle", "datasets", "download",
                handle, "-p", tmp, "--unzip", "-o", "-q"
            ],
            check=True,
            timeout=600
        )

        matches = list(Path(tmp).rglob(filename))

        assert len(matches) == 1
        assert sha146(matches[0]) == expected

        temporary = dest.with_suffix(".copying")

        shutil.copy2(matches[0], temporary)

        assert sha146(temporary) == expected

        temporary.replace(dest)

    return dest

def extract_verified146(z, member, dest, expected):

    assert not member.startswith("/")
    assert ".." not in Path(member).parts

    dest.parent.mkdir(parents=True, exist_ok=True)

    if not dest.exists():

        temporary = dest.with_suffix(".copying")

        with z.open(member) as src:
            with open(temporary, "wb") as dst:
                shutil.copyfileobj(src, dst)

        assert sha146(temporary) == expected

        temporary.replace(dest)

    assert sha146(dest) == expected

# ------------------------------------------------------------
# 1. Recover exact master transfer
# ------------------------------------------------------------

archive146 = download146(
    "mdmahamudulhanhv/bi-ede-stage04-master-transfer-v3",
    "master_bundle.bin",
    BASE146 / "master_bundle.zip",
    MSHA146
)

with zipfile.ZipFile(archive146) as z:

    integrity146 = json.loads(z.read("integrity.json"))

    for name, expected in integrity146.items():

        extract_verified146(
            z, name, MASTER146 / name, expected
        )

    (MASTER146 / "integrity.json").write_bytes(
        z.read("integrity.json")
    )

assert sha146(
    MASTER146 / "exclusive_platform_allocation.json"
) == ASHA146

assert sha146(
    MASTER146 / "worker133.py"
) == (
    "03697727eab92df08f710f042f8b7182d"
    "8b304f805f322d5c408cdd617ed30fc"
)

queue146 = read146(MASTER146 / "queue133.json")

assert len(queue146["assignments"]) == 21

assert len({
    x["run_id"] for x in queue146["assignments"]
}) == 21

assert queue146["protocol_sha256"] == PSHA146

print("Master transfer integrity: PASS")
print("Master training queue: 21/21 VERIFIED")

# ------------------------------------------------------------
# 2. Locate frozen research executables
# ------------------------------------------------------------

ROOT146 = Path(
    "/kaggle/input/datasets/mdmahamudulhanhv/"
    "bi-ede-definitive-training-transfer"
)

if not ROOT146.is_dir():

    ROOT146 = Path(kagglehub.dataset_download(
        "mdmahamudulhanhv/"
        "bi-ede-definitive-training-transfer/versions/1"
    ))

PROTO146 = ROOT146 / "definitive_protocol_v1"

assert sha146(
    PROTO146 / "frozen_training_protocol.json"
) == PSHA146

protocol146 = read146(
    PROTO146 / "frozen_training_protocol.json"
)

print("Frozen research protocol: PASS")

# ------------------------------------------------------------
# 3. Recover EfficientNet and MobileNet archives
# ------------------------------------------------------------

expected_eff146 = {
    42: (
        11,
        "ac54ba6a0a7b2b8d718ddae3883b836abd591c55c97f9fa9f9af69e1456ba93e"
    ),
    123: (
        8,
        "6867fad727ee9ebb6670d69b24a7ec479db70dcfdb50f9ca078b288c1889b14d"
    ),
    2026: (
        9,
        "ae3c14cdafb0915e5c4f3f8ef1244fa14389632f88c1c1203eaec25434372aa6"
    )
}

REC146 = BASE146 / "baseline_recovery"
REC146.mkdir(exist_ok=True)

records146 = []

for backbone in [
    "mobilenet_v3_small",
    "efficientnet_b0"
]:

    for seed in [42, 123, 2026]:

        rid = f"T1__{backbone}__seed{seed}"

        if backbone == "mobilenet_v3_small":

            arc = MASTER146 / f"{rid}_recovery.zip"

            assert sha146(arc) == integrity146[arc.name]

            epochs = {42: 11, 123: 10, 2026: 17}[seed]

        else:

            epochs, expected = expected_eff146[seed]

            arc = download146(
                "mdmahamudulhanhv/"
                f"bi-ede-effnet-t1-s{seed}-definitive-v2",
                "checkpoint_bundle.bin",
                REC146 / f"{rid}.zip",
                expected
            )

        folder = REC146 / rid
        folder.mkdir(exist_ok=True)

        with zipfile.ZipFile(arc) as z:

            manifest = json.loads(
                z.read("backup_manifest.json")
            )

            assert manifest["run_id"] == rid
            assert manifest["completed_epochs"] == epochs
            assert manifest["training_finished"] is True
            assert manifest["protocol_sha256"] == PSHA146
            assert manifest["test_data_accessed"] is False

            for name, expected in manifest[
                "artifact_hashes"
            ].items():

                extract_verified146(
                    z,
                    f"run/{name}",
                    folder / name,
                    expected
                )

            for name, expected in manifest[
                "protected_checkpoints"
            ].items():

                assert sha146(folder / name) == expected

        records146.append({
            "run_id": rid,
            "backbone": backbone,
            "seed": seed,
            "epochs": epochs,
            "folder": str(folder),
            "archive_sha256": sha146(arc),
            "config_sha256": manifest["config_sha256"]
        })

        print(rid, "| Archive recovery: PASS")

assert len(records146) == 6

(BASE146 / "recovery_inputs.json").write_text(
    json.dumps(records146, indent=2)
)

# ------------------------------------------------------------
# 4. Fresh isolated GPU process
# ------------------------------------------------------------

gpu_script146 = r'''
import sys, json, hashlib, importlib.util, gc
import platform

from pathlib import Path

import torch
import torchvision
import pandas as pd
import numpy as np
import PIL

BASE = Path(sys.argv[1])
ROOT = Path(sys.argv[2])
PROTO = ROOT / "definitive_protocol_v1"

assert torch.cuda.device_count() == 1

torch.cuda.set_device(0)
DEVICE = torch.device("cuda:0")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def load(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def readj(p):
    return json.loads(Path(p).read_text())

protocol = readj(
    PROTO / "frozen_training_protocol.json"
)

registry = pd.read_csv(PROTO / "run_registry.csv")

def input_path(name):

    item = protocol["input_artifacts"][name]

    original = str(item["path"])

    marker = "/BI-EDE_Research/"

    assert marker in original, original

    path = ROOT / original.split(marker, 1)[1]

    assert sha(path) == item["sha256"]

    return path

trainer = load(
    "trainer146",
    input_path("trainer")
)

retention = load(
    "retention146",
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

runner = load("runner146", runner_path)

api = readj(
    ROOT / "definitive_runner_v1"
    / "selection_api.json"
)

wm = pd.read_csv(
    input_path("pretrained_model_manifest")
)

records = readj(BASE / "recovery_inputs.json")

def state_equal(a, b):

    if torch.is_tensor(a):

        return (
            torch.is_tensor(b)
            and a.dtype == b.dtype
            and torch.equal(a.cpu(), b.cpu())
        )

    if isinstance(a, dict):

        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(
                state_equal(a[k], b[k]) for k in a
            )
        )

    if isinstance(a, (tuple, list)):

        return (
            isinstance(b, (tuple, list))
            and len(a) == len(b)
            and all(
                state_equal(x, y)
                for x, y in zip(a, b)
            )
        )

    return a == b

def get_saved_state(ckpt, name):

    keys = [
        name,
        name + "_state",
        name + "_state_dict"
    ]

    matches = [
        ckpt[k] for k in keys
        if k in ckpt and isinstance(ckpt[k], dict)
    ]

    assert len(matches) == 1, (
        name, list(ckpt.keys())
    )

    return matches[0]

results = []

for item in records:

    rid = item["run_id"]

    print("\nGPU RECOVERY:", rid, flush=True)

    row = registry.loc[
        registry.run_id == rid
    ].iloc[0]

    config_path = PROTO / row.config_path

    assert sha(config_path) == row.config_sha256

    assert row.config_sha256 == item["config_sha256"]

    cfg = readj(config_path)

    folder = Path(item["folder"])

    plan, ckpt = runner.checkpoint_state(
        folder, retention, cfg
    )

    assert plan["completed_epochs"] == item["epochs"]

    state = trainer.initial_selection()

    stopped = False

    for i, h in enumerate(ckpt["history"]):

        assert not stopped
        assert h["epoch"] == i + 1

        state, actions = runner.update_adapter(
            trainer, state, i,
            h["clean_nll"],
            h["challenge_nll"],
            api["input_mode"]
        )

        stopped = bool(actions[api["stop_key"]])

    assert stopped or item["epochs"] == cfg["epochs"]

    wr = wm.loc[
        wm.backbone == cfg["backbone"]
    ].iloc[0]

    weight_path = (
        ROOT / "pretrained_weights/checkpoints"
        / Path(wr.weight_path).name
    )

    assert sha(weight_path) == wr.weight_sha256

    model = trainer.make_model(
        cfg["backbone"],
        cfg["seed"],
        weight_path,
        wr.weight_sha256
    ).to(DEVICE)

    optimizer = trainer.make_optimizer(
        model,
        backbone_lr=cfg["backbone_lr"],
        head_lr=cfg["head_lr"],
        weight_decay=cfg["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"],
        eta_min=0.0
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0
    )

    # Restore only. No optimizer step or training.

    trainer.resume_checkpoint(
        folder, model, optimizer,
        scheduler, scaler, cfg
    )

    for name, obj in [
        ("model", model),
        ("optimizer", optimizer),
        ("scheduler", scheduler),
        ("scaler", scaler)
    ]:

        assert state_equal(
            obj.state_dict(),
            get_saved_state(ckpt, name)
        ), name

    model.eval()

    with torch.inference_mode():

        logits = model(
            torch.zeros(
                1, 3, 384, 384,
                device=DEVICE
            )
        )

        assert logits.shape == (1, 3)
        assert torch.isfinite(logits).all()

    assert retention.retention_plan(
        folder, cfg
    )["protected"] == plan["protected"]

    results.append({
        "run_id": rid,
        "completed_epochs": item["epochs"],
        "full_checkpoint_state_restored": True,
        "early_stopping_replayed": True,
        "protected_checkpoint_hashes_verified": True,
        "synthetic_gpu_forward_pass": True,
        "additional_epochs": 0,
        "cross_platform_training_performed": False,
        "test_data_accessed": False
    })

    print(
        rid,
        "| Model + optimizer + scheduler + scaler: PASS",
        flush=True
    )

    del model, optimizer, scheduler, scaler, ckpt

    gc.collect()
    torch.cuda.empty_cache()

assert len(results) == 6

report = {
    "verified_runs": 6,
    "verified_epochs": sum(
        x["completed_epochs"] for x in results
    ),
    "gpu": torch.cuda.get_device_name(0),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "numpy": np.__version__,
    "pillow": PIL.__version__,
    "runs": results,
    "next_epoch_numerical_replay_tested": False,
    "cross_platform_training_equivalence_established": False,
    "additional_training_epochs": 0,
    "test_data_accessed": False
}

(BASE / "fresh_gpu_recovery_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nFRESH GPU RECOVERY: 6/6 PASS", flush=True)
'''

script146 = BASE146 / "fresh_gpu_recovery.py"

compile(gpu_script146, str(script146), "exec")

script146.write_text(gpu_script146)

env146 = os.environ.copy()

env146["CUDA_VISIBLE_DEVICES"] = "0"

subprocess.run(
    [
        sys.executable,
        "-u",
        str(script146),
        str(BASE146),
        str(ROOT146)
    ],
    env=env146,
    check=True
)

report146 = BASE146 / "fresh_gpu_recovery_report.json"

result146 = read146(report146)

assert result146["verified_runs"] == 6
assert result146["verified_epochs"] == 66
assert result146["additional_training_epochs"] == 0

# ------------------------------------------------------------
# 5. Preserve fresh GPU recovery evidence remotely
# ------------------------------------------------------------

HANDLE146 = (
    "mdmahamudulhanhv/"
    "bi-ede-stage03-fresh-gpu-recovery-v3"
)

report_sha146 = sha146(report146)

with tempfile.TemporaryDirectory() as tmp:

    folder = Path(tmp)

    shutil.copy2(report146, folder / report146.name)
    shutil.copy2(script146, folder / script146.name)

    (folder / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "BI-EDE Stage03 Fresh GPU Recovery V3",
            "id": HANDLE146,
            "licenses": [{"name": "other"}]
        })
    )

    response = subprocess.run(
        [
            "kaggle", "datasets", "create",
            "-p", str(folder)
        ],
        capture_output=True,
        text=True,
        timeout=300
    )

    print(response.stdout)
    print(response.stderr)

import time

verified146 = False

for attempt in range(12):

    with tempfile.TemporaryDirectory() as tmp:

        response = subprocess.run(
            [
                "kaggle", "datasets", "download",
                HANDLE146,
                "-p", tmp, "--unzip", "-o", "-q"
            ],
            capture_output=True,
            text=True,
            timeout=180
        )

        matches = list(
            Path(tmp).rglob(report146.name)
        )

        if response.returncode == 0 and len(matches) == 1:

            assert sha146(matches[0]) == report_sha146

            scripts = list(
                Path(tmp).rglob(script146.name)
            )

            assert len(scripts) == 1
            assert sha146(scripts[0]) == sha146(script146)

            verified146 = True
            break

    time.sleep(10)

assert verified146

print("\nSTATUS: CELL 146K COMPLETE")
print("FRESH GPU RECOVERY: 6/6 PASS")
print("PREVIOUS CONVNEXT GPU RECOVERY: 3/3")
print("TOTAL BASELINE RECOVERY: 9/9")
print("MASTER QUEUE: 21/21 VERIFIED")
print("PERMANENT RECOVERY EVIDENCE: PASS")
print("REPORT SHA256:", report_sha146)
print("DATASET:", HANDLE146)
print("ADDITIONAL TRAINING EPOCHS: 0")
print("TEST DATA: LOCKED")
