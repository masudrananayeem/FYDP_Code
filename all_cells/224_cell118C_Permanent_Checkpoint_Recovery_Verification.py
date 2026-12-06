# ============================================================
# BI-EDE | Cell 118C
# Permanent Checkpoint Recovery Verification
# CPU compatible | Read-only | No deletion | No training
# ============================================================

import json
import hashlib
import importlib.util
import sys
import zipfile
import pandas as pd
import torch

from pathlib import Path

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
RUNS = ROOT / "definitive_runs"
PROTO = ROOT / "definitive_protocol_v1"
RUNNER = ROOT / "definitive_runner_v1"
QUEUE = ROOT / "definitive_queue_v1"

def sha118(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def load118(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module

# 1. Verify frozen protocol

protocol_path = PROTO / "frozen_training_protocol.json"

assert sha118(protocol_path) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol118 = json.loads(
    protocol_path.read_text()
)

trainer_path = Path(
    protocol118["input_artifacts"]["trainer"]["path"]
)

assert sha118(trainer_path) == (
    protocol118["input_artifacts"]["trainer"]["sha256"]
)

print("Frozen protocol and trainer: PASS")

# 2. Verify permanent runner and retention code

backups118 = [
    (
        ROOT / (
            "BI-EDE_Cell104_Runner_"
            "20261130T202124_679129Z.zip"
        ),
        RUNNER,
        (
            "07fd4162cad18d1f9918f181d0b62b5fa9"
            "88050e5500bf34cf549aedaf7834af"
        )
    ),
    (
        ROOT / (
            "BI-EDE_Cell102_Retention_"
            "20261130T201306_072936Z.zip"
        ),
        ROOT / "checkpoint_retention_v1",
        (
            "775930d172db2156599449d2c35c744643"
            "cb198b29c5b02a1d7e5407326aa77b"
        )
    )
]

for archive, folder, expected in backups118:

    assert sha118(archive) == expected

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        for name in z.namelist():

            if name.endswith("/"):
                continue

            assert hashlib.sha256(
                z.read(name)
            ).hexdigest() == sha118(folder / name)

print("Runner and retention integrity: PASS")

trainer118 = load118(
    "trainer118",
    trainer_path
)

retention118 = load118(
    "retention118",
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

runner118 = load118(
    "runner118",
    RUNNER / "definitive_runner.py"
)

api118 = json.loads(
    (RUNNER / "selection_api.json").read_text()
)

# 3. Inspect all Colab baseline runs

registry118 = pd.read_csv(
    PROTO / "run_registry.csv"
)

live118 = pd.read_csv(
    RUNS / "run_registry_live.csv"
)

queue118 = registry118[
    (registry118.stage == 3)
    & (registry118.backbone != "convnext_tiny")
].copy()

assert len(queue118) == 6

results118 = []

for row in queue118.itertuples(index=False):

    config_path = PROTO / row.config_path

    assert sha118(config_path) == row.config_sha256

    cfg = json.loads(config_path.read_text())

    folder = RUNS / row.run_id

    live_row = live118.loc[
        live118.run_id == row.run_id
    ].iloc[0]

    print("\n" + "=" * 65)
    print("RUN:", row.run_id)
    print("=" * 65)

    if not (folder / "latest.json").exists():

        assert not list(folder.glob("*.pth"))

        assert int(live_row.completed_epochs) == 0

        print("Not started: VERIFIED")

        results118.append({
            "run_id": row.run_id,
            "completed_epochs": 0,
            "training_finished": False,
            "next_epoch": 1,
            "checkpoint_status": "NOT_STARTED"
        })

        continue

    # Verify actual checkpoint hashes, resume state,
    # best models and training history.

    plan, checkpoint = runner118.checkpoint_state(
        folder,
        retention118,
        cfg
    )

    completed = plan["completed_epochs"]

    history = checkpoint["history"]

    assert len(history) == completed

    assert completed == int(
        live_row.completed_epochs
    )

    assert len(plan["protected"]) == 3

    print("Checkpoint SHA256 verification: PASS")

    print("Latest resume checkpoint: PASS")
    print("Best clean checkpoint: PASS")
    print("Best challenge checkpoint: PASS")

    # 4. Replay original early-stopping rule

    state = trainer118.initial_selection()

    stopped = False

    for i, record in enumerate(history):

        assert int(record["epoch"]) == i + 1

        assert not stopped, (
            "Training continued beyond stopping rule"
        )

        state, actions = runner118.update_adapter(
            trainer118,
            state,
            i,
            record["clean_nll"],
            record["challenge_nll"],
            api118["input_mode"]
        )

        stopped = bool(
            actions[api118["stop_key"]]
        )

    finished = (
        stopped
        or completed == cfg["epochs"]
    )

    best_clean = min(
        history,
        key=lambda x: (
            float(x["clean_nll"]),
            int(x["epoch"])
        )
    )

    best_challenge = min(
        history,
        key=lambda x: (
            float(x["challenge_nll"]),
            int(x["epoch"])
        )
    )

    print("Verified epochs:", completed)
    print("Early stopping reached:", stopped)
    print("Training finished:", finished)

    print(
        "Best clean epoch:",
        best_clean["epoch"]
    )

    print(
        "Best clean NLL:",
        best_clean["clean_nll"]
    )

    print(
        "Best challenge epoch:",
        best_challenge["epoch"]
    )

    print(
        "Best challenge NLL:",
        best_challenge["challenge_nll"]
    )

    print(
        "Challenge Macro-F1:",
        best_challenge["challenge_macro_f1"]
    )

    print(
        "Next epoch:",
        "NONE - FINISHED"
        if finished else completed + 1
    )

    results118.append({
        "run_id": row.run_id,
        "completed_epochs": completed,
        "training_finished": finished,
        "next_epoch": (
            None if finished else completed + 1
        ),
        "best_clean_epoch": best_clean["epoch"],
        "best_clean_nll": best_clean["clean_nll"],
        "best_challenge_epoch": best_challenge["epoch"],
        "best_challenge_nll": best_challenge["challenge_nll"],
        "challenge_macro_f1": best_challenge[
            "challenge_macro_f1"
        ],
        "checkpoint_status": "VERIFIED"
    })

    del checkpoint

# 5. Read-only writer lock inspection

lock118 = RUNS / ".active_writer"

print("\nWRITER LOCK REVIEW")

if lock118.exists():

    print(lock118.read_text())
    print("Lock retained for controlled recovery")

else:

    print("No writer lock")

# 6. Recovery summary

df118 = pd.DataFrame(results118)

print("\n" + "=" * 65)
print("COLAB RECOVERY SUMMARY")
print("=" * 65)

print(df118[[
    "run_id",
    "completed_epochs",
    "training_finished",
    "next_epoch",
    "checkpoint_status"
]].to_string(index=False))

print(
    "\nTotal verified definitive epochs:",
    df118.completed_epochs.sum()
)

print(
    "Finished baseline training runs:",
    df118.training_finished.sum(),
    "/ 6"
)

print(
    "GPU available:",
    torch.cuda.is_available()
)

print("\nSTATUS: CELL 118C COMPLETE")
print("PERMANENT CHECKPOINT INTEGRITY: PASS")
print("EARLY STOPPING REPLAY: PASS")
print("WRITER LOCK: UNCHANGED")
print("CHECKPOINTS DELETED: 0")
print("TRAINING NOT STARTED")
print("TEST DATA: LOCKED")
