# BI-EDE | Cell 141C
# MobileNet-only baseline recovery

from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
PROTO = ROOT / "definitive_protocol_v1"
RUNS = ROOT / "definitive_runs"
QUEUE = ROOT / "definitive_queue_v1"

allocation_path = (
    ROOT / "platform_allocation_v2"
    / "exclusive_platform_allocation.json"
)

assert hashlib.sha256(
    allocation_path.read_bytes()
).hexdigest() == (
    "a31fc429454842ec3f3a9f92d841a2f00"
    "ec2476549c1a85f7e54b8177cf4c6f5"
)

allocation = json.loads(allocation_path.read_text())

assert not (RUNS / ".active_writer").exists()

registry = pd.read_csv(PROTO / "run_registry.csv")

run_id = "T1__mobilenet_v3_small__seed2026"

assert run_id in allocation["colab_run_ids"]
assert run_id not in allocation["kaggle_run_ids"]

row = registry.loc[
    registry.run_id == run_id
].iloc[0]

config_path = PROTO / row.config_path

assert hashlib.sha256(
    config_path.read_bytes()
).hexdigest() == row.config_sha256

config = json.loads(config_path.read_text())
folder = RUNS / run_id

def inspect141():

    plan, checkpoint = runner104.checkpoint_state(
        folder, retention103, config
    )

    history = checkpoint["history"]

    state = trainer103.initial_selection()

    stopped = False

    for i, record in enumerate(history):

        assert not stopped
        assert record["epoch"] == i + 1

        state, actions = runner104.update_adapter(
            trainer103,
            state,
            i,
            record["clean_nll"],
            record["challenge_nll"],
            api104["input_mode"]
        )

        stopped = bool(
            actions[api104["stop_key"]]
        )

    finished = (
        stopped or len(history) == config["epochs"]
    )

    return plan, history, finished

plan, history, finished = inspect141()

print("Verified epochs:", len(history))
print("Training already finished:", finished)

if not finished:

    dataset = paired103.FallbackPairedDataset(
        train103,
        train_bg103,
        DATA103,
        MASK103,
        POLICY103,
        BG103,
        regime="T1",
        size=384,
        seed=2026,
        verify_files=True
    )

    result = runner104.run_definitive(
        root=ROOT,
        config=config,
        config_sha=row.config_sha256,
        registry=registry,
        trainer=trainer103,
        retention=retention103,
        objective=paired103.paired_objective,
        dataset=dataset,
        clean_dataset=clean104,
        challenge_dataset=challenge104,
        selection=selection104,
        schedule=schedule104,
        build_model=build103,
        weights=weights103,
        selection_api=api104,
        max_new_epochs=25
    )

    plan, history, finished = inspect141()

assert finished

# Verify all saved selection predictions.

for epoch in range(len(history)):

    pred_dir = folder / "selection_predictions"

    runner104.validate_predictions(
        pd.read_csv(
            pred_dir / f"epoch_{epoch:04d}_clean.csv"
        ),
        pd.read_csv(
            pred_dir / f"epoch_{epoch:04d}_challenge.csv"
        ),
        selection104,
        schedule104
    )

best_clean = min(
    history,
    key=lambda x: (x["clean_nll"], x["epoch"])
)

best_challenge = min(
    history,
    key=lambda x: (x["challenge_nll"], x["epoch"])
)

summary = {
    "run_id": run_id,
    "backbone": "mobilenet_v3_small",
    "seed": 2026,
    "completed_epochs": len(history),
    "training_finished": True,
    "best_clean_epoch": best_clean["epoch"],
    "best_clean_nll": best_clean["clean_nll"],
    "best_challenge_epoch": best_challenge["epoch"],
    "best_challenge_nll": best_challenge["challenge_nll"],
    "challenge_macro_f1": best_challenge["challenge_macro_f1"],
    "total_training_seconds": sum(
        x["seconds"] for x in history
    ),
    "protected_checkpoints": plan["protected"],
    "formal_completion_pending": True,
    "test_data_accessed": False
}

summary_path = QUEUE / f"{run_id}.json"

if summary_path.exists():

    prior = json.loads(summary_path.read_text())

    assert prior["training_finished"]
    assert prior["completed_epochs"] == len(history)

else:

    runner104.atomic_json(summary_path, summary)

print(json.dumps(summary, indent=2))

print("\nSTATUS: CELL 141C COMPLETE")
print("MOBILENET SEED 2026 TRAINING: FINISHED")
print("CHECKPOINT VERIFICATION: PASS")
print("EFFICIENTNET COLAB TRAINING: BLOCKED")
print("TEST DATA: LOCKED")
