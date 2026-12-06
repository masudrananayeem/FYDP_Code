# ============================================================
# BI-EDE | Cell 129C
# Read-only Colab Training Progress Audit
# ============================================================

from pathlib import Path
import pandas as pd
import json

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
RUNS = ROOT / "definitive_runs"
QUEUE = ROOT / "definitive_queue_v1"

registry = pd.read_csv(
    ROOT / "definitive_protocol_v1/run_registry.csv"
)

allocation = json.loads(
    (QUEUE / "exclusive_platform_allocation.json").read_text()
)

colab_ids = set(allocation["colab_run_ids"])

baseline = registry[
    (registry.regime == "T1") &
    (registry.run_id.isin(colab_ids))
]

assert len(baseline) == 6

results = []

for row in baseline.itertuples(index=False):

    folder = RUNS / row.run_id
    history_path = folder / "history.csv"
    summary_path = QUEUE / f"{row.run_id}.json"

    epochs = 0
    finished = False
    clean_nll = None
    challenge_nll = None
    macro_f1 = None

    if history_path.is_file():

        history = pd.read_csv(history_path)
        epochs = len(history)

        if epochs:

            clean_nll = history.clean_nll.min()

            best = history.loc[
                history.challenge_nll.idxmin()
            ]

            challenge_nll = best.challenge_nll
            macro_f1 = best.challenge_macro_f1

    if summary_path.is_file():

        summary = json.loads(summary_path.read_text())

        finished = bool(
            summary.get("training_finished", False)
        )

    status = (
        "FINISHED" if finished
        else "STARTED" if epochs
        else "PENDING"
    )

    results.append({
        "backbone": row.backbone,
        "seed": row.seed,
        "saved_epochs": epochs,
        "status": status,
        "best_clean_nll": clean_nll,
        "best_challenge_nll": challenge_nll,
        "challenge_macro_f1": macro_f1
    })

df129 = pd.DataFrame(results)

print("\nCOLAB BASELINE PROGRESS")
print(df129.to_string(index=False))

finished129 = int(
    (df129.status == "FINISHED").sum()
)

print("\nColab finished:", finished129, "/ 6")
print("Kaggle finished: 3 / 3")

print(
    "Overall baseline reported finished:",
    finished129 + 3, "/ 9"
)

print(
    "Overall definitive training reported finished:",
    finished129 + 3, "/ 30"
)

print(
    "Colab saved epochs:",
    df129.saved_epochs.sum()
)

lock129 = RUNS / ".active_writer"

print("\nACTIVE WRITER:")

if lock129.exists():
    print(lock129.read_text())
else:
    print("No active writer lock")

print("\nSTATUS: CELL 129C COMPLETE")
print("READ-ONLY PROGRESS AUDIT")
print("NO FILES MODIFIED")
print("TEST DATA: LOCKED")
