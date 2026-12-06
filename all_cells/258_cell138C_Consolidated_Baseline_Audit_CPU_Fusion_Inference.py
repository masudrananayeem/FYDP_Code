# ============================================================
# BI-EDE | Cell 138C
# Consolidated Baseline Audit + CPU Fusion Inference
# No GPU consumption | No training | No test access
# ============================================================

from pathlib import Path
from google.colab import userdata
from torch.utils.data import DataLoader

import os, sys, json, hashlib, zipfile
import shutil, tempfile, subprocess
import importlib.util, gc

import torch
import pandas as pd
import numpy as np

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")
PROTO = ROOT / "definitive_protocol_v1"
RUNS = ROOT / "definitive_runs"
QUEUE = ROOT / "definitive_queue_v1"
OUT = ROOT / "colab_baseline_completion_v1"

assert ROOT.is_dir()
assert not torch.cuda.is_available(), "Use CPU Colab"

OUT.mkdir(exist_ok=True)

torch.set_num_threads(min(4, os.cpu_count() or 2))

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)

def save_csv(path, frame):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def verify_member(archive, expected_sha, path):
    assert sha(archive) == expected_sha
    with zipfile.ZipFile(archive) as z:
        matches = [
            n for n in z.namelist()
            if Path(n).name == path.name
        ]
        assert len(matches) == 1
        assert hashlib.sha256(
            z.read(matches[0])
        ).hexdigest() == sha(path)

# ------------------------------------------------------------
# 1. Permanent GPU preflight evidence recovery
# ------------------------------------------------------------

PREFLIGHT_SHA = (
    "b592dfb22086d58b67e095b6a49c33dea"
    "5bbb777caa4cbb1d053eb52cc0a6ff5"
)

PREFLIGHT = ROOT / "BI-EDE_Stage04_GPU_Preflight.zip"

if not PREFLIGHT.exists():

    os.environ["KAGGLE_API_TOKEN"] = userdata.get(
        "KAGGLE_API_TOKEN"
    )

    with tempfile.TemporaryDirectory() as tmp:

        subprocess.run(
            [
                "kaggle", "datasets", "download",
                "mdmahamudulhanhv/bi-ede-stage04-gpu-preflight",
                "-p", tmp, "--unzip", "-o"
            ],
            check=True,
            timeout=120
        )

        matches = list(
            Path(tmp).rglob("preflight_bundle.bin")
        )

        assert len(matches) == 1
        assert sha(matches[0]) == PREFLIGHT_SHA

        temp = PREFLIGHT.with_suffix(".copying")
        shutil.copy2(matches[0], temp)
        assert sha(temp) == PREFLIGHT_SHA
        temp.replace(PREFLIGHT)

assert sha(PREFLIGHT) == PREFLIGHT_SHA

with zipfile.ZipFile(PREFLIGHT) as z:

    integrity = json.loads(z.read("integrity.json"))

    assert len(integrity) == 7

    for name, expected in integrity.items():
        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

    preflight = json.loads(
        z.read("combined_preflight.json")
    )

    assert preflight["identical_paired_inputs_verified"]
    assert not preflight["test_data_accessed"]

print("Permanent GPU preflight backup: PASS")

# ------------------------------------------------------------
# 2. Verify frozen protocol and executable modules
# ------------------------------------------------------------

protocol_path = PROTO / "frozen_training_protocol.json"

PROTOCOL_SHA = (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

assert sha(protocol_path) == PROTOCOL_SHA

protocol = read_json(protocol_path)

inputs = {}

for name in [
    "trainer",
    "pretrained_model_manifest",
    "revised_mask_manifest",
    "revised_challenge_schedule"
]:

    entry = protocol["input_artifacts"][name]
    path = Path(entry["path"])
    assert sha(path) == entry["sha256"]
    inputs[name] = path

runner_path = (
    ROOT / "definitive_runner_v1"
    / "definitive_runner.py"
)

assert sha(runner_path) == (
    "34192fec877d7ab82a3b930ae8157df8"
    "d3f72faebe36c0eee7b16283e329ee97"
)

retention_path = (
    ROOT / "checkpoint_retention_v1"
    / "checkpoint_retention.py"
)

verify_member(
    ROOT / "BI-EDE_Cell102_Retention_20261130T201306_072936Z.zip",
    "775930d172db2156599449d2c35c744643cb198b29c5b02a1d7e5407326aa77b",
    retention_path
)

cachelib_path = (
    ROOT / "resolution_freeze"
    / "20261130T160718_243619Z"
    / "fixed_evaluation_cache.py"
)

verify_member(
    ROOT / "BI-EDE_Cell94C_20261130T160718_243619Z.zip",
    "1b9e92484594564853031dd600ca0eee7480ca7f5481670e7fd8987b8831f13f",
    cachelib_path
)

trainer = load_module("trainer138", inputs["trainer"])
runner = load_module("runner138", runner_path)
retention = load_module("retention138", retention_path)
cachelib = load_module("cachelib138", cachelib_path)

api = runner.probe_selection(trainer)

assert api["input_mode"] == "float"
assert api["stop_key"] == "early_stop"

print("Frozen protocol and executable modules: PASS")

# ------------------------------------------------------------
# 3. Prepare exact common fusion cache
# ------------------------------------------------------------

FUSION = ROOT / (
    "BI-EDE_Common_Fusion_Cache_20261201T001909_402242Z.zip"
)

assert sha(FUSION) == (
    "6ab5b446f9971e3d1860e044368283fad"
    "5c78a4b0d189355852e7f4c928c804d"
)

CACHE = Path("/content/BI-EDE_CPU_Fusion_Cache")

cache_hashes = {
    "fusion_clean/images.npy":
        "c0d2fd693218e470ef140d919dff687e5cc857d2acc5b4b00b1f9793c2ecbad4",
    "fusion_clean/metadata.json":
        "595a947ab70fc4594157b146cd7114044e67148107c5058261888cde48c20603",
    "fusion_challenge/images.npy":
        "6ff9eab286fcbcb9e82a5f5a293790b009fd7fbcdadb97d12d885aa7da91c0f1",
    "fusion_challenge/metadata.json":
        "35dfe3c41bfe92dacfed94c3ee164a8682f6dc83e2e818957e02232a36eaface"
}

with zipfile.ZipFile(FUSION) as z:

    for name, expected in cache_hashes.items():

        destination = CACHE / name

        if not destination.exists():
            z.extract(name, CACHE)

        assert sha(destination) == expected, name

clean = cachelib.FixedEvaluationCache(
    CACHE / "fusion_clean"
)

challenge = cachelib.FixedEvaluationCache(
    CACHE / "fusion_challenge"
)

assert len(clean) == 236
assert len(challenge) == 636

clean_loader = DataLoader(
    clean, batch_size=16, shuffle=False, num_workers=0
)

challenge_loader = DataLoader(
    challenge, batch_size=16, shuffle=False, num_workers=0
)

print("Exact common fusion cache: PASS")

# ------------------------------------------------------------
# 4. Development-only manifests
# ------------------------------------------------------------

manifest = pd.read_csv(inputs["revised_mask_manifest"])

selection = manifest[
    manifest.proposed_split == "selection"
].copy()

fusion = manifest[
    manifest.proposed_split == "fusion"
].copy()

schedule = pd.read_csv(
    inputs["revised_challenge_schedule"]
)

selection_schedule = schedule[
    schedule.file_id.isin(selection.file_id)
].copy()

fusion_schedule = schedule[
    schedule.file_id.isin(fusion.file_id)
].copy()

assert len(selection) == 445
assert len(selection_schedule) == 1179
assert len(fusion) == 236
assert len(fusion_schedule) == 636

labels = dict(zip(
    fusion.file_id,
    fusion.class_id.astype(int)
))

def validate_fusion(pred, is_challenge):

    assert len(pred) == (636 if is_challenge else 236)

    if is_challenge:

        assert pred.variant_id.is_unique

        assert set(zip(
            pred.file_id, pred.variant_id
        )) == set(zip(
            fusion_schedule.file_id,
            fusion_schedule.variant_id
        ))

    else:

        assert pred.file_id.is_unique
        assert set(pred.file_id) == set(labels)

    assert (
        pred.file_id.map(labels).astype(int)
        == pred.label.astype(int)
    ).all()

    probs = pred[["p_0", "p_1", "p_2"]].to_numpy()

    assert np.isfinite(probs).all()
    assert (probs >= 0).all()
    assert np.max(np.abs(probs.sum(axis=1) - 1)) < 1e-5
    assert np.isfinite(pred.nll).all()

# ------------------------------------------------------------
# 5. Identify finished Colab baseline experiments
# ------------------------------------------------------------

registry = pd.read_csv(PROTO / "run_registry.csv")

allocation = read_json(
    QUEUE / "exclusive_platform_allocation.json"
)

baseline = registry[
    (registry.regime == "T1") &
    registry.run_id.isin(allocation["colab_run_ids"])
]

assert len(baseline) == 6

pretrained = pd.read_csv(
    inputs["pretrained_model_manifest"]
)

results = []

for row in baseline.itertuples(index=False):

    run_id = row.run_id

    summary_path = QUEUE / f"{run_id}.json"

    if not summary_path.exists():

        print(run_id, "| Not finished - skipped")
        continue

    summary = read_json(summary_path)

    if not summary.get("training_finished", False):

        print(run_id, "| Still training - skipped")
        continue

    print("\nREVIEW:", run_id, flush=True)

    config_path = PROTO / row.config_path

    assert sha(config_path) == row.config_sha256

    config = read_json(config_path)

    folder = RUNS / run_id

    plan, checkpoint = runner.checkpoint_state(
        folder, retention, config
    )

    history = checkpoint["history"]

    del checkpoint

    # Replay frozen stopping policy.

    state = trainer.initial_selection()
    stopped = False

    for i, record in enumerate(history):

        assert not stopped
        assert record["epoch"] == i + 1

        state, actions = runner.update_adapter(
            trainer, state, i,
            record["clean_nll"],
            record["challenge_nll"],
            api["input_mode"]
        )

        stopped = bool(actions[api["stop_key"]])

    assert stopped or len(history) == config["epochs"]

    assert len(history) == plan["completed_epochs"]

    # Verify every saved epoch's selection predictions.

    for epoch in range(len(history)):

        pred_dir = folder / "selection_predictions"

        runner.validate_predictions(
            pd.read_csv(
                pred_dir / f"epoch_{epoch:04d}_clean.csv"
            ),
            pd.read_csv(
                pred_dir / f"epoch_{epoch:04d}_challenge.csv"
            ),
            selection,
            selection_schedule
        )

    print("Checkpoint + stopping + selection audit: PASS")

    run_out = OUT / run_id
    run_out.mkdir(exist_ok=True)

    # Preserve full history for scientific review.

    save_csv(
        run_out / "verified_history.csv",
        pd.DataFrame(history)
    )

    # --------------------------------------------------------
    # 6. Generate fusion predictions for both checkpoint policies
    # --------------------------------------------------------

    for policy, metric in [
        ("best_clean", "clean_nll"),
        ("best_challenge", "challenge_nll")
    ]:

        best = min(
            history,
            key=lambda x: (x[metric], x["epoch"])
        )

        filename = (
            f"{policy}_epoch_{best['epoch'] - 1:04d}.pth"
        )

        checkpoint_path = folder / filename

        assert filename in plan["protected"]

        checkpoint_sha = sha(checkpoint_path)

        assert checkpoint_sha == plan["protected"][filename]

        policy_out = run_out / policy
        policy_out.mkdir(exist_ok=True)

        receipt_path = policy_out / "prediction_receipt.json"

        clean_path = policy_out / "fusion_clean_predictions.csv"

        challenge_path = (
            policy_out / "fusion_challenge_predictions.csv"
        )

        if receipt_path.exists():

            receipt = read_json(receipt_path)

            assert receipt["checkpoint_sha256"] == checkpoint_sha

            assert receipt["protocol_sha256"] == PROTOCOL_SHA

            assert sha(clean_path) == receipt["clean_sha256"]

            assert sha(challenge_path) == receipt["challenge_sha256"]

            validate_fusion(pd.read_csv(clean_path), False)

            validate_fusion(pd.read_csv(challenge_path), True)

            print(policy, "| Existing predictions VERIFIED")

            continue

        weights_row = pretrained.loc[
            pretrained.backbone == row.backbone
        ]

        assert len(weights_row) == 1

        weights_row = weights_row.iloc[0]

        weight_path = Path(weights_row.weight_path)

        assert sha(weight_path) == weights_row.weight_sha256

        trainer.set_seed(int(row.seed))

        model = trainer.make_model(
            row.backbone,
            int(row.seed),
            weight_path,
            weights_row.weight_sha256
        ).cpu()

        saved = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        expected_keys = set(model.state_dict())

        candidates = []

        if isinstance(saved, dict):

            if set(saved) == expected_keys:
                candidates.append(saved)

            for value in saved.values():

                if isinstance(value, dict):

                    if set(value) == expected_keys:
                        candidates.append(value)

        assert len(candidates) == 1, (
            "Unexpected checkpoint structure",
            filename
        )

        model.load_state_dict(candidates[0], strict=True)

        del saved, candidates

        print(
            policy,
            "| CPU fusion inference starting",
            flush=True
        )

        clean_metrics, clean_pred = trainer.evaluate(
            model,
            clean_loader,
            torch.device("cpu"),
            challenge=False
        )

        validate_fusion(clean_pred, False)

        save_csv(clean_path, clean_pred)

        challenge_metrics, challenge_pred = trainer.evaluate(
            model,
            challenge_loader,
            torch.device("cpu"),
            challenge=True
        )

        validate_fusion(challenge_pred, True)

        save_csv(challenge_path, challenge_pred)

        receipt = {
            "run_id": run_id,
            "policy": policy,
            "selected_epoch": best["epoch"],
            "checkpoint_filename": filename,
            "checkpoint_sha256": checkpoint_sha,
            "protocol_sha256": PROTOCOL_SHA,
            "config_sha256": row.config_sha256,
            "clean_rows": len(clean_pred),
            "challenge_rows": len(challenge_pred),
            "clean_sha256": sha(clean_path),
            "challenge_sha256": sha(challenge_path),
            "inference_device": "CPU",
            "torch_version": str(torch.__version__),
            "fusion_cache_hashes": cache_hashes,
            "test_data_accessed": False
        }

        save_json(receipt_path, receipt)

        print(policy, "| Fusion predictions: 872 PASS")

        del model, clean_pred, challenge_pred

        gc.collect()

    # --------------------------------------------------------
    # 7. Permanent completed-run evidence
    # --------------------------------------------------------

    result = {
        "run_id": run_id,
        "backbone": row.backbone,
        "seed": int(row.seed),
        "completed_epochs": len(history),
        "training_finished": True,
        "checkpoint_audit_passed": True,
        "early_stopping_verified": True,
        "selection_predictions_verified": True,
        "fusion_prediction_rows": 1744,
        "protected_checkpoints": plan["protected"],
        "fresh_gpu_resume_verification_pending": True,
        "test_data_accessed": False
    }

    save_json(run_out / "artifact_review.json", result)

    evidence = {
        str(path.relative_to(run_out)): sha(path)
        for path in sorted(run_out.rglob("*"))
        if path.is_file()
        and path.name != "integrity.json"
    }

    save_json(run_out / "integrity.json", evidence)

    results.append(result)

    print(run_id, "| PERMANENT EVIDENCE SAVED", flush=True)

# ------------------------------------------------------------
# 8. Final snapshot
# ------------------------------------------------------------

save_json(
    OUT / "latest_completion_snapshot.json",
    {
        "reviewed_colab_runs": len(results),
        "total_colab_baseline_runs": 6,
        "fusion_prediction_rows": sum(
            r["fusion_prediction_rows"] for r in results
        ),
        "runs": results,
        "stage03_full_gate_passed": False,
        "test_data_accessed": False
    }
)

print("\nSTATUS: CELL 138C COMPLETE")
print("GPU PREFLIGHT DRIVE BACKUP: PASS")
print("COLAB BASELINES REVIEWED:", len(results), "/ 6")
print("COLAB FUSION PREDICTIONS:", len(results) * 1744)
print("CONVNEXT FUSION PREDICTIONS: 5232")
print("TOTAL BASELINE FUSION PREDICTIONS:",
      5232 + len(results) * 1744)
print("ADDITIONAL TRAINING: NONE")
print("FRESH GPU RESUME REVIEW: PENDING FOR COLAB")
print("STAGE 03 FULL GATE: PENDING")
print("TEST DATA: LOCKED")
