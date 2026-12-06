# ============================================================
# BI-EDE | Cell 154C
# Grad-CAM and computational efficiency preparation
# CPU only | Synthetic inputs | No test access
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import json
import hashlib
import zipfile
import importlib.util
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path("/content/drive/MyDrive/BI-EDE_Research")

OUT = ROOT / "explainability_efficiency_v1"
OUT.mkdir(exist_ok=True)

assert ROOT.is_dir()

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def savej(p, obj):
    Path(p).write_text(
        json.dumps(obj, indent=2, default=str)
    )

PROTO = ROOT / "definitive_protocol_v1"

protocol_path = PROTO / "frozen_training_protocol.json"

assert sha(protocol_path) == (
    "384a5b42a17042e2cb4ac55e58ea1bf114"
    "eebbe3ac51c6a4dff76e09eabe26d0"
)

protocol = json.loads(protocol_path.read_text())

def frozen_input(name):

    entry = protocol["input_artifacts"][name]

    p = Path(entry["path"])

    assert sha(p) == entry["sha256"]

    return p

def load(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    mod = importlib.util.module_from_spec(spec)

    sys.modules[name] = mod

    spec.loader.exec_module(mod)

    return mod

trainer = load(
    "trainer154",
    frozen_input("trainer")
)

wm = pd.read_csv(
    frozen_input("pretrained_model_manifest")
)

print("Frozen trainer and weight manifest: PASS")

# ------------------------------------------------------------
# 1. Grad-CAM implementation
# ------------------------------------------------------------

SOURCE = r'''
import hashlib
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = [
    "mobilenet_v3_small",
    "efficientnet_b0",
    "convnext_tiny"
]

def target_layer(model, backbone):

    assert backbone in BACKBONES

    # Last spatial feature stage before pooling/classifier.
    return model.features[-1]

def gradcam(model, backbone, image, class_id=None):

    assert image.ndim == 4
    assert image.shape[0] == 1
    assert image.shape[1] == 3

    assert torch.isfinite(image).all()

    layer = target_layer(model, backbone)

    activations = []

    def hook(module, inputs, output):

        assert torch.is_tensor(output)
        activations.append(output)

    old_mode = model.training

    model.eval()

    handle = layer.register_forward_hook(hook)

    try:

        with torch.enable_grad():

            x = image.detach().clone()
            x.requires_grad_(True)

            logits = model(x)

            assert logits.shape == (1, 3)
            assert torch.isfinite(logits).all()

            assert len(activations) == 1

            feature = activations[0]

            assert feature.ndim == 4
            assert feature.shape[-1] > 1
            assert feature.shape[-2] > 1

            predicted = int(
                logits.argmax(dim=1).item()
            )

            target = (
                predicted
                if class_id is None
                else int(class_id)
            )

            assert target in [0, 1, 2]

            gradients = torch.autograd.grad(
                logits[0, target],
                feature
            )[0]

            assert gradients.shape == feature.shape
            assert torch.isfinite(gradients).all()

            gradient_norm = float(
                gradients.detach().norm().item()
            )

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            heatmap = torch.relu(
                (weights * feature).sum(
                    dim=1,
                    keepdim=True
                )
            )

            resized = F.interpolate(
                heatmap,
                size=image.shape[-2:],
                mode="bilinear",
                align_corners=False
            )[0, 0]

            minimum = resized.min()
            maximum = resized.max()

            span = float(
                (maximum - minimum).item()
            )

            degenerate = span <= 1e-12

            if degenerate:

                normalized = torch.zeros_like(
                    resized
                )

            else:

                normalized = (
                    resized - minimum
                ) / (maximum - minimum)

            assert torch.isfinite(normalized).all()

            probabilities = torch.softmax(
                logits, dim=1
            )[0]

            return {
                "heatmap": (
                    normalized.detach().cpu().numpy()
                ),
                "predicted_class": predicted,
                "attribution_target_class": target,
                "probabilities": (
                    probabilities.detach().cpu().numpy()
                ),
                "spatial_feature_shape": list(
                    feature.shape
                ),
                "gradient_norm": gradient_norm,
                "degenerate_heatmap": degenerate
            }

    finally:

        handle.remove()

        model.train(old_mode)

def attribution_inside_mask(heatmap, mask):

    h = np.asarray(
        heatmap,
        dtype=np.float64
    )

    m = np.asarray(mask)

    assert h.ndim == 2
    assert h.shape == m.shape

    assert np.isfinite(h).all()
    assert (h >= 0).all()

    assert np.isin(m, [0, 1]).all()

    mask = m.astype(bool)

    assert mask.any()
    assert not mask.all()

    area_fraction = float(mask.mean())

    total = float(h.sum())

    if total <= 1e-12:

        return {
            "attribution_fraction": None,
            "mask_area_fraction": area_fraction,
            "area_normalized_enrichment": None,
            "degenerate_heatmap": True
        }

    fraction = float(
        h[mask].sum() / total
    )

    return {
        "attribution_fraction": fraction,
        "mask_area_fraction": area_fraction,
        "area_normalized_enrichment": (
            fraction / area_fraction
        ),
        "degenerate_heatmap": False
    }

def parameter_counts(model):

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "parameter_memory_bytes": int(
            parameter_bytes
        )
    }

def estimate_conv_linear_macs(model, example):

    records = []
    handles = []

    def hook(module, inputs, output):

        if isinstance(module, nn.Conv2d):

            kernel = (
                module.kernel_size[0]
                * module.kernel_size[1]
            )

            macs = (
                output.numel()
                * (module.in_channels // module.groups)
                * kernel
            )

        elif isinstance(module, nn.Linear):

            macs = (
                output.numel()
                * module.in_features
            )

        else:
            return

        records.append(int(macs))

    old_mode = model.training

    model.eval()

    try:

        for module in model.modules():

            if isinstance(
                module,
                (nn.Conv2d, nn.Linear)
            ):

                handles.append(
                    module.register_forward_hook(
                        hook
                    )
                )

        with torch.inference_mode():

            logits = model(example)

        assert logits.shape == (
            example.shape[0], 3
        )

        total = sum(records)

        return {
            "batch_size": int(example.shape[0]),
            "conv_linear_macs_per_image": (
                total / example.shape[0]
            ),
            "approx_conv_linear_flops_per_image": (
                2 * total / example.shape[0]
            ),
            "convention": "One MAC equals two FLOPs",
            "scope": (
                "Conv2d and Linear operations only"
            ),
            "excluded_operations": [
                "Normalization",
                "Activation",
                "Pooling",
                "Elementwise operations",
                "Softmax",
                "Preprocessing"
            ]
        }

    finally:

        for handle in handles:
            handle.remove()

        model.train(old_mode)

def benchmark_forward(
    models,
    example,
    weights=None,
    warmup=20,
    repeats=100
):

    assert len(models) in [1, 3]
    assert warmup > 0
    assert repeats >= 10

    assert example.ndim == 4
    assert example.dtype == torch.float32

    device = example.device

    if weights is None:

        weights = [
            1 / len(models)
        ] * len(models)

    weights = np.asarray(
        weights, dtype=np.float64
    )

    assert len(weights) == len(models)
    assert (weights >= 0).all()
    assert np.isclose(weights.sum(), 1)

    modes = [m.training for m in models]

    for model in models:

        assert next(
            model.parameters()
        ).device == device

        model.eval()

    def synchronize():

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def forward():

        probabilities = []

        # Sequential execution on the same device.
        # All ensemble backbones are included.

        for model in models:

            logits = model(example)

            probabilities.append(
                torch.softmax(logits, dim=1)
            )

        return sum(
            float(w) * p
            for w, p in zip(
                weights, probabilities
            )
        )

    times = []

    try:

        with torch.inference_mode():

            with torch.autocast(
                device_type=device.type,
                enabled=False
            ):

                for _ in range(warmup):
                    forward()

                synchronize()

                for _ in range(repeats):

                    synchronize()

                    start = time.perf_counter()

                    output = forward()

                    synchronize()

                    times.append(
                        time.perf_counter() - start
                    )

        assert torch.isfinite(output).all()

        times = np.asarray(times)

        return {
            "device": str(device),
            "number_of_models": len(models),
            "batch_size": int(example.shape[0]),
            "precision": "FP32",
            "warmup_iterations": warmup,
            "measured_iterations": repeats,
            "mean_latency_ms": float(
                times.mean() * 1000
            ),
            "median_latency_ms": float(
                np.median(times) * 1000
            ),
            "p95_latency_ms": float(
                np.percentile(times, 95) * 1000
            ),
            "throughput_images_per_second": float(
                example.shape[0] / times.mean()
            ),
            "preprocessing_included": False,
            "host_to_device_transfer_included": False,
            "softmax_and_fusion_included": True
        }

    finally:

        for model, mode in zip(
            models, modes
        ):

            model.train(mode)

def deterministic_rank(file_id, salt):

    return hashlib.sha256(
        f"{salt}|{file_id}".encode()
    ).hexdigest()
'''

MODULE = OUT / "explainability_efficiency.py"

compile(SOURCE, str(MODULE), "exec")

if MODULE.exists():

    assert MODULE.read_text() == SOURCE

else:

    MODULE.write_text(SOURCE)

tools = load(
    "explainability154",
    MODULE
)

print("Reusable Grad-CAM and efficiency module: READY")

# ------------------------------------------------------------
# 2. Synthetic tests on actual model architectures
# ------------------------------------------------------------

torch.set_num_threads(2)

torch.manual_seed(42)

example = torch.randn(
    1, 3, 384, 384,
    dtype=torch.float32
)

results = []

import gc

for backbone in tools.BACKBONES:

    row = wm.loc[
        wm.backbone == backbone
    ]

    assert len(row) == 1

    row = row.iloc[0]

    weight_path = Path(row.weight_path)

    assert sha(weight_path) == row.weight_sha256

    model = trainer.make_model(
        backbone,
        42,
        weight_path,
        row.weight_sha256
    ).cpu().eval()

    params = tools.parameter_counts(model)

    macs = tools.estimate_conv_linear_macs(
        model, example
    )

    cam = tools.gradcam(
        model,
        backbone,
        example,
        class_id=1
    )

    heatmap = cam["heatmap"]

    assert heatmap.shape == (384, 384)
    assert np.isfinite(heatmap).all()

    assert heatmap.min() >= 0
    assert heatmap.max() <= 1.000001

    assert cam["gradient_norm"] > 0

    assert params["total_parameters"] > 0

    assert macs[
        "conv_linear_macs_per_image"
    ] > 0

    record = {
        "backbone": backbone,
        **params,
        **macs,
        "gradcam_feature_shape": cam[
            "spatial_feature_shape"
        ],
        "gradcam_gradient_norm": cam[
            "gradient_norm"
        ],
        "gradcam_degenerate_heatmap": cam[
            "degenerate_heatmap"
        ],
        "gradcam_output_shape": list(
            heatmap.shape
        ),
        "synthetic_input_only": True,
        "trained_disease_checkpoint_used": False
    }

    results.append(record)

    print(
        backbone,
        "| Parameters:",
        f"{params['total_parameters']:,}",
        "| Spatial shape:",
        cam["spatial_feature_shape"],
        "| Gradient: PASS",
        "| Resizing: PASS",
        flush=True
    )

    del model, cam, heatmap

    gc.collect()

assert len(results) == 3

# ------------------------------------------------------------
# 3. Synthetic attribution negative controls
# ------------------------------------------------------------

mask = np.zeros(
    (384, 384), dtype=np.uint8
)

mask[:, :192] = 1

uniform_heatmap = np.ones(
    (384, 384), dtype=float
)

m = tools.attribution_inside_mask(
    uniform_heatmap, mask
)

assert np.isclose(
    m["attribution_fraction"], 0.5
)

assert np.isclose(
    m["area_normalized_enrichment"], 1.0
)

zero = tools.attribution_inside_mask(
    np.zeros((384, 384)),
    mask
)

assert zero["attribution_fraction"] is None
assert zero["degenerate_heatmap"]

print("Attribution mask mathematical checks: PASS")

# ------------------------------------------------------------
# 4. Synthetic benchmark utility verification
# ------------------------------------------------------------

toy = nn.Sequential(
    nn.Conv2d(3, 3, 1),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten()
).eval()

toy_input = torch.randn(
    1, 3, 16, 16
)

single = tools.benchmark_forward(
    [toy],
    toy_input,
    warmup=2,
    repeats=10
)

ensemble = tools.benchmark_forward(
    [toy, toy, toy],
    toy_input,
    warmup=2,
    repeats=10
)

assert single["mean_latency_ms"] > 0
assert ensemble["mean_latency_ms"] > 0

assert ensemble["number_of_models"] == 3

print("Single-model benchmark utility: PASS")
print("Ensemble benchmark utility: PASS")

# ------------------------------------------------------------
# 5. Candidate evaluation policy
# ------------------------------------------------------------

plan = {
    "gradcam": {
        "target_layer": "features[-1]",
        "resolution": 384,
        "attribution_target": "Predicted class logit",
        "incorrect_case_extra_map": "True class logit",
        "representative_seed_candidate": 42,
        "checkpoint_policy": "best_challenge",
        "candidate_sample_selection": {
            "shared_samples_per_class_per_partition": 2,
            "method": (
                "Sort eligible file IDs by SHA256 of "
                "fixed salt and file ID; select first two"
            ),
            "salt": "BI-EDE-GRADCAM-V1",
            "additional_cases": (
                "One correct and one incorrect case "
                "per class and model-regime combination, "
                "ranked by the same deterministic rule"
            ),
            "missing_case_policy": (
                "Report unavailable, never substitute "
                "a cherry-picked case"
            ),
            "sample_selection_after_model_freeze": True
        },
        "degenerate_maps_retained": True,
        "interpretation": (
            "Qualitative supporting evidence only; "
            "not proof of disease localization or causality"
        )
    },
    "efficiency": {
        "resolution": 384,
        "candidate_latency_batch_size": 1,
        "candidate_throughput_batch_size": 16,
        "precision": "FP32",
        "warmup_iterations": 20,
        "measured_iterations": 100,
        "gpu_synchronization": True,
        "same_hardware_required": True,
        "ensemble_execution": (
            "Three sequential model forwards, "
            "softmax and weighted probability fusion"
        ),
        "preprocessing_included": False,
        "host_to_device_transfer_included": False,
        "macs_scope": "Conv2d and Linear only",
        "flops_convention": "2 FLOPs per MAC"
    },
    "final_policy_frozen": False,
    "actual_disease_gradcam_performed": False,
    "actual_model_latency_benchmark_performed": False,
    "test_data_accessed": False
}

PLAN = OUT / "candidate_explainability_efficiency_plan.json"

savej(PLAN, plan)

# ------------------------------------------------------------
# 6. Save verification and model structure measurements
# ------------------------------------------------------------

report = {
    "architecture_checks": 3,
    "gradcam_gradient_checks": 3,
    "gradcam_resize_checks": 3,
    "attribution_mask_checks": "PASS",
    "benchmark_utility_checks": "PASS",
    "architecture_results": results,
    "module_sha256": sha(MODULE),
    "candidate_plan_sha256": sha(PLAN),
    "synthetic_only": True,
    "additional_training": False,
    "test_data_accessed": False
}

REPORT = OUT / "verification_report.json"

savej(REPORT, report)

TABLE = OUT / "model_structure_measurements.csv"

pd.DataFrame(results).to_csv(
    TABLE,
    index=False
)

# ------------------------------------------------------------
# 7. Permanent verified backup
# ------------------------------------------------------------

STAMP = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

BACKUP = ROOT / (
    f"BI-EDE_Explainability_Preparation_{STAMP}.zip"
)

files = [
    MODULE, PLAN, REPORT, TABLE
]

integrity = {
    p.name: sha(p)
    for p in files
}

with zipfile.ZipFile(
    BACKUP,
    "x",
    zipfile.ZIP_DEFLATED
) as z:

    for p in files:
        z.write(p, p.name)

    z.writestr(
        "integrity.json",
        json.dumps(integrity, indent=2)
    )

with zipfile.ZipFile(BACKUP) as z:

    assert z.testzip() is None

    for name, expected in integrity.items():

        assert hashlib.sha256(
            z.read(name)
        ).hexdigest() == expected

print("\nMODEL STRUCTURE MEASUREMENTS")

print(
    pd.DataFrame(results)[[
        "backbone",
        "total_parameters",
        "trainable_parameters",
        "conv_linear_macs_per_image",
        "approx_conv_linear_flops_per_image"
    ]].to_string(index=False)
)

print("\n" + "=" * 60)
print("STATUS: CELL 154C COMPLETE")
print("GRAD-CAM ARCHITECTURES: 3/3 PASS")
print("PARAMETER AND MACS MEASUREMENTS: 3/3")
print("ATTRIBUTION MATHEMATICAL CHECKS: PASS")
print("BENCHMARK UTILITIES: PASS")
print("PERMANENT BACKUP: PASS")
print("ACTUAL DISEASE EXPLAINABILITY: NOT STARTED")
print("FINAL LATENCY BENCHMARK: NOT STARTED")
print("ADDITIONAL TRAINING: NONE")
print("TEST DATA: LOCKED")
print("BACKUP:", BACKUP)
print("SHA256:", sha(BACKUP))
print("=" * 60)
