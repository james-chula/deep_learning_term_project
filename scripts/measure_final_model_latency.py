#!/usr/bin/env python3
"""Measure milliseconds per batch-one output for the frozen final checkpoints.

The benchmark uses one synthetic, already-preprocessed 3x224x224 tensor. It
therefore measures model inference and probability generation, not image loading,
resize, tensor conversion, or normalization. It never loads BloodMNIST.
"""

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_experiment import load_stage_d_models
DEFAULT_CONFIG = ROOT / "docs/final_test_config.json"
DEFAULT_ARCHIVES = (
    ROOT / "runs/stage-c-confirm-runs/20261203T041946Z_bloodmnist_finetune_100pct_proposal_lr0.001_seed42_finetune.zip",
    ROOT / "runs/stage-c-confirm-runs/20261203T043525Z_bloodmnist_finetune_100pct_proposal_lr0.001_seed123_finetune.zip",
    ROOT / "runs/stage-c-runs/20261203T034210Z_bloodmnist_finetune_100pct_proposal_lr0.001_seed2026_finetune.zip",
)
DEFAULT_OUTPUT = ROOT / "reports/final/inference_latency.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure batch-one latency of the three frozen final ResNet-18 checkpoints."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--archives",
        type=Path,
        nargs=3,
        metavar=("SEED42_ZIP", "SEED123_ZIP", "SEED2026_ZIP"),
        default=DEFAULT_ARCHIVES,
        help="The three immutable source run ZIPs named by final_test_config.json.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Device to measure; CUDA is the reviewed experiment device.",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def forward_probabilities(model, inputs):
    return torch.softmax(model(inputs), dim=1)


def forward_ensemble(models, inputs):
    probabilities = [forward_probabilities(model, inputs) for model in models]
    return torch.stack(probabilities, dim=0).mean(dim=0)


def measure_cuda(call, warmup, iterations):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for index in range(iterations):
        starts[index].record()
        call()
        ends[index].record()
    torch.cuda.synchronize()
    return [float(start.elapsed_time(end)) for start, end in zip(starts, ends)]


def measure_cpu(call, warmup, iterations):
    for _ in range(warmup):
        call()
    measurements = []
    for _ in range(iterations):
        started = time.perf_counter_ns()
        call()
        measurements.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return measurements


def summarize(measurements):
    ordered = sorted(measurements)
    count = len(ordered)
    percentile_95_index = max(0, min(count - 1, int(0.95 * count + 0.999999) - 1))
    return {
        "mean_ms_per_output": float(statistics.fmean(ordered)),
        "median_ms_per_output": float(statistics.median(ordered)),
        "p95_ms_per_output": float(ordered[percentile_95_index]),
        "min_ms_per_output": float(ordered[0]),
        "max_ms_per_output": float(ordered[-1]),
        "iterations": count,
    }


def main():
    args = parse_args()
    if args.warmup < 0 or args.iterations < 1:
        raise SystemExit("--warmup must be non-negative and --iterations must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable. Use a T4 runtime or pass --device cpu.")

    device = torch.device(args.device)
    final_config, models_by_seed, provenance = load_stage_d_models(
        args.config,
        args.archives,
        device,
    )
    for model in models_by_seed.values():
        model.eval()

    image_size = int(final_config["frozen_condition"]["image_size"])
    generator = torch.Generator(device=device).manual_seed(20261205)
    inputs = torch.randn(
        1,
        3,
        image_size,
        image_size,
        generator=generator,
        device=device,
    )
    measure = measure_cuda if device.type == "cuda" else measure_cpu
    seed_results = []

    with torch.inference_mode():
        for seed, model in sorted(models_by_seed.items()):
            measurements = measure(
                lambda model=model: forward_probabilities(model, inputs),
                args.warmup,
                args.iterations,
            )
            seed_results.append({"seed": seed, **summarize(measurements)})

        ordered_models = [models_by_seed[seed] for seed in sorted(models_by_seed)]
        ensemble_measurements = measure(
            lambda: forward_ensemble(ordered_models, inputs),
            args.warmup,
            args.iterations,
        )

    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or platform.machine()
    )
    payload = {
        "schema_version": 1,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement": {
            "device_type": device.type,
            "device_name": device_name,
            "batch_size": 1,
            "input_shape": list(inputs.shape),
            "input_kind": "synthetic already-preprocessed float32 tensor",
            "included": "ResNet-18 forward pass and softmax probability generation",
            "excluded": "image loading, resize, tensor conversion, normalization, and host-to-device transfer",
            "warmup_iterations": args.warmup,
            "timed_iterations": args.iterations,
            "timing_method": (
                "CUDA events with final torch.cuda.synchronize"
                if device.type == "cuda"
                else "time.perf_counter_ns"
            ),
            "torch_inference_mode": True,
            "model_eval_mode": True,
            "precision": str(inputs.dtype).replace("torch.", ""),
        },
        "single_checkpoint_results": seed_results,
        "single_checkpoint_mean_of_seed_means_ms": float(statistics.fmean(
            row["mean_ms_per_output"] for row in seed_results
        )),
        "three_checkpoint_probability_ensemble": summarize(ensemble_measurements),
        "checkpoint_provenance": provenance,
        "interpretation": (
            "The report's final metrics summarize three seed-specific models. "
            "Single-checkpoint rows measure one model output; the ensemble row measures "
            "one averaged output produced by running all three checkpoints sequentially."
        ),
        "safety": {
            "dataset_loaded": False,
            "training_performed": False,
            "checkpoint_selection_performed": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Device: {device_name}")
    for row in seed_results:
        print(
            f"Seed {row['seed']}: mean {row['mean_ms_per_output']:.3f} ms/output; "
            f"median {row['median_ms_per_output']:.3f}; p95 {row['p95_ms_per_output']:.3f}"
        )
    ensemble = payload["three_checkpoint_probability_ensemble"]
    print(
        "Three-checkpoint averaged output: "
        f"mean {ensemble['mean_ms_per_output']:.3f} ms/output; "
        f"median {ensemble['median_ms_per_output']:.3f}; "
        f"p95 {ensemble['p95_ms_per_output']:.3f}"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
