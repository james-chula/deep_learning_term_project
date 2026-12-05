#!/usr/bin/env python3
"""Compute paired image-bootstrap confidence intervals from saved evidence.

This is post-hoc analysis only. It reads saved validation/test predictions and does
not load BloodMNIST, run inference, train a model, select a checkpoint, or alter
any source evidence.
"""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)
DEFAULT_TEST_ARCHIVE = ROOT / "runs/khin-test-run.zip"
DEFAULT_VALIDATION_ARCHIVES = (
    ROOT / "runs/stage-c-confirm-runs/20261203T041946Z_bloodmnist_finetune_100pct_proposal_lr0.001_seed42_finetune.zip",
    ROOT / "runs/stage-c-confirm-runs/20261203T043525Z_bloodmnist_finetune_100pct_proposal_lr0.001_seed123_finetune.zip",
    ROOT / "runs/stage-c-runs/20261203T034210Z_bloodmnist_finetune_100pct_proposal_lr0.001_seed2026_finetune.zip",
)
DEFAULT_OUTPUT = ROOT / "reports/final/bootstrap_intervals.json"
EXPECTED_TEST_ARCHIVE_SHA256 = "d580469876aa3af52b83a729b3295a933b24951dd1069659b24878550699ef08"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_unique_zip_member(archive, basename):
    matches = [name for name in archive.namelist() if Path(name).name == basename]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {basename!r} in {archive.filename}; found {len(matches)}."
        )
    return archive.read(matches[0])


def load_json_member(archive, basename):
    return json.loads(read_unique_zip_member(archive, basename).decode("utf-8"))


def load_npz_member(archive, basename):
    raw = read_unique_zip_member(archive, basename)
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        return {name: arrays[name].copy() for name in arrays.files}


def require_integer_vector(name, values, length, class_count):
    values = np.asarray(values)
    if values.dtype != np.int64 or values.shape != (length,):
        raise RuntimeError(
            f"{name} must have dtype int64 and shape ({length},); "
            f"found {values.dtype} and {values.shape}."
        )
    if np.any((values < 0) | (values >= class_count)):
        raise RuntimeError(f"{name} contains a class index outside 0..{class_count - 1}.")


def require_probabilities(name, values, length, class_count, predictions):
    values = np.asarray(values)
    if values.shape != (length, class_count) or not np.issubdtype(values.dtype, np.floating):
        raise RuntimeError(
            f"{name} must be a floating array with shape ({length}, {class_count}); "
            f"found {values.dtype} and {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"{name} contains a non-finite value.")
    if np.any((values < -1e-6) | (values > 1.0 + 1e-6)):
        raise RuntimeError(f"{name} contains a value outside [0, 1].")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError(f"Rows in {name} do not sum to one.")
    if not np.array_equal(values.argmax(axis=1), predictions):
        raise RuntimeError(f"Argmax values in {name} do not match saved predictions.")


def macro_f1(labels, predictions, class_count):
    confusion = np.bincount(
        labels * class_count + predictions,
        minlength=class_count * class_count,
    ).reshape(class_count, class_count)
    true_positive = np.diag(confusion).astype(np.float64)
    predicted_count = confusion.sum(axis=0)
    true_count = confusion.sum(axis=1)
    denominator = 2.0 * true_positive + (predicted_count - true_positive) + (true_count - true_positive)
    class_f1 = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros(class_count, dtype=np.float64),
        where=denominator != 0,
    )
    return float(class_f1.mean())


def percentile_interval(samples, confidence_level):
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(samples, [tail, 1.0 - tail], method="linear")
    return float(lower), float(upper)


def summarize_seed_values(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "seed_values": {str(seed): float(value) for seed, value in zip(SEEDS, values)},
        "mean": float(values.mean()),
        "sample_sd": float(values.std(ddof=1)),
        "seed_count": int(values.size),
    }


def load_test_evidence(path, audit, final_test_config):
    path = Path(path)
    archive_sha256 = sha256_file(path)
    if path.resolve() == DEFAULT_TEST_ARCHIVE.resolve() and archive_sha256 != EXPECTED_TEST_ARCHIVE_SHA256:
        raise RuntimeError("The reviewed final-test archive SHA-256 does not match the approved value.")

    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != {"stage_d_results.json", "test_outputs.npz"}:
            raise RuntimeError("Final-test archive members differ from the reviewed Stage D format.")
        results = load_json_member(archive, "stage_d_results.json")
        arrays = load_npz_member(archive, "test_outputs.npz")

    if results.get("scope") != "final_test_stage_d":
        raise RuntimeError("Final-test evidence has the wrong scope.")
    if results.get("test_evaluated") is not True or results.get("test_policy") != "single_final_reading":
        raise RuntimeError("Final-test evidence does not record the approved single final reading.")
    if results.get("training_performed") is not False:
        raise RuntimeError("Final-test evidence unexpectedly records training.")
    if results.get("checkpoint_selection_performed") is not False:
        raise RuntimeError("Final-test evidence unexpectedly records checkpoint selection.")
    if results.get("frozen_condition") != final_test_config.get("frozen_condition"):
        raise RuntimeError("Final-test evidence does not match the frozen condition.")

    class_count = len(audit["class_mapping"])
    example_count = int(audit["provider_split_sizes"]["test"])
    expected_keys = {"labels"}
    for seed in SEEDS:
        expected_keys.update({f"predictions_seed{seed}", f"probabilities_seed{seed}"})
    if set(arrays) != expected_keys:
        raise RuntimeError(f"Unexpected test output fields: {sorted(set(arrays) ^ expected_keys)}")

    labels = arrays["labels"]
    require_integer_vector("test labels", labels, example_count, class_count)
    predictions = {}
    for seed in SEEDS:
        prediction_key = f"predictions_seed{seed}"
        probability_key = f"probabilities_seed{seed}"
        require_integer_vector(prediction_key, arrays[prediction_key], example_count, class_count)
        require_probabilities(
            probability_key,
            arrays[probability_key],
            example_count,
            class_count,
            arrays[prediction_key],
        )
        predictions[seed] = arrays[prediction_key]

    recorded = {int(row["seed"]): row for row in results["seed_metrics"]}
    for seed in SEEDS:
        calculated = macro_f1(labels, predictions[seed], class_count)
        if not np.isclose(calculated, recorded[seed]["macro_f1"], rtol=0.0, atol=1e-12):
            raise RuntimeError(f"Recomputed test macro-F1 does not match saved evidence for seed {seed}.")

    return {
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "sha256": archive_sha256,
        "labels": labels,
        "predictions": predictions,
        "class_count": class_count,
    }


def load_validation_evidence(paths, audit, final_test_config):
    class_count = len(audit["class_mapping"])
    example_count = int(audit["provider_split_sizes"]["val"])
    expected_keys = {
        "sample_positions",
        "labels",
        "predictions",
        "probabilities",
        "canonical_class_names",
        "display_class_names",
    }
    expected_names = [audit["class_mapping"][str(index)] for index in range(class_count)]
    expected_condition = final_test_config["frozen_condition"]
    loaded = {}
    sources = []

    for path in map(Path, paths):
        with zipfile.ZipFile(path) as archive:
            arrays = load_npz_member(archive, "validation_outputs.npz")
            metadata = load_json_member(archive, "run_metadata.json")
            metrics = load_json_member(archive, "metrics.json")
        if set(arrays) != expected_keys:
            raise RuntimeError(f"Unexpected validation output fields in {path}.")
        config = metadata.get("config", {})
        seed = int(config.get("seed", -1))
        if seed not in SEEDS or seed in loaded:
            raise RuntimeError(f"Unexpected or duplicate validation seed {seed} in {path}.")
        for key in (
            "mode",
            "augmentation_policy",
            "learning_rate",
            "weight_decay",
            "epochs",
            "batch_size",
            "image_size",
            "num_classes",
        ):
            if config.get(key) != expected_condition[key]:
                raise RuntimeError(f"Validation archive {path} differs on frozen setting {key}.")
        if metadata.get("training_fraction") != expected_condition["training_fraction"]:
            raise RuntimeError(f"Validation archive {path} has the wrong training fraction.")
        if metadata.get("test_evaluated") is not False or metadata.get("test_policy") != "locked_not_loaded":
            raise RuntimeError(f"Validation archive {path} does not retain the locked-test policy.")

        require_integer_vector("validation labels", arrays["labels"], example_count, class_count)
        require_integer_vector("validation predictions", arrays["predictions"], example_count, class_count)
        require_probabilities(
            "validation probabilities",
            arrays["probabilities"],
            example_count,
            class_count,
            arrays["predictions"],
        )
        if not np.array_equal(arrays["sample_positions"], np.arange(example_count, dtype=np.int64)):
            raise RuntimeError(f"Validation sample positions are not deterministic in {path}.")
        if arrays["canonical_class_names"].tolist() != expected_names:
            raise RuntimeError(f"Canonical class names differ from the audit manifest in {path}.")
        calculated = macro_f1(arrays["labels"], arrays["predictions"], class_count)
        if not np.isclose(calculated, metrics["macro_f1"], rtol=0.0, atol=1e-12):
            raise RuntimeError(f"Recomputed validation macro-F1 does not match saved evidence in {path}.")

        loaded[seed] = {
            "labels": arrays["labels"],
            "predictions": arrays["predictions"],
        }
        sources.append({
            "seed": seed,
            "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
            "sha256": sha256_file(path),
        })

    if set(loaded) != set(SEEDS):
        raise RuntimeError(f"Validation evidence must contain exactly seeds {SEEDS}.")
    reference_labels = loaded[SEEDS[0]]["labels"]
    for seed in SEEDS[1:]:
        if not np.array_equal(reference_labels, loaded[seed]["labels"]):
            raise RuntimeError("Validation labels are not aligned across seeds.")
    return {
        "labels": reference_labels,
        "predictions": {seed: loaded[seed]["predictions"] for seed in SEEDS},
        "class_count": class_count,
        "sources": sorted(sources, key=lambda row: row["seed"]),
    }


def bootstrap_test_macro_f1(evidence, replicates, confidence_level, rng):
    labels = evidence["labels"]
    predictions = evidence["predictions"]
    class_count = evidence["class_count"]
    seed_values = [macro_f1(labels, predictions[seed], class_count) for seed in SEEDS]
    bootstrap_means = np.empty(replicates, dtype=np.float64)

    for replicate in range(replicates):
        indices = rng.integers(0, labels.size, size=labels.size)
        sampled_labels = labels[indices]
        bootstrap_means[replicate] = np.mean([
            macro_f1(sampled_labels, predictions[seed][indices], class_count)
            for seed in SEEDS
        ])

    lower, upper = percentile_interval(bootstrap_means, confidence_level)
    summary = summarize_seed_values(seed_values)
    summary.update({
        "metric": "macro_f1",
        "split": "test",
        "image_count": int(labels.size),
        "bootstrap_mean": float(bootstrap_means.mean()),
        "confidence_interval": {"lower": lower, "upper": upper},
    })
    return summary


def bootstrap_validation_recall(evidence, class_index, replicates, confidence_level, rng):
    labels = evidence["labels"]
    predictions = evidence["predictions"]
    class_positions = np.flatnonzero(labels == class_index)
    if class_positions.size == 0:
        raise RuntimeError(f"Validation class {class_index} has no examples.")
    correctness = {
        seed: (predictions[seed][class_positions] == class_index)
        for seed in SEEDS
    }
    seed_values = [float(correctness[seed].mean()) for seed in SEEDS]
    sampled_offsets = rng.integers(
        0,
        class_positions.size,
        size=(replicates, class_positions.size),
    )
    bootstrap_means = np.mean(
        np.stack([
            correctness[seed][sampled_offsets].mean(axis=1)
            for seed in SEEDS
        ], axis=1),
        axis=1,
    )
    lower, upper = percentile_interval(bootstrap_means, confidence_level)
    summary = summarize_seed_values(seed_values)
    summary.update({
        "metric": "recall",
        "split": "validation",
        "class_index": int(class_index),
        "support": int(class_positions.size),
        "bootstrap_mean": float(bootstrap_means.mean()),
        "confidence_interval": {"lower": lower, "upper": upper},
    })
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute paired image-bootstrap 95% intervals from immutable saved predictions."
    )
    parser.add_argument("--test-archive", type=Path, default=DEFAULT_TEST_ARCHIVE)
    parser.add_argument(
        "--validation-archives",
        type=Path,
        nargs=3,
        metavar=("SEED42_ZIP", "SEED123_ZIP", "SEED2026_ZIP"),
        default=DEFAULT_VALIDATION_ARCHIVES,
    )
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=20261205)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.replicates < 1:
        raise SystemExit("--replicates must be positive.")
    if not 0.0 < args.confidence_level < 1.0:
        raise SystemExit("--confidence-level must be between zero and one.")

    audit_path = ROOT / "artifacts/data_audit/audit_manifest.json"
    final_test_config_path = ROOT / "docs/final_test_config.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    final_test_config = json.loads(final_test_config_path.read_text(encoding="utf-8"))

    test = load_test_evidence(args.test_archive, audit, final_test_config)
    validation = load_validation_evidence(args.validation_archives, audit, final_test_config)
    test_rng = np.random.default_rng(args.bootstrap_seed)
    validation_rng = np.random.default_rng(args.bootstrap_seed + 1)

    test_macro_f1 = bootstrap_test_macro_f1(
        test,
        args.replicates,
        args.confidence_level,
        test_rng,
    )
    per_class_recall = []
    for class_index in range(validation["class_count"]):
        row = bootstrap_validation_recall(
            validation,
            class_index,
            args.replicates,
            args.confidence_level,
            validation_rng,
        )
        row["canonical_class_name"] = audit["class_mapping"][str(class_index)]
        per_class_recall.append(row)
    lowest_recall = min(per_class_recall, key=lambda row: row["mean"])

    payload = {
        "schema_version": 1,
        "scope": "posthoc_saved_prediction_bootstrap",
        "method": {
            "name": "paired image-level percentile bootstrap",
            "confidence_level": args.confidence_level,
            "replicates": args.replicates,
            "bootstrap_seed_test": args.bootstrap_seed,
            "bootstrap_seed_validation": args.bootstrap_seed + 1,
            "pairing": "the same resampled image positions are used for all three seed models within each replicate",
            "estimand": "arithmetic mean of the three seed-specific metric values",
            "interpretation": "evaluation-sample uncertainty conditional on the three saved models",
            "not_estimated": "full training-seed uncertainty",
            "quantile_method": "NumPy linear percentile at equal-tailed bounds",
        },
        "source_evidence": {
            "test_archive": {"path": test["path"], "sha256": test["sha256"]},
            "validation_archives": validation["sources"],
            "audit_manifest": {
                "path": str(audit_path.relative_to(ROOT)),
                "sha256": sha256_file(audit_path),
            },
            "final_test_config": {
                "path": str(final_test_config_path.relative_to(ROOT)),
                "sha256": sha256_file(final_test_config_path),
            },
        },
        "test_macro_f1": test_macro_f1,
        "lowest_validation_recall": lowest_recall,
        "validation_per_class_recall": per_class_recall,
        "safety": {
            "training_performed": False,
            "inference_performed": False,
            "checkpoint_selection_performed": False,
            "source_evidence_modified": False,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    interval = test_macro_f1["confidence_interval"]
    recall_interval = lowest_recall["confidence_interval"]
    print(f"Wrote {args.output}")
    print(
        "Test macro-F1: "
        f"{test_macro_f1['mean']:.6f} (seed SD {test_macro_f1['sample_sd']:.6f}; "
        f"{args.confidence_level:.0%} bootstrap interval "
        f"[{interval['lower']:.6f}, {interval['upper']:.6f}])"
    )
    print(
        f"Lowest validation recall: {lowest_recall['canonical_class_name']}: "
        f"{lowest_recall['mean']:.6f} (seed SD {lowest_recall['sample_sd']:.6f}; "
        f"{args.confidence_level:.0%} bootstrap interval "
        f"[{recall_interval['lower']:.6f}, {recall_interval['upper']:.6f}]; "
        f"n={lowest_recall['support']})"
    )


if __name__ == "__main__":
    main()
