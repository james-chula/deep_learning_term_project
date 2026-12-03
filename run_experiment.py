"""Shared APIs for the Colab BloodMNIST validation-only workflow.

The Colab notebook composes these APIs stage by stage for identified batches,
previews, diagnostics, and evidence downloads. No test split is loaded,
requested, or evaluated.
"""
import csv
import hashlib
import io
import json
import random
import subprocess
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score

from config import CONFIG
from model import create_checkpoint_model, create_model
from train import evaluate_models_once, train_one_epoch, validate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_t4():
    if not torch.cuda.is_available():
        raise RuntimeError("Use Google Colab with an NVIDIA T4 GPU; CPU runs are not allowed.")
    gpu_name = torch.cuda.get_device_name(0)
    if "T4" not in gpu_name:
        raise RuntimeError(f"An NVIDIA T4 GPU is required; found: {gpu_name}")
    return gpu_name


def current_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def package_versions():
    import matplotlib
    import medmnist
    import sklearn
    import torchvision
    return {
        "python": __import__("sys").version,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "medmnist": medmnist.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }

## reporting purpose
def model_initialization(mode):
    """Return explicit model-weight provenance for evidence metadata."""
    if mode == "majority":
        return "not_applicable"
    if mode == "scratch":
        return "random_weights_none"
    if mode in {"linear_probe", "finetune"}:
        return "imagenet1k_v1"
    raise ValueError(f"Unknown mode: {mode}")

## reporting purpose
def experiment_context(config):
    """Summarize what this run changes and why it is being run."""
    return {
        "condition_id": config["condition_id"],
        "experiment_stage": config["experiment_stage"],
        "seed_role": config["seed_role"],
        "training_fraction": "1pct" if config["use_fixed_1pct_subset"] else "100pct",
        "augmentation_policy": config["augmentation_policy"],
        "model_initialization": model_initialization(config["mode"]),
    }


def make_output_folder():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(CONFIG["output_root"]) / f"{stamp}_{CONFIG['run_name']}_{CONFIG['mode']}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_checkpoint(path, payload):
    """Atomically replace a neural evidence checkpoint after an epoch completes."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_history(history, output_folder):
    if not history:
        return
    with (output_folder / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def save_plot(history, output_folder):
    if not history:
        return
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, [row["train_loss"] for row in history], label="train loss")
    plt.plot(epochs, [row["validation_loss"] for row in history], label="validation loss")
    plt.plot(epochs, [row["validation_macro_f1"] for row in history], label="validation macro-F1")
    plt.xlabel("epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_folder / "learning_curves.png", dpi=150)
    plt.close()


def validation_metrics(labels, predictions, probabilities=None):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    classes = list(range(CONFIG["num_classes"]))
    ## this returns
    ## {'label 1': {'precision':0.5,
    ##              'recall':1.0,
    ##              'f1-score':0.67,
    ##              'support':1},
    ##  'label 2': { ... },
    ##   ...
    ## }
    report = classification_report(
        labels,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class = []
    for class_index in classes:
        class_report = report[str(class_index)]
        per_class.append({
            "class_index": class_index,
            "support": int(class_report["support"]),
            "precision": float(class_report["precision"]),
            "recall": float(class_report["recall"]),
            "f1": float(class_report["f1-score"]),
        })

    result = {
        "accuracy": float((labels == predictions).mean()),
        "macro_f1": float(f1_score(
            labels,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0,
        )),
        "per_class": per_class,
    }
    if probabilities is not None:
        try:
            result["macro_ovr_roc_auc"] = float(roc_auc_score(
                labels,
                probabilities,
                labels=classes,
                multi_class="ovr",
                average="macro",
            ))
        except ValueError:
            result["macro_ovr_roc_auc"] = None
    return result


def train_neural_mode(mode, train_loader, validation_loader, device, output_folder):
    """Train one neural strategy and keep its best validation checkpoint."""
    model = create_model(CONFIG["num_classes"], mode).to(device)
    trainable_parameters = (
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    loss_function = torch.nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=CONFIG["epochs"],
    )
    best_f1 = -1.0
    best_epoch = None
    best_metrics = None
    history = []
    for epoch in range(1, CONFIG["epochs"] + 1):
        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_function,
            device,
            freeze_backbone=(mode == "linear_probe"),
        )
        validation_result = validate(
            model,
            validation_loader,
            loss_function,
            device,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "validation_loss": validation_result["loss"],
            "validation_accuracy": validation_result["accuracy"],
            "validation_macro_f1": validation_result["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        save_checkpoint(
            output_folder / "last_model.pt",
            {"epoch": epoch, "model_state_dict": model.state_dict()},
        )
        if validation_result["macro_f1"] > best_f1:
            best_f1 = validation_result["macro_f1"]
            best_epoch = epoch
            best_metrics = validation_result
            save_checkpoint(
                output_folder / "best_model.pt",
                {"epoch": epoch, "model_state_dict": model.state_dict()},
            )
        scheduler.step()
    save_history(history, output_folder)
    save_plot(history, output_folder)
    return best_epoch, best_f1, validation_metrics(best_metrics["labels"], best_metrics["predictions"], best_metrics["probabilities"]), history


def class_names_from_audit(audit_manifest_path):
    """Return class names ordered by integer class ID from the audited manifest."""
    manifest = json.loads(Path(audit_manifest_path).read_text(encoding="utf-8"))
    mapping = manifest.get("class_mapping")
    if not isinstance(mapping, dict):
        raise ValueError("Audit manifest is missing class_mapping.")
    expected = list(range(CONFIG["num_classes"]))
    observed = sorted(int(key) for key in mapping)
    if observed != expected:
        raise ValueError("Audit class IDs do not match configured classes.")
    return [mapping[str(index)] for index in expected]


def display_class_name(class_id, class_names):
    """Return a concise plot label while preserving canonical class names elsewhere."""
    aliases = {
        3: "immature granulocytes",
    }
    class_id = int(class_id)
    return aliases.get(class_id, class_names[class_id])


def display_class_names(class_names):
    """Return plot-safe aliases ordered exactly like the canonical class names."""
    return [display_class_name(index, class_names) for index in range(len(class_names))]


def save_validation_outputs(selected_result, class_names, output_folder):
    """Save minimal selected validation outputs for reproducible later analysis."""
    labels = np.asarray(selected_result["labels"], dtype=np.int64)
    predictions = np.asarray(selected_result["predictions"], dtype=np.int64)
    if labels.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError("Validation labels and predictions must be aligned vectors.")

    sample_count = len(labels)
    class_count = len(class_names)
    probabilities = selected_result.get("probabilities")
    if probabilities is None:
        probabilities = np.empty((sample_count, 0), dtype=np.float32)
    else:
        probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 2 or probabilities.shape[0] != sample_count:
        raise ValueError("Validation probabilities must align with labels.")
    if probabilities.shape[1] not in {0, class_count}:
        raise ValueError("Validation probabilities have an unexpected class dimension.")

    arrays = {
        "sample_positions": np.arange(sample_count, dtype=np.int64),
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
        "canonical_class_names": np.asarray(class_names),
        "display_class_names": np.asarray(display_class_names(class_names)),
    }
    np.savez_compressed(Path(output_folder) / "validation_outputs.npz", **arrays)

    save_json(Path(output_folder) / "validation_outputs_manifest.json", {
        "schema_version": 1,
        "source": "selected validation result; neural modes reload best_model.pt",
        "ordering": "official validation loader order with shuffle=False",
        "sample_identity": "sample_positions are zero-based positions in that deterministic order",
        "reconstruction": "validation images are omitted because the audited dataset and deterministic validation transform reconstruct them from sample_positions",
        "class_name_policy": "canonical names are evidence; display names are plot-only aliases",
        "derivation_policy": "save source arrays only; derive mistakes, confusion matrices, metrics, confidence, margins, entropy, rankings, losses, support, and prevalence later",
        "unavailable_values": "an empty probability matrix indicates probabilities unavailable for that mode",
        "arrays": {
            name: {"dtype": str(values.dtype), "shape": list(values.shape)}
            for name, values in arrays.items()
        },
    })


def evaluate_best_checkpoint(mode, validation_loader, device, output_folder):
    """Reload and evaluate the macro-F1-selected neural checkpoint on validation."""
    if mode not in {"linear_probe", "finetune", "scratch"}:
        raise ValueError("Best-checkpoint evaluation applies only to neural modes.")
    checkpoint_path = Path(output_folder) / "best_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Selected checkpoint not found: {checkpoint_path}")
    model = create_model(CONFIG["num_classes"], mode).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    result = validate(model, validation_loader, torch.nn.CrossEntropyLoss(), device)
    return model, checkpoint["epoch"], result


def save_confusion_matrices(labels, predictions, class_names, output_folder):
    """Save count and row-normalized validation confusion matrices."""
    import matplotlib.pyplot as plt
    classes = list(range(len(class_names)))
    plot_class_names = display_class_names(class_names)
    counts = confusion_matrix(labels, predictions, labels=classes)
    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals != 0)
    for matrix, title, filename, fmt in [
        (counts, "Validation confusion matrix (counts)", "confusion_matrix_counts.png", "d"),
        (normalized, "Validation confusion matrix (row-normalized)", "confusion_matrix_normalized.png", ".2f"),
    ]:
        figure, axis = plt.subplots(figsize=(10, 8))
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=None if fmt == "d" else 1)
        axis.set(xticks=classes, yticks=classes, xticklabels=plot_class_names, yticklabels=plot_class_names,
                 xlabel="Predicted class", ylabel="True class", title=title)
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
        threshold = float(matrix.max()) / 2 if matrix.size else 0
        for row in classes:
            for column in classes:
                value = format(matrix[row, column], fmt)
                axis.text(column, row, value, ha="center", va="center",
                          color="white" if matrix[row, column] > threshold else "black", fontsize=8)
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(Path(output_folder) / filename, dpi=150)
        plt.close(figure)


def save_per_class_chart(metrics, class_names, output_folder):
    """Save grouped validation precision/recall/F1 bars."""
    import matplotlib.pyplot as plt
    rows = metrics["per_class"]
    positions = np.arange(len(rows))
    plot_class_names = display_class_names(class_names)
    width = 0.25
    figure, axis = plt.subplots(figsize=(12, 5))
    for offset, key, label in [(-width, "precision", "Precision"), (0, "recall", "Recall"), (width, "f1", "F1")]:
        axis.bar(positions + offset, [row[key] for row in rows], width, label=label)
    axis.set(ylim=(0, 1), ylabel="Score", title="Selected-checkpoint validation metrics by class")
    axis.set_xticks(positions, plot_class_names, rotation=45, ha="right")
    axis.legend()
    figure.tight_layout()
    figure.savefig(Path(output_folder) / "per_class_metrics.png", dpi=150)
    plt.close(figure)


def save_misclassified_samples(validation_loader, predictions, class_names, output_folder, max_items=16):
    """Save the first validation mistakes in loader order without touching test data."""
    import matplotlib.pyplot as plt
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    prediction_index = 0
    mistakes = []
    for images, labels in validation_loader:
        for image, label in zip(images, labels.view(-1)):
            predicted = int(predictions[prediction_index])
            prediction_index += 1
            if predicted != int(label) and len(mistakes) < max_items:
                mistakes.append((image.cpu(), int(label), predicted))
        if len(mistakes) >= max_items:
            break
    if prediction_index > len(predictions):
        raise ValueError("Prediction count is shorter than validation data.")
    if not mistakes:
        return None
    columns = 4
    rows = int(np.ceil(len(mistakes) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (image, truth, predicted) in zip(axes.flat, mistakes):
        display = (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axis.imshow(display)
        axis.set_title(
            f"true: {display_class_name(truth, class_names)}\n"
            f"pred: {display_class_name(predicted, class_names)}",
            fontsize=8,
        )
        axis.axis("off")
    figure.suptitle("Misclassified validation samples")
    figure.tight_layout()
    destination = Path(output_folder) / "misclassified_samples.png"
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def save_validation_diagnostics(labels, predictions, metrics, validation_loader, class_names, output_folder):
    """Write all validation-only diagnostic figures for the selected result."""
    save_confusion_matrices(labels, predictions, class_names, output_folder)
    save_per_class_chart(metrics, class_names, output_folder)
    save_misclassified_samples(validation_loader, predictions, class_names, output_folder)


def _analysis_json_from_zip(archive, filename, *, required=True):
    matches = [name for name in archive.namelist() if Path(name).name == filename]
    if not matches and not required:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {filename} in run archive; found {len(matches)}.")
    return json.loads(archive.read(matches[0]).decode("utf-8"))


def _analysis_npz_from_zip(archive):
    matches = [name for name in archive.namelist() if Path(name).name == "validation_outputs.npz"]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one validation_outputs.npz in run archive; "
            f"found {len(matches)}."
        )
    with np.load(io.BytesIO(archive.read(matches[0])), allow_pickle=False) as payload:
        return {name: payload[name].copy() for name in payload.files}


def _safe_zip_members(archive):
    """Reject archive members that could escape their extraction destination."""
    for member in archive.infolist():
        path = Path(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe ZIP member: {member.filename}")


def sha256_file(path):
    """Return the SHA-256 digest of an immutable source evidence archive."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_authorized_stage_d_models(authorization_path, archive_paths, device):
    """Load exactly the three authorized validation-selected checkpoints."""
    authorization = json.loads(Path(authorization_path).read_text(encoding="utf-8"))
    if authorization.get("authorization_status") != "authorized":
        raise PermissionError("Stage D is not authorized.")
    authorization_id = authorization.get("authorization_id")
    if authorization_id != "stage-d-2026-12-03-001":
        raise PermissionError("Unexpected Stage D authorization ID.")
    frozen = authorization.get("frozen_condition", {})
    if frozen.get("seeds") != [42, 123, 2026] or frozen.get("mode") != "finetune":
        raise ValueError("Authorized Stage D condition differs from the frozen headline.")
    entries = authorization.get("checkpoints", [])
    supplied = {Path(path).name: Path(path) for path in archive_paths}
    if len(entries) != 3 or set(supplied) != {entry["source_archive_name"] for entry in entries}:
        raise ValueError("Stage D requires exactly the three authorized source archives.")
    models = {}
    provenance = []
    for entry in sorted(entries, key=lambda item: item["seed"]):
        archive_path = supplied[entry["source_archive_name"]]
        archive_sha = sha256_file(archive_path)
        if archive_sha != entry["source_archive_sha256"]:
            raise ValueError(f"Source archive hash mismatch for seed {entry['seed']}.")
        with zipfile.ZipFile(archive_path) as archive:
            _safe_zip_members(archive)
            members = [name for name in archive.namelist() if Path(name).name == "best_model.pt"]
            if len(members) != 1:
                raise ValueError(f"Expected one best_model.pt for seed {entry['seed']}.")
            checkpoint_bytes = archive.read(members[0])
        checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
        if checkpoint_sha != entry["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for seed {entry['seed']}.")
        checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location=device, weights_only=True)
        if checkpoint.get("epoch") != entry["best_epoch"]:
            raise ValueError(f"Checkpoint epoch mismatch for seed {entry['seed']}.")
        model = create_checkpoint_model(frozen["num_classes"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models[int(entry["seed"])] = model
        provenance.append({
            "seed": entry["seed"],
            "source_archive_name": entry["source_archive_name"],
            "source_archive_sha256": archive_sha,
            "checkpoint_sha256": checkpoint_sha,
            "best_epoch": entry["best_epoch"],
            "validation_macro_f1": entry["validation_macro_f1"],
            "source_commit": entry["source_commit"],
        })
    return authorization, models, provenance


def run_authorized_stage_d(
    authorization, models, provenance, test_loader, test_metadata, device, output_folder
):
    """Evaluate all authorized models once and save separate Stage D evidence."""
    if authorization.get("authorization_id") != test_metadata.get("authorization_id"):
        raise PermissionError("Test dataset authorization does not match checkpoint authorization.")
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=False)
    results = evaluate_models_once(
        models, test_loader, device, num_classes=authorization["frozen_condition"]["num_classes"]
    )
    metric_names = ["accuracy", "macro_f1", "macro_ovr_roc_auc"]
    seed_rows = []
    arrays = {}
    shared_labels = None
    for seed in sorted(results):
        result = results[seed]
        labels = np.asarray(result["labels"], dtype=np.int64)
        if shared_labels is None:
            shared_labels = labels
        elif not np.array_equal(shared_labels, labels):
            raise ValueError("Stage D models were not evaluated against identical test ordering.")
        seed_rows.append({"seed": seed, **{name: result[name] for name in metric_names}})
        arrays[f"predictions_seed{seed}"] = np.asarray(result["predictions"], dtype=np.int64)
        arrays[f"probabilities_seed{seed}"] = np.asarray(result["probabilities"], dtype=np.float32)
    arrays["labels"] = shared_labels
    np.savez_compressed(output_folder / "test_outputs.npz", **arrays)
    aggregate = {}
    for metric in metric_names:
        values = np.asarray([row[metric] for row in seed_rows], dtype=float)
        aggregate[f"{metric}_mean"] = float(values.mean())
        aggregate[f"{metric}_sample_sd"] = float(values.std(ddof=1))
    evidence = {
        "schema_version": 1,
        "scope": "authorized_final_test_stage_d",
        "authorization_id": authorization["authorization_id"],
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_source_commit": current_commit(),
        "frozen_condition": authorization["frozen_condition"],
        "test_dataset": test_metadata,
        "checkpoint_provenance": provenance,
        "seed_metrics": seed_rows,
        "aggregate_metrics": aggregate,
        "test_evaluated": True,
        "test_policy": "authorized_single_final_reading",
        "training_performed": False,
        "checkpoint_selection_performed": False,
    }
    save_json(output_folder / "stage_d_results.json", evidence)
    archive_path = shutil.make_archive(str(output_folder), "zip", root_dir=output_folder)
    return evidence, Path(archive_path)


def discover_run_archives(batch_sources):
    """Index nested batch ZIPs or directories of individual run ZIPs."""
    discovered = []
    for source in map(Path, batch_sources):
        if source.is_dir():
            run_paths = sorted(source.glob("*.zip"))
            if not run_paths:
                raise ValueError(f"No individual run ZIPs found in {source}.")
            for run_path in run_paths:
                discovered.append({
                    "batch_path": str(source),
                    "batch_sha256": None,
                    "archive_name": run_path.name,
                    "run_path": str(run_path),
                    "batch_member": None,
                })
            continue
        if not source.is_file():
            raise FileNotFoundError(f"Batch source not found: {source}")
        with zipfile.ZipFile(source) as batch:
            _safe_zip_members(batch)
            run_members = sorted(
                member for member in batch.namelist()
                if member.lower().endswith(".zip")
            )
        if not run_members:
            raise ValueError(f"No individual run ZIPs found in {source}.")
        batch_digest = sha256_file(source)
        for member in run_members:
            discovered.append({
                "batch_path": str(source),
                "batch_sha256": batch_digest,
                "archive_name": Path(member).name,
                "run_path": None,
                "batch_member": member,
            })
    return discovered


def _read_run_archive(run_archive):
    run_path = run_archive.get("run_path")
    if run_path:
        return Path(run_path).read_bytes()
    with zipfile.ZipFile(run_archive["batch_path"]) as batch:
        _safe_zip_members(batch)
        return batch.read(run_archive["batch_member"])


def _analysis_close(left, right, tolerance=1e-6):
    if left is None or right is None:
        return left is right
    return bool(np.isclose(float(left), float(right), rtol=tolerance, atol=tolerance))


def load_validation_evidence(run_archive, *, expected_validation_count=1712):
    """Load and fail-closed validate one immutable validation run archive."""
    archive_bytes = _read_run_archive(run_archive)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        _safe_zip_members(archive)
        config = _analysis_json_from_zip(archive, "config.json")
        metadata = _analysis_json_from_zip(archive, "run_metadata.json")
        metrics = _analysis_json_from_zip(archive, "metrics.json")
        summary = _analysis_json_from_zip(archive, "summary.json")
        manifest = _analysis_json_from_zip(archive, "validation_outputs_manifest.json")
        source_archive = _analysis_json_from_zip(
            archive, "source_archive_manifest.json", required=False
        )
        arrays = _analysis_npz_from_zip(archive)

    required_arrays = {
        "sample_positions", "labels", "predictions", "probabilities",
        "canonical_class_names", "display_class_names",
    }
    if set(arrays) != required_arrays:
        raise ValueError(
            f"Validation array set differs for {run_archive['archive_name']}: "
            f"{sorted(arrays)}"
        )
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported validation-output schema version.")
    if manifest.get("ordering") != "official validation loader order with shuffle=False":
        raise ValueError("Validation outputs are not in deterministic official order.")
    manifest_arrays = manifest.get("arrays")
    if not isinstance(manifest_arrays, dict) or set(manifest_arrays) != required_arrays:
        raise ValueError("Validation-output manifest array set differs from the schema.")
    for name, values in arrays.items():
        declared = manifest_arrays[name]
        if declared.get("dtype") != str(values.dtype) or declared.get("shape") != list(values.shape):
            raise ValueError(f"Manifest dtype/shape mismatch for {name}.")

    labels = np.asarray(arrays["labels"], dtype=np.int64)
    predictions = np.asarray(arrays["predictions"], dtype=np.int64)
    sample_positions = np.asarray(arrays["sample_positions"], dtype=np.int64)
    probabilities = np.asarray(arrays["probabilities"], dtype=np.float64)
    canonical_names = [str(value) for value in arrays["canonical_class_names"].tolist()]
    display_names = [str(value) for value in arrays["display_class_names"].tolist()]
    class_count = len(canonical_names)
    if labels.shape != (expected_validation_count,) or predictions.shape != labels.shape:
        raise ValueError("Validation labels/predictions do not contain all official examples.")
    if not np.array_equal(sample_positions, np.arange(expected_validation_count)):
        raise ValueError("Validation sample positions do not match deterministic official order.")
    if class_count != CONFIG["num_classes"] or len(display_names) != class_count:
        raise ValueError("Validation evidence has an unexpected class-name count.")
    if display_names != display_class_names(canonical_names):
        raise ValueError("Display class aliases differ from the repository policy.")
    if np.any(labels < 0) or np.any(labels >= class_count):
        raise ValueError("Validation labels contain an invalid class ID.")
    if np.any(predictions < 0) or np.any(predictions >= class_count):
        raise ValueError("Validation predictions contain an invalid class ID.")
    if probabilities.shape not in {(expected_validation_count, class_count), (expected_validation_count, 0)}:
        raise ValueError("Validation probabilities have an unexpected shape.")
    if probabilities.shape[1]:
        if not np.isfinite(probabilities).all():
            raise ValueError("Validation probabilities contain non-finite values.")
        if np.any(probabilities < -1e-6) or np.any(probabilities > 1 + 1e-6):
            raise ValueError("Validation probabilities fall outside [0, 1].")
        if not np.allclose(probabilities.sum(axis=1), 1, rtol=1e-5, atol=1e-5):
            raise ValueError("Validation probability rows do not sum to one.")
        if not np.array_equal(probabilities.argmax(axis=1), predictions):
            raise ValueError("Saved predictions differ from probability argmax.")

    if metadata.get("test_evaluated") is not False:
        raise ValueError("Run metadata does not retain test_evaluated=false.")
    if metadata.get("test_policy") != "locked_not_loaded":
        raise ValueError("Run metadata does not retain the locked test policy.")
    provider = metadata.get("provider", {})
    if provider.get("test_policy") != "locked_not_loaded":
        raise ValueError("Provider metadata does not retain the locked test policy.")
    if provider.get("validation_examples") != expected_validation_count:
        raise ValueError("Provider validation count differs from the official split.")
    if summary.get("test_evaluated") is not False:
        raise ValueError("Run summary does not retain test_evaluated=false.")

    metadata_config = metadata.get("config")
    if metadata_config != config:
        raise ValueError("Run metadata configuration differs from config.json.")
    context = experiment_context(config)
    for field in [
        "condition_id", "experiment_stage", "seed_role", "augmentation_policy",
        "model_initialization",
    ]:
        if metadata.get(field) != context[field] or summary.get(field) != context[field]:
            raise ValueError(f"Evidence metadata disagrees for {field}.")
    if summary.get("training_fraction") != context["training_fraction"]:
        raise ValueError("Summary training fraction differs from configuration.")
    if summary.get("mode") != config.get("mode"):
        raise ValueError("Summary mode differs from configuration.")

    recomputed = validation_metrics(
        labels,
        predictions,
        probabilities if probabilities.shape[1] else None,
    )
    for field in ["accuracy", "macro_f1", "macro_ovr_roc_auc"]:
        if field in metrics or field in recomputed:
            if not _analysis_close(metrics.get(field), recomputed.get(field)):
                raise ValueError(f"Saved and recomputed {field} differ.")
    if not _analysis_close(summary.get("best_validation_macro_f1"), recomputed["macro_f1"]):
        raise ValueError("Summary macro-F1 differs from validation outputs.")

    compact_digest = hashlib.sha256(archive_bytes).hexdigest()
    archive_name = run_archive["archive_name"]
    archive_digest = compact_digest
    if source_archive is not None:
        archive_name = source_archive.get("original_archive_name", archive_name)
        archive_digest = source_archive.get("original_archive_sha256")
        if not isinstance(archive_digest, str) or len(archive_digest) != 64:
            raise ValueError("Compact evidence lacks a valid original archive SHA-256.")
    return {
        "archive_name": archive_name,
        "archive_sha256": archive_digest,
        "compact_archive_name": run_archive["archive_name"],
        "compact_archive_sha256": compact_digest,
        "batch_path": run_archive["batch_path"],
        "batch_sha256": run_archive["batch_sha256"],
        "config": config,
        "metadata": metadata,
        "summary": summary,
        "metrics": recomputed,
        "sample_positions": sample_positions,
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
        "canonical_class_names": canonical_names,
        "display_class_names": display_names,
    }


def condition_key(evidence):
    """Return exact reportable settings, excluding seed and stage labels."""
    config = evidence["config"]
    return (
        config["mode"],
        "1pct" if config["use_fixed_1pct_subset"] else "100pct",
        config["augmentation_policy"],
        float(config["learning_rate"]),
        int(config["epochs"]),
        int(config["batch_size"]),
        float(config["weight_decay"]),
        int(config["image_size"]),
        evidence["metadata"]["model_initialization"],
    )


def aggregate_validation_conditions(evidence_runs, *, expected_seeds=(42, 123, 2026)):
    """Aggregate exact selected conditions using mean and sample standard deviation."""
    grouped = {}
    for evidence in evidence_runs:
        grouped.setdefault(condition_key(evidence), []).append(evidence)
    summaries = []
    for key, runs in sorted(grouped.items()):
        seeds = [int(run["config"]["seed"]) for run in runs]
        if sorted(seeds) != sorted(expected_seeds) or len(set(seeds)) != len(seeds):
            raise ValueError(f"Condition {key} has incomplete or duplicate seeds: {seeds}")
        mode, scale, augmentation, learning_rate, epochs, batch_size, weight_decay, image_size, initialization = key
        row = {
            "mode": mode,
            "training_fraction": scale,
            "augmentation_policy": augmentation,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "image_size": image_size,
            "model_initialization": initialization,
            "seeds": sorted(seeds),
            "run_count": len(runs),
        }
        for metric in ["accuracy", "macro_f1", "macro_ovr_roc_auc"]:
            metric_values = [run["metrics"].get(metric) for run in runs]
            if any(value is None for value in metric_values):
                row[f"{metric}_mean"] = None
                row[f"{metric}_sample_sd"] = None
                continue
            values = np.asarray(metric_values, dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sample_sd"] = float(values.std(ddof=1))
        summaries.append(row)
    return summaries


def per_class_validation_summary(evidence_runs, *, expected_seeds=(42, 123, 2026)):
    """Preserve per-seed class metrics and aggregate each class with sample SD."""
    groups = {}
    seed_rows = []
    for evidence in evidence_runs:
        key = condition_key(evidence)
        groups.setdefault(key, []).append(evidence)
        total = len(evidence["labels"])
        for class_metrics in evidence["metrics"]["per_class"]:
            class_index = class_metrics["class_index"]
            seed_rows.append({
                "condition_key": key,
                "seed": int(evidence["config"]["seed"]),
                "class_index": class_index,
                "canonical_class_name": evidence["canonical_class_names"][class_index],
                "support": class_metrics["support"],
                "prevalence": class_metrics["support"] / total,
                "precision": class_metrics["precision"],
                "recall": class_metrics["recall"],
                "f1": class_metrics["f1"],
            })
    summaries = []
    for key, runs in sorted(groups.items()):
        seeds = sorted(int(run["config"]["seed"]) for run in runs)
        if seeds != sorted(expected_seeds):
            raise ValueError(f"Condition {key} has incomplete per-class seeds: {seeds}")
        relevant = [row for row in seed_rows if row["condition_key"] == key]
        for class_index in range(len(runs[0]["canonical_class_names"])):
            rows = [row for row in relevant if row["class_index"] == class_index]
            supports = {row["support"] for row in rows}
            prevalences = {row["prevalence"] for row in rows}
            if len(supports) != 1 or len(prevalences) != 1:
                raise ValueError("Validation support/prevalence changed across seeds.")
            summary = {
                "condition_key": key,
                "class_index": class_index,
                "canonical_class_name": rows[0]["canonical_class_name"],
                "support": rows[0]["support"],
                "prevalence": rows[0]["prevalence"],
            }
            for metric in ["precision", "recall", "f1"]:
                values = np.asarray([row[metric] for row in rows], dtype=float)
                summary[f"{metric}_mean"] = float(values.mean())
                summary[f"{metric}_sample_sd"] = float(values.std(ddof=1))
            summaries.append(summary)
    return seed_rows, summaries


def derive_validation_analysis(evidence):
    """Derive in-memory diagnostics from immutable validation source arrays."""
    labels = evidence["labels"]
    predictions = evidence["predictions"]
    probabilities = evidence["probabilities"]
    class_count = len(evidence["canonical_class_names"])
    counts = confusion_matrix(labels, predictions, labels=list(range(class_count)))
    result = {
        "correct_mask": labels == predictions,
        "mistake_positions": evidence["sample_positions"][labels != predictions],
        "confusion_counts": counts,
        "class_support": np.bincount(labels, minlength=class_count),
    }
    result["class_prevalence"] = result["class_support"] / len(labels)
    if probabilities.shape[1]:
        sorted_probabilities = np.sort(probabilities, axis=1)
        confidence = probabilities.max(axis=1)
        result.update({
            "confidence": confidence,
            "true_class_probability": probabilities[np.arange(len(labels)), labels],
            "prediction_margin": sorted_probabilities[:, -1] - sorted_probabilities[:, -2],
            "predictive_entropy": -(probabilities * np.log(np.clip(probabilities, 1e-12, 1))).sum(axis=1),
        })
    return result


def _write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Cannot write empty analysis table: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_validation_analysis_package(
    evidence_runs,
    selected_condition_keys,
    headline_key,
    output_folder,
):
    """Write separate validation-only report tables and figures from source evidence."""
    import matplotlib.pyplot as plt

    output_folder = Path(output_folder)
    figures = output_folder / "figures"
    figures.mkdir(parents=True, exist_ok=False)
    selected_runs = [run for run in evidence_runs if condition_key(run) in selected_condition_keys]
    condition_rows = aggregate_validation_conditions(selected_runs)
    per_class_seed_rows, per_class_rows = per_class_validation_summary(selected_runs)
    headline_runs = [run for run in selected_runs if condition_key(run) == headline_key]
    if len(headline_runs) != 3:
        raise ValueError("Headline condition must contain exactly three seeds.")
    class_names = headline_runs[0]["canonical_class_names"]
    if any(run["canonical_class_names"] != class_names for run in evidence_runs):
        raise ValueError("Canonical class names differ across evidence runs.")

    run_rows = []
    for run in sorted(selected_runs, key=lambda item: (condition_key(item), item["config"]["seed"])):
        config = run["config"]
        run_rows.append({
            "archive_name": run["archive_name"],
            "archive_sha256": run["archive_sha256"],
            "condition_id": config["condition_id"],
            "mode": config["mode"],
            "training_fraction": "1pct" if config["use_fixed_1pct_subset"] else "100pct",
            "augmentation_policy": config["augmentation_policy"],
            "learning_rate": config["learning_rate"],
            "seed": config["seed"],
            "accuracy": run["metrics"]["accuracy"],
            "macro_f1": run["metrics"]["macro_f1"],
            "macro_ovr_roc_auc": run["metrics"]["macro_ovr_roc_auc"],
            "best_epoch": run["summary"]["best_epoch"],
            "git_commit": run["metadata"]["git_commit"],
            "test_evaluated": False,
            "test_policy": "locked_not_loaded",
        })
    condition_export = []
    for row in condition_rows:
        condition_export.append({
            **{key: value for key, value in row.items() if key != "seeds"},
            "seeds": ",".join(map(str, row["seeds"])),
        })
    per_class_seed_export = [
        {**row, "condition_key": repr(row["condition_key"])}
        for row in per_class_seed_rows
    ]
    per_class_export = [
        {**row, "condition_key": repr(row["condition_key"])}
        for row in per_class_rows
    ]
    _write_csv(output_folder / "included_runs.csv", run_rows)
    _write_csv(output_folder / "condition_summary.csv", condition_export)
    _write_csv(output_folder / "per_class_seed_metrics.csv", per_class_seed_export)
    _write_csv(output_folder / "per_class_summary.csv", per_class_export)

    comparison_rows = sorted(
        condition_rows,
        key=lambda row: (
            row["training_fraction"], row["mode"], row["augmentation_policy"]
        ),
    )
    comparison_labels = [
        f"{row['mode'].replace('_', ' ')}\n{row['training_fraction']} / {row['augmentation_policy']}"
        for row in comparison_rows
    ]
    positions = np.arange(len(comparison_rows))
    figure, axis = plt.subplots(figsize=(13, 6))
    axis.bar(
        positions,
        [row["macro_f1_mean"] for row in comparison_rows],
        yerr=[row["macro_f1_sample_sd"] for row in comparison_rows],
        capsize=4,
        color=["#2f6f9f" if row["augmentation_policy"] == "none" else "#d97706" for row in comparison_rows],
    )
    axis.set(
        ylim=(0, 1.02),
        ylabel="Validation macro-F1 (mean ± sample SD)",
        title="Selected validation conditions across seeds 42, 123, and 2026",
    )
    axis.set_xticks(positions, comparison_labels, rotation=35, ha="right")
    figure.tight_layout()
    figure.savefig(figures / "selected_conditions_macro_f1.png", dpi=150)
    plt.close(figure)

    plot_names = display_class_names(class_names)
    pooled_counts = sum(
        derive_validation_analysis(run)["confusion_counts"] for run in headline_runs
    )
    row_totals = pooled_counts.sum(axis=1, keepdims=True)
    pooled_normalized = np.divide(
        pooled_counts,
        row_totals,
        out=np.zeros_like(pooled_counts, dtype=float),
        where=row_totals != 0,
    )
    for matrix, title, filename, fmt in [
        (pooled_counts, "Headline validation confusion matrix (3-seed pooled counts)", "headline_confusion_counts.png", "d"),
        (pooled_normalized, "Headline validation confusion matrix (3-seed row-normalized)", "headline_confusion_normalized.png", ".2f"),
    ]:
        figure, axis = plt.subplots(figsize=(10, 8))
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=None if fmt == "d" else 1)
        axis.set(
            xticks=range(len(class_names)), yticks=range(len(class_names)),
            xticklabels=plot_names, yticklabels=plot_names,
            xlabel="Predicted class", ylabel="True class", title=title,
        )
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
        threshold = float(matrix.max()) / 2 if matrix.size else 0
        for row_index in range(len(class_names)):
            for column_index in range(len(class_names)):
                axis.text(
                    column_index, row_index, format(matrix[row_index, column_index], fmt),
                    ha="center", va="center",
                    color="white" if matrix[row_index, column_index] > threshold else "black",
                    fontsize=8,
                )
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(figures / filename, dpi=150)
        plt.close(figure)

    headline_class_rows = [row for row in per_class_rows if row["condition_key"] == headline_key]
    positions = np.arange(len(class_names))
    width = 0.25
    figure, axis = plt.subplots(figsize=(13, 6))
    for offset, metric, label in [(-width, "precision", "Precision"), (0, "recall", "Recall"), (width, "f1", "F1")]:
        axis.bar(
            positions + offset,
            [row[f"{metric}_mean"] for row in headline_class_rows],
            width,
            yerr=[row[f"{metric}_sample_sd"] for row in headline_class_rows],
            capsize=3,
            label=label,
        )
    axis.set(ylim=(0, 1.02), ylabel="Validation score (mean ± sample SD)", title="Headline per-class validation metrics across three seeds")
    axis.set_xticks(positions, plot_names, rotation=45, ha="right")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures / "headline_per_class_metrics.png", dpi=150)
    plt.close(figure)

    confidence_correct = []
    confidence_errors = []
    error_rows = []
    for run in headline_runs:
        derived = derive_validation_analysis(run)
        confidence = derived.get("confidence")
        if confidence is not None:
            confidence_correct.extend(confidence[derived["correct_mask"]].tolist())
            confidence_errors.extend(confidence[~derived["correct_mask"]].tolist())
            mistake_indexes = np.flatnonzero(~derived["correct_mask"])
            for index in mistake_indexes:
                error_rows.append({
                    "seed": run["config"]["seed"],
                    "sample_position": int(run["sample_positions"][index]),
                    "true_class_index": int(run["labels"][index]),
                    "true_class_name": class_names[int(run["labels"][index])],
                    "predicted_class_index": int(run["predictions"][index]),
                    "predicted_class_name": class_names[int(run["predictions"][index])],
                    "predicted_confidence": float(derived["confidence"][index]),
                    "true_class_probability": float(derived["true_class_probability"][index]),
                    "prediction_margin": float(derived["prediction_margin"][index]),
                    "predictive_entropy": float(derived["predictive_entropy"][index]),
                })
    if error_rows:
        error_rows.sort(key=lambda row: (-row["predicted_confidence"], row["seed"], row["sample_position"]))
        _write_csv(output_folder / "headline_validation_errors.csv", error_rows)
    if confidence_correct and confidence_errors:
        figure, axis = plt.subplots(figsize=(8, 5))
        bins = np.linspace(0, 1, 21)
        axis.hist(confidence_correct, bins=bins, alpha=0.65, label="Correct", density=True)
        axis.hist(confidence_errors, bins=bins, alpha=0.65, label="Incorrect", density=True)
        axis.set(xlabel="Predicted-class probability", ylabel="Density", title="Headline validation confidence across three seeds")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figures / "headline_confidence_correct_vs_error.png", dpi=150)
        plt.close(figure)

    analysis_manifest = {
        "schema_version": 1,
        "scope": "validation_only",
        "test_evaluated": False,
        "test_policy": "locked_not_loaded",
        "checkpoint_rule": "neural outputs originate from reloaded best_model.pt selected solely by validation macro-F1",
        "aggregation": "arithmetic mean and sample standard deviation across seeds 42, 123, and 2026",
        "confusion_matrix_note": "pooled counts describe three evaluations of the same 1712 validation examples",
        "source_runs": [
            {
                "archive_name": run["archive_name"],
                "archive_sha256": run["archive_sha256"],
                "batch_path": run["batch_path"],
                "batch_sha256": run["batch_sha256"],
                "condition_id": run["config"]["condition_id"],
                "git_commit": run["metadata"]["git_commit"],
            }
            for run in selected_runs
        ],
        "headline_condition_key": repr(headline_key),
        "canonical_class_names": class_names,
    }
    save_json(output_folder / "analysis_manifest.json", analysis_manifest)
    return create_artifact_zip(output_folder), condition_rows, per_class_rows


def create_artifact_zip(output_folder):
    """Create a ZIP next to a completed evidence directory and return its path."""
    folder = Path(output_folder)
    archive = shutil.make_archive(str(folder), "zip", root_dir=folder.parent, base_dir=folder.name)
    return Path(archive)
