"""Shared APIs for the Colab BloodMNIST validation-only workflow.

The Colab notebook composes these APIs stage by stage for identified batches,
previews, diagnostics, and evidence downloads. No test split is loaded,
requested, or evaluated.
"""
import csv
import json
import random
import subprocess
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score

from config import CONFIG
from model import create_model
from train import train_one_epoch, validate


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


def create_artifact_zip(output_folder):
    """Create a ZIP next to a completed evidence directory and return its path."""
    folder = Path(output_folder)
    archive = shutil.make_archive(str(folder), "zip", root_dir=folder.parent, base_dir=folder.name)
    return Path(archive)
