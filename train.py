"""Direct train and validation loops. Validation never updates model weights."""

import torch
from sklearn.metrics import f1_score, roc_auc_score


def train_one_epoch(model, loader, optimizer, loss_function, device, freeze_backbone=False):
    """Update training weights; keep a frozen probe backbone in evaluation mode."""
    if freeze_backbone:
        # The pretrained backbone stays unchanged, including its BatchNorm
        # running statistics. Only the new final classifier learns.
        model.eval()
        model.fc.train()
    else:
        model.train()
    total_loss = 0.0
    correct = 0
    examples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.view(-1).long().to(device, non_blocking=True)
        optimizer.zero_grad()
        scores = model(images)
        loss = loss_function(scores, labels)
        loss.backward()
        optimizer.step()
        examples += labels.size(0)
        total_loss += loss.item() * labels.size(0)
        correct += (scores.argmax(dim=1) == labels).sum().item()
    return {"loss": total_loss / examples, "accuracy": correct / examples}


@torch.no_grad()
def validate(model, loader, loss_function, device):
    """Measure validation metrics without gradients or optimizer updates."""
    model.eval()
    total_loss = 0.0
    correct = 0
    examples = 0
    true_labels, predicted_labels, probabilities = [], [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.view(-1).long().to(device, non_blocking=True)
        scores = model(images)
        loss = loss_function(scores, labels)
        predictions = scores.argmax(dim=1)
        examples += labels.size(0)
        total_loss += loss.item() * labels.size(0)
        correct += (predictions == labels).sum().item()
        true_labels.extend(labels.cpu().tolist())
        predicted_labels.extend(predictions.cpu().tolist())
        probabilities.extend(torch.softmax(scores, dim=1).cpu().tolist())
    return {
        "loss": total_loss / examples,
        "accuracy": correct / examples,
        "macro_f1": f1_score(true_labels, predicted_labels, average="macro", zero_division=0),
        "labels": true_labels,
        "predictions": predicted_labels,
        "probabilities": probabilities,
    }


@torch.no_grad()
def evaluate_models_once(models, loader, device, num_classes=8):
    """Evaluate frozen models together in one deterministic loader traversal."""
    if not models:
        raise ValueError("Stage D requires at least one frozen model.")
    for model in models.values():
        model.eval()
    labels = []
    predictions = {seed: [] for seed in models}
    probabilities = {seed: [] for seed in models}
    for images, batch_labels in loader:
        images = images.to(device, non_blocking=True)
        batch_labels = batch_labels.view(-1).long()
        labels.extend(batch_labels.tolist())
        for seed, model in models.items():
            scores = model(images)
            batch_probabilities = torch.softmax(scores, dim=1).cpu()
            probabilities[seed].extend(batch_probabilities.tolist())
            predictions[seed].extend(batch_probabilities.argmax(dim=1).tolist())
    results = {}
    one_hot = torch.nn.functional.one_hot(torch.tensor(labels), num_classes=num_classes).numpy()
    for seed in models:
        seed_probabilities = torch.tensor(probabilities[seed]).numpy()
        seed_predictions = predictions[seed]
        results[seed] = {
            "accuracy": float(sum(a == b for a, b in zip(labels, seed_predictions)) / len(labels)),
            "macro_f1": float(f1_score(labels, seed_predictions, average="macro", zero_division=0)),
            "macro_ovr_roc_auc": float(roc_auc_score(
                one_hot, seed_probabilities, average="macro", multi_class="ovr"
            )),
            "labels": labels,
            "predictions": seed_predictions,
            "probabilities": probabilities[seed],
        }
    return results


def validate_majority(probabilities, validation_loader):
    """Evaluate fixed majority predictions against validation labels only."""
    labels = []
    for _, batch_labels in validation_loader:
        labels.extend(batch_labels.view(-1).tolist())
    predictions = probabilities.argmax(dim=1).tolist()
    return {
        "accuracy": float(sum(a == b for a, b in zip(labels, predictions)) / len(labels)),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "labels": labels,
        "predictions": predictions,
    }
