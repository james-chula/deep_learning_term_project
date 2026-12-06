"""Create the pretrained or randomly initialized eight-class ResNet-18."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def create_checkpoint_model(num_classes=8):
    """Build ResNet-18 for strict loading of a complete trained checkpoint."""
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def create_model(num_classes=8, mode="finetune"):
    """Return the configured ResNet-18 with an eight-class output layer.

    ``linear_probe`` freezes an ImageNet-pretrained backbone; ``finetune``
    updates that pretrained backbone; ``scratch`` initializes all weights
    randomly and leaves them trainable. The majority baseline has no model.
    """
    if mode not in {"linear_probe", "finetune", "scratch"}:
        raise ValueError("Model creation is valid only for linear_probe, finetune, or scratch.")
    weights = None if mode == "scratch" else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if mode == "linear_probe":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.fc.parameters():
            parameter.requires_grad_(True)
    return model


def majority_probabilities(train_labels, validation_count, num_classes=8):
    """Predict the majority training class for every validation example."""
    labels = torch.as_tensor(train_labels).view(-1).long()
    majority = int(torch.bincount(labels, minlength=num_classes).argmax().item())
    probabilities = torch.zeros((validation_count, num_classes), dtype=torch.float32)
    probabilities[:, majority] = 1.0
    return probabilities, majority
