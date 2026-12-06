"""Verified single-image inference helpers for the Colab demonstration.

This module loads one frozen validation-selected checkpoint and predicts user-
supplied images. It does not construct a dataset, train, select checkpoints, or
write experiment evidence.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path, PurePosixPath

import torch
from torchvision import transforms

from bloodmnist_baselines import build_demo_validation_dataset  # pyright: ignore[reportMissingImports]
from model import create_checkpoint_model

DEMO_ARCHIVE_NAME = (
    "20261203T043525Z_bloodmnist_finetune_100pct_proposal_"
    "lr0.001_seed123_finetune.zip"
)
DEMO_ARCHIVE_SHA256 = "bcd114c68eadd224a55deec29a8fcd22eee527bacddee3454557f6778e2b93c8"
DEMO_CHECKPOINT_SHA256 = "eaf202661dbf74252346cd8ed71635063ee7758f47c4f1b60a0ee362281cf571"
DEMO_SEED = 123
DEMO_BEST_EPOCH = 13
IMAGE_SIZE = 224
NUM_CLASSES = 8
GALLERY_PER_CLASS = 2
GALLERY_SEED = 20261206
DISPLAY_CLASS_NAMES = (
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocytes",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
)


def sha256_bytes(payload):
    """Return the hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(payload).hexdigest()


def _validate_zip_members(names):
    """Reject absolute and parent-traversing ZIP member paths."""
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("The uploaded archive contains an unsafe member path.")


def load_verified_demo_model(archive_path, device):
    """Verify and strictly load the frozen seed-123 checkpoint from its run ZIP."""
    archive_path = Path(archive_path)
    if archive_path.name != DEMO_ARCHIVE_NAME:
        raise ValueError(f"Expected the frozen seed-123 archive named {DEMO_ARCHIVE_NAME}.")
    archive_bytes = archive_path.read_bytes()
    if sha256_bytes(archive_bytes) != DEMO_ARCHIVE_SHA256:
        raise ValueError("Uploaded model archive SHA-256 does not match the frozen artifact.")

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        _validate_zip_members(archive.namelist())
        checkpoint_members = [
            name for name in archive.namelist()
            if not name.endswith("/") and PurePosixPath(name).name == "best_model.pt"
        ]
        if len(checkpoint_members) != 1:
            raise ValueError("Expected exactly one best_model.pt in the uploaded archive.")
        checkpoint_bytes = archive.read(checkpoint_members[0])

    if sha256_bytes(checkpoint_bytes) != DEMO_CHECKPOINT_SHA256:
        raise ValueError("best_model.pt SHA-256 does not match the frozen seed-123 checkpoint.")
    # The exact checkpoint bytes are SHA-256 verified above before restricted loading.
    checkpoint = torch.load(  # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
        io.BytesIO(checkpoint_bytes), map_location=device, weights_only=True
    )
    if not isinstance(checkpoint, dict) or checkpoint.get("epoch") != DEMO_BEST_EPOCH:
        raise ValueError(f"Expected the validation-selected checkpoint from epoch {DEMO_BEST_EPOCH}.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_state_dict.")

    model = create_checkpoint_model(NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def load_class_names(audit_manifest_path):
    """Load canonical class names in strict integer-ID order from the audit manifest."""
    try:
        manifest = json.loads(Path(audit_manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Could not read a valid audit manifest.") from error
    mapping = manifest.get("class_mapping")
    if not isinstance(mapping, dict) or sorted(mapping) != [str(i) for i in range(NUM_CLASSES)]:
        raise ValueError("Audit manifest class mapping does not contain IDs 0 through 7.")
    names = tuple(mapping[str(i)] for i in range(NUM_CLASSES))
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("Audit manifest contains an invalid class name.")
    return names


def build_validation_gallery(audit_manifest_path, per_class=GALLERY_PER_CLASS, seed=GALLERY_SEED):
    """Return a deterministic class-balanced validation gallery with hidden labels."""
    if per_class < 1:
        raise ValueError("Gallery must include at least one image per class.")
    provided = build_demo_validation_dataset(audit_manifest_path=audit_manifest_path)
    if provided.metadata.get("test_policy") != "locked_not_loaded":
        raise ValueError("Demo gallery provider must leave test data locked and unloaded.")

    grouped = {class_id: [] for class_id in range(NUM_CLASSES)}
    validation_count = int(provided.metadata["validation_examples"])
    for position in range(validation_count):
        image, label = provided.val[position]
        class_id = int(torch.as_tensor(label).reshape(-1)[0].item())
        if class_id not in grouped:
            raise ValueError("Validation gallery encountered an unexpected class ID.")
        grouped[class_id].append((position, image.convert("RGB").copy()))
    if any(len(items) < per_class for items in grouped.values()):
        raise ValueError("Validation split cannot supply the requested balanced gallery.")

    generator = torch.Generator().manual_seed(seed)
    chosen = []
    for class_id in range(NUM_CLASSES):
        order = torch.randperm(len(grouped[class_id]), generator=generator)[:per_class]
        for offset in order.tolist():
            position, image = grouped[class_id][offset]
            chosen.append({
                "validation_position": position,
                "true_class_id": class_id,
                "image": image,
            })
    display_order = torch.randperm(len(chosen), generator=generator).tolist()
    gallery = []
    for choice_number, offset in enumerate(display_order, start=1):
        item = dict(chosen[offset])
        item["choice_number"] = choice_number
        gallery.append(item)
    return gallery, provided.metadata


def inference_transform():
    """Return the deterministic preprocessing used for validation and final inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


def predict_image(model, image, device, canonical_class_names):
    """Return all class probabilities and ranked metadata for one RGB image."""
    if len(canonical_class_names) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} canonical class names.")
    inputs = inference_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(inputs), dim=1)[0].detach().cpu()
    if probabilities.shape != (NUM_CLASSES,) or not torch.isfinite(probabilities).all():
        raise ValueError("Model produced invalid class probabilities.")
    values = probabilities.tolist()
    order = sorted(range(NUM_CLASSES), key=values.__getitem__, reverse=True)
    ranked = [
        {
            "class_id": class_id,
            "class_name": canonical_class_names[class_id],
            "display_name": DISPLAY_CLASS_NAMES[class_id],
            "probability": values[class_id],
        }
        for class_id in order
    ]
    return {
        "predicted_class_id": order[0],
        "predicted_class_name": canonical_class_names[order[0]],
        "predicted_display_name": DISPLAY_CLASS_NAMES[order[0]],
        "confidence": values[order[0]],
        "probabilities": values,
        "ranked": ranked,
    }
