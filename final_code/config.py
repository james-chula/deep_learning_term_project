"""Edit this one dictionary to select a validation-only BloodMNIST run.

Allowed modes: majority, linear_probe, finetune, scratch. Test data are
intentionally absent from the active tuning and confirmation workflow.
"""

CONFIG = {
    "mode": "finetune",  # majority | linear_probe | finetune | scratch

    # These names make each saved run easy to identify and compare later.
    "run_name": "bloodmnist_finetune_1pct",
    "condition_id": "finetune-1pct-none-lr0.001-seed2026",
    "experiment_stage": "lr_selection",  # why this run is being performed
    "seed_role": "selection",  # selection chooses settings; confirmation reports spread
    "seed": 2026,
    "epochs": 20,  # used by neural modes; ignored by majority
    "batch_size": 64,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "num_workers": 2,
    "image_size": 224,
    "num_classes": 8,
    "use_fixed_1pct_subset": True,
    "augmentation_policy": "none",  # none | proposal
    "audit_manifest_path": "artifacts/data_audit/audit_manifest.json",
    "output_root": "outputs",
}
