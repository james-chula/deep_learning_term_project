# Final test plan

**Recorded:** 3 December 2026

**Status:** `ready_for_final_test`

## Frozen condition

| Setting | Frozen value |
|---|---|
| Dataset | Official 28px BloodMNIST archive |
| Training data | 100% of the official training split |
| Validation data | All 1,712 official validation examples |
| Strategy | Full fine-tuning |
| Architecture | ResNet-18 |
| Initialization | ImageNet `IMAGENET1K_V1` |
| Augmentation | Training-only random horizontal flip, random vertical flip, and rotation up to ±15° |
| Resize and normalization | One resize to 224px; ImageNet normalization |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Epochs | 20 |
| Batch size | 64 |
| Seeds | 42, 123, and 2026 |
| Checkpoint rule | Highest validation macro-F1 independently for each seed; final metrics come from reloading `best_model.pt` |
| Validation result | Macro-F1 0.980110 ± 0.000557 (sample SD) |

The final test stage uses the existing validation-selected checkpoints for seeds 42, 123, and 2026. It performs no training, retuning, or checkpoint selection. The ordinary training workflow remains validation-only, while the final notebook section constructs the deterministic official test loader and saves test results as separate evidence.

The machine-readable frozen configuration and checkpoint list are in `docs/final_test_config.json`.
