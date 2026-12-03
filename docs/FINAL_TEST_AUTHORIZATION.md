# Final test authorization

**Recorded:** 3 December 2026  
**Authorization status:** `not_authorized`  
**Test policy:** `locked_not_loaded`

## Validation freeze record

The controlled validation study is complete. The validation-selected headline condition is frozen as follows:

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
| Confirmation source commit | `dac54ae20fd82181caf1407d67881cacec959632` |

The Stage C selection seed-2026 run was produced at commit `84f33202d63e480c4782d463c0d8c5ba58d013de`. The seed-42 and seed-123 confirmation runs were produced at commit `dac54ae20fd82181caf1407d67881cacec959632`. Comparison found no changes to `config.py`, `data.py`, `model.py`, `train.py`, or `run_experiment.py` between those commits.

## Authorization gate

No final test evaluation is authorized by this record. The current provider and workflow must continue to expose only the official `train` and `val` splits. Do not add or use a test-loading path while the status above is `not_authorized`.

Before Stage D can begin, the Project Lead must explicitly authorize the final test stage and that authorization must be recorded here. Once authorized, Stage D may evaluate only the frozen condition above for seeds 42, 123, and 2026, using each seed's validation-selected checkpoint. It must report mean and sample standard deviation and must not change settings or rerun the test stage after observing results.
