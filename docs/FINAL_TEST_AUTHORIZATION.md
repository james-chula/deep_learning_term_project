# Final test authorization

**Recorded:** 3 December 2026  
**Authorization status:** `authorized`

**Authorization ID:** `stage-d-2026-12-03-001`

**Implementation status:** `authorized_stage_d_available_in_notebook`

**Validation evidence policy:** `locked_not_loaded`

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

The Project Lead explicitly authorized the one-time Stage D evaluation under authorization ID `stage-d-2026-12-03-001`. The machine-readable allowlist is `docs/final_test_authorization.json`. It pins the frozen condition, official dataset identity, three original Stage C archive SHA-256 digests, three `best_model.pt` SHA-256 digests, selected epochs, validation macro-F1 values, and source commits.

Authorization does not alter or invalidate any completed validation evidence. Existing validation artifacts must continue to record `test_evaluated: false` and `test_policy: locked_not_loaded`. Stage D evidence must be separate and must trace each original archive and checkpoint.

The repository policy now permits one isolated Stage D loader under this authorization ID. The ordinary provider remains train/validation-only; the Stage D path is available only in `notebooks/colab_run.ipynb`, requires the exact three authorized source archives, and produces separate test evidence.

Once the narrow provider exception is approved and implemented, Stage D may evaluate only the frozen condition above for seeds 42, 123, and 2026, using each seed's existing validation-selected `best_model.pt`. All three checkpoints should be validated before test construction and evaluated in one deterministic test-loader traversal where feasible. Report per-seed metrics plus mean and sample standard deviation. Do not retrain, retune, replace checkpoints, change settings, or rerun after observing results.
