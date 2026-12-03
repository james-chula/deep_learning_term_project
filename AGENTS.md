# Repository instructions

## Workflow boundaries

- The active implementation is the five root modules `config.py`, `data.py`, `model.py`, `train.py`, and `run_experiment.py`; `src/bloodmnist_baselines/data.py` is the sole dataset provider. Do not revive removed framework-style runners.
- Keep ordinary training and model-selection workflows validation-only. `build_provider_datasets` must continue to expose only official `train` and `val`, and all existing validation evidence must retain `test_evaluated: false` and `test_policy: locked_not_loaded`. The sole exception is the explicitly authorized Stage D path identified by `stage-d-2026-12-03-001`: an isolated provider API may construct the official test split only to evaluate the frozen seed-42/123/2026 validation-selected `best_model.pt` checkpoints. Stage D must not train, retune, replace checkpoints, alter validation artifacts, or provide a general test option; its evidence must be separate.
- `CONFIG` in `config.py` supplies defaults for the notebook composer. Its modes are exactly `majority`, `linear_probe`, `finetune`, and `scratch`. The notebook is the sole execution interface; `run_experiment.py` exports shared workflow APIs and must not gain a CLI entry point. Preserve the frozen LR/seed/augmentation plan in `docs/FINAL_EXPERIMENT_PROTOCOL.md`; do not alter controlled-run settings after observing results.
- The fixed 1% condition is the committed 120-item training membership in `splits/bloodmnist_train_1pct_seed2026.npz`. Its path comes from `artifacts/data_audit/audit_manifest.json`, not `config.py`; missing or mismatched subset data must fail closed. Validation always uses all 1,712 official validation examples.
- Preserve the data contract: official 28px BloodMNIST archive, one resize to 224px in transforms, ImageNet normalization, and neural checkpoint selection solely by validation macro-F1. Main strategy runs use `augmentation_policy=none`; the later proposal-policy ablation adds training-only horizontal/vertical flips and ±15° rotation. Validation is never randomly augmented.
- The provider returns `ProviderDatasets`; callers use `.train`, `.val`, and `.metadata`, not dictionary access.

## Execution and verification

- Focused static suite: `PYTHONPATH=src python3 -m unittest tests/test_simple_workflow.py`. Run a single test with, for example, `PYTHONPATH=src python3 -m unittest tests.test_simple_workflow.SimpleWorkflowStaticTests.test_fixed_subset_cannot_fallback`.
- The suite imports the provider and therefore needs NumPy even though most checks are static. The ignored local `.venv` may be unusable outside its original Nix environment; do not treat it as reproducible setup.
- Colab supplies CUDA-compatible Torch/TorchVision; `requirements-colab.txt` intentionally pins only the other runtime packages. Do not assume installing that file creates a complete local environment.
- `notebooks/colab_run.ipynb` is the sole execution interface. Dataset storage defaults to `.data/medmnist`; set `MEDMNIST_DATA_ROOT` to place it elsewhere (the notebook uses `/content/medmnist`).
- The notebook is intentionally an interactive experiment composer, not a minimal launcher. It owns validated batch overrides, sequencing, previews, status/failure handling, device checks, and downloads while calling shared Python APIs. Keep safety-critical dataset construction, model/training behavior, metrics, checkpoint reload, diagnostics, and evidence rules in the modules. Its `USE_GPU=False` path is for CPU pilot/debug runs; reviewed GPU evidence still requires and records a T4.

## Change constraints

- The notebook clones and uses the latest repository default-branch version; do not add a fixed commit pin or commit-equality execution gate. Continue recording the resolved source commit in run evidence for traceability.
- Only the Project Lead performs Git commit/push/pull operations. Leave working-tree changes for review unless the user explicitly changes this policy.
- Preserve evidence semantics: neural final metrics/diagnostics and `validation_outputs.npz` come from reloading `best_model.pt`; `last_model.pt` is only the final epoch. Keep validation loader order deterministic because saved outputs and misclassification plots use validation sample positions. Canonical audit class names stay in evidence; concise aliases are display-only.
- Do not report implementation, static checks, CPU pilots, or unreviewed artifacts as final experiment results. Consult `PROJECT_STATE.md` for the latest approved evidence/status and `DECISION_LOG.md` for protocol decisions; older prose may describe superseded status.
