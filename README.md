# BloodMNIST validation-only ResNet-18 project

## Current status

This repository contains one validation-only workflow for four conditions:

- `majority`: predicts the class most frequent in the selected official training data;
- `linear_probe`: ImageNet-pretrained ResNet-18 with only its final layer trainable;
- `finetune`: ImageNet-pretrained ResNet-18 with all parameters trainable;
- `scratch`: randomly initialized ResNet-18 with all parameters trainable.

The approved progress report is `reports/progress/PROGRESS_REPORT.pdf`; its maintained source is `reports/progress/PROGRESS_REPORT.tex`, but it is now a historical single-seed milestone. The controlled validation study is complete: `docs/EXPERIMENT_STAGE_HANDOFF.md` records the three-seed strategy and augmentation results, while `docs/FINAL_TEST_AUTHORIZATION.md` freezes the validation-selected headline condition.

The test split remains locked and not authorized. The active provider constructs only official `train` and `val` datasets; no execution interface, configuration, or mode can request test data. Do not present validation findings as final test performance.

## Layout and public interfaces

```text
config.py            one plain configuration dictionary and mode/data-fraction selection
data.py              train/validation transforms, loaders, and safety checks
model.py             majority procedure and pretrained ResNet-18 modes
train.py             direct train and validation loops
run_experiment.py    shared metrics, training orchestration, diagnostics, and evidence APIs
src/bloodmnist_baselines/data.py
                      audited official train/validation provider; no test API
notebooks/colab_run.ipynb
                      interactive Colab experiment composer and batch interface
artifacts/data_audit/audit_manifest.json
                      dataset/split/subset audit contract
splits/bloodmnist_train_1pct_seed2026.npz
                      fixed 1% training membership
```

`notebooks/colab_run.ipynb` is the sole execution interface. It validates identified per-run overrides, calls the shared data/model/training/evaluation APIs stage by stage, presents previews and diagnostics, continues after per-run failures, and packages batch evidence. `CONFIG` in `config.py` supplies its defaults, while `run_experiment.py` exports shared workflow APIs and is not directly executable. The notebook may own composition and presentation logic, but safety-critical data, model, training, metric, checkpoint, and diagnostic behavior stays in the Python modules.

For each notebook run, select one `mode`, give a unique run/condition identity and seed, and set `use_fixed_1pct_subset` to choose the fixed 1% training condition (`True`) or the full official-training condition (`False`). Set `augmentation_policy` to `none` for the main strategy comparison or `proposal` for training-only horizontal/vertical flips and ±15° rotation. The selected data fraction and augmentation change **training only**; validation always uses the complete official validation split with deterministic preprocessing. The frozen final-run plan and LR/seed matrix are in `docs/FINAL_EXPERIMENT_PROTOCOL.md`.

## Reproducible 1% versus 100% plan

The required comparison uses the same official validation split, metric, seed policy, preprocessing, and mode definition at two training fractions:

| Training condition | Configuration | Training membership | Validation / selection |
|---|---|---|---|
| 1% | `use_fixed_1pct_subset=True` | Versioned fixed manifest; 120 examples; seed 2026 | Full official validation set; macro-F1 for neural checkpoint selection |
| 100% | `use_fixed_1pct_subset=False` | All 11,959 official training examples | Same full official validation set; macro-F1 for neural checkpoint selection |

Do not replace the fixed 1% membership with a newly sampled subset. A planned condition is not complete until its Colab evidence is saved. Any later multi-seed aggregation or final test evaluation requires an explicitly approved protocol; final test evaluation is outside this workflow.

## Colab experiment-composer workflow

1. Ensure the latest intended project changes are available on the repository's default branch.
2. Open `notebooks/colab_run.ipynb` in Google Colab. Keep `USE_GPU=True` for reviewed T4 evidence; `False` is available for CPU pilot/debug runs and is recorded in provenance.
3. The setup stage removes any stale `/content/project` checkout, clones the latest default-branch version, records the resolved source commit, installs `requirements-colab.txt`, and sets `MEDMNIST_DATA_ROOT=/content/medmnist`. Dataset files therefore remain outside the checkout.
4. Maintain identified runs in stage-specific lists. The notebook preserves the completed Stage A, Stage B, Stage C selection, and Stage C confirmation matrices. Validation is complete, so `ACTIVE_RUN_CONFIGS` is intentionally empty. The final-test path remains absent and blocked by `docs/FINAL_TEST_AUTHORIZATION.md` until explicit Project Lead authorization.
5. For completed validation analysis, upload `validation-analysis-evidence.zip` in the notebook's validation-evidence section. This compact bundle contains the required JSON/NPZ evidence for all 37 runs and original-archive hashes, but omits checkpoints and already-derived run figures. The notebook reproduces the seven selected three-seed aggregates and exports a separate analysis ZIP with tables, figures, hashes, and a validation-only manifest.
6. Retain the original source evidence and the exported analysis ZIP. The analysis never modifies original run evidence, retrains a model, or loads the test split.

The notebook is intentionally a composer rather than a minimal launcher: it owns interactive sequencing, batch policy, evidence import, presentation, status reporting, and downloads while reusing repository modules for safety-critical computation. Reviewed GPU evidence requires and records an NVIDIA T4; artifact-only analysis does not require retraining.

## Safety and data contract

- Execution input is the official 28×28 BloodMNIST archive. Its required MD5 is `7053d0359d879ad8a5505303e11de1dc`; the audited local SHA-256 is recorded in `artifacts/data_audit/audit_manifest.json`.
- Official provider split sizes are 11,959 train / 1,712 validation / 3,421 locked test. The test count is provenance only: test data are never loaded by the active workflow.
- Official 28×28 images are resized exactly once to 224×224 in `data.py` transforms. A separately distributed 224px archive checksum is reference-only, not the active execution-input checksum.
- The fixed 1% setting resolves the subset path from the audit manifest (currently splits/bloodmnist_train_1pct_seed2026.npz); a missing or invalid declaration/file fails rather than silently using full training data. config.py does not duplicate this path.
- The fixed manifest applies only to training; validation always uses the full official validation split.
- `best_model.pt` for neural modes is selected only by validation macro-F1. Validation does not update weights.
- No final test evaluation can occur in this workflow because no test dataset is loaded. Do not use validation results to claim final test performance.

## Evidence per Colab run

Every run writes `outputs/.../` with:

- `run_metadata.json`: source commit, GPU, package versions, provider/data identity, seed, subset identity, and test-lock status;
- `config.json`: exact configuration copy;
- `metrics.json`: validation accuracy, macro-F1, valid multiclass OVR ROC-AUC where defined, and per-class precision/recall/F1/support;
- `validation_outputs.npz`: minimal source arrays for later analysis—deterministic validation sample positions, true labels, predictions, class probabilities, canonical class names, and concise display names;
- `validation_outputs_manifest.json`: schema, ordering/sample-identity rules, image-reconstruction note, derivation policy, unavailable-value convention, and each saved array's dtype and shape;
- `summary.json`: selected mode, best validation macro-F1, runtime, and explicit `test_evaluated: false`;
- neural modes only: `best_model.pt`, `last_model.pt`, `history.csv`, and `learning_curves.png`.

Diagnostic plots use concise display aliases where needed, while canonical audited class names remain preserved in the saved validation outputs. Labels, predictions, and probabilities are the source arrays used later to derive confusion matrices, metrics, ROC/calibration/confidence/error analysis, rankings, and alternative plots. Validation images are not duplicated in every run archive: deterministic sample positions, the audited dataset, and the fixed validation transform reconstruct them.

A result is reportable only when these files are traceable to the recorded source commit, the saved configuration, the T4 run, and the audited data/subset contract.
