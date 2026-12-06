# BloodMNIST ResNet-18 controlled study

## Current status

This repository contains one controlled training and validation workflow for four conditions:

- `majority`: predicts the class most frequent in the selected official training data;
- `linear_probe`: ImageNet-pretrained ResNet-18 with only its final layer trainable;
- `finetune`: ImageNet-pretrained ResNet-18 with all parameters trainable;
- `scratch`: randomly initialized ResNet-18 with all parameters trainable.

The approved progress report is `reports/progress/PROGRESS_REPORT.pdf`; its maintained source is `reports/progress/PROGRESS_REPORT.tex`, but it is now a historical single-seed milestone. The controlled validation study is complete: `docs/EXPERIMENT_STAGE_HANDOFF.md` records the three-seed strategy and augmentation results, while `docs/FINAL_TEST_PLAN.md` freezes the validation-selected headline condition.

The controlled validation study and isolated Stage D final test are complete. Ordinary training and model-selection APIs remain train/validation-only. Stage D evaluated the three frozen validation-selected checkpoints once on all 3,421 official test images and saved separate evidence in `runs/khin-test-run.zip`. Validation findings and final-test findings remain explicitly distinguished.

## Layout and public interfaces

```text
config.py            one plain configuration dictionary and mode/data-fraction selection
data.py              train/validation loaders and isolated final-test loader
model.py             majority procedure and pretrained ResNet-18 modes
train.py             direct training, validation, and frozen-model evaluation loops
run_experiment.py    shared metrics, training orchestration, diagnostics, and evidence APIs
src/bloodmnist_baselines/data.py
                      audited train/validation provider and isolated Stage D test constructor
notebooks/colab_run.ipynb
                      interactive Colab experiment composer and batch interface
notebooks/run_demo.ipynb
                      standalone verified single-image inference demonstration
demo.py               frozen demo-checkpoint verification and inference helpers
artifacts/data_audit/audit_manifest.json
                      dataset/split/subset audit contract
splits/bloodmnist_train_1pct_seed2026.npz
                      fixed 1% training membership
```

`notebooks/colab_run.ipynb` is the sole experiment training, validation, and final-evaluation interface. It validates identified per-run overrides, calls the shared data/model/training/evaluation APIs stage by stage, presents previews and diagnostics, continues after per-run failures, and packages batch evidence. `CONFIG` in `config.py` supplies its defaults, while `run_experiment.py` exports shared workflow APIs and is not directly executable. The notebook may own composition and presentation logic, but safety-critical data, model, training, metric, checkpoint, and diagnostic behavior stays in the Python modules.

`notebooks/run_demo.ipynb` is a separate inference-only Colab demonstration. It manually accepts the original frozen seed-123 run ZIP, verifies the pinned archive and checkpoint SHA-256 digests through `demo.py`, and displays a deterministic, class-balanced, label-hidden gallery from the official validation split for an audience member to choose from. It never loads test data and does not train, tune, select a checkpoint, or create experiment evidence.

For each notebook run, select one `mode`, give a unique run/condition identity and seed, and set `use_fixed_1pct_subset` to choose the fixed 1% training condition (`True`) or the full official-training condition (`False`). Set `augmentation_policy` to `none` for the main strategy comparison or `proposal` for training-only horizontal/vertical flips and ±15° rotation. The selected data fraction and augmentation change **training only**; validation always uses the complete official validation split with deterministic preprocessing. The frozen final-run plan and LR/seed matrix are in `docs/FINAL_EXPERIMENT_PROTOCOL.md`.

## Reproducible 1% versus 100% plan

The required comparison uses the same official validation split, metric, seed policy, preprocessing, and mode definition at two training fractions:

| Training condition | Configuration | Training membership | Validation / selection |
|---|---|---|---|
| 1% | `use_fixed_1pct_subset=True` | Versioned fixed manifest; 120 examples; seed 2026 | Full official validation set; macro-F1 for neural checkpoint selection |
| 100% | `use_fixed_1pct_subset=False` | All 11,959 official training examples | Same full official validation set; macro-F1 for neural checkpoint selection |

Do not replace the fixed 1% membership with a newly sampled subset. A planned condition is not complete until its Colab evidence is saved. The final-test configuration and exact checkpoint/archive digests are recorded in `docs/final_test_config.json`; Stage D does not provide a general test option or alter validation artifacts.

## Colab experiment-composer workflow

1. Ensure the latest intended project changes are available on the repository's default branch.
2. Open `notebooks/colab_run.ipynb` in Google Colab. Keep `USE_GPU=True` for reviewed T4 evidence; `False` is available for CPU pilot/debug runs and is recorded in provenance.
3. The setup stage removes any stale `/content/project` checkout, clones the latest default-branch version, records the resolved source commit, installs `requirements-colab.txt`, and sets `MEDMNIST_DATA_ROOT=/content/medmnist`. Dataset files therefore remain outside the checkout.
4. Maintain identified runs in stage-specific lists. The notebook preserves the completed Stage A, Stage B, Stage C selection, and Stage C confirmation matrices. Validation is complete, so `ACTIVE_RUN_CONFIGS` is intentionally empty.
5. For completed validation analysis, place `validation-analysis-evidence.zip` in `/content` or upload it in the notebook's validation-evidence section. The notebook reproduces the seven selected three-seed aggregates and exports a separate analysis ZIP with tables, figures, hashes, and a validation-only manifest.
6. Stage D is already complete and must not be rerun. Its reviewed output is `runs/khin-test-run.zip`; the three frozen source run ZIPs retain the original validation-selected checkpoints.
7. Retain the original source evidence, validation-analysis package, and Stage D ZIP. Validation artifacts remain unchanged with `test_evaluated: false`; only the separate Stage D evidence records final-test evaluation.

The notebook is intentionally a composer rather than a minimal launcher: it owns interactive sequencing, batch policy, evidence import, presentation, status reporting, and downloads while reusing repository modules for safety-critical computation. Reviewed GPU evidence requires and records an NVIDIA T4; artifact-only analysis does not require retraining.

## Safety and data contract

- Execution input is the official 28×28 BloodMNIST archive. Its required MD5 is `7053d0359d879ad8a5505303e11de1dc`; the audited local SHA-256 is recorded in `artifacts/data_audit/audit_manifest.json`.
- Official split sizes are 11,959 train / 1,712 validation / 3,421 test. Ordinary workflows expose only train and validation; the isolated completed Stage D path constructed test once for frozen-checkpoint inference.
- Official 28×28 images are resized exactly once to 224×224 in `data.py` transforms. A separately distributed 224px archive checksum is reference-only, not the active execution-input checksum.
- The fixed 1% setting resolves the subset path from the audit manifest (currently splits/bloodmnist_train_1pct_seed2026.npz); a missing or invalid declaration/file fails rather than silently using full training data. config.py does not duplicate this path.
- The fixed manifest applies only to training; validation always uses the full official validation split.
- `best_model.pt` for neural modes is selected only by validation macro-F1. Validation does not update weights.
- Stage D performed inference only on the three existing `best_model.pt` checkpoints. It did not train, retune, replace checkpoints, or select a model using test results.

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

A result is reportable only when these files are traceable to the recorded source commit, saved configuration, reviewed compute run, and audited data/subset contract.

## Final Stage D evidence

The reviewed final-test archive is `runs/khin-test-run.zip` (SHA-256 `d580469876aa3af52b83a729b3295a933b24951dd1069659b24878550699ef08`). It contains `stage_d_results.json` and `test_outputs.npz`. The evidence records source commit `5e0369ed7e3a3062b601434f2b72243c054dc5a8`, official dataset hashes, all three checkpoint/archive hashes, per-seed metrics, aggregate mean and sample SD, and explicit `training_performed: false` and `checkpoint_selection_performed: false` flags.
