# Simplified validation-only workflow

## Approved design

The project uses five procedural root modules and one locked provider module:

1. `config.py`: plain `CONFIG` dictionary; selects `majority`, `linear_probe`, `finetune`, or `scratch` and records controlled-run identity.
2. `data.py`: creates train/validation transforms and loaders through the provider.
3. `model.py`: majority predictions and pretrained eight-class ResNet-18 creation.
4. `train.py`: direct training and validation routines.
5. `run_experiment.py`: shared seed, training orchestration, validation-only selection, diagnostics, and evidence APIs.
6. `src/bloodmnist_baselines/data.py`: validated official train/validation source with no test-loading API.

The execution sequence is:

```text
device/provenance gate -> seed -> train/validation data -> selected mode -> validation -> save evidence
```

`notebooks/colab_run.ipynb` is the sole experiment training, validation, and final-evaluation interface. It may select CPU for explicitly identified pilot/debug runs; reviewed GPU evidence requires and records a T4. The separate `notebooks/run_demo.ipynb` performs only verified single-image inference from a label-hidden official-validation gallery, keeps test data locked, and never creates experiment evidence.

## Modes

| Mode | Training rule | Checkpoint selection |
|---|---|---|
| `majority` | No neural model; use selected training labels only | Not applicable |
| `linear_probe` | Freeze pretrained ResNet-18 backbone; update final layer only | Validation macro-F1 |
| `finetune` | Update all pretrained ResNet-18 parameters | Validation macro-F1 |
| `scratch` | Train all randomly initialized ResNet-18 parameters | Validation macro-F1 |

## Safety invariants

- Provider constructs only official training and validation datasets.
- Test data cannot be requested through the active API.
- Source image size is checked as 28 and transformed once to 224. Main strategy runs use deterministic training preprocessing; the `proposal` augmentation policy adds training-only horizontal/vertical flips and ±15° rotation. Validation is deterministic.
- A requested 1% run resolves the versioned fixed-subset path from the audit manifest and cannot fall back to full training data; configuration does not duplicate that path.
- Validation does not call an optimizer or update weights.
- Neural `best_model.pt` is saved only when validation macro-F1 improves.
- All summaries record `test_evaluated: false`.

## Colab experiment composer

`notebooks/colab_run.ipynb` is the interactive composition and batch interface over the modular Python workflow. It may own:

- runtime/source setup from the latest default-branch version, with the resolved commit recorded;
- validated stage-specific run-config overrides and fresh per-run configuration copies;
- CPU/T4 selection with recorded device provenance;
- stage-by-stage calls to shared APIs, previews, figures, and status presentation;
- per-run failure isolation and per-run/batch ZIP packaging.

The notebook must reuse the Python modules for audited dataset construction, transforms/loaders, model creation, training and validation loops, metrics, checkpoint selection/reload, diagnostics, and evidence serialization. Composition code in the notebook is intentional; duplicating or bypassing these safety-critical implementations is not.
