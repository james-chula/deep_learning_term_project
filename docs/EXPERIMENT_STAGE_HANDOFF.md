# Experiment stage handoff

**Recorded:** 2 December 2026  
**Purpose:** Resume the frozen experiment protocol after the currently configured Stage A batch finishes.  
**Authority:** Follow `FINAL_EXPERIMENT_PROTOCOL.md`; this file is an operational handoff, not permission to change the protocol.

## Current position

The notebook currently configures **Stage A only**:

- 2 deterministic majority baselines: 1% and 100% training data;
- 18 neural learning-rate-selection runs;
- all neural runs use seed 2026, 20 epochs, batch size 64, weight decay 0.0001, no augmentation, and validation macro-F1 for checkpoint and LR selection.

Do not configure Stage B from partial results. First complete and validate every Stage A artifact and the batch manifest.

## Stage A matrix

| Strategy | Training data | LR candidates | Seed | Augmentation |
|---|---:|---|---:|---|
| `linear_probe` | 1% | 0.0001, 0.001, 0.01 | 2026 | `none` |
| `linear_probe` | 100% | 0.0001, 0.001, 0.01 | 2026 | `none` |
| `finetune` | 1% | 0.00001, 0.0001, 0.001 | 2026 | `none` |
| `finetune` | 100% | 0.00001, 0.0001, 0.001 | 2026 | `none` |
| `scratch` | 1% | 0.0001, 0.001, 0.01 | 2026 | `none` |
| `scratch` | 100% | 0.0001, 0.001, 0.01 | 2026 | `none` |

The majority baseline has no meaningful LR sweep or seed repetition.

## Stage A completion checks

Before selecting any LR:

1. Confirm all 20 configured runs succeeded, or document and rerun failures according to the protocol.
2. Confirm every successful run has its independent evidence ZIP and appears in `batch_results.json`.
3. Confirm the automatically recorded source commit, configuration, T4 device, audited subset/data identity, and locked-test metadata are present and internally consistent.
4. Confirm neural final metrics, diagnostics, and `validation_outputs.npz` came from reloading `best_model.pt`.
5. Confirm `validation_outputs.npz` and its manifest contain the aligned source arrays: deterministic sample positions, labels, predictions, probabilities, and canonical/display class names. Derive confusion matrices, mistakes, confidence/error fields, rankings, support, prevalence, and other analysis later.
6. Confirm no test data were loaded and evidence records `test_evaluated: false` and `test_policy: locked_not_loaded`.
7. Extract validation macro-F1 for all 18 neural selection runs.

## LR-selection rule

Select one LR **independently for each strategy/data-scale condition** using seed-2026 validation macro-F1. This creates six selected LRs.

- Choose the candidate with the highest validation macro-F1.
- Resolve an exact tie by choosing the lower LR.
- Record the choice before running Stage B.
- Do not change an LR after seeing Stage B results.
- Do not select or reject settings using test results.

### Decision table to complete after Stage A

| Strategy | Data | Candidate macro-F1 values | Selected LR | Selection reason | Evidence reference |
|---|---:|---|---:|---|---|
| `linear_probe` | 1% | pending | pending | pending | pending |
| `linear_probe` | 100% | pending | pending | pending | pending |
| `finetune` | 1% | pending | pending | pending | pending |
| `finetune` | 100% | pending | pending | pending | pending |
| `scratch` | 1% | pending | pending | pending | pending |
| `scratch` | 100% | pending | pending | pending | pending |

## Stage B: main confirmation and spread

After recording the six LR choices, generate **12 additional neural runs**:

- one seed-42 run and one seed-123 run for each selected strategy/data-scale condition;
- use the selected LR and keep every other controlled setting identical;
- reuse the matching selected Stage A seed-2026 run as the third confirmation result only when every setting is identical.

Each of the six conditions must therefore contain:

```text
selected LR + seed 42
selected LR + seed 123
selected LR + seed 2026  (reused from Stage A)
```

Report mean and sample standard deviation across the three seeds for accuracy, macro-F1, and macro one-vs-rest ROC-AUC. Preserve per-class precision, recall, F1, support, and prevalence without hiding seed variation.

## Stage C: augmentation comparison

After Stage B aggregation:

1. Select the best 100%-data strategy by three-seed mean validation macro-F1.
2. Resolve an exact tie by lower sample standard deviation, then lower compute cost.
3. For that strategy only, run `augmentation_policy="proposal"` at 100% data with its same three prespecified LR candidates and seed 2026.
4. Select the augmented LR by validation macro-F1, with the same lower-LR exact-tie rule.
5. Run the selected augmented configuration at seeds 42 and 123.
6. Reuse its selected seed-2026 augmentation run as the third result.
7. Compare augmentation `none` versus `proposal` using three-seed mean and sample standard deviation.

This stage adds **5 neural runs** when the existing unaugmented arm is reused: three augmented LR-selection runs plus two seed-confirmation runs.

## Stage D: freeze and final test gate

After all validation decisions are complete:

1. Write a freeze record naming the headline 100%-data strategy, augmentation policy, LR, epochs, seeds, preprocessing, source commit, and checkpoint rule.
2. Obtain explicit Project Lead authorization before adding or using any test-loading path.
3. Evaluate only the frozen headline condition for seeds 42, 123, and 2026, using each seed's validation-selected checkpoint.
4. Read the test set only in this single gated stage and report mean and sample standard deviation.
5. Do not alter settings or rerun the test stage to improve results.

The current implementation intentionally cannot load test data. Stage D is therefore blocked until the validation study is complete and authorization is recorded.

## Remaining workload after Stage A

| Work | Count |
|---|---:|
| Main seed-confirmation neural runs | 12 |
| Augmentation neural runs | 5 |
| Final gated test evaluations | 3 |

Across the complete plan, eligible reuse gives 35 neural validation executions, 2 majority executions, and 3 final test evaluations.

## Resume checklist

When Stage A artifacts arrive:

1. Validate the batch and evidence.
2. Fill the six-row LR decision table above.
3. Record the selections in `DECISION_LOG.md` and update `PROJECT_STATE.md`.
4. Generate and review the 12 Stage B configurations.
5. Run Stage B only after that review.
