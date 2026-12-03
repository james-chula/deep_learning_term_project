# Experiment stage handoff

**Recorded:** 2 December 2026  
**Purpose:** Track progression through the frozen experiment protocol and preserve stage parameters.
**Authority:** Follow `FINAL_EXPERIMENT_PROTOCOL.md`; this file is an operational handoff, not permission to change the protocol.

## Current position

Stage A is complete and validated:

- 2 deterministic majority baselines: 1% and 100% training data;
- 18 neural learning-rate-selection runs;
- all neural runs used seed 2026, 20 epochs, batch size 64, weight decay 0.0001, no augmentation, and validation macro-F1 for checkpoint and LR selection.

The notebook preserves Stage A in `RUN_CONFIGS_STAGE_A`, defines the 12 seed-42/123 confirmation runs in `RUN_CONFIGS_STAGE_B`, and currently executes Stage B through `ACTIVE_RUN_CONFIGS`.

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

### Stage A decisions recorded 2 December 2026

All 20 Stage A runs succeeded on a Tesla T4 at recorded source commit `916a73abdc6a07742626f711580baf6032bd6974`. All individual archives passed integrity checks, and required evidence/configuration checks passed.

| Strategy | Data | Candidate validation macro-F1 values | Selected LR | Selection reason | Evidence reference |
|---|---:|---|---:|---|---|
| `linear_probe` | 1% | 0.0001: 0.122666; 0.001: 0.378263; 0.01: 0.642449 | 0.01 | Highest macro-F1 | `runs/stage-a-extracted-runs/` |
| `linear_probe` | 100% | 0.0001: 0.758971; 0.001: 0.833551; 0.01: 0.855846 | 0.01 | Highest macro-F1 | `runs/stage-a-extracted-runs/` |
| `finetune` | 1% | 0.00001: 0.355899; 0.0001: 0.708750; 0.001: 0.763468 | 0.001 | Highest macro-F1 | `runs/stage-a-extracted-runs/` |
| `finetune` | 100% | 0.00001: 0.956576; 0.0001: 0.972850; 0.001: 0.969161 | 0.0001 | Highest macro-F1 | `runs/stage-a-extracted-runs/` |
| `scratch` | 1% | 0.0001: 0.190452; 0.001: 0.678475; 0.01: 0.219089 | 0.001 | Highest macro-F1 | `runs/stage-a-extracted-runs/` |
| `scratch` | 100% | 0.0001: 0.967108; 0.001: 0.964391; 0.01: 0.959480 | 0.0001 | Highest macro-F1 | `runs/stage-a-extracted-runs/` |

No exact tie occurred. These choices are frozen for Stage B and must not change after confirmation results are observed.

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

## Stage B results and strategy decision

All 12 Stage B runs succeeded on Tesla T4. Combining seeds 42 and 123 with each matching selected seed-2026 Stage A run produced:

| Strategy | Data | Accuracy mean ± sample SD | Macro-F1 mean ± sample SD | Macro OvR ROC-AUC mean ± sample SD |
|---|---:|---:|---:|---:|
| `linear_probe` | 1% | 0.676791 ± 0.020671 | 0.629072 ± 0.025480 | 0.927379 ± 0.002847 |
| `finetune` | 1% | 0.808411 ± 0.020742 | 0.772695 ± 0.022539 | 0.964513 ± 0.004083 |
| `scratch` | 1% | 0.730530 ± 0.080502 | 0.670532 ± 0.087389 | 0.949850 ± 0.011691 |
| `linear_probe` | 100% | 0.872664 ± 0.001545 | 0.856744 ± 0.001036 | 0.985647 ± 0.000075 |
| `finetune` | 100% | 0.972352 ± 0.002051 | **0.971710 ± 0.002340** | 0.998989 ± 0.000217 |
| `scratch` | 100% | 0.968069 ± 0.003217 | 0.966626 ± 0.004522 | 0.998407 ± 0.000248 |

By the frozen rule, `finetune` is selected for Stage C because it has the highest three-seed mean validation macro-F1 at 100% data. No tie-break was needed. Its no-augmentation LR is 0.0001, but the augmented arm receives its own independent LR sweep as required.

Stage A and Stage B recorded different source commits, but comparison of those commits found no changes to `config.py`, `data.py`, `model.py`, `train.py`, or `run_experiment.py`; differences were orchestration, tests, and documentation only. Reuse of matching seed-2026 Stage A results is therefore accepted.

## Stage C: augmentation comparison

The notebook now activates three `augmentation_selection` runs for `finetune`, 100% data, `augmentation_policy="proposal"`, seed 2026, and LRs 0.00001, 0.0001, and 0.001.

After those three runs:

1. Select the augmented LR by validation macro-F1, resolving an exact tie by lower LR.
2. Run the selected augmented configuration at seeds 42 and 123.
3. Reuse its selected seed-2026 augmentation run as the third result.
4. Compare augmentation `none` versus `proposal` using three-seed mean and sample standard deviation.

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

## Next checklist

1. Review the displayed 12-run Stage B plan before training.
2. Run Stage B on a T4 and retain all per-run ZIPs plus `batch_results.json`.
3. Validate Stage B evidence and combine each seed-42/123 result with its matching selected Stage A seed-2026 result.
4. Compute three-seed means and sample standard deviations.
5. Select the best 100%-data strategy by the frozen rule before configuring Stage C.
