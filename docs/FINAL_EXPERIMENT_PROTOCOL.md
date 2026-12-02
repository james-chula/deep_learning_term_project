# Final experiment protocol

**Frozen before final controlled runs:** 30 November 2026  
**Primary selection metric:** validation macro-F1  
**Execution target:** Google Colab NVIDIA T4  
**Test policy:** locked until the validation decisions below are complete

## Questions and fixed conditions

The final study asks:

1. How do a frozen ImageNet ResNet-18 linear probe, full ImageNet fine-tuning, and a randomly initialized ResNet-18 compare under the same budget?
2. How does using 1% rather than 100% of official training data affect those strategies?
3. For the best 100%-data strategy selected from validation results, does the proposal's training-only augmentation improve performance?

All neural strategy comparisons use ResNet-18, cross-entropy, AdamW, cosine decay, batch size 64, weight decay 0.0001, image size 224, and 20 epochs. Neural checkpoints are selected by validation macro-F1. The official validation split is unchanged and receives deterministic resize, tensor conversion, and ImageNet normalization only.

The fixed 1% condition uses only `splits/bloodmnist_train_1pct_seed2026.npz` (120 training examples). The 100% condition uses all 11,959 official training examples. Both use all 1,712 validation examples.

## Strategies and initialization

| Strategy | ResNet-18 initialization | Trainable parameters |
|---|---|---|
| `linear_probe` | ImageNet `IMAGENET1K_V1` | Final classifier only |
| `finetune` | ImageNet `IMAGENET1K_V1` | All parameters |
| `scratch` | Random (`weights=None`) | All parameters |

The deterministic majority baseline is reported at each data scale but does not receive meaningless LR or seed repetitions.

## Learning-rate selection

Use seed 2026 for validation-only LR selection. Do not choose a candidate from test results.

| Strategy | Candidates |
|---|---|
| `linear_probe` | 0.0001, 0.001, 0.01 |
| `finetune` | 0.00001, 0.0001, 0.001 |
| `scratch` | 0.0001, 0.001, 0.01 |

Run each strategy/candidate at both 1% and 100%. Select one LR independently for each strategy and data scale by validation macro-F1. Resolve an exact tie by lower LR, then record the decision before confirmation runs.

A seed-2026 selection run may also serve as that condition's seed-2026 confirmation result only if its LR is selected and every other setting is identical.

## Main comparison and spread

For every selected strategy/data-scale condition, run seeds 42, 123, and 2026. Report mean and sample standard deviation, never the best seed, for accuracy, macro-F1, and macro one-vs-rest ROC-AUC. Report pooled condition context plus per-class precision, recall, F1, support, and prevalence without hiding seed variation.

Select the best strategy for the augmentation study using the three-seed mean validation macro-F1 at 100% training data. Resolve an exact tie by lower sample standard deviation, then lower compute cost.

## Augmentation comparison

Run the augmentation comparison at 100% training data because the course specification does not prescribe a scale and the team selected the full-data condition before running it.

- `none`: resize to 224, tensor conversion, ImageNet normalization.
- `proposal`: resize to 224, random horizontal flip, random vertical flip, random rotation up to ±15 degrees, tensor conversion, ImageNet normalization.

Validation transforms never use random augmentation. Give the augmented arm the same number of LR candidates as its unaugmented counterpart, using that strategy's prespecified candidate set. The unaugmented strategy selection/main runs may be reused. Select the augmented LR on validation seed 2026, then compare augmentation off/on with seeds 42, 123, and 2026.

## Run identification and evidence

Three labels appear because they serve different practical purposes:

- notebook `id`: identifies one row in a batch and in failure messages;
- `run_name`: gives the saved output folder a readable name;
- `condition_id`: groups the exact experimental settings for later comparison.

Every run must record:

- unique `condition_id` and `run_name`;
- `experiment_stage`: `lr_selection`, `seed_confirmation`, `augmentation_selection`, or `augmentation_confirmation`;
- `seed_role`: `selection` or `confirmation`;
- strategy, initialization, data scale, augmentation policy, LR, seed, epoch budget, source commit, and compute device;
- audited dataset/subset identity and locked-test status;
- selected checkpoint epoch and validation metrics.

Failed runs remain in the batch manifest and are rerun with the same condition ID plus an explicitly documented attempt suffix. Do not silently replace a failed condition with changed settings.

## Freeze and single final test stage

After validation aggregation, write a freeze record naming the headline 100%-data strategy, augmentation policy, LR, epochs, seeds, preprocessing, source commit, and checkpoint rule. The Project Lead must explicitly authorize the test stage.

The gated test stage evaluates only the frozen headline condition for seeds 42, 123, and 2026, using each seed's validation-selected checkpoint. It reports mean and sample standard deviation and sets `test_evaluated: true`. No model, LR, epoch, augmentation, seed, or checkpoint decision may change after test results are observed, and the test stage is not rerun to improve results.

## Stage checklist

Work through these stages in order. Do not skip ahead after seeing a promising result.

1. Run the 18 LR-selection conditions and two majority baselines currently generated by the notebook.
2. Check that all output ZIPs and the batch manifest are complete.
3. Select one LR for each strategy/data scale using validation macro-F1 and record the choices.
4. Generate the missing seed-42 and seed-123 confirmation runs; reuse selected seed-2026 runs only when every setting matches.
5. Aggregate three-seed means and sample standard deviations.
6. Select the best 100%-data strategy by mean validation macro-F1.
7. Run and select the augmented LR, then complete the three-seed augmentation comparison.
8. Freeze the headline condition in a test-authorization record.
9. Only after Project Lead authorization, run the single three-seed final test stage.
10. Do not change settings or rerun the test stage after seeing test results.

## Planned run count

Before reuse, the validation plan contains:

- 18 LR-selection runs: 3 strategies × 2 data scales × 3 candidates;
- 18 main confirmation results: 3 strategies × 2 scales × 3 seeds, with up to 6 selected seed-2026 runs reused;
- 5 additional augmentation runs when the unaugmented arm is reused: 3 augmented LR candidates plus seeds 42 and 123 at the selected LR;
- 2 deterministic majority runs;
- 3 final test evaluations after freeze and authorization.

Thus the expected controlled validation workload is 35 neural executions plus 2 majority executions when all eligible seed-2026 runs are reused. The final gated test stage adds 3 evaluations, not training runs.
