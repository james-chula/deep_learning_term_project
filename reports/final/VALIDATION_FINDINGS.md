# Validation-Only Findings for the Final Report and Presentation

**Evidence reviewed:** 3 December 2026  
**Analysis package:** `runs/validation-analysis.zip`  
**Analysis package SHA-256:** `be1605f80280b8f4608f5d7c7b03af87f2856db9bec6c2de762071790fd338bd`  
**Scope:** official BloodMNIST validation split only  
**Validation-evidence test status:** `test_evaluated: false`; `test_policy: locked_not_loaded`

**Separate final-test evidence:** `runs/khin-test-run.zip`

> **Required reporting qualifier.** Sections 1--9 below describe model-selection results on the official 1,712-image validation split. Those immutable validation artifacts did not load the test split. The separately reviewed Stage D evidence is summarized in Section 10 and must not be conflated with validation analysis or real-world clinical performance.

## 1. Study questions

The controlled study addresses three questions:

1. How do an ImageNet-pretrained frozen linear probe, ImageNet-pretrained full fine-tuning, and random-initialized training compare under a common ResNet-18 architecture and 20-epoch budget?
2. How does performance change between the fixed 1% training condition (120 images) and the full official training split (11,959 images)?
3. For the validation-selected strategy, how does the selected proposal-augmentation configuration compare with the selected no-augmentation configuration?

The study uses BloodMNIST, an eight-class collection of 17,092 RGB blood-cell images distributed by MedMNIST under CC BY 4.0. The official split contains 11,959 training, 1,712 validation, and 3,421 test images. The model is intended for educational research and classroom demonstration, not diagnosis or patient care.

## 2. Frozen protocol and evidence rules

All selected neural conditions use:

- ResNet-18 with an eight-class output layer;
- official 28×28 BloodMNIST source images, resized once to 224×224;
- ImageNet normalization;
- cross-entropy loss, AdamW, cosine learning-rate schedule, and weight decay 0.0001;
- batch size 64 and 20 epochs;
- seeds 42, 123, and 2026;
- deterministic, unaugmented evaluation on all 1,712 official validation examples;
- checkpoint selection solely by validation macro-F1;
- final saved predictions and metrics from reloading each run's `best_model.pt`.

The main strategy runs use no augmentation. The proposal policy applies random horizontal flip, random vertical flip, and rotation up to ±15° to training images only. Learning rates were selected independently for each strategy/data-scale condition using the prespecified seed-2026 sweep. The selected augmented arm also received its own prespecified learning-rate sweep. Means below use the three seeds, and spread is the sample standard deviation (`ddof=1`).

## 3. Main three-seed validation results

| Strategy | Training data | Selected LR | Accuracy | Macro-F1 | Macro OvR ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Linear probe | 1% | 0.01 | 0.676791 ± 0.020671 | 0.629072 ± 0.025480 | 0.927379 ± 0.002847 |
| Fine-tuning | 1% | 0.001 | **0.808411 ± 0.020742** | **0.772695 ± 0.022539** | **0.964513 ± 0.004083** |
| Scratch | 1% | 0.001 | 0.730530 ± 0.080502 | 0.670532 ± 0.087389 | 0.949850 ± 0.011691 |
| Linear probe | 100% | 0.01 | 0.872664 ± 0.001545 | 0.856744 ± 0.001036 | 0.985647 ± 0.000075 |
| Fine-tuning | 100% | 0.0001 | **0.972352 ± 0.002051** | **0.971710 ± 0.002340** | **0.998989 ± 0.000217** |
| Scratch | 100% | 0.0001 | 0.968069 ± 0.003217 | 0.966626 ± 0.004522 | 0.998407 ± 0.000248 |

The deterministic majority baseline predicts neutrophil and provides validation accuracy 0.194509, macro-F1 0.040709, and macro OvR ROC-AUC 0.500000 at both training scales. It is context rather than a three-seed estimate.

### 3.1 Strategy comparison

Fine-tuning had the highest mean validation macro-F1 at both training scales. At 1% data, fine-tuning exceeded scratch by 0.102162 (10.216 percentage points) and the linear probe by 0.143623 (14.362 points). Scratch was especially variable in this low-data condition: macro-F1 sample SD was 0.087389, compared with 0.022539 for fine-tuning.

At 100% data, unaugmented fine-tuning exceeded scratch by 0.005084 (0.508 points) and the linear probe by 0.114966 (11.497 points). The fine-tuning-versus-scratch gap is modest relative to the large probe gap and should not be overstated. The evidence supports selection of fine-tuning by the frozen highest-mean-macro-F1 rule; it does not establish a broad causal advantage in other datasets or training regimes.

### 3.2 Effect of training-data scale

Moving from 1% to 100% training data increased mean validation macro-F1 for every strategy:

- linear probe: +0.227673 (22.767 points);
- fine-tuning: +0.199015 (19.901 points);
- scratch: +0.296094 (29.609 points).

The full-data conditions also showed much smaller seed spread. This pattern is consistent with the 120-image condition being difficult and seed-sensitive, especially from random initialization. Because this is an observed comparison between fixed experimental conditions, it should not be presented as a universal learning-curve estimate.

![Selected validation conditions](assets/selected_conditions_macro_f1.png)

**Figure 1.** Validation macro-F1 mean ± sample SD for the seven selected conditions across seeds 42, 123, and 2026. The 1% condition uses a fixed 120-image training membership; every condition evaluates the same 1,712 official validation examples.

## 4. Augmentation comparison and selected validation configuration

| Fine-tuning condition | Selected LR | Accuracy | Macro-F1 | Macro OvR ROC-AUC |
|---|---:|---:|---:|---:|
| 100%, no augmentation | 0.0001 | 0.972352 ± 0.002051 | 0.971710 ± 0.002340 | 0.998989 ± 0.000217 |
| 100%, proposal augmentation | 0.001 | **0.981503 ± 0.000674** | **0.980110 ± 0.000557** | **0.999440 ± 0.000124** |

The selected proposal-policy configuration exceeded the selected no-augmentation configuration by 0.008400 macro-F1 (0.840 percentage points). The seed-wise proposal-minus-none differences were positive for all three seeds: +1.048, +0.732, and +0.740 percentage points for seeds 42, 123, and 2026, respectively.

This is **not a pure same-learning-rate estimate of augmentation's isolated effect**. The no-augmentation and proposal arms used independently selected learning rates, 0.0001 and 0.001. The defensible conclusion is that the selected proposal-policy configuration achieved the higher three-seed mean validation macro-F1 under the frozen protocol.

The selected validation configuration is therefore: 100%-data ImageNet-initialized ResNet-18 full fine-tuning, proposal augmentation, LR 0.001, weight decay 0.0001, batch size 64, 20 epochs, and seeds 42/123/2026. Its validation results are accuracy 0.981503 ± 0.000674, macro-F1 0.980110 ± 0.000557, and macro OvR ROC-AUC 0.999440 ± 0.000124.

## 5. Per-class results for the selected configuration

Support and prevalence are fixed because every seed evaluates the same validation split.

| Class | Support | Prevalence | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Basophil | 122 | 7.13% | 0.9649 ± 0.0090 | 0.9727 ± 0.0047 | 0.9687 ± 0.0021 |
| Eosinophil | 312 | 18.22% | 1.0000 ± 0.0000 | 0.9979 ± 0.0019 | 0.9989 ± 0.0009 |
| Erythroblast | 155 | 9.05% | 0.9936 ± 0.0064 | 0.9892 ± 0.0074 | 0.9914 ± 0.0019 |
| Immature granulocytes | 290 | 16.94% | 0.9648 ± 0.0057 | 0.9425 ± 0.0072 | **0.9535 ± 0.0012** |
| Lymphocyte | 122 | 7.13% | 0.9755 ± 0.0079 | 0.9781 ± 0.0095 | 0.9768 ± 0.0063 |
| Monocyte | 143 | 8.35% | 0.9591 ± 0.0169 | 0.9767 ± 0.0107 | 0.9677 ± 0.0070 |
| Neutrophil | 333 | 19.45% | 0.9792 ± 0.0050 | 0.9900 ± 0.0017 | 0.9846 ± 0.0022 |
| Platelet | 235 | 13.73% | 0.9986 ± 0.0024 | 1.0000 ± 0.0000 | **0.9993 ± 0.0012** |

Platelet was strongest by mean F1, with recall 1.0000 in every seed. Eosinophil was similarly strong, with precision 1.0000 in every seed. Immature granulocytes had the lowest mean recall and F1, while monocytes had the lowest mean precision. Monocyte and basophil had the next-lowest mean F1 values, 0.9677 and 0.9687. These are descriptive validation-set differences; the evidence does not determine whether morphology, labels, prevalence, or another factor caused the ordering.

![Per-class metrics for the selected configuration](assets/headline_per_class_metrics.png)

**Figure 2.** Per-class precision, recall, and F1 mean ± sample SD for the three selected-model validation runs. Canonical class names remain authoritative; concise aliases are used only for display.

## 6. Confusion and repeated-error analysis

The models trained with seeds 42, 123, and 2026 made 33, 31, and 31 incorrect validation predictions, respectively, giving 95 incorrect predictions in total. Because all three models evaluated the same 1,712 images, the same image could appear among the errors more than once.

### 6.1 Dominant class-pair confusions

| Unordered class pair | Pooled errors | Share of 95 errors |
|---|---:|---:|
| Immature granulocytes ↔ neutrophil | 26 | 27.4% |
| Immature granulocytes ↔ monocyte | 23 | 24.2% |
| Immature granulocytes ↔ basophil | 14 | 14.7% |
| Immature granulocytes ↔ lymphocyte | 10 | 10.5% |
| Immature granulocytes ↔ erythroblast | 7 | 7.4% |
| Basophil ↔ lymphocyte | 7 | 7.4% |

The top three pairs account for 63/95 errors (66.3%). Overall, 80/95 error records (84.2%) involve immature granulocytes as the true or predicted class. The largest directional confusions are immature granulocytes → neutrophil (19), immature granulocytes → monocyte (13), monocyte → immature granulocytes (10), immature granulocytes → basophil (9), and neutrophil → immature granulocytes (7). Of the immature-granulocyte-related records, 50 are true immature granulocytes assigned elsewhere and 30 are other classes assigned to immature granulocytes.

![Normalized confusion matrix for the selected configuration](assets/headline_confusion_normalized.png)

**Figure 3.** Row-normalized validation confusion matrix for the selected configuration pooled across three seeds. Rows are true classes and columns are predicted classes. Pooling is descriptive: each seed evaluates the same 1,712 examples.

### 6.2 Persistent errors

After counting each image only once, the 95 incorrect predictions correspond to 49 different validation images:

- 18 positions were wrong in all three seeds;
- 10 were wrong in two seeds;
- 21 were wrong in one seed.

Thus, 28 of the 49 images (57.1%) were misclassified by at least two models, accounting for 74 of the 95 incorrect predictions (77.9%). All 18 images misclassified by every model received the same incorrect class label from all three. Examples include:

| Validation position | Repeated error | Confidence range across erroneous runs |
|---:|---|---:|
| 3 | Neutrophil → monocyte | 0.997–0.999 |
| 79 | Immature granulocytes → neutrophil | 0.946–0.994 |
| 96 | Monocyte → immature granulocytes | 0.931–0.990 |
| 203 | Immature granulocytes → lymphocyte | 0.983–1.000 |
| 619 | Immature granulocytes → basophil | 0.944–0.976 |
| 1179 | Erythroblast → immature granulocytes | 0.949–0.999 |
| 1371 | Immature granulocytes → lymphocyte | 0.869–0.992 |

These persistent mistakes warrant qualitative image review, but the saved outputs alone cannot distinguish intrinsic visual ambiguity, annotation uncertainty, shared model bias, or another explanation.

## 7. Confidence behavior

Across the 95 incorrect predictions, predicted-class confidence had mean 0.8166, sample SD 0.1479, median 0.8429, and range 0.4710–0.9996. High-confidence errors were common:

- 56/95 (58.9%) had confidence at least 0.80;
- 38/95 (40.0%) had confidence at least 0.90;
- 23/95 (24.2%) had confidence at least 0.95;
- 11/95 (11.6%) had confidence at least 0.99.

Here, confidence is the probability that a model assigns to its predicted class. Across 5,041 correct predictions, mean confidence was 0.9884 and median confidence was 0.99996. Correct predictions generally received higher confidence, but some incorrect predictions also received very high confidence. Therefore, confidence alone did not reliably show whether a prediction was correct. This comparison does not test whether the reported probabilities are well calibrated.

![Confidence distributions for the selected configuration](assets/headline_confidence_correct_vs_error.png)

**Figure 4.** Density histograms of predicted-class probability for correct and incorrect selected-model validation predictions pooled across three seeds. Some incorrect predictions remain highly confident.

## 8. Limitations and responsible interpretation

1. **Validation selection versus final test.** Validation was used for LR selection, checkpoint selection, strategy selection, augmentation selection, and detailed error analysis. A separate one-time Stage D reading now provides final-test metrics for the frozen selected-model checkpoints, but it does not remove benchmark-specific or deployment limitations.
2. **Repeated validation observations.** Seed-pooled counts reuse the same 1,712 examples and are not independent observations.
3. **Small seed sample.** Means and sample SDs use three prespecified seeds; they do not characterize all training randomness.
4. **Augmentation and LR are coupled.** The two augmentation arms use separately selected LRs, so their difference is not an isolated augmentation effect.
5. **Dataset and deployment gap.** BloodMNIST is a curated benchmark derived from one collection setting. Performance may not transfer to other populations, laboratories, microscopes, preparation procedures, or image quality conditions.
6. **Low source resolution.** The official 28×28 images are enlarged to 224×224; resizing does not restore absent microscopic detail.
7. **Leakage verification.** Missing patient identifiers limit independent verification of subject overlap across official splits.
8. **Class-specific risk.** Errors concentrate around immature granulocytes and related confusions. In a clinical setting, such mistakes could mislead interpretation; the system must not be used for diagnosis, treatment, triage, or autonomous patient-care decisions.
9. **Confidence is not a safety guarantee.** Highly confident repeated errors show that a threshold on model confidence cannot by itself establish reliability.

## 9. Report-ready claims and prohibited claims

### Supported claims

- “Across seeds 42, 123, and 2026, full-data fine-tuning achieved the highest mean validation macro-F1 among the three unaugmented strategies.”
- “The selected proposal-augmentation configuration achieved validation macro-F1 0.980110 ± 0.000557, compared with 0.971710 ± 0.002340 for the selected no-augmentation configuration.”
- “The augmentation configurations used independently selected learning rates, so this is not an augmentation-only causal estimate.”
- “Immature granulocytes had the lowest per-class recall and F1 for the selected configuration, and 84.2% of pooled error records involved that class as truth or prediction.”
- “Some validation errors were repeated across all three seeds and assigned confidence above 0.99.”

### Unsupported or prohibited claims

- Do not call validation metrics “test accuracy,” and do not call the separate benchmark test metrics “clinical accuracy” or universal generalization performance.
- Do not state that augmentation alone caused a 0.840-point improvement.
- Do not treat 5,136 pooled predictions as independent samples.
- Do not infer annotation errors or biological causes from the saved outputs alone.
- Do not claim the model is calibrated or safe because most correct predictions are highly confident.
- Do not recommend clinical deployment.

## 10. Presentation-ready messages

1. **Question:** Can ImageNet transfer improve eight-class blood-cell classification, especially with only 1% of training data?
2. **Data:** BloodMNIST provides official train/validation/test splits; development used train and validation, followed by one separate frozen-checkpoint test evaluation.
3. **Design:** Compare frozen probe, full fine-tuning, and scratch at fixed 1% and 100% data under a common ResNet-18 budget.
4. **Main result:** Fine-tuning leads at both scales; more training data produces large gains for every strategy.
5. **Augmentation:** The selected proposal-policy configuration has the highest validation mean, with the caveat that each arm selected its own LR.
6. **Error lesson:** Remaining errors cluster around immature granulocytes and can be highly confident and stable across seeds.
7. **Responsible use:** This is a benchmark study and classroom demonstration, not a diagnostic system.
8. **Final test:** Frozen checkpoints achieved test macro-F1 $0.974205 \pm 0.001959$ across the three prespecified seeds.

## 10. Final Stage D test evidence

The frozen selected-model checkpoints were evaluated once on all 3,421 official BloodMNIST test examples. Stage D performed inference only and records `training_performed: false` and `checkpoint_selection_performed: false`.

| Seed | Accuracy | Macro-F1 | Macro OvR ROC-AUC |
|---:|---:|---:|---:|
| 42 | 0.977200 | 0.975758 | 0.998973 |
| 123 | 0.973692 | 0.972005 | 0.998735 |
| 2026 | 0.976030 | 0.974850 | 0.998807 |
| **Mean ± sample SD** | **0.975641 ± 0.001786** | **0.974205 ± 0.001959** | **0.998838 ± 0.000123** |

The reviewed archive is `runs/khin-test-run.zip`, SHA-256 `d580469876aa3af52b83a729b3295a933b24951dd1069659b24878550699ef08`. It records source commit `5e0369ed7e3a3062b601434f2b72243c054dc5a8`, the official dataset hashes, and all three frozen checkpoint/archive hashes.

## 11. Evidence map

| Claim or asset | Generated source |
|---|---|
| Seven selected condition metrics | `runs/validation-analysis/condition_summary.csv` |
| Included run IDs, commits, and hashes | `runs/validation-analysis/included_runs.csv` |
| Seed-level per-class metrics | `runs/validation-analysis/per_class_seed_metrics.csv` |
| Three-seed per-class means and SDs | `runs/validation-analysis/per_class_summary.csv` |
| Selected-model error records and confidence fields | `runs/validation-analysis/headline_validation_errors.csv` |
| Analysis scope and checkpoint semantics | `runs/validation-analysis/analysis_manifest.json` |
| Main comparison figure | `runs/validation-analysis/figures/selected_conditions_macro_f1.png` |
| Confusion figures | `runs/validation-analysis/figures/headline_confusion_counts.png`, `headline_confusion_normalized.png` |
| Per-class figure | `runs/validation-analysis/figures/headline_per_class_metrics.png` |
| Confidence figure | `runs/validation-analysis/figures/headline_confidence_correct_vs_error.png` |
| Frozen protocol and LR decisions | `docs/FINAL_EXPERIMENT_PROTOCOL.md`, `docs/EXPERIMENT_STAGE_HANDOFF.md` |
| Frozen final-test plan and checkpoint digests | `docs/FINAL_TEST_PLAN.md`, `docs/final_test_config.json` |
| Final-test metrics, outputs, and provenance | `runs/khin-test-run.zip` |

## 12. Open items before submission

- Add one contribution paragraph per member in that member's own words.
- Finalize the responsible-use and AI-tool declaration with every tool and purpose.
- Prepare a five-minute live demonstration using a permitted non-test input and a two-minute backup recording.
- Verify that every prose number in the final report also appears in a table or figure.
- Include every configuration and LR sweep in the report appendix.
