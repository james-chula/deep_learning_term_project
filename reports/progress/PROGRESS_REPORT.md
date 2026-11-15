# Blood Cell Classification with ResNet-18: Progress Report

**Course:** 2102666 Fundamentals of Deep Learning and Applications  
**Team:** Kaung Min Khant (6872011721); Padamyar Khin (6872054721)  
**Route:** A — Track 1, image classification by transfer learning  
**Status:** 14 November 2026 · **Submission:** 16 November 2026, 13:00 Asia/Bangkok

## 1. Problem and milestone status

We classify color microscope images into eight BloodMNIST blood-cell categories. The intended users are learners and researchers studying transfer learning under limited labels; a wrong prediction can confuse morphologically similar cells, so this pilot is **not a clinical diagnostic system**. We prioritize macro-F1, per-class precision/recall, and one-vs-rest (OvR) ROC-AUC rather than accuracy alone.

| Progress requirement | Status on 14 November 2026 | Evidence / gap |
|---|---|---|
| Data loaded and fixed split with counts | Complete | Official 11,959/1,712/3,421 train/validation/test split; fixed 1% manifest (120 images) |
| Two baselines with numbers | Complete at 1% | Majority and frozen ResNet-18 linear probe |
| First deep result and curves | Complete at 1% | Full fine-tuning; two learning-curve figures |
| Proposal feedback: 1% versus 100% | **Incomplete / main risk** | Only 1% is complete; no 100% result is claimed |
| Test protection | Complete for current runs | Validation only; artifacts record `test_evaluated: false` |

## 2. Data, licence, split, and methods

BloodMNIST (MedMNIST v2) contains 17,092 RGB images derived from the peripheral blood-cell image collection of Acevedo et al. [1,2]. MedMNIST states that BloodMNIST is distributed under **CC BY 4.0**, permitting reuse with attribution [3]. We retain the official split: 11,959 training, 1,712 validation, and 3,421 locked test images. The active workflow loads only training and validation data. Official 28×28 images are resized once to 224×224. A versioned, class-stratified 1% training manifest contains 120 images selected with seed 2026.

| Class | Full train n (%) | Fixed 1% n (%) | Validation n (%) |
|---|---:|---:|---:|
| Basophil | 852 (7.12) | 9 (7.50) | 122 (7.13) |
| Eosinophil | 2,181 (18.24) | 22 (18.33) | 312 (18.22) |
| Erythroblast | 1,085 (9.07) | 11 (9.17) | 155 (9.05) |
| Immature granulocytes | 2,026 (16.94) | 20 (16.67) | 290 (16.94) |
| Lymphocyte | 849 (7.10) | 9 (7.50) | 122 (7.13) |
| Monocyte | 993 (8.30) | 10 (8.33) | 143 (8.35) |
| Neutrophil | 2,330 (19.48) | 23 (19.17) | 333 (19.45) |
| Platelet | 1,643 (13.74) | 16 (13.33) | 235 (13.73) |
| **Total** | **11,959** | **120** | **1,712** |

The trivial baseline predicts the selected-training majority class (neutrophil). The simple baseline freezes an ImageNet-pretrained ResNet-18 and trains its eight-class linear head. The first deep model fine-tunes all parameters of the same pretrained architecture. ResNet-18 provides a standard, affordable Track 1 transfer-learning backbone; cross-entropy matches the mutually exclusive labels. All neural pilots use 10 epochs, batch size 64, learning rate 0.001, weight decay 0.0001, image size 224, and seed 2026. Checkpoints are selected only by validation macro-F1.

<div class="page-break"></div>

## 3. First validation results

All metrics use the same 1,712-image validation set; its class prevalence is shown above and beside the class-level metrics below. These are **single-seed pilot results**, not mean-and-spread estimates.

| Method (fixed 1% train) | Accuracy | Macro-F1 | Macro OvR AUC | Best epoch | CPU runtime |
|---|---:|---:|---:|---:|---:|
| Majority class | 0.1945 | 0.0407 | 0.5000 | — | 6.5 s |
| Frozen ResNet-18 linear probe | 0.3458 | 0.2357 | 0.6894 | 10 | 31.4 min |
| ResNet-18 full fine-tuning | **0.7477** | **0.6975** | **0.9695** | 10 | 30.1 min |

For this fixed subset and seed, fine-tuning improves macro-F1 by 0.4618 over the frozen probe and by 0.6568 over the majority baseline. This supports continued study of representation adaptation under scarce labels, but it does **not** yet establish a general advantage: the 100% arm, random initialization, independent learning-rate selection, and seed spread are unfinished. Because both learned models selected epoch 10, the configured horizon may also truncate further improvement.

**Fine-tuned model: validation class metrics.** Prevalence is validation support / 1,712.

| Class | Prevalence | Precision | Recall |
|---|---:|---:|---:|
| Basophil | 122 (7.13%) | 0.4667 | 0.8033 |
| Eosinophil | 312 (18.22%) | 0.7281 | 0.9872 |
| Erythroblast | 155 (9.05%) | 0.8675 | 0.8452 |
| Immature granulocytes | 290 (16.94%) | 0.7456 | 0.2931 |
| Lymphocyte | 122 (7.13%) | 0.8649 | 0.2623 |
| Monocyte | 143 (8.35%) | 0.4979 | 0.8252 |
| Neutrophil | 333 (19.45%) | 0.9109 | 0.8288 |
| Platelet | 235 (13.73%) | 0.9789 | 0.9872 |

Recall varies sharply: lymphocytes (0.2623) and immature granulocytes (0.2931) are frequently missed, despite high recall for eosinophils and platelets (both about 0.987). This class-level disparity is masked by aggregate accuracy and requires confusion-matrix/error analysis before final claims.

<div class="figure-row">
<figure><img src="assets/linear_probe_learning_curves.png"><figcaption><b>Figure 1.</b> Frozen linear-probe curves (10 epochs). Validation macro-F1 selects the checkpoint.</figcaption></figure>
<figure><img src="assets/finetune_learning_curves.png"><figcaption><b>Figure 2.</b> Full fine-tuning curves (10 epochs). Validation macro-F1 selects the checkpoint.</figcaption></figure>
</div>

<div class="page-break"></div>

## 4. Proposal-to-progress changes, blockers, and recovery

| Proposal / feedback item | Completed or changed | Reason / consequence |
|---|---|---|
| Limited-data transfer question | Fixed stratified 1% manifest created; 100% retained as required comparator | Implements instructor feedback, but the missing 100% result is the principal progress-report risk |
| 20 epochs, batch size 32 | Pilot uses 10 epochs, batch size 64 | Obtained first numbers within available compute; final fair matrix must lock one reviewed budget |
| Free Colab T4 | Current evidence ran on CPU | Metrics are valid pilot evidence, but runtime does not demonstrate the required T4 reproducibility or under-two-hour budget |
| Test read once after choices freeze | Provider has no active test-loading path | Current report is validation-only; no test result exists |

| Blocker / risk | Owner | Dated recovery action |
|---|---|---|
| **100% arm absent (main instructor-feedback risk)** | Training Engineer; Project Lead verifies evidence | By **23 November 2026**, run 100% linear probe, full fine-tuning, and random-init arms on the same validation protocol |
| CPU rather than planned Colab T4 | Project Lead coordinates approved Colab execution | By **23 November 2026**, rerun pinned configs on a confirmed T4 and record device/runtime provenance |
| One seed; no spread | Training Engineer / Experiment Coordinator | By **30 November 2026**, complete at least three seeds for main-table arms and report mean and spread |
| LR fairness, random-init, augmentation incomplete | Experiment Coordinator | By **30 November 2026**, finish equal-budget LR selection and best-method augmentation ablation before model freeze |
| Final test still locked | Project Lead alone authorizes | After choices freeze by **30 November 2026**, permit one final test reading; otherwise report validation only |

## 5. Reproducibility, responsible use, and remaining plan

> **Reproducibility box.** All three batch IDs (`majority-1pct`, `linear-probe-1pct`, `finetune-1pct`) succeeded at source commit `8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3`. Evidence records CPU; Python 3.13.18; PyTorch 2.14.1+cpu; torchvision 0.29.1+cpu; MedMNIST 3.0.2; ImageNet-1K V1 weights; seed 2026; and `test_evaluated: false`. Audit-manifest SHA-256: `a3c2898bfbd24e3c1867724cd8ad52cfdd8f7768771b18cc345ea4f11389d76f`; source archive: `062023e186f537e26b3c21ea3b2614ddfc475e8a14825dfd20663bbb7e37bddc`; fixed subset: `11d34a47d4a048a954b3ade270e5abda003f181237b24d34e07fe974ef9c035d`; batch results: `abe803605171d9552c60f16a1af2d4e8908995c4f41a4d9c9819077b969244f6`. Version-controlled evidence is under `artifacts/progress_1pct/`; report figures are under `reports/progress/assets/`.

**Responsible use and AI declaration.** BloodMNIST is used for attributed educational research under CC BY 4.0 [3]. The model must not guide diagnosis or patient care: class-specific misses could disproportionately affect cases resembling lymphocytes or immature granulocytes, and this curated benchmark does not establish clinical validity. Generative-AI assistants were used for code/documentation review and drafting support; the team remains responsible for checking code, provenance, calculations, citations, and every reported claim. No AI-generated or copied experiment result is included.

| Absolute date | Remaining work / completion criterion |
|---|---|
| **16 November 2026, 13:00** | Submit this 2–3-page report with verified counts, baseline/deep numbers, curves, limitations, and explicit 100% gap |
| **23 November 2026** | Complete the 1%/100% controlled arms on T4 with unique config IDs and explicit failed-run reporting; start multi-seed runs |
| **30 November 2026** | Finish three-seed mean/spread and augmentation ablation; complete error analysis; freeze choices; only then seek one test authorization |
| **7 December 2026** | Submit final report/repository and demonstrate the pinned headline model |

## References

[1] J. Yang et al., “MedMNIST v2—A large-scale lightweight benchmark for 2D and 3D biomedical image classification,” *Scientific Data*, 10, 41, 2023.  
[2] A. Acevedo et al., “A dataset of microscopic peripheral blood cell images for development of automatic recognition systems,” *Data in Brief*, 30, 105474, 2020.  
[3] MedMNIST, “MedMNIST dataset licence,” GitHub repository README, accessed 14 November 2026, https://github.com/MedMNIST/MedMNIST.
