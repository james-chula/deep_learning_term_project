# Report and reproducibility status

**Last updated:** 15 November 2026, 00:40 Asia/Bangkok  
**Current evidence commit:** `8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3`  
**Working branch / expected documentation commit:** Project Lead to determine; no Git action performed by Report & Reproducibility Lead.

## Current status

The authoritative report is maintained in `reports/progress/PROGRESS_REPORT.tex`, with reproducible Tectonic instructions in `reports/progress/BUILD_LATEX.md`. The compiled `reports/progress/PROGRESS_REPORT.pdf` is exactly three A4 pages.

The report now includes the verified 1%-versus-100% validation comparison. The 100% condition uses all 11,959 training images, the same 1,712-image validation split, seed 2026, 10 epochs for trained models, commit `8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3`. The reported 100% validation metrics are: majority 0.194509 accuracy / 0.040709 macro-F1 / 0.500000 macro OvR AUROC; frozen probe 0.870911 / 0.850966 / 0.985023; fine-tuning 0.974883 / 0.973541 / 0.999338. Both trained 100% models select epoch 10. The test split was locked and not loaded.

The previous claim that the 100% condition was missing has been removed. Remaining limitations are single-seed evidence, unfinished random-initialization and augmentation comparisons, learning-rate fairness work, and epoch-10 boundary selections. Metrics interpretation remains cautious and validation-only.

## Verified evidence and presentation

- Fixed 1% evidence root: `artifacts/progress_1pct/`; fixed manifest has 120 samples.
- Source commit for both scales: `8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3`.
- 1% evidence: validation-only, seed 2026, test locked/not loaded.
- 100% evidence: validation-only, seed 2026, train n=11,959, validation n=1,712, test locked/not loaded.
- Figure assets remain `reports/progress/assets/linear_probe_learning_curves.png` and `reports/progress/assets/finetune_learning_curves.png`; captions now identify them as 1% curves.
- The report retains normal text proportions, sequential full-width Section 2, separate metrics justification, concise full-width Changes Since Proposal, licence/permitted use, responsible-use/AI declaration, and no Reproducibility Record.

## LaTeX verification

- Tectonic compilation succeeds.
- Output: 3 pages, A4 (595.28 x 841.89 points).
- Log contains no overfull or underfull box warning.
- Extracted-text checks confirm the 1%-versus-100% heading, 100% headline values, explicit validation-only/test-lock wording, and Changes Since Proposal.
- All three pages were rendered to PNG at 150 dpi and visually inspected. Strict final visual QA passed every page: no clipping, overlap, distorted typography, forced word break, malformed reference, unreadable table, or blocking page-balance issue.

## Submission dependencies

1. Project Lead performs final acceptance and Git review/commit.
2. Multi-seed, random-initialization, learning-rate fairness, augmentation, and longer-horizon work remain pending.
3. Final test evaluation remains prohibited until validation choices are frozen and Project Lead gives separate authorization.

## Delivery preference

For report review, provide only the PDF compiled from the maintained `.tex` source. Do not send `.tex` or build files unless explicitly requested. Maintain source and build documentation internally.

## Safeguards

No test-set result is present or authorized. All report numbers are explicitly validation-only. Final test evaluation remains prohibited until validation choices are frozen and Project Lead gives separate authorization.
