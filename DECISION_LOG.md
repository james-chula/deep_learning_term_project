# Decision log

## 3 December 2026 — one-time Stage D test evaluation authorized

The Project Lead explicitly authorized one final test evaluation of the frozen headline condition under authorization ID `stage-d-2026-12-03-001`. The authorized inputs are exactly the three existing validation-selected Stage C `best_model.pt` checkpoints for seeds 42, 123, and 2026; their source archive and checkpoint SHA-256 digests are pinned in `docs/final_test_authorization.json`. No retraining, retuning, checkpoint replacement, setting change, or rerun after observing results is permitted. Completed validation evidence remains immutable and validation-only.

The repository policy was narrowly revised to permit an isolated authorization-specific Stage D loader while leaving ordinary training and model selection validation-only. The sole Colab notebook now provides the final path; no test data have yet been constructed.

## 13 November 2026, 11:34 Asia/Bangkok — first fine-tuning simplification

A root-level procedural fine-tuning workflow was introduced to replace a framework-style launcher. It established a thin Colab launcher, validation macro-F1 checkpoint selection, provenance capture, and a locked test policy.

## 13 November 2026, 13:12 Asia/Bangkok — simplify all workflows and remove unnecessary files

Authorized scope expanded to majority-class baseline, frozen ResNet-18 linear-probe baseline, and fine-tuning. The required outcome is one small modular `.py` workflow, a thin GitHub-imported Colab launcher, no test usage, and removal of obsolete code only after replacement verification.

Retention requirements: keep project state, this decision log, Colab reproducibility instructions, fixed data/subset audit records, baseline and fine-tuning descriptions, and validation-only/locked-test safeguards. A deletion is acceptable only when the item is unreferenced by the active launcher/config/modules and is not the sole provenance, reproducibility, artifact-interpretation, or safeguard record.

## 13 November 2026, 13:19 Asia/Bangkok — accept consolidated design pending final pin confirmation

Accepted design: one `CONFIG["mode"]` selects `majority`, `linear_probe`, or `finetune`; `CONFIG["use_fixed_1pct_subset"]` selects the required training-data condition. `True` uses the versioned fixed 1% membership (`splits/bloodmnist_train_1pct_seed2026.npz`, 120 examples, seed 2026); `False` uses the complete official training split. Both conditions use the same full official validation split and validation macro-F1 for neural checkpoint selection.

All modes use one audited official train/validation provider. The active execution input is the official 28×28 archive, then a single deterministic resize to 224×224; any separately distributed 224px archive checksum is reference-only. The test split has no active loading path and all run evidence records `test_evaluated: false`. No experiment result is implied by implementation or static verification.

## 13 November 2026, 14:00 Asia/Bangkok — documentation reconciliation after simplification

README and project state were reconciled to document the 1% versus 100% comparison, active archive/checksum policy, thin-notebook boundary, evidence schema, and result-reporting requirements. At this time no Colab T4 experiment evidence exists. The Project Lead must confirm the final pushed source commit and exact Colab pin before any execution; prior stable-base/provider/launcher references remain provenance, not authorization to run a later consolidated workflow.

## 13 November 2026, 14:10 Asia/Bangkok - provider returns ProviderDatasets

The shared provider build_provider_datasets(*, audit_manifest_path, image_size, train_transform, val_transform, subset_manifest_path=None) now returns the frozen dataclass ProviderDatasets(train, val, metadata), exported from bloodmnist_baselines, matching the canonical contract Project Lead reported for SHA 8a637d34017bce6311225b82fd5d3a6563d7dd26. Root data.py uses attribute access. Subset validation is one private train-only helper; no test constructor or option exists. Static checks only; no experiment and no Git action.

## 13 November 2026, 14:11 Asia/Bangkok — defer controlled-matrix interface

User approved deferral of the controlled-matrix interface: augmentation on/off, learning-rate candidate/stage, seed-role, and expanded comparable-condition metadata are not included in this stabilization push. The existing committed configuration still documents the 1% versus 100% data-fraction selection. No controlled-matrix run is authorized until the deferred controls and evidence contract are implemented and reviewed.


## 13 November 2026, 14:40 Asia/Bangkok — narrowly normalize provider class-label whitespace

The audit/provider class mapping comparison may ignore repeated whitespace and whitespace immediately before an opening parenthesis. Class IDs and all semantic label text remain strict. This addresses the MedMNIST 3.0.2 class-3 formatting difference without changing the audited artifact or weakening provenance validation.

## 13 November 2026, 15:37 Asia/Bangkok — audit manifest owns fixed-subset path

The fixed 1% subset path is resolved from the audit manifest subset_manifest field. config.py no longer duplicates it. A compatibility override, if supplied programmatically, must equal the audited path or execution fails. This removes divergent sources of truth while preserving strict no-fallback behavior.

## 30 November 2026 — clarify notebook as experiment composer

The Colab notebook is intentionally an interactive experiment composer, not merely a thin launcher. It owns reviewed-source setup, validated identified batches, stage sequencing, previews, status and failure isolation, and evidence downloads. It must continue to call the modular Python APIs for safety-critical dataset construction, models, training/validation, metrics, selected-checkpoint evaluation, diagnostics, and evidence rules.

## 2 December 2026 — notebook becomes sole execution interface

CLI support was dropped. `notebooks/colab_run.ipynb` is the sole execution interface, while `run_experiment.py` only exports shared workflow APIs. The former `main()` and `__main__` entry point were removed.

## 2 December 2026 — use latest repository version in Colab

At the user's direction, the notebook no longer requires a fixed 40-character commit pin and no longer compares the runtime commit against an expected commit. A fresh setup clones the latest default-branch version. The resolved commit remains recorded in run evidence as passive provenance.

## 2 December 2026 — Stage A learning rates selected

All 20 Stage A runs succeeded and passed archive, evidence, provenance, configuration, and locked-test checks. Validation macro-F1 selected the following LRs independently: linear probe 1%/100% = 0.01/0.01; fine-tuning 1%/100% = 0.001/0.0001; scratch 1%/100% = 0.001/0.0001. No exact tie occurred. These six choices are frozen for Stage B. The matching seed-2026 Stage A runs will be reused, and Stage B adds only seeds 42 and 123.

## 3 December 2026 — Stage B selects fine-tuning for augmentation

All 12 Stage B runs succeeded and passed evidence checks. At 100% data, three-seed mean validation macro-F1 ± sample SD was 0.856744 ± 0.001036 for linear probe, 0.971710 ± 0.002340 for fine-tuning, and 0.966626 ± 0.004522 for scratch. Fine-tuning is selected for Stage C by the highest mean; no tie-break was required. Stage C gives 100%-data augmented fine-tuning an independent seed-2026 sweep over the proposal-prespecified LRs 0.00001, 0.0001, and 0.001.

## 3 December 2026 — Stage C augmented learning rate selected

All three augmentation-selection runs succeeded and passed archive, configuration, evidence, selected-checkpoint, validation-output, and locked-test checks. Seed-2026 validation macro-F1 was 0.967402 at LR 0.00001, 0.980133 at LR 0.0001, and 0.980249 at LR 0.001. LR 0.001 is selected by the highest macro-F1. The result was not an exact tie, so the lower-LR tie-break was not used. The choice is frozen for augmented confirmation; seeds 42 and 123 will be run and the selected seed-2026 result reused.

## 3 December 2026 — validation headline frozen after Stage C

Both augmented confirmation runs succeeded and passed evidence checks. Across seeds 42, 123, and 2026, proposal augmentation achieved validation macro-F1 0.980110 ± 0.000557, versus 0.971710 ± 0.002340 without augmentation. The frozen validation headline is therefore 100%-data ImageNet-initialized fine-tuning with proposal augmentation, LR 0.001, 20 epochs, batch size 64, weight decay 0.0001, and checkpoint selection solely by validation macro-F1. Test evaluation remains locked and not authorized.
