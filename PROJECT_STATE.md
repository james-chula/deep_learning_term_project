# Project state

**Last updated:** 4 December 2026
**Project:** BloodMNIST Deep Learning Term Project
**Execution status:** The controlled validation study, artifact-driven analysis, and final Stage D evaluation are complete. The frozen headline is 100%-data ImageNet ResNet-18 fine-tuning with proposal augmentation, LR 0.001, weight decay 0.0001, 20 epochs, batch size 64, and seeds 42/123/2026. Its final-test accuracy is 0.975641 ± 0.001786, macro-F1 is 0.974205 ± 0.001959, and macro OvR ROC-AUC is 0.998838 ± 0.000123.

## Current approved implementation

A single procedural training and validation workflow supports:

- `majority` baseline;
- `linear_probe` (ImageNet-pretrained ResNet-18, frozen backbone, trainable final layer);
- `finetune` (ImageNet-pretrained ResNet-18, all layers trainable).

Active experiment implementation is root `config.py`, `data.py`, `model.py`, `train.py`, and `run_experiment.py`, with one provider at `src/bloodmnist_baselines/data.py`. `notebooks/colab_run.ipynb` is the sole training, validation, and final-evaluation interface: it validates identified batch overrides and sequences the shared modular APIs for previews, execution, diagnostics, failure reporting, and evidence downloads. `run_experiment.py` exports shared APIs and has no CLI entry point. The separate `notebooks/run_demo.ipynb` and `demo.py` provide verified single-image inference with the frozen seed-123 checkpoint and a deterministic, label-hidden official-validation gallery. They keep the test split locked, perform no training or checkpoint selection, and create no experiment evidence.

The canonical shared provider API is:

```python
build_provider_datasets(
    *, audit_manifest_path, image_size, train_transform, val_transform,
    subset_manifest_path=None,
) -> ProviderDatasets(train, val, metadata)
```

The provider is exported from `bloodmnist_baselines`; consumers use the returned
attributes (`datasets.train`, `datasets.val`, `datasets.metadata`), not dictionary
access. The Project Lead reported canonical code SHA
`8a637d34017bce6311225b82fd5d3a6563d7dd26`; this working-tree alignment has not
been an experiment and awaits Lead Git review.

## Safety contract

- Ordinary training and model-selection workflows construct only official training and validation splits; the isolated completed Stage D path constructed the official test split for frozen-checkpoint inference.
- Official 28×28 images are resized once to 224×224 in active transforms.
- Fixed 1% membership is `splits/bloodmnist_train_1pct_seed2026.npz`, seed 2026; it is train-only and failures do not fall back to full training.
- Validation and Stage D inference do not update weights.
- Neural checkpoints are selected by validation macro-F1 only.
- Validation run evidence retains `test_evaluated: false`; separate Stage D evidence records `test_evaluated: true`, `training_performed: false`, and `checkpoint_selection_performed: false`.

## Git / Colab status

- Stabilization source commit pushed to `origin/main`: `cbfc3d741cb00eb9eccd568a09aa60e789f37646`.
- The early notebook pin was `cbfc3d741cb00eb9eccd568a09aa60e789f37646`, the pushed source commit containing the reviewed provider, checkpoint-metrics, documentation, and safety changes.
- This follow-up pin commit documents the source pin; it does not change execution code beyond the launcher value.
- Repository remote: `git@github.com:james-chula/deep_learning_term_project.git`.
- Only Project Lead performs Git commits/pushes/pulls.

## Documentation and evidence

- Workflow: `SIMPLIFIED_WORKFLOW.md`.
- Decisions: `DECISION_LOG.md`.
- Future Colab evidence: `outputs/<timestamp>_<run-name>_<mode>/` with metadata, configuration, metrics, summary, and neural checkpoints/history/curve where applicable.

## Migration / removal

Removed as obsolete after active replacement: old separate baseline runner, metric module, baseline YAML config, duplicate/stale Colab notebooks, staged training framework, local data-audit notebook, old provider/interface documents, Nix/local Jupyter scaffolding, stale status/tracker/report templates, and generated caches. Required audit manifest, fixed subset manifest, proposal/schedule documents, source requirements, and active documentation are retained.

## Blocker and next action

**Deferred by user on 13 November 2026, 14:11 Asia/Bangkok:** controlled-matrix controls (augmentation toggle, LR-candidate/stage fields, seed-role fields, and expanded condition metadata) are deferred. They are required before controlled-matrix analysis, but are outside this stabilization/push.

**Blocker:** no Colab T4 execution authorization for the final Lead-reviewed pinned commit.
**Owner:** Project Lead for Git/pin; user for explicit execution approval.
**Next action:** Project Lead pushes the follow-up launcher-pin commit, then waits for explicit user authorization before any Colab T4 run. No Colab run is authorized by this Git action alone.


## 13 November 2026, 14:40 Asia/Bangkok — Colab audit-validation correction

The first Colab launch at source cbfc3d741cb00eb9eccd568a09aa60e789f37646 stopped before dataset construction because the audit artifact has a space before the class-3 parenthesis while MedMNIST 3.0.2 does not. Validation now canonicalizes only repeated whitespace and whitespace immediately before an opening parenthesis while retaining exact class-ID and semantic-label checks. Focused tests cover cosmetic whitespace, meaningful changes, swapped assignments, missing IDs, and non-string labels. Static suite: 10 tests passed. No dataset was loaded and no experiment ran during this correction. The corrected source commit is ba769bfb4aad80ad7ab0c0e54451b2516e99ab81; the launcher is pinned to it.

- Corrected source commit: ba769bfb4aad80ad7ab0c0e54451b2516e99ab81. The Colab launcher is pinned to this correction.

## 13 November 2026, 14:45 Asia/Bangkok — MedMNIST root creation correction

A Colab launch exposed that MedMNIST 3.0.2 requires its configured root directory to exist before dataset initialization. The provider now creates MEDMNIST_DATA_ROOT (default .data/medmnist) with parent directories before constructing train or validation datasets. A regression check enforces this ordering. No dataset or experiment was run for this correction. Corrected source commit: a7a4cd2ea490416374b95fb6301a129b5f190803. The Colab launcher is pinned to this source commit.

## 13 November 2026, 15:37 Asia/Bangkok — subset path source consolidated

The user pushed notebook entry-point update eb45400958b1ec185d02821155b75426f5ac239e. The fixed 1% subset path now comes from audit_manifest.json rather than a duplicate config.py value; any programmatic override must match. Static suite: 12 tests passed with PYTHONPATH=src. No dataset was loaded and no experiment ran. Source commit: 3e9d6ee25fcee2f26c5157568a5ced807da42b04. The Colab launcher is pinned to this source commit.

## 13 November 2026, 18:05 Asia/Bangkok — Colab checkout and data-root isolation

The Colab launcher now removes any stale /content/project directory before cloning and sets MEDMNIST_DATA_ROOT=/content/medmnist for the entry-point process. BloodMNIST data therefore resides outside the repository checkout under /content, while repository deletion/reclone does not target the dataset directory. Notebook structure and command assertions passed; no dataset was downloaded and no experiment ran. Source commit: b34cc5ed882b3d059d53465bbd9f72e8572af175. The launcher is pinned to this source commit; the following documentation-only commit publishes the pin.


## 13 November 2026, 20:40 Asia/Bangkok — stage-by-stage progress-report notebook

The Colab notebook now exposes runtime/provenance, configuration, data audit and samples, model/setup inspection, training, curves, explicit best-checkpoint reload and validation, confusion matrices, per-class metrics, misclassification examples, and evidence ZIP export as separate stages while reusing modular Python APIs. The CLI remains supported. Test loading remains absent. Adversarial review found no correctness blocker; 13/13 static unit tests passed and active Python compiled. Reviewed workflow source commit: 23f9f15f6020720b1320ba1c69dd8b0137eed814. The notebook is pinned to that source. Pin-publication commit: fe859e7. No experiment ran on the Team Computer.

## 13 November 2026, 21:13 Asia/Bangkok — concise plot label alias

Added `display_class_name()` to modular Python and updated the notebook sample visualization to use it. Class ID 3 is displayed as `immature granulocytes`; canonical audit/metric class names remain unchanged. Static suite: 14 tests passed; Python compilation and notebook JSON validation passed. No experiment ran on the Team Computer. Source commit: `6b71dff8ea41fb599cc33497de88c56700900881`; launcher pin commit: `f72c850d96c1f43197f548d41db3f4936b23306f`.


## 13 November 2026, 21:24 Asia/Bangkok — safe Colab reclone working directory

Added the Colab content-directory change before removing and cloning the project checkout, preventing stale-current-directory failures when the setup cell is rerun from inside the prior checkout. Notebook structure check and diff check passed. No experiment ran. Launcher fix commit: ff691e9c.


## 14 November 2026, 09:02 Asia/Bangkok — resilient Colab imports after reclone

Updated the Colab configuration cell to remove stale project paths, clear Python importer-cache entries for /content/project and /content/project/src, invalidate import caches, and discard a stale config module before import. The cell now also fails early if /content/project/config.py is absent. This addresses intermittent ModuleNotFoundError after deleting and recreating the checkout at the same path in a live Colab kernel. Notebook JSON validation and diff checks passed. No experiment ran. Expected commit: pending this Git operation.


## 14 November 2026, 10:51 Asia/Bangkok — identified multi-run Colab batch

The Colab experiment composer now accepts a validated `RUN_CONFIGS` list whose entries contain a unique notebook run ID and repository-config overrides. A fresh copy of repository defaults is applied for each run to prevent cross-run leakage. Notebook-only orchestration functions repeat the existing modular data/model/training/evaluation APIs sequentially. Per-run exceptions are recorded with the run ID, error type, message, and traceback; the batch continues with later runs and prints a final status list plus explicit failed IDs. Successful runs retain independent evidence ZIPs and are collected with `batch_results.json` in a batch ZIP. Duplicate IDs/run names, unknown config keys, and invalid modes fail before execution. Static suite: 14 tests passed; notebook JSON validation passed. No dataset or experiment was run on the Team Computer. Batch workflow source commit: c5403123596a61f1f4d12dddccbb204124a064d8. The launcher is pinned to this source commit; the following documentation/pin commit publishes it.

## 14 November 2026, 11:15 Asia/Bangkok — Selectable CPU/T4 batch device

The Colab notebook now exposes a single `USE_GPU` flag. `True` requires and uses an NVIDIA T4; `False` runs the full batch on CPU without requiring CUDA. Every run records `compute_device`; CPU runs record `gpu: null`. Batch continuation/failure reporting and archives are unchanged. Edited notebook JSON/cells and diff checks passed; the repository environment lacked pytest, so the existing static suite was not rerun. No dataset or experiment ran on the Team Computer. Workflow source commit: `8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3`; launcher pinned to that source in the following publication commit.


## 14 November 2026, 13:33 Asia/Bangkok — verified 1% pilot evidence and progress report

Validated three independent evidence ZIPs plus `batch_results.json`; all archives passed integrity checks and all batch entries succeeded. On the fixed 1% subset (120 training examples, seed 2026) and full validation split (1,712), majority / frozen linear probe / full fine-tuning achieved macro-F1 0.040709 / 0.235684 / 0.697500, accuracy 0.194509 / 0.345794 / 0.747664, and macro OvR ROC-AUC 0.500000 / 0.689351 / 0.969485. Test remained locked and not loaded. Evidence records source commit `8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3` and CPU execution.

Progress report draft: `reports/progress/PROGRESS_REPORT.md`; compact version-controlled evidence: `artifacts/progress_1pct/`; figures: `reports/progress/assets/`. Full checkpoints and uploaded ZIPs remain outside Git.

**Decision:** treat current results as single-seed validation pilot evidence, not final comparison results.
**Blockers:** CPU/T4 provenance mismatch; random-initialization arm, 100% condition, independent learning-rate selection, three-seed mean/spread, and augmentation ablation remain incomplete.
**Owners:** Training Engineer for T4 execution pipeline and runs; Experiment Coordinator for matrix/aggregation; Report Lead for report/evidence documentation; Project Lead for Git and timeline.
**Next action:** review and submit progress report by 16 November 2026, 13:00 Asia/Bangkok; then complete controlled T4 matrix by 23–30 November.
**Expected/current commit:** experiment evidence expects `8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3`; repository HEAD before this report commit was `4faaac0`.


## 15 November 2026, 15:30 Asia/Bangkok — progress report approved

The user approved reports/progress/PROGRESS_REPORT.pdf for use. The authoritative 1% evidence is the Tesla T4 rerun batch supplied on 15 November 2026: majority runtime 51.63109230995178 s, linear-probe runtime 47.03819298744202 s, and fine-tuning runtime 47.98152279853821 s. The approved report compares these with the verified 100% runtimes of 78.00701642036438 s, 270.591810464859 s, and 440.0883593559265 s, respectively. The report retains both class-metric tables and all four learning-curve figures.

**Decision:** use the current compiled PDF as the approved progress report. Supersede the earlier 1% pilot evidence and runtime interpretation with the Tesla T4 rerun artifacts.
**Artifacts/evidence:** authoritative uploaded 1% batch_results.json plus three run ZIPs (majority, linear probe, fine-tune); maintained report source and compiled PDF under reports/progress/. Large ZIP/checkpoint artifacts remain outside Git.
**Owners/next actions:** Project Lead maintains Git and project state; Experiment Coordinator owns later controlled comparisons; Report Lead owns future report revisions.
**Due date:** progress report approved before the 16 November 2026, 13:00 Asia/Bangkok deadline.
**Expected/current commit:** run evidence records source commit 8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3; repository state publication commit to be recorded after commit.

## 30 November 2026 — final controlled protocol prepared

The final validation protocol is frozen in `docs/FINAL_EXPERIMENT_PROTOCOL.md`: 20 epochs; independent prespecified LR sweeps; linear probe, fine-tuning, and random-initialization strategies at fixed 1% and full 100% training data; seeds 42/123/2026 for selected configurations; and a 100%-data augmentation ablation for the best validation strategy. The notebook composer generates the first batch of 18 neural LR-selection runs plus two deterministic majority baselines. Configuration/evidence now records condition, stage, seed role, data scale, augmentation, and model initialization. The test split remains locked and is not part of this implementation stage.

**Next action:** Project Lead reviews and publishes the intended latest repository version, then runs the generated LR-selection batch on a Colab T4. No LR may be selected and no confirmation matrix may be generated until that evidence is validated.

## 2 December 2026 — Stage A continuation handoff recorded

`docs/EXPERIMENT_STAGE_HANDOFF.md` records the 20-run Stage A batch, evidence-completion checks, six independent LR decisions, 12-run Stage B confirmation matrix, later five-run augmentation stage, and final final test gate. Stage A decisions were subsequently filled after complete evidence validation.

## 2 December 2026 — latest-version Colab setup

The fixed commit pin and commit-equality execution checks were removed from the notebook at the user's direction. Each fresh Colab setup now clones the latest repository default-branch version. Runs continue to record the resolved `git_commit` in evidence for traceability, but commit identity no longer blocks execution.

## 2 December 2026 — post-run analysis outputs expanded

Every run now saves `validation_outputs.npz` plus `validation_outputs_manifest.json`. The artifact intentionally contains only source arrays needed for later analysis: deterministic validation sample positions, labels, predictions, probabilities, and canonical/display class names. Derived values such as mistakes, confusion matrices, confidence, entropy, rankings, support, prevalence, and metrics are regenerated later rather than duplicated. Neural outputs come from reloading `best_model.pt`. Diagnostic figures consistently use concise display aliases, while canonical audited names remain in evidence. Validation images are reconstructable from saved positions and the deterministic audited validation dataset, so they are not redundantly copied into every run archive.

## 2 December 2026 — Stage A completed and Stage B configured

All 20 Stage A runs succeeded on Tesla T4 at recorded source commit `916a73abdc6a07742626f711580baf6032bd6974`; all individual archives and required evidence checks passed. Selected LRs are linear probe 1%/100% = 0.01/0.01, fine-tuning 1%/100% = 0.001/0.0001, and scratch 1%/100% = 0.001/0.0001. The notebook preserves Stage A in `RUN_CONFIGS_STAGE_A`, defines the 12 seed-42/123 confirmation runs in `RUN_CONFIGS_STAGE_B`, and reuses matching seed-2026 Stage A results for three-seed aggregation.

## 3 December 2026 — Stage B completed; Stage C selection configured

All 12 Stage B runs succeeded on Tesla T4 and passed required evidence checks. Fine-tuning won the frozen 100%-data strategy selection with three-seed validation macro-F1 0.971710 ± 0.002340, versus scratch 0.966626 ± 0.004522 and linear probe 0.856744 ± 0.001036. The notebook preserves Stage B and the three 100%-data augmented fine-tuning LR-selection runs.

## 3 December 2026 — Stage C LR selected; confirmation configured

All three proposal-augmentation LR-selection runs succeeded on Tesla T4 and passed archive, controlled-configuration, evidence, selected-checkpoint, validation-output schema, and locked-test checks. Seed-2026 validation macro-F1 was 0.967402 at LR 0.00001, 0.980133 at LR 0.0001, and 0.980249 at LR 0.001. LR 0.001 was frozen as the augmented LR by the highest macro-F1; no exact tie occurred.

## 3 December 2026 — validation complete; headline frozen

Both Stage C confirmation runs succeeded on Tesla T4 and passed required checks. Combining them with the selected seed-2026 run gives proposal augmentation accuracy 0.981503 ± 0.000674, macro-F1 0.980110 ± 0.000557, and macro OvR ROC-AUC 0.999440 ± 0.000124. This exceeds the no-augmentation macro-F1 of 0.971710 ± 0.002340. The frozen validation headline is 100%-data fine-tuning with proposal augmentation and LR 0.001. Every validation matrix remains in the notebook, but `ACTIVE_RUN_CONFIGS` is empty. At that point Stage D remained blocked pending the frozen final-test decision; the later the final-test plan is recorded below.

## 3 December 2026 — artifact-driven validation analysis added

The sole Colab notebook now includes validation-evidence import, fail-closed archive/schema/metric checks, seven-condition three-seed aggregation, headline per-class metrics with prevalence, pooled descriptive confusion matrices, confidence/error analysis, and a separate downloadable analysis package. Shared derivation lives in `run_experiment.py`; original run ZIPs remain immutable. A local integration run over all 37 controlled archives reproduced the recorded aggregates and generated the expected CSV/PNG/JSON package without training or test access.

## 3 December 2026 — validation findings synthesized

The received `runs/validation-analysis.zip` passed integrity and locked-test checks and was extracted under `runs/validation-analysis/`. `reports/final/VALIDATION_FINDINGS.md` now provides the validation-only source narrative for the report and presentation, including strategy/data-scale comparisons, the qualified augmentation comparison, headline per-class metrics, confusion pairs, persistent and high-confidence errors, limitations, claim boundaries, and an evidence map. Report-ready figure copies are under `reports/final/assets/`.

## 3 December 2026 — Stage D final test prepared

The project prepared one final test evaluation under the Stage D plan while keeping all headline settings frozen. `docs/final_test_config.json` pins the exact three original Stage C archives, their SHA-256 digests, each `best_model.pt` digest, selected epoch, validation macro-F1, source commit, and official dataset identity. Existing validation evidence remains immutable with `test_evaluated: false` and `test_policy: locked_not_loaded`.

The repository policy permits the frozen final test, and the sole Colab notebook contains an isolated final-test section. It requires the exact three frozen source ZIPs, strictly loads their existing validation-selected checkpoints, evaluates the models together in one deterministic official test-loader traversal, and writes separate Stage D evidence.

## 4 December 2026 — Stage D final test completed

`runs/khin-test-run.zip` passed structure, dataset-identity, checkpoint-provenance, array-shape, probability, prediction, metric, and aggregate-statistic checks. The archive SHA-256 is `d580469876aa3af52b83a729b3295a933b24951dd1069659b24878550699ef08`; evidence records evaluation source commit `5e0369ed7e3a3062b601434f2b72243c054dc5a8`. Per-seed test macro-F1 is 0.975758 (seed 42), 0.972005 (seed 123), and 0.974850 (seed 2026), giving 0.974205 ± 0.001959. Stage D records `training_performed: false` and `checkpoint_selection_performed: false`; no test-driven changes or reruns are planned.
