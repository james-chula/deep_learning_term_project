# Project document inputs

These are the source documents that define the project requirements and approved reporting context.

## Course specification

- [`term_project_instructions_and_schedule_track_1.md`](term_project_instructions_and_schedule_track_1.md)
  - Authoritative Track 1 term-project instructions, schedule, required comparison, metrics, evaluation rules, deliverables, and marking criteria.

## Proposal feedback

- [`Proposal_Feedback.md`](Proposal_Feedback.md)
  - Instructor feedback requiring the split/class counts and prevalence table.
  - Requires comparison at fixed, class-stratified 1% and full 100% training-data sizes.

## Approved progress report

- [`reports/progress/PROGRESS_REPORT.pdf`](reports/progress/PROGRESS_REPORT.pdf)
  - Current approved progress report.
- [`reports/progress/PROGRESS_REPORT.tex`](reports/progress/PROGRESS_REPORT.tex)
  - Maintained source for the approved report.
- [`reports/progress/BUILD_LATEX.md`](reports/progress/BUILD_LATEX.md)
  - Reproducible build instructions.

## Interpretation

Use the course specification and proposal feedback as the primary external requirements. Use the approved progress report as the accepted record of previously reported progress. For current implementation status, protocol decisions, and approved evidence, consult [`PROJECT_STATE.md`](PROJECT_STATE.md), [`DECISION_LOG.md`](DECISION_LOG.md), and [`docs/FINAL_EXPERIMENT_PROTOCOL.md`](docs/FINAL_EXPERIMENT_PROTOCOL.md).

For completed validation-stage evidence, use [`docs/EXPERIMENT_STAGE_HANDOFF.md`](docs/EXPERIMENT_STAGE_HANDOFF.md). It records Stage A LR decisions, Stage B strategy results, the Stage C augmentation comparison, and the frozen validation headline. The separate [`docs/FINAL_TEST_AUTHORIZATION.md`](docs/FINAL_TEST_AUTHORIZATION.md) records authorization `stage-d-2026-12-03-001`; the isolated final-test path is available in the sole Colab notebook.

For evidence-backed interpretation and report/presentation wording, use [`reports/final/VALIDATION_FINDINGS.md`](reports/final/VALIDATION_FINDINGS.md). It maps the validation-only claims, per-class findings, confusion and confidence analysis, limitations, and report-ready figures to the generated files under `runs/validation-analysis/`.

Do not treat drafts, static checks, pilot runs, or unreviewed artifacts as approved experimental results.
