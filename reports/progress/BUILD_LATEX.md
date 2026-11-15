# Progress report LaTeX build

Build from the repository root:

```bash
tectonic --keep-logs --keep-intermediates \
  --outdir reports/progress \
  reports/progress/PROGRESS_REPORT.tex
```

The source uses paths relative to `reports/progress/`, so Tectonic must be invoked from the repository root as shown. Required figure assets:

- `reports/progress/assets/linear_probe_learning_curves.png`
- `reports/progress/assets/finetune_learning_curves.png`

Expected output:

- `reports/progress/PROGRESS_REPORT.pdf`

Verification commands:

```bash
pdfinfo reports/progress/PROGRESS_REPORT.pdf | grep -E 'Pages|Page size'
pdftotext reports/progress/PROGRESS_REPORT.pdf - | grep -E \
  '100% arm absent|test_evaluated|8ecfbb36a5e1af95c33b64120491c82dd7b5d8e3|CC BY 4.0'
```

Acceptance criteria: exactly 2–3 A4 pages; both figures present; no missing-reference/file warnings; current validated metrics, provenance, CPU/T4 limitation, missing-100% risk, and locked-test statement retained.
