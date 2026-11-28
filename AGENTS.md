# Coding-agent operating guide

## Identity and objective

This is UCSD CSE 258 Assignment 2, **Beyond Accuracy: Clothing Fit Prediction
Through Personalized Features, Class Imbalance, and Cold-Start Analysis**. The
required current deliverable is an executed, self-contained `workbook.html`
backed by reproducible source code, tests, artifacts, and documentation. Do not
create a video URL, presentation, or peer-grading response unless explicitly
asked.

## Required reading order

Before changing anything, read:

1. `README.md` (project source of truth)
2. this file
3. `PROJECT_STATUS.md` (live execution state)
4. relevant notebook sections and `src/` modules
5. `artifacts/run_manifest.json` and existing result artifacts

Inspect `git status` first. Preserve user work and verified implementations;
do not rewrite the project from scratch without a documented reason.

## Navigation and conventions

- `notebooks/clothing_fit_prediction.ipynb`: readable research narrative.
- `src/`: reusable preprocessing, splits, features, models, and evaluation.
- `tests/`: fast correctness and leakage regression tests.
- `scripts/`: reproducible experiment/notebook entry points.
- `artifacts/`: generated metrics, figures, and the current run manifest.
- `data/`: local raw data; the gzip file is ignored by Git.
- Use repository-relative `pathlib.Path` paths, type hints where helpful,
  docstrings for public functions, seed 42, and label order `[0, 1, 2]`.
- Keep text matrices sparse. Do not materialize user-item dense matrices.

## Methodological invariants

Do not silently change the dataset, target, label encoding, main question,
primary metric, split protocol, feature-availability rules, or assignment
scope. If a change is necessary, explain it, update all documentation, and
rerun every affected experiment.

- Target: `small=0`, `fit=1`, `large=2`.
- Primary selection metric: validation macro F1.
- Primary protocol: approximately 70/15/15 chronological split by complete
  review-date groups; dates never straddle boundaries.
- Secondary protocol: seeded stratified random 80/10/10 diagnostic.
- Test labels are used once, after validation locks each configuration.
- Exact duplicate records are removed before splitting.
- Current review text, review summary, and rating are post-rental and must not
  enter a pre-rental feature matrix.
- Learned preprocessing is fit on training data only. Unknown categories must
  be handled.
- Chronological training history for a row may use only strictly earlier dates;
  equal-date rows are featurized before their labels update state.
- Validation/test chronological historical features use a fixed lookup learned
  from training only; their labels never update it.
- Random-split training target aggregates must be out-of-fold; evaluation
  lookups are fit only on random training data.
- Smoothing priors used for target aggregates must obey the same exclusion.
- Never use `eval()` for raw records, fabricate results, tune on test labels,
  invent model probabilities, or describe retrospective text models as
  deployable pre-rental predictors.

## Evaluation and testing

Direct comparisons must use the same eligible rows and class order. Report
accuracy, macro precision/recall/F1, balanced accuracy/error, per-class
metrics, ordinal MAE, severe opposite-direction sizing errors, timing, and
score-based metrics only when valid scores exist. Use `zero_division=0` and
surface absent classes.

Run `../../.venv/bin/python -m pytest` after implementation changes. Tests must
cover parsers, split disjointness/chronology, same-date and future leakage,
historical smoothing/current-target exclusion, cold-start fallbacks,
out-of-fold history, metrics, class order, shapes, unknown categories, and
the post-rental feature denylist. Synthetic data is for unit tests only.

## Resource and notebook rules

Use laptop-CPU-compatible methods, bounded grids/vocabularies, and measured
runtimes. Smoke runs never count as final results. The final notebook must use
the full valid population, restart/execute sequentially without traceback,
and be exported to exactly `workbook.html`. Verify that it starts with
`<!DOCTYPE html>`, includes outputs/figures/tables, and does not depend on local
image files.

## Documentation, Git, and completion

Before ending a meaningful change, update `README.md`, `PROJECT_STATUS.md`,
and the run manifest as applicable. Do not claim execution that did not occur.
Do not expose raw IDs, secrets, or credentials. Do not automatically commit,
push, delete user work, or track the raw dataset/environment/caches.

Completion requires actual full-data execution; locked held-out evaluation;
Experiments A-H plus feasible I/J; result-specific interpretation; passing
tests; a clean executed notebook; valid self-contained HTML; synchronized
artifacts, README, status, and manifest; and explicit disclosure of anything
failed, reduced, deferred, or requiring manual verification.

