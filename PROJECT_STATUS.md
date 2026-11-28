# Project status

Last updated: 2026-11-28 (America/Los_Angeles)

## Current state

- Phase: **IN_PROGRESS — repository/data audit and initial architecture**
- Git: repository exists on `main`, with no commits yet; supplied files were
  untracked when work began.
- Dataset: local official gzip is available at
  `data/renttherunway_final_data.json.gz`; gzip integrity and SHA-256 have been
  verified. Full schema/statistical audit is in progress.
- Environment: shared `../../.venv` uses Python 3.13.1 and contains the required
  scientific Python/Jupyter stack. Exact compatibility tests are pending.
- Notebook: NOT_STARTED.
- `workbook.html`: NOT_STARTED.

## Completed

- Read the supplied end-to-end specification in full.
- Extracted the authoritative course PDF and confirmed the five 5-mark research
  sections, 4-mark peer grading, HTML filename/format, and clean-output rule.
- Inspected repository and Git state without overwriting existing work.
- Verified raw gzip readability and initial SHA-256
  `c24b32298c8732521fa19fcd216401f609f170bbfccf3359c038f803c711c7ae`.
- Created the project layout, initial README/AGENTS/status documents,
  dependency lock list, and ignore rules.

## In progress

- Real-data schema, quality, missingness, label, date, and interaction audit.
- Primary-source verification of the three required related-work papers.
- Leakage-safe implementation and test design.

## Remaining

1. Finish verified data documentation.
2. Implement and test preprocessing, splits, history, models, and metrics.
3. Implement EDA and Experiments A-J.
4. Pass smoke execution on real data.
5. Run full validation, lock configurations, and evaluate held-out tests.
6. Inspect figures/tables and write result-specific analysis.
7. Execute the final notebook from a clean kernel and export HTML.
8. Run final tests and documentation/handoff audit.

## Known failures and bugs

- None yet. No experiment has been represented as executed.
- Running `git status` from `/Users/raymonsadhra/CSE258` fails because the Git
  root is the nested `Assignment2/258-Assignment2`; commands must run there.

## Latest verification

- Tests: NOT_STARTED.
- Smoke run: NOT_STARTED.
- Full run: NOT_STARTED.
- Notebook execution: NOT_STARTED.
- HTML validation: NOT_STARTED.

## Experiment tracker

| Experiment | Implementation | Execution | Verification | Result artifact | Notes |
|---|---|---|---|---|---|
| A Model comparison | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| B Class imbalance | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| C Feature ablation | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| D Cold start | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| E Temporal vs random | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| F Feature availability/text | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| G Regularization | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| H Errors/interpretability | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Core |
| I Bootstrap uncertainty | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Enhancement |
| J Confidence abstention | NOT_STARTED | NOT_STARTED | NOT_STARTED | — | Enhancement |

## Immediate next step

Complete the dataset and environment audits, then implement the parsers,
cleaning rules, split invariants, historical features, and their unit tests
before any predictive experiment is trusted.

