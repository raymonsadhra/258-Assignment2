# Beyond Accuracy: Clothing Fit Prediction Through Personalized Features, Class Imbalance, and Cold-Start Analysis

## 1. Project overview

This repository is the reproducible research implementation for UCSD **CSE
258: Web Mining and Recommender Systems, Assignment 2**. It studies three-class
fit classification on the Rent the Runway Clothing Fit dataset: given a
customer profile, item context, and the size the customer selected, predict
whether that observed selection was **too small**, **fit**, or **too large**.

The project goes beyond headline accuracy. Correct-fit labels dominate this
dataset, so a model can look accurate while failing customers who need sizing
help. The main question is:

> How do personalization, class imbalance, and feature availability affect the
> reliability of clothing fit prediction in realistic recommendation settings?

The real-world use case is a pre-rental warning or sizing-assistance component.
This task predicts the outcome of an *observed selected size*; it does not infer
the optimal unobserved alternative size, observe returns, or establish a causal
reduction in returns. A second, explicitly retrospective analysis measures how
much current review text/rating reveal after the outcome.

Current status: implementation is in progress. See [PROJECT_STATUS.md](PROJECT_STATUS.md)
for verified work and [AGENTS.md](AGENTS.md) for invariants.

Expected in-scope deliverables are the executed
`notebooks/clothing_fit_prediction.ipynb`, generated research artifacts, and
exactly `workbook.html`. Presentation/video and peer-grading work are out of
scope until separately requested.

## 2. Assignment requirements and rubric

The notebook and approximately 20-minute presentation are assessed together:

| Component | Marks | Notebook coverage target |
|---|---:|---|
| Predictive task | 5 | Section 1; task, validity, metrics, baselines |
| EDA/data/preprocessing | 5 | Section 2; provenance, cleaning, tables, plots |
| Modeling | 5 | Section 3; objectives, course models, trade-offs, code |
| Evaluation | 5 | Section 4; controlled experiments A-J and interpretation |
| Related work | 5 | Section 5; verified primary sources and comparison limits |
| Peer grading | 4 | Later `responses.txt`; not in current scope |

A feature-complete, correct, well-explained submission is worth roughly 4/5 per
research component; 5/5 requires particularly thorough or excellent work. The
submission notebook must be exported as clean, readable `workbook.html` with
all outputs present; graders must not need to execute it. A future presentation
requires `video_url.txt`, and later peer grading requires `responses.txt`.
Neither is fabricated here.

### Rubric coverage map (planned; execution status is tracked separately)

| Requirement | Notebook | Implementation/experiment |
|---|---|---|
| Task and validity | §1 | label/feature contracts; baselines |
| Data context and EDA | §2 | `src/data.py`, `src/preprocessing.py`, EDA artifacts |
| Course models | §3 | `src/modeling.py`; Experiment A |
| Evaluation protocol | §4 | `src/splitting.py`, `src/evaluation.py`; A-J |
| Related work | §5 | verified bibliography and protocol-aware comparison |

## 3. Dataset documentation

- Dataset: Rent the Runway Clothing Fit Dataset.
- Curators: UCSD McAuley Lab; introduced with Misra, Wan, and McAuley
  (RecSys 2018).
- Catalog page: <https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit>
- Official file: <https://mcauleylab.ucsd.edu/public_datasets/data/renttherunway/renttherunway_final_data.json.gz>
- Alternative source: <https://www.kaggle.com/rmisra/clothing-fit-dataset-for-size-recommendation/>
- Local file: `data/renttherunway_final_data.json.gz` (Git-ignored).
- Raw format: gzip-compressed JSON Lines; parsed with `json.loads`, never
  `eval()`.
- Verified initial SHA-256:
  `c24b32298c8732521fa19fcd216401f609f170bbfccf3359c038f803c711c7ae`.
- Verified gzip integrity: passed `gzip -t` on 2026-11-28.

Verified dimensions, fields, date range, unique counts, label distribution,
missingness, duplicates, provenance/usage notes, and download commands will be
filled from the active real-data audit rather than copied as assumptions.

### Expected data dictionary

| Field | Expected type | Meaning | Pre-rental availability | Planned use |
|---|---|---|---|---|
| `fit` | string | observed fit outcome | target, not an input | label |
| `user_id` | string | customer identifier | yes internally | history joins only; never displayed |
| `item_id` | string | product identifier | yes internally | history joins only |
| `bust size` | string | self-reported band/cup | assumed profile context; caveat | parsed measurements |
| `weight` | string | self-reported weight | assumed profile context; caveat | parsed measurement |
| `height` | string | self-reported height | assumed profile context; caveat | parsed measurement |
| `age` | string/number | self-reported age | assumed profile context; caveat | numeric measurement |
| `body type` | string | self-reported body type | assumed profile context; caveat | categorical feature |
| `item_id`/`category` | string | product and garment type | yes | item history/category |
| `size` | number | selected catalog size | yes | principal clothing feature |
| `rented for` | string | rental occasion | assumed known at choice time | categorical feature |
| `review_date` | string | review date | split proxy only | chronological protocol |
| `rating` | number | post-rental rating | **no** | retrospective ablation only |
| `review_text` | string | post-rental review | **no** | retrospective text models only |
| `review_summary` | string | post-rental summary | **no** | retrospective text models only |

The exact observed schema will supersede this expected dictionary after audit.
Profile measurements may have been recorded retrospectively; the notebook must
state this dataset limitation.

Download/integrity commands, from this repository root:

```bash
../../.venv/bin/python scripts/download_data.py
shasum -a 256 data/renttherunway_final_data.json.gz
gzip -t data/renttherunway_final_data.json.gz
```

The downloader is not yet implemented; do not use that command until status
marks it tested.

## 4. Predictive task

The fixed target map and class order are `small=0`, `fit=1`, `large=2`.

- **Primary pre-rental setting:** selected size, garment/category context,
  customer measurements/body type, rental occasion, and leakage-safe history.
- **Retrospective setting:** adds current rating, review text, and summary to
  quantify unavailable post-outcome information.

The primary output is one of the three fit outcomes for a known selected size.
The model neither recommends an unseen size directly nor predicts style liking,
returns, or intervention effects.

## 5. Research questions and hypotheses

| ID | Hypothesis and rationale | Controlled evidence | Main metric | Current finding |
|---|---|---|---|---|
| H1 | Accuracy is misleading under correct-fit dominance. | A/B: majority vs unweighted/weighted models | macro F1, class recall | Pending |
| H2 | User/item history improves over basic structured features. | A/C: controlled history ablations | macro F1 | Pending |
| H3 | Sparse or unseen users/items are harder. | D: support/cold-start strata | macro F1 and support | Pending |
| H4 | Current review/rating improve retrospective classification but are unavailable pre-rental. | F: common-row feature availability | macro F1 | Pending |
| H5 | Nonlinear/ordinal models capture relationships missed by logistic regression. | A/G: ridge/logistic/SVM/HGB | macro F1, ordinal MAE | Pending |

Findings remain pending until real experiments execute; expectations are not
reported as results.

## 6. Course alignment

| Course concept | Project implementation |
|---|---|
| Supervised regression / regularization | ordinal ridge with validation-selected L2 |
| Multiclass classification | multinomial logistic regression |
| Support vector machines | linear SVM/hinge loss |
| Naive Bayes / text mining | count-vectorized review classifier |
| Bag-of-words and TF-IDF | bounded sparse text representations |
| Class imbalance/evaluation | class weights, macro/per-class metrics, BER |
| Model selection | isolated train/validation/test partitions |
| Personalization/recommenders | leakage-safe user/item history and cold start |

## 7. Repository architecture

```text
.
├── README.md                 # complete project/reference (manual)
├── AGENTS.md                 # persistent agent rules (manual)
├── PROJECT_STATUS.md         # live verified state (manual)
├── requirements.txt          # tested dependency versions (manual)
├── data/                     # local raw gzip; ignored, required for runs
├── docs/                     # authoritative assignment PDF
├── notebooks/                # executed research notebook
├── src/                      # reusable research implementation
├── tests/                    # synthetic correctness/leakage tests
├── scripts/                  # data/run/notebook entry points
├── artifacts/                # generated metrics, figures, manifest
└── workbook.html             # final generated submission artifact
```

The intended primary execution entry point is `scripts/run_experiments.py`;
notebook generation/execution will have a separate documented entry point.
Modify parsers/cleaning in `src/preprocessing.py`, splitting in
`src/splitting.py`, history in `src/historical_features.py`, estimators in
`src/modeling.py`, and metric/bootstrap logic in `src/evaluation.py`.

## 8. End-to-end pipeline and protocol

```text
raw gzip JSON -> schema validation/cleaning -> EDA -> duplicate removal
 -> chronological + random splits -> leakage-safe history/preprocessing
 -> validation model selection -> locked held-out evaluation
 -> experiments/plots/tables -> executed notebook -> HTML verification
```

Primary chronological evaluation sorts valid review dates and groups all equal
dates at boundaries for an approximate 70/15/15 split. Review date is only a
proxy for historical feedback availability, not necessarily transaction time.
The random stratified 80/10/10 split is secondary and diagnostic.

All learned transforms and class weights are training-only. Chronological
training history is strictly prior-date and equal-date batched. Validation and
test history is fixed from training without updating on held-out labels. Random
training history is out-of-fold. Validation chooses hyperparameters; test is
isolated until configurations are locked. Seed is 42.

## 9. Planned preprocessing and feature groups

- Parse `5' 6"`-style height into inches; parse pounds; split bust band/cup;
  coerce age/size; preserve malformed/missing values for imputation.
- Audit implausible values before transparent bounds/missing conversion.
- Median-impute/scale numerical columns and most-frequent-impute/one-hot encode
  bounded categoricals, fit only on training; ignore unseen categories.
- Optional BMI is justified and ablated rather than assumed beneficial.
- Historical features use smoothed label probabilities
  `(count_k + alpha * prior_k) / (n + alpha)`, counts, prior selected-size
  means, availability indicators, and current-minus-history differences.
- Count/TF-IDF text is normalized conservatively, bounded, and always sparse.

Planned controlled groups are clothing-only, customer-only, customer+clothing,
all pre-rental structured, user-history, item-history, and full history.

## 10. Model and experiment registries

### Models

| ID | Model | Feature group/objective | Course connection | Status |
|---|---|---|---|---|
| M0 | Majority | training prior | baseline | NOT_STARTED |
| M1 | Stratified random | training prior sampling | chance baseline | NOT_STARTED |
| M2 | Smoothed category prior | category class frequencies | recommender prior | NOT_STARTED |
| M3 | Historical prior | user/item smoothed frequencies | personalization | NOT_STARTED |
| M4 | Ordinal ridge | structured squared loss + L2 | regression | NOT_STARTED |
| M5 | Logistic | structured softmax cross-entropy + L2 | classification | NOT_STARTED |
| M6 | Weighted logistic | structured class-weighted loss | imbalance | NOT_STARTED |
| M7 | Linear SVM | structured hinge loss | SVM | NOT_STARTED |
| M8 | Personalized logistic | structured + history | recommender systems | NOT_STARTED |
| M9 | Histogram boosting | bounded dense structured/history | nonlinear modeling | NOT_STARTED |
| M10 | Count NB | current review counts | Naive Bayes/text | NOT_STARTED |
| M11 | Count logistic | current review counts | sparse classification | NOT_STARTED |
| M12 | TF-IDF logistic | current review TF-IDF | text mining | NOT_STARTED |
| M13 | Hybrid logistic | structured + text (+ rating) | feature availability | NOT_STARTED |

Selected hyperparameters, implementation locations, probability/score support,
runtime, and final status will be synchronized after validation.

### Experiments

| ID | Question | Models/controls | Output | Status |
|---|---|---|---|---|
| A | Which pre-rental family is strongest? | M0-M9, common split | locked comparison | NOT_STARTED |
| B | What does weighting trade? | M0/M5/M6 | metrics, recall, CM/PR | NOT_STARTED |
| C | Which feature groups help? | controlled logistic family | ablation table/chart | NOT_STARTED |
| D | Where does cold start hurt? | M5 vs M8, fixed bins | supported subgroup metrics | NOT_STARTED |
| E | Does temporal evaluation differ? | same subset/grids, two splits | overlap/performance | NOT_STARTED |
| F | How much do outcome-time fields reveal? | M10-M13 and pre-rental comparator | common-row table | NOT_STARTED |
| G | How sensitive is regularization? | logistic C, ridge alpha | train/validation curves | NOT_STARTED |
| H | What errors/features drive behavior? | strongest models | CM, slices, coefficients | NOT_STARTED |
| I | How uncertain are gains? | user-cluster bootstrap, ~500 reps | 95% CIs | NOT_STARTED |
| J | Can confidence support abstention? | validation-chosen thresholds | coverage/performance | NOT_STARTED |

## 11. Evaluation definitions

Macro F1 is primary because each label contributes equally despite imbalance.
The project also reports accuracy; macro precision/recall; balanced accuracy
(mean class recall); balanced error rate `1 - balanced_accuracy`; per-class
precision/recall/F1/support; ordinal MAE `mean(|y - y_hat|)`; severe error rate
`P({y,y_hat}={small,large})`; one-vs-rest macro ROC-AUC and per-class average
precision when valid probabilities/decision scores exist; and fit/inference
time. Unsupported score metrics are explicitly unavailable. Undefined class
metrics use `zero_division=0`, with absent support surfaced.

Experiment I uses a reproducible user-cluster bootstrap where feasible.
Experiment J locks confidence thresholds on validation rather than test.

## 12. Results

No experimental result is yet claimed. After full execution this section will
be generated/synchronized from structured CSV/JSON artifacts and will report
the run identifier, population, selected hyperparameters, uncertainty, negative
results, and computational trade-offs.

## 13. Setup and execution

Current tested interpreter location is `../../.venv/bin/python` from this
directory (Python 3.13.1). Dependencies are listed in `requirements.txt`.

```bash
cd Assignment2/258-Assignment2
python3 -m venv .venv
source .venv/bin/activate                 # macOS/Linux
# .venv\Scripts\activate                  # Windows PowerShell
python -m pip install -r requirements.txt
python -m pytest
```

Smoke/full-run/notebook/export commands will be added only after their entry
points exist and have been tested. The final export must be reproducible with
`jupyter nbconvert --to html --output workbook.html ...`, and validation must
check the exact doctype, tracebacks, outputs, figures, and embedded resources.

## 14. Reproducibility, tests, and artifact management

Every verified run will record dataset checksum/dimensions, seed, Python and
package versions, Git revision, configuration, split boundaries/sizes,
hyperparameters, timings, artifact paths, notebook state, and warnings in
`artifacts/run_manifest.json`. Outputs are stale if checksum, config, code,
split, preprocessing, or features change; affected experiments and the final
notebook must then be regenerated.

Tests will verify parser behavior, malformed values, labels, duplicates,
chronology/disjointness, equal-date/future/current-target leakage, history
smoothing/fallbacks/out-of-fold construction, metrics/class order/shapes,
unseen categories, text train-only vocabulary, and pre-rental denylisting.
Passing tests reduce risk but do not prove the absence of every bug or leakage
path.

## 15. Related work (verification in progress)

1. R. Misra, M. Wan, and J. McAuley, “Decomposing Fit Semantics for Product
   Size Recommendation in Metric Spaces,” RecSys 2018,
   <https://doi.org/10.1145/3240323.3240398>.
2. V. Sembium et al., “Bayesian Models for Product Size Recommendations,” WWW
   2018, <https://doi.org/10.1145/3178876.3186149>.
3. R. Guigourès et al., “A Hierarchical Bayesian Model for Size Recommendation
   in Fashion,” RecSys 2018.

Full authorship, methods, dataset provenance, cold-start protocols, and the
reported Rent the Runway AUC context are being checked against primary papers.
Numerical comparisons will explicitly account for different targets, splits,
features, preprocessing, and metric averaging; this project is not presumed to
be a direct reproduction or state of the art.

## 16. Decision log, limitations, and future work

- Rent the Runway directly exposes ordinal fit feedback and sparse user/item
  interactions relevant to the course.
- Three labels preserve directionality; macro F1 prevents the dominant `fit`
  class from defining success.
- Chronological evaluation better approximates information flow; random is a
  paper-comparison diagnostic, not a deployment simulation.
- Current review/rating are outcome-time information and belong only to the
  retrospective study.
- Sparse linear text models are transparent and CPU-practical; deep learning is
  unnecessary for the research questions.
- Validation—not test—selects models. Cold start matters because history-based
  recommenders have uneven information.
- Offline associations do not demonstrate causal or production impact.

Known inherent limitations include self-reported/subjective labels and
measurements, reviewer/selection bias, missing profiles, review date as a time
proxy, unknown timing of profile measurements, inconsistent catalog-size
semantics, sparse histories, no outcomes for unselected sizes, no return or
intervention labels, and uncertain generalization beyond historical RTR users.
Implementation limitations will be separated here after execution. Future work
may study latent-factor and ordinal probabilistic size models, calibrated online
evaluation, richer catalogs, and conversational/generative assistance grounded
in actual product measurements.

## 17. Continuing This Project

Read README → AGENTS → PROJECT_STATUS → relevant code/notebook → current run
manifest. Confirm `git status`, dataset checksum, and artifact run ID before
trusting results. Preserve target/class order, split/feature-availability rules,
and test isolation. Change the smallest relevant module, add or update tests,
rerun all affected experiments, execute the notebook, then synchronize the
three documents and manifest. Never treat a smoke artifact as final or use
held-out labels to repair a reported model.

The immediate next tasks are recorded in PROJECT_STATUS. That file, not an old
notebook output, is authoritative for completed versus unfinished execution.

## 18. Submission checklist

| Requirement | Implemented | Tested | Executed | Verified/ready |
|---|---:|---:|---:|---:|
| Dataset acquisition/integrity | Partial | Partial | Yes (local check) | No |
| Predictive task/EDA/modeling/evaluation/related work | No | No | No | No |
| Leakage-safe chronological and random protocols | No | No | No | No |
| Experiments A-H | No | No | No | No |
| Enhancements I-J | No | No | No | No |
| Clean full notebook | No | No | No | No |
| `workbook.html` doctype/content/self-containment | No | No | No | No |
| README/AGENTS/status/manifest synchronized | Partial | — | — | No |
| Presentation/video | Out of scope | — | — | Deferred |
| Peer grading | Out of scope | — | — | Deferred |

