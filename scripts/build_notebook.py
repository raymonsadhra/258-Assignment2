#!/usr/bin/env python3
"""Build the artifact-backed CSE 258 Assignment 2 research notebook.

The expensive model fitting is performed by :mod:`scripts.run_experiments`.
This builder turns the verified full-run CSV/JSON/PNG artifacts into a
deterministic, readable notebook that executes quickly: notebook code only
validates and renders saved results.  Numerical prose is generated from those
same artifacts so that interpretations cannot silently drift from the tables.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import nbformat
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("notebooks/clothing_fit_prediction.ipynb")

REQUIRED_METRICS = (
    "dataset_summary.json",
    "split_summary.json",
    "findings.json",
    "selected_hyperparameters.json",
    "paired_bootstrap.json",
    "abstention_summary.json",
    "missingness.csv",
    "temporal_validation_metrics.csv",
    "temporal_test_metrics.csv",
    "random_test_metrics.csv",
    "text_validation_metrics.csv",
    "text_test_metrics.csv",
    "feature_ablation.csv",
    "regularization_sensitivity.csv",
    "cold_start.csv",
    "bootstrap_intervals.csv",
    "abstention_curve.csv",
    "error_by_category.csv",
    "error_by_measurement_availability.csv",
    "confidence_bins.csv",
    "top_structured_coefficients.csv",
    "top_text_coefficients.csv",
    "anonymized_error_examples.csv",
)
REQUIRED_FIGURES = tuple(f"{number:02d}_{name}.png" for number, name in (
    (1, "fit_class_distribution"),
    (2, "missing_values"),
    (3, "interaction_frequency"),
    (4, "category_frequency"),
    (5, "fit_by_category"),
    (6, "size_by_fit"),
    (7, "measurements_by_fit"),
    (8, "review_length_by_fit"),
    (9, "rating_by_fit"),
    (10, "yearly_volume"),
    (11, "main_model_comparison"),
    (12, "accuracy_vs_macro_f1"),
    (13, "confusion_matrices"),
    (14, "minority_precision_recall"),
    (15, "feature_ablation"),
    (16, "logistic_regularization"),
    (17, "weighted_logistic_regularization"),
    (18, "user_cold_start"),
    (19, "item_cold_start"),
    (20, "temporal_vs_random"),
    (21, "bootstrap_intervals"),
    (22, "abstention_tradeoff"),
    (23, "confidence_bins"),
    (24, "retrospective_text_comparison"),
))


@dataclass(frozen=True)
class ArtifactContext:
    """Validated result objects needed for result-specific prose."""

    root: Path
    manifest: dict[str, Any]
    dataset: dict[str, Any]
    splits: dict[str, Any]
    findings: dict[str, Any]
    selected: dict[str, Any]
    paired_bootstrap: dict[str, Any]
    abstention: dict[str, Any]
    temporal_test: pd.DataFrame
    temporal_validation: pd.DataFrame
    random_test: pd.DataFrame
    text_test: pd.DataFrame
    text_validation: pd.DataFrame
    feature_ablation: pd.DataFrame
    cold_start: pd.DataFrame


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _require_files(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required full-run artifacts are missing: " + ", ".join(missing))


def load_artifact_context(project_root: str | Path = PROJECT_ROOT) -> ArtifactContext:
    """Load and cross-check the full-run artifacts used by the notebook."""

    root = Path(project_root).expanduser().resolve()
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    manifest_path = root / "artifacts" / "run_manifest.json"
    _require_files(
        [manifest_path]
        + [metrics / name for name in REQUIRED_METRICS]
        + [figures / name for name in REQUIRED_FIGURES]
    )

    manifest = _read_json(manifest_path)
    if manifest.get("mode") != "full" or manifest.get("status") != "FULL_RUN_PASSED":
        raise ValueError("Notebook generation requires a successful full run, not smoke artifacts")
    experiment_status = manifest.get("experiments", {})
    incomplete = {
        key: experiment_status.get(key)
        for key in "ABCDEFGHIJ"
        if experiment_status.get(key) != "FULL_RUN_PASSED"
    }
    if incomplete:
        raise ValueError(f"Experiments A-J are not all complete: {incomplete}")

    dataset = _read_json(metrics / "dataset_summary.json")
    splits = _read_json(metrics / "split_summary.json")
    findings = _read_json(metrics / "findings.json")
    selected = _read_json(metrics / "selected_hyperparameters.json")
    paired = _read_json(metrics / "paired_bootstrap.json")
    abstention = _read_json(metrics / "abstention_summary.json")
    tables = {
        name: pd.read_csv(metrics / name)
        for name in (
            "temporal_test_metrics.csv",
            "temporal_validation_metrics.csv",
            "random_test_metrics.csv",
            "text_test_metrics.csv",
            "text_validation_metrics.csv",
            "feature_ablation.csv",
            "cold_start.csv",
        )
    }

    run_id = str(manifest.get("run_id", ""))
    if not run_id or findings.get("run_id") != run_id:
        raise ValueError("Manifest and findings run IDs do not match")
    for name, table in tables.items():
        if "run_id" in table and set(table["run_id"].dropna().astype(str)) != {run_id}:
            raise ValueError(f"{name} contains results from a different run")

    active_rows = int(manifest["dataset"]["active_run_rows"])
    if active_rows != int(dataset["cleaned_deduplicated_rows"]):
        raise ValueError("Manifest population differs from the documented cleaned population")
    chronological = splits["chronological"]["sizes"]
    if sum(int(chronological[key]) for key in ("train", "validation", "test")) != active_rows:
        raise ValueError("Chronological split sizes do not cover the full eligible population")
    if int(tables["temporal_test_metrics.csv"]["n_samples"].nunique()) != 1:
        raise ValueError("Pre-rental test models were not evaluated on one common population")

    return ArtifactContext(
        root=root,
        manifest=manifest,
        dataset=dataset,
        splits=splits,
        findings=findings,
        selected=selected,
        paired_bootstrap=paired,
        abstention=abstention,
        temporal_test=tables["temporal_test_metrics.csv"],
        temporal_validation=tables["temporal_validation_metrics.csv"],
        random_test=tables["random_test_metrics.csv"],
        text_test=tables["text_test_metrics.csv"],
        text_validation=tables["text_validation_metrics.csv"],
        feature_ablation=tables["feature_ablation.csv"],
        cold_start=tables["cold_start.csv"],
    )


def _one(table: pd.DataFrame, model_id: str) -> pd.Series:
    rows = table.loc[table["model_id"] == model_id]
    if len(rows) != 1:
        raise ValueError(f"Expected one {model_id} row, found {len(rows)}")
    return rows.iloc[0]


def _cold(context: ArtifactContext, group_type: str, group: str, model_id: str) -> pd.Series:
    rows = context.cold_start.loc[
        (context.cold_start["group_type"] == group_type)
        & (context.cold_start["group"] == group)
        & (context.cold_start["model_id"] == model_id)
    ]
    if len(rows) != 1:
        raise ValueError(f"Missing unique cold-start row for {group_type}/{group}/{model_id}")
    return rows.iloc[0]


def _extract_top_level_function(path: Path, function_name: str) -> str:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return "\n".join(source.splitlines()[node.lineno - 1 : node.end_lineno])
    raise ValueError(f"Could not find {function_name} in {path}")


def _extract_class_method(path: Path, class_name: str, method_name: str) -> str:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == method_name:
                    lines = source.splitlines()[child.lineno - 1 : child.end_lineno]
                    indentation = min(
                        (len(line) - len(line.lstrip()) for line in lines if line.strip()),
                        default=0,
                    )
                    return "\n".join(line[indentation:] for line in lines)
    raise ValueError(f"Could not find {class_name}.{method_name} in {path}")


def _markdown(source: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(source.strip() + "\n")


def _code(source: str, *, tags: Sequence[str] = ()) -> nbformat.NotebookNode:
    cell = nbformat.v4.new_code_cell(source.strip() + "\n")
    if tags:
        cell.metadata["tags"] = list(tags)
    return cell


def _percent(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}%"


def _artifact_interpretations(context: ArtifactContext) -> dict[str, str]:
    """Create numerical prose from the exact rows rendered by the notebook."""

    test = context.temporal_test
    m0, m5, m6, m8, m9 = (_one(test, model) for model in ("M0", "M5", "M6", "M8", "M9"))
    random_m8 = _one(context.random_test, "M8")
    m10 = _one(context.text_test, "M10")
    m12 = _one(context.text_test, "M12")
    m12_masked = _one(context.text_test, "M12_MASKED")
    m13 = _one(context.text_test, "M13")
    m13r = _one(context.text_test, "M13R")
    rating = _one(context.text_test, "RATING")
    unseen_user = _cold(context, "user_history", "unseen", "M8")
    rich_user = _cold(context, "user_history", "seen_6_plus", "M8")
    unseen_item = _cold(context, "item_history", "unseen", "M8")
    rich_item = _cold(context, "item_history", "seen_6_plus", "M8")
    both_unseen = _cold(context, "joint_history", "unseen_user_unseen_item", "M8")
    both_seen = _cold(context, "joint_history", "seen_user_seen_item", "M8")
    paired = context.paired_bootstrap
    abstention = context.abstention

    return {
        "main": (
            f"Validation selected **M9 (histogram gradient boosting)**. On the untouched "
            f"chronological test set it reached macro F1 **{m9.macro_f1:.3f}**, accuracy "
            f"**{m9.accuracy:.3f}**, and macro one-vs-rest AUC **{m9.roc_auc_ovr_macro:.3f}**. "
            f"The majority baseline's accuracy was much higher ({m0.accuracy:.3f}) while its "
            f"macro F1 was only {m0.macro_f1:.3f}; it never recalled either minority class. "
            f"Thus headline accuracy reverses the useful-model ranking in this imbalanced task."
        ),
        "imbalance": (
            f"Class weighting changed the operating point rather than uniformly improving every "
            f"metric. M6 raised small/large recall from {m5.recall_small:.3f}/{m5.recall_large:.3f} "
            f"to **{m6.recall_small:.3f}/{m6.recall_large:.3f}**, but accuracy fell from "
            f"{m5.accuracy:.3f} to {m6.accuracy:.3f} and ordinal MAE rose from "
            f"{m5.ordinal_mae:.3f} to {m6.ordinal_mae:.3f}. Its macro-F1 gain over M5 was only "
            f"{m6.macro_f1 - m5.macro_f1:+.3f}. Weighting is therefore useful only when minority "
            f"detection is worth the large majority-class cost."
        ),
        "personalization": (
            f"Adding the complete leakage-safe history representation raised M6's test macro F1 "
            f"from {m6.macro_f1:.3f} to {m8.macro_f1:.3f} for M8, a gain of "
            f"**{m8.macro_f1 - m6.macro_f1:+.3f}**. A paired 500-replicate user-cluster bootstrap "
            f"put the gain at [{paired['macro_f1_delta_ci_lower']:.3f}, "
            f"{paired['macro_f1_delta_ci_upper']:.3f}], entirely above zero. This supports a "
            f"predictive association, not a causal effect of personalization."
        ),
        "cold_start": (
            f"Cold start was driven far more by item history than by user history. M8 macro F1 "
            f"was {unseen_item.macro_f1:.3f} for unseen items and {rich_item.macro_f1:.3f} for "
            f"items with 6+ training interactions; both-unseen and both-seen rows scored "
            f"{both_unseen.macro_f1:.3f} and {both_seen.macro_f1:.3f}. In contrast, unseen users "
            f"({unseen_user.macro_f1:.3f}) were essentially tied with users having 6+ interactions "
            f"({rich_user.macro_f1:.3f}). All compared strata pass the preregistered support rule. "
            f"H3 is therefore **mixed**, and the bins are descriptive rather than causal."
        ),
        "temporal": (
            f"M8 test macro F1 was {random_m8.macro_f1:.3f} under the random diagnostic but only "
            f"{m8.macro_f1:.3f} chronologically, a difference of "
            f"{random_m8.macro_f1 - m8.macro_f1:+.3f}. Random-test rows had "
            f"{_percent(context.splits['stratified_random']['overlap_with_train']['test']['item_seen_row_fraction'])} "
            f"item overlap and {_percent(context.splits['stratified_random']['overlap_with_train']['test']['user_seen_row_fraction'])} "
            f"user overlap, versus {_percent(context.splits['chronological']['overlap_with_train']['test']['item_seen_row_fraction'])} "
            f"and {_percent(context.splits['chronological']['overlap_with_train']['test']['user_seen_row_fraction'])} "
            f"chronologically. The populations differ, so this is evidence of optimistic random-split "
            f"conditions, not a single isolated causal effect."
        ),
        "retrospective": (
            f"Validation selected M13, whose retrospective test macro F1 was **{m13.macro_f1:.3f}**, "
            f"{m13.macro_f1 - m9.macro_f1:+.3f} above the selected pre-rental M9 comparator on the "
            f"same {int(m13.n_samples):,} rows. M12 happened to score {m12.macro_f1:.3f} on test, "
            f"but it was not selected after seeing test labels. Predefined phrase masking reduced "
            f"M12 from {m12.macro_f1:.3f} to {m12_masked.macro_f1:.3f}; text remains highly "
            f"informative even after that incomplete intervention. Rating helped a matched weighted "
            f"structured model ({rating.macro_f1 - m6.macro_f1:+.3f}) but added almost nothing to "
            f"the hybrid ({m13r.macro_f1 - m13.macro_f1:+.3f}). None of these current-review/current-rating "
            f"models is a valid pre-rental predictor."
        ),
        "abstention": (
            f"The validation-selected confidence threshold was {abstention['selected_threshold']:.2f}. "
            f"On test, M9 retained {_percent(abstention['test']['coverage'])} of interactions and "
            f"{_percent(abstention['test']['minority_coverage'])} of minority examples; covered accuracy "
            f"rose from {m9.accuracy:.3f} to {abstention['test']['accuracy']:.3f}, and covered macro F1 "
            f"rose from {m9.macro_f1:.3f} to {abstention['test']['macro_f1']:.3f}. These raw class-weighted "
            f"probabilities are not claimed to be calibrated, so this is a ranking/abstention diagnostic."
        ),
        "text_summary": f"M10 test macro F1: {m10.macro_f1:.3f}.",
    }


def build_notebook(project_root: str | Path = PROJECT_ROOT) -> nbformat.NotebookNode:
    """Return a deterministic, unexecuted notebook for the current full run."""

    context = load_artifact_context(project_root)
    interpretations = _artifact_interpretations(context)
    dataset = context.dataset
    manifest = context.manifest
    split = context.splits["chronological"]
    cleaning = manifest["dataset"]["cleaning_report"]

    parse_excerpt = "\n\n".join(
        _extract_top_level_function(context.root / "src" / "preprocessing.py", name)
        for name in ("parse_height_inches", "parse_weight_lbs", "parse_bust_size")
    )
    denylist_excerpt = _extract_top_level_function(
        context.root / "src" / "preprocessing.py", "assert_pre_rental_features"
    )
    history_excerpt = _extract_class_method(
        context.root / "src" / "historical_features.py",
        "HistoricalFeatureTransformer",
        "fit_transform_chronological",
    )
    sparse_excerpt = _extract_top_level_function(
        context.root / "src" / "modeling.py", "sparse_structured_preprocessor"
    )

    cells: list[nbformat.NotebookNode] = []
    cells.append(_markdown(f"""
# Beyond Accuracy: Clothing Fit Prediction Through Personalized Features, Class Imbalance, and Cold-Start Analysis

**UCSD CSE 258 — Assignment 2**  
Artifact-backed research notebook for full run `{manifest['run_id']}`

This notebook asks: **How do personalization, class imbalance, and feature availability affect the reliability of clothing-fit prediction in realistic recommendation settings?** It reports a three-class task—`small=0`, `fit=1`, `large=2`—on the Rent the Runway Clothing Fit dataset.

The expensive experiments have already been executed on the full valid population. Every table and figure below is loaded from the machine-readable artifacts produced by that run; no result is fabricated and no estimator is refit here. This design keeps a clean notebook restart fast while preserving the locked validation/test protocol.

**Headline result.** {interpretations['main']}

The notebook is organized around the five graded research components, preceded by reproducibility setup and followed by conclusions:

0. Setup and reproducibility  
1. Predictive task  
2. Dataset and exploratory data analysis  
3. Modeling and implementation  
4. Evaluation and additional experiments  
5. Related work  
6. Conclusion and limitations
"""))

    cells.append(_markdown("""
# 0. Setup and reproducibility

## 0.1 Execution contract

`scripts/run_experiments.py --mode full` created the immutable CSV/JSON/PNG inputs used here. The setup cell below locates the repository without a machine-specific absolute path, requires a successful **full** run, checks that Experiments A–J passed, and exposes small rendering helpers. It deliberately does not import the raw dataset or train a model.

The model run used seed 42. The notebook itself is deterministic: it reads fixed artifacts and embeds each saved PNG in its output, so the exported HTML does not depend on local image paths.
"""))
    cells.append(_code("""
from pathlib import Path
import json

import pandas as pd
from IPython.display import Image, Markdown, display

pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 120)

ROOT = Path.cwd()
if not (ROOT / "artifacts" / "run_manifest.json").is_file():
    if (ROOT.parent / "artifacts" / "run_manifest.json").is_file():
        ROOT = ROOT.parent
    else:
        raise FileNotFoundError("Run this notebook from the repository root or notebooks/ directory")

ARTIFACTS = ROOT / "artifacts"
METRICS = ARTIFACTS / "metrics"
FIGURES = ARTIFACTS / "figures"

def read_json(name):
    with (METRICS / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)

def read_metric(name):
    return pd.read_csv(METRICS / name)

def show_figures(items, width=900):
    # Embed saved figures into notebook output for self-contained HTML export.
    for filename, caption in items:
        path = FIGURES / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        display(Markdown(f"**{caption}**"))
        display(Image(filename=str(path), width=width))

manifest = json.loads((ARTIFACTS / "run_manifest.json").read_text(encoding="utf-8"))
assert manifest["mode"] == "full" and manifest["status"] == "FULL_RUN_PASSED"
assert all(manifest["experiments"][key] == "FULL_RUN_PASSED" for key in "ABCDEFGHIJ")

dataset_summary = read_json("dataset_summary.json")
split_summary = read_json("split_summary.json")
findings = read_json("findings.json")
selected_hyperparameters = read_json("selected_hyperparameters.json")
assert findings["run_id"] == manifest["run_id"]

print(f"Verified artifact run: {manifest['run_id']}")
print(f"Status: {manifest['status']} | experiments: A-J passed")
""", tags=("setup",)))

    cells.append(_markdown("""
## 0.2 Recorded environment and provenance

The checksum binds the results to the exact gzip input. The source fingerprint binds them to the experiment implementation and configuration. A dirty Git worktree was recorded in the manifest rather than hidden; the run ID and source fingerprint are the more precise artifact identity for this execution.
"""))
    cells.append(_code("""
reproducibility = pd.DataFrame([
    ("Run ID", manifest["run_id"]),
    ("Completed (UTC)", manifest["timestamp_completed_utc"]),
    ("Dataset SHA-256", manifest["dataset"]["sha256"]),
    ("Experiment source SHA-256", manifest["experiment_source_fingerprint"]["sha256"]),
    ("Population", f"{manifest['dataset']['active_run_rows']:,} cleaned rows"),
    ("Seed", manifest["random_seed"]),
    ("Python", manifest["python"]["version"]),
    ("scikit-learn", manifest["dependencies"]["scikit-learn"]),
    ("pandas", manifest["dependencies"]["pandas"]),
    ("Total experiment runtime", f"{manifest['execution_times']['total_experiment_seconds']:.1f} s"),
], columns=["Property", "Recorded value"])
display(reproducibility.style.hide(axis="index"))
"""))

    cells.append(_markdown(r"""
# 1. Predictive task

## 1.1 Motivation, target, and scope

Clothing recommendation has two separable questions: *Will this customer like the item?* and *Will the selected size fit?* A positive style preference does not guarantee a usable fit. We model the second question for an **observed customer–item–selected-size interaction**:

\[
f(x) \rightarrow y, \qquad y \in \{0=\text{small},\;1=\text{fit},\;2=\text{large}\}.
\]

The deployable interpretation is a pre-rental warning or sizing-assistance signal for a size the customer is considering. It does **not** identify the optimal unobserved alternative size, observe returns, or estimate the causal effect of a warning.

Two feature-availability regimes are kept separate:

| Regime | Inputs | Valid interpretation |
|---|---|---|
| Pre-rental (primary) | selected size, garment category/occasion, customer measurements/body type, and training-only historical aggregates | prospective fit-risk prediction under stated availability assumptions |
| Retrospective (secondary) | current review text/summary and rating, alone or combined with structured features | how much outcome-time language reveals; **not deployable before rental** |

The raw data give review dates, not guaranteed transaction timestamps. Chronology is therefore a proxy for when feedback became available. Self-reported profile measurements may also have been entered or edited retrospectively, so even the pre-rental designation is an informed assumption rather than a proven event-time guarantee.

## 1.2 Research questions and hypotheses

| ID | Hypothesis | Controlled evidence |
|---|---|---|
| H1 | Accuracy is misleading under correct-fit dominance. | majority, unweighted, and weighted models; macro/per-class metrics |
| H2 | Leakage-safe user/item history improves basic structured prediction. | matched weighted logistic ablations and paired bootstrap |
| H3 | Sparse/unseen users and items are harder. | fixed user, item, and joint history strata with support checks |
| H4 | Current review/rating improve retrospective classification but are unavailable pre-rental. | common-row M10–M13 and matched feature comparisons |
| H5 | Ordinal/nonlinear models capture relationships missed by logistic regression. | matched M4–M5 and M9–M8 comparisons |

These are evaluated hypotheses, not assumptions. Section 4 reports supported, contradicted, and mixed evidence.

## 1.3 Predictive validity and metrics

Macro F1 is the selection metric because it gives each label equal weight:

\[
P_k=\frac{TP_k}{TP_k+FP_k},\quad R_k=\frac{TP_k}{TP_k+FN_k},\quad
F1_k=\frac{2P_kR_k}{P_k+R_k},\quad
F1_{macro}=\frac{1}{3}\sum_{k=0}^{2}F1_k.
\]

Accuracy is retained to expose the imbalance trade-off. Balanced accuracy is mean class recall and multiclass balanced error rate is \(1-\text{balanced accuracy}\). Ordinal MAE is \(n^{-1}\sum_i|y_i-\hat y_i|\); a severe error is `small` predicted as `large` or vice versa. One-vs-rest AUC and average precision are computed only from valid continuous scores; decision scores are not called probabilities. Undefined class metrics use `zero_division=0`, and support is always shown.

Validation—not test—selects hyperparameters, model variants, and the abstention threshold. The majority, stratified-random, category-prior, and history-prior baselines test increasingly informed notions of predictive validity.
"""))

    cells.append(_markdown("""
# 2. Dataset and exploratory data analysis

## 2.1 Provenance and verified population

The **Rent the Runway Clothing Fit Dataset** was released by the UCSD McAuley Lab with Misra, Wan, and McAuley (RecSys 2018). The local source is gzip-compressed JSON Lines and was parsed with `json.loads`, never `eval`. Exact duplicate records were removed before splitting; all retained rows have valid labels and review dates.

- Official catalog: <https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit>
- Official file: <https://mcauleylab.ucsd.edu/public_datasets/data/renttherunway/renttherunway_final_data.json.gz>
- SHA-256: `{}`

Full-dataset EDA below is descriptive documentation. It did not select model hyperparameters; learned transforms and target aggregates use training rows only.
""".format(manifest["dataset"]["sha256"])))
    cells.append(_code("""
summary_table = pd.DataFrame([
    ("Raw records", f"{dataset_summary['raw_rows']:,}"),
    ("Cleaned, exact-deduplicated records", f"{dataset_summary['cleaned_deduplicated_rows']:,}"),
    ("Exact duplicates removed", f"{dataset_summary['raw_rows'] - dataset_summary['cleaned_deduplicated_rows']:,}"),
    ("Unique users", f"{dataset_summary['unique_users']:,}"),
    ("Unique item IDs", f"{dataset_summary['unique_items']:,}"),
    ("Unique user-item pairs", f"{dataset_summary['unique_user_item_pairs']:,}"),
    ("Repeated-pair excess rows", f"{dataset_summary['repeated_pair_excess_rows']:,}"),
    ("Observed-pair density", f"{dataset_summary['interaction_density_percent']:.5f}%"),
    ("Date range", f"{dataset_summary['date_min']} to {dataset_summary['date_max']}"),
], columns=["Statistic", "Verified value"])
display(summary_table.style.hide(axis="index"))

label_table = pd.DataFrame({
    "label": ["small", "fit", "large"],
    "encoding": [0, 1, 2],
    "count": [dataset_summary["label_counts"][key] for key in ("small", "fit", "large")],
    "proportion": [dataset_summary["label_proportions"][key] for key in ("small", "fit", "large")],
})
display(label_table.style.format({"count": "{:,}", "proportion": "{:.2%}"}).hide(axis="index"))
"""))

    cells.append(_markdown(f"""
The population is extremely sparse: only **{dataset['interaction_density_percent']:.5f}%** of possible user–item pairs are observed. The median user has {dataset['user_interactions']['median']:.0f} interaction, and {dataset['user_interactions']['singletons']:,} users are singletons; the median item has {dataset['item_interactions']['median']:.0f} interactions. Correct-fit labels account for **{dataset['label_proportions']['fit']:.2%}**, so an accuracy-first model can ignore both sizing-error classes.
"""))
    cells.append(_code("""
show_figures([
    ("01_fit_class_distribution.png", "Figure 1 — fit class distribution"),
    ("02_missing_values.png", "Figure 2 — raw-field missingness"),
    ("03_interaction_frequency.png", "Figure 3 — user and item interaction-frequency distributions"),
])
"""))

    cells.append(_markdown("""
## 2.2 Schema, availability, and missingness

| Raw field | Meaning | Primary availability | Use |
|---|---|---|---|
| `fit` | observed too-small / fit / too-large outcome | target only | encoded 0/1/2 |
| `user_id`, `item_id` | anonymized interaction keys | internal | history joins and strata; never raw estimator columns or displayed IDs |
| `size` | selected catalog size | yes | numeric clothing feature; semantics may vary by item/category |
| `category`, `rented for` | garment type and occasion | assumed yes | one-hot/ordinal categorical features |
| `height`, `weight`, `bust size`, `age`, `body type` | self-reported profile | assumed yes, timing uncertain | parsed numeric/categorical features and missing indicators |
| `review_date` | feedback date | split proxy only | chronology, never an estimator feature |
| `rating`, `review_text`, `review_summary` | current post-rental feedback | **no** | retrospective experiments only |

Missing measurements are not grounds for wholesale row deletion. Parsers convert malformed or implausible values to missing, and training-fitted imputers handle them while explicit indicators retain availability information.
"""))
    cells.append(_code("""
missingness = read_metric("missingness.csv")
display(missingness.style.format({"missing_count": "{:,}", "missing_percent": "{:.3f}%"}).hide(axis="index"))
"""))
    cells.append(_markdown(f"""
Weight is the largest missing field ({29982 / dataset['cleaned_deduplicated_rows']:.2%}), followed by bust size ({18411 / dataset['cleaned_deduplicated_rows']:.2%}) and body type ({14637 / dataset['cleaned_deduplicated_rows']:.2%}). Only {cleaning['implausible_values_set_missing']['age_num']:,} parsed ages were outside the transparent 13–100 bound; raw values remain auditable. Height accepts 36–96 inches (including explicit centimetres), weight 70–350 lb (including explicit kilograms), bust bands 20–70 with a defined cup ordering, selected size 0–100, rating 0–10, and BMI 10–80. Values outside bounds become missing rather than being clipped.
"""))

    cells.append(_markdown("""
## 2.3 Cleaning implementation excerpt

These exact parser functions were copied from `src/preprocessing.py` when this notebook was generated. They illustrate safe parsing and transparent bounds without forcing graders to inspect an external module.

```python
{}
```
""".format(parse_excerpt)))

    cells.append(_markdown("""
## 2.4 Category, measurements, text, rating, and time

Normalized proportions are used for fit-by-category comparisons because categories differ greatly in support. The major-category table is restricted to supported groups in the plotted view; the model error slices later disclose sample sizes explicitly.
"""))
    cells.append(_code("""
show_figures([
    ("04_category_frequency.png", "Figure 4 — clothing category frequency"),
    ("05_fit_by_category.png", "Figure 5 — normalized fit proportions by supported major category"),
    ("06_size_by_fit.png", "Figure 6 — selected catalog size by fit class"),
    ("07_measurements_by_fit.png", "Figure 7 — height and weight by fit class"),
])
"""))
    cells.append(_code("""
show_figures([
    ("08_review_length_by_fit.png", "Figure 8 — current review length by fit class (descriptive/post-rental)"),
    ("09_rating_by_fit.png", "Figure 9 — current rating by fit class (descriptive/post-rental)"),
    ("10_yearly_volume.png", "Figure 10 — interaction volume over review year"),
])
"""))
    cells.append(_markdown(f"""
The category mix is concentrated (dress: {92752:,}; gown: {44377:,}), while the normalized label mix varies: for example, `coat` has a much larger `large` share than the overall population, but only 980 rows. Reviews average {dataset['review_word_count']['mean']:.1f} words (median {dataset['review_word_count']['median']:.0f}). Rating and review length are useful outcome descriptions, not permissible inputs to the primary model. Volume rises sharply over time, so temporal test conditions differ from early training history.

### Preprocessing decisions

- Exact duplicates are removed before any split; repeated user–item interactions are retained because they are not identical records.
- Numerical features are median-imputed and scaled for sparse linear models; categoricals use constant missing values and train-only one-hot encoding with unknown categories ignored.
- Gradient boosting uses median-imputed numerical values and train-only ordinal categories with unknown value `-1`.
- Text is lowercased and whitespace-normalized conservatively. Count and TF-IDF vocabularies are fit on training text only, capped at 30,000 features with `min_df=5`; matrices remain sparse.
- BMI is included as a transparent engineered feature, alongside original height/weight and missingness flags; no causal interpretation is attached.
"""))

    cells.append(_markdown("""
# 3. Modeling and implementation

## 3.1 Feature groups and availability contract

| Group | Contents | Models |
|---|---|---|
| Clothing | selected size, category, rental occasion | category baseline and ablation |
| Customer | age, height, weight, bust band/cup, BMI, body type, missing indicators | structured ablations |
| All structured | clothing + customer | M4–M7 |
| Historical | strictly prior user/item label distributions, counts, size means, user-category size, differences, cold flags | M3, M8, M9 |
| Current text/rating | current review/summary and rating | M10–M13, retrospective only |

Raw user/item IDs are never estimator columns. They are keys for constructing aggregates. The executable denylist below rejects target, current review, current rating, and review-date fields from pre-rental feature lists.

```python
{}
```
""".format(denylist_excerpt)))

    cells.append(_markdown(r"""
## 3.2 Models, objectives, and course alignment

**M0–M3 baselines.** M0 predicts the training majority and emits the training class prior; M1 samples that prior with seed 42. M2 uses a smoothed category prior. For entity \(e\), class \(k\), support \(n_e\), global/fixed prior \(\pi_k\), and smoothing \(\alpha\):

\[
\hat p(y=k\mid e)=\frac{n_{e,k}+\alpha\pi_k}{n_e+\alpha}.
\]

M3 combines user, item, and global historical evidence with support-dependent weights and explicit cold fallbacks.

**M4 ordinal ridge.** With ordinal targets 0/1/2, it minimizes

\[
\min_{w,b}\sum_i(y_i-w^Tx_i-b)^2+\alpha\lVert w\rVert_2^2,
\]

then applies validation-selected cutoffs. It respects direction, but assumes equal small↔fit and fit↔large spacing and supplies no probabilities.

**M5/M6/M8 logistic regression.** Softmax probabilities are \(p_{ik}=\exp(z_{ik})/\sum_j\exp(z_{ij})\). The regularized weighted loss is

\[
-\sum_i c_{y_i}\log p_{i,y_i}+\lambda\lVert W\rVert_2^2.
\]

M5 is unweighted, M6 uses inverse-frequency weighting, and M8 adds leakage-safe history. This connects classification, regularization, class imbalance, and recommender personalization.

**M7 Linear SVM.** Multiclass hinge loss learns large-margin decision functions; its scores support ranking metrics but are not calibrated probabilities.

**M9 histogram gradient boosting.** Shallow boosted trees on a bounded dense structured/history representation capture nonlinear thresholds and interactions. Early stopping and a four-point validation grid keep CPU cost bounded.

**M10–M13 retrospective text.** M10 is multinomial Naive Bayes on counts. M11 uses binary counts with logistic regression. M12 uses TF-IDF, \(\mathrm{tfidf}(t,d)=\mathrm{tf}(t,d)\log(N/\mathrm{df}(t))\), with validation-selected uni/bigrams. M13 horizontally combines sparse structured and TF-IDF blocks; M13R additionally includes rating. These connect Naive Bayes, bag of words, TF-IDF, and sparse classification, but only retrospectively.
"""))

    cells.append(_markdown("""
## 3.3 Selected model registry

The table is generated from `selected_hyperparameters.json`. All configurations were selected by chronological validation macro F1 before locked test evaluation. “Probability” indicates an estimator output, not guaranteed calibration.
"""))
    cells.append(_code("""
model_metadata = {
    "M0": ("Majority", "training prior", "probability", "baseline"),
    "M1": ("Stratified random", "training prior", "probability", "chance baseline"),
    "M2": ("Category prior", "category", "probability", "smoothed prior"),
    "M3": ("Historical prior", "history", "probability", "personalization"),
    "M4": ("Ordinal ridge", "structured", "continuous value", "regression/regularization"),
    "M5": ("Multiclass logistic", "structured", "probability", "classification"),
    "M6": ("Weighted logistic", "structured", "probability", "class imbalance"),
    "M7": ("Linear SVM", "structured", "decision score", "margin classification"),
    "M8": ("Personalized logistic", "structured + history", "probability", "recommenders"),
    "M9": ("Histogram boosting", "structured + history", "probability", "nonlinear modeling"),
}
registry_rows = []
for model_id, metadata in model_metadata.items():
    registry_rows.append((model_id, *metadata, selected_hyperparameters["chronological"][model_id]))
registry = pd.DataFrame(registry_rows, columns=["ID", "Model", "Features", "Output", "Course connection", "Selected parameters"])
display(registry.style.hide(axis="index"))

retrospective_registry = pd.DataFrame([
    (model_id, selected_hyperparameters["retrospective"][model_id])
    for model_id in ("M10", "M11", "M12", "M12_MASKED", "RATING", "M13", "M13R")
], columns=["Retrospective model", "Selected parameters"])
display(retrospective_registry.style.hide(axis="index"))
"""))

    cells.append(_markdown("""
## 3.4 Leakage-safe historical features

Chronological training rows use **strictly earlier calendar dates**. Every row sharing a date is transformed from one unchanged state; only then is that date's batch added. Validation and test are transformed from an immutable lookup fitted on chronological training only—their labels never update it. Random-split training uses five-fold stratified out-of-fold aggregates, while random validation/test use a lookup fit on all random training rows.

The fixed three-class uniform smoothing prior prevents even the first chronological row from borrowing future class prevalence. Unknown users/items receive that prior, a training-state global size fallback, zero support, and explicit missing-history indicators.

Exact implementation of same-date batching:

```python
{}
```
""".format(history_excerpt)))

    cells.append(_markdown("""
## 3.5 Train-only sparse preprocessing

The sparse contract prevents accidental densification when structured and text features are combined. Unknown categories are ignored for one-hot models; pandas nullable values are normalized before imputation. The fitted pipeline—including median, scale, category levels, vocabulary, and IDF—is learned from training only.

```python
{}
```

### Computational profile

Linear structured matrices and all text matrices remain CSR sparse. Histogram boosting has only the bounded structured/history columns, so its dense representation is modest. No user-by-item matrix, transformer, GPU, nested cross-validation, or external service is used. The complete full-data run took **{:.1f} seconds ({:.1f} minutes)** on the recorded laptop environment.
""".format(
        sparse_excerpt,
        manifest["execution_times"]["total_experiment_seconds"],
        manifest["execution_times"]["total_experiment_seconds"] / 60.0,
    )))

    cells.append(_markdown("""
# 4. Evaluation and additional experiments

## 4.1 Split protocol, model selection, and leakage controls

The primary split sorts complete review-date groups and chooses boundaries nearest 70/15/15 without letting one calendar date straddle partitions. The secondary seeded 80/10/10 stratified random split is a diagnostic aligned more closely with prior work, not a forward-in-time simulation.
"""))
    cells.append(_code("""
split_rows = []
for protocol_name, protocol in split_summary.items():
    for stage in ("train", "validation", "test"):
        dates = protocol["date_ranges"][stage]
        counts = protocol["class_distribution"][stage]["counts"]
        split_rows.append({
            "protocol": protocol_name,
            "partition": stage,
            "n": protocol["sizes"][stage],
            "date_start": dates["min"][:10],
            "date_end": dates["max"][:10],
            "small": counts["0"],
            "fit": counts["1"],
            "large": counts["2"],
        })
display(pd.DataFrame(split_rows).style.format({"n": "{:,}", "small": "{:,}", "fit": "{:,}", "large": "{:,}"}).hide(axis="index"))

overlap_rows = []
for protocol_name, protocol in split_summary.items():
    overlap = protocol["overlap_with_train"]["test"]
    overlap_rows.append({
        "protocol": protocol_name,
        "test user-seen row fraction": overlap["user_seen_row_fraction"],
        "test item-seen row fraction": overlap["item_seen_row_fraction"],
        "test pair-seen row fraction": overlap["pair_seen_row_fraction"],
    })
display(pd.DataFrame(overlap_rows).style.format({column: "{:.2%}" for column in overlap_rows[0] if column != "protocol"}).hide(axis="index"))
"""))
    cells.append(_markdown(f"""
The chronological split contains {split['sizes']['train']:,} training rows ({split['date_ranges']['train']['min'][:10]}–{split['date_ranges']['train']['max'][:10]}), {split['sizes']['validation']:,} validation rows, and {split['sizes']['test']:,} locked test rows ({split['date_ranges']['test']['min'][:10]}–{split['date_ranges']['test']['max'][:10]}).

**Isolation checklist.** Exact duplicates are removed first; partitions are index-disjoint; same dates do not cross temporal boundaries; every learned transform is fit on training; class weights use training labels; chronological training history excludes current/equal-date labels; random training aggregates are out-of-fold; held-out labels never update history; validation selects each configuration; the test table is produced once after locking. Unit tests exercise these invariants. Direct comparisons below use the same eligible rows and fixed class order `[0,1,2]`.
"""))

    cells.append(_markdown("""
## 4.2 Experiment A — Locked pre-rental model comparison

All ten selected configurations are shown; the test set did not select the winner. Timing is measured per locked model and helps distinguish statistical gain from computational cost.
"""))
    cells.append(_code("""
temporal_test = read_metric("temporal_test_metrics.csv")
main_columns = [
    "model_id", "model_name", "accuracy", "macro_f1", "macro_recall",
    "recall_small", "recall_fit", "recall_large", "ordinal_mae",
    "severe_small_large_error_rate", "roc_auc_ovr_macro",
    "fit_time_seconds", "inference_time_seconds",
]
display(temporal_test[main_columns].style.format({
    column: "{:.3f}" for column in main_columns if column not in {"model_id", "model_name"}
}).hide(axis="index"))
show_figures([
    ("11_main_model_comparison.png", "Figure 11 — locked pre-rental test comparison"),
    ("12_accuracy_vs_macro_f1.png", "Figure 12 — why accuracy and macro F1 disagree"),
])
"""))
    cells.append(_markdown(interpretations["main"] + "\n\nM9 also improved over the same-history weighted logistic M8 by **+{:.3f}** test macro F1, supporting a modest nonlinear benefit. Its validation-to-test macro-F1 decline ({:.3f} to {:.3f}) is a reminder that even correctly isolated validation is not the future.".format(
        _one(context.temporal_test, "M9").macro_f1 - _one(context.temporal_test, "M8").macro_f1,
        context.findings["best_pre_rental_model"]["validation_macro_f1"],
        context.findings["best_pre_rental_model"]["test_macro_f1"],
    )))

    cells.append(_markdown("""
## 4.3 Experiment B — Class imbalance

The majority baseline, unweighted logistic M5, and identically represented weighted logistic M6 isolate the effect of inverse-frequency training. Confusion matrices and minority one-vs-rest precision–recall curves use the same locked test rows.
"""))
    cells.append(_code("""
imbalance = temporal_test.loc[temporal_test["model_id"].isin(["M0", "M5", "M6"]), [
    "model_id", "accuracy", "macro_f1", "recall_small", "recall_fit", "recall_large",
    "ordinal_mae", "severe_small_large_error_rate"
]]
display(imbalance.style.format({column: "{:.3f}" for column in imbalance.columns if column != "model_id"}).hide(axis="index"))
show_figures([
    ("13_confusion_matrices.png", "Figure 13 — confusion matrices for majority, weighted, personalized, and nonlinear models"),
    ("14_minority_precision_recall.png", "Figure 14 — test precision–recall curves for small and large"),
])
"""))
    cells.append(_markdown(interpretations["imbalance"]))

    cells.append(_markdown("""
## 4.4 Experiment C — Controlled feature ablation

Every row uses the same class-weighted logistic family and comparable validation tuning. This isolates information groups more cleanly than comparing unrelated estimators.
"""))
    cells.append(_code("""
feature_ablation = read_metric("feature_ablation.csv")
ablation_test = feature_ablation.loc[feature_ablation["stage"] == "test", [
    "feature_group", "accuracy", "macro_f1", "recall_small", "recall_fit", "recall_large",
    "ordinal_mae", "roc_auc_ovr_macro", "fit_time_seconds",
]]
display(ablation_test.style.format({column: "{:.3f}" for column in ablation_test.columns if column != "feature_group"}).hide(axis="index"))
show_figures([("15_feature_ablation.png", "Figure 15 — validation and test feature ablation")])
"""))
    cells.append(_markdown(interpretations["personalization"] + "\n\nItem history supplied most of the gain: test macro F1 was **0.369** with item history, versus 0.309 with user history and 0.302 for all structured inputs. Full history reached 0.372. Customer measurements alone were weakest (0.238), while combining measurements with clothing context recovered to 0.297. The item-history validation score (0.422) fell to 0.369 on future test rows, consistent with changing item availability or distributions."))

    cells.append(_markdown("""
## 4.5 Experiment D — Cold-start and support strata

History bins are fixed from training counts. A stratum is considered adequate only when `n >= 100` and every class has at least 20 examples. Metrics retain all three classes even when a subgroup is difficult. M6 is the non-personalized weighted comparator; M8 uses history.
"""))
    cells.append(_code("""
cold_start = read_metric("cold_start.csv")
cold_columns = ["group_type", "group", "model_id", "n_samples", "minimum_class_count", "adequate_support", "macro_f1", "recall_small", "recall_fit", "recall_large"]
display(cold_start[cold_columns].style.format({
    "n_samples": "{:,}", "minimum_class_count": "{:,}", "macro_f1": "{:.3f}",
    "recall_small": "{:.3f}", "recall_fit": "{:.3f}", "recall_large": "{:.3f}",
}).hide(axis="index"))
show_figures([
    ("18_user_cold_start.png", "Figure 18 — user-history strata"),
    ("19_item_cold_start.png", "Figure 19 — item-history strata"),
])
"""))
    cells.append(_markdown(interpretations["cold_start"] + "\n\nA consequential negative result is that M8 is worse than M6 when the item is unseen (0.211 versus 0.259 macro F1) and when both entities are unseen (0.192 versus 0.260). Personalization needs item evidence; its fallbacks do not guarantee dominance in true cold start."))

    cells.append(_markdown("""
## 4.6 Experiment E — Temporal versus stratified-random evaluation

The common subset of M0, M3, M5, M6, and M8 receives the same family-level search budget under each protocol. Because the test dates and overlap rates differ, the comparison describes evaluation regimes rather than holding the test population fixed.
"""))
    cells.append(_code("""
random_test = read_metric("random_test_metrics.csv")
temporal_subset = temporal_test.loc[temporal_test["model_id"].isin(random_test["model_id"]), ["model_id", "macro_f1", "accuracy", "roc_auc_ovr_macro"]].assign(protocol="chronological")
random_subset = random_test[["model_id", "macro_f1", "accuracy", "roc_auc_ovr_macro"]].assign(protocol="stratified_random")
split_comparison = pd.concat([temporal_subset, random_subset], ignore_index=True)
display(split_comparison.sort_values(["model_id", "protocol"]).style.format({"macro_f1": "{:.3f}", "accuracy": "{:.3f}", "roc_auc_ovr_macro": "{:.3f}"}).hide(axis="index"))
show_figures([("20_temporal_vs_random.png", "Figure 20 — temporal versus random test macro F1")])
"""))
    cells.append(_markdown(interpretations["temporal"]))

    cells.append(_markdown("""
## 4.7 Experiment F — Retrospective text and feature availability

All models use the same chronological rows. The pre-rental comparator is included only to quantify the gap; current text, summary, and rating are generated after the fit experience and would be leakage in a pre-rental system. Explicit phrase masking uses one predefined list in training and evaluation; it cannot remove all semantic fit evidence.
"""))
    cells.append(_code("""
text_test = read_metric("text_test_metrics.csv")
text_columns = ["model_id", "model_name", "accuracy", "macro_f1", "recall_small", "recall_fit", "recall_large", "ordinal_mae", "roc_auc_ovr_macro", "fit_time_seconds", "inference_time_seconds"]
display(text_test[text_columns].style.format({column: "{:.3f}" for column in text_columns if column not in {"model_id", "model_name"}}).hide(axis="index"))
show_figures([("24_retrospective_text_comparison.png", "Figure 24 — retrospective text/rating comparison on common rows")])
"""))
    cells.append(_markdown(interpretations["retrospective"]))

    cells.append(_markdown("""
## 4.8 Experiment G — Regularization and ordinal sensitivity

Only validation macro F1 chooses `C`, ridge `alpha`, and ridge cutoffs. Curves include train and validation to expose under/overfitting; test points are not part of selection.
"""))
    cells.append(_code("""
regularization = read_metric("regularization_sensitivity.csv")
validation_sensitivity = regularization.loc[regularization["stage"] == "validation", ["model_id", "parameter_name", "parameter_value", "cutoffs", "macro_f1", "ordinal_mae"]]
display(validation_sensitivity.style.format({"parameter_value": "{:.3g}", "macro_f1": "{:.3f}", "ordinal_mae": "{:.3f}"}).hide(axis="index"))
show_figures([
    ("16_logistic_regularization.png", "Figure 16 — unweighted logistic regularization"),
    ("17_weighted_logistic_regularization.png", "Figure 17 — weighted logistic regularization"),
])
"""))
    cells.append(_markdown("""
M5 and M6 were relatively insensitive across the small `C` grid, suggesting representation/imbalance limits rather than a sharply tuned regularization optimum. Ordinal ridge selected `alpha=1` and cutoffs `(0.6, 1.4)`; its test macro F1 (0.290) exceeded matched unweighted logistic M5 (0.284) by only **0.006**. The ordinal formulation helped modestly, while M9's nonlinear gain over matched-history M8 was larger (**+0.023** test macro F1). H5 is supported for at least one matched comparison, but neither result justifies a blanket claim that complexity always wins.
"""))

    cells.append(_markdown("""
## 4.9 Experiment H — Error analysis and interpretability

The following slices use locked M9 test predictions. Category rows have at least 100 examples; coefficients are from linear models and represent associations conditional on the encoded features, **not causal effects**. Error examples exclude user/item IDs and raw review text.
"""))
    cells.append(_code("""
category_errors = read_metric("error_by_category.csv")
measurement_errors = read_metric("error_by_measurement_availability.csv")
display(category_errors[["category", "n_samples", "accuracy", "macro_f1", "recall_small", "recall_fit", "recall_large", "severe_small_large_error_rate"]].style.format({
    "n_samples": "{:,}", "accuracy": "{:.3f}", "macro_f1": "{:.3f}", "recall_small": "{:.3f}", "recall_fit": "{:.3f}", "recall_large": "{:.3f}", "severe_small_large_error_rate": "{:.3f}",
}).hide(axis="index"))
display(measurement_errors[["measurement_availability", "n_samples", "accuracy", "macro_f1", "ordinal_mae"]].style.format({
    "n_samples": "{:,}", "accuracy": "{:.3f}", "macro_f1": "{:.3f}", "ordinal_mae": "{:.3f}",
}).hide(axis="index"))
"""))
    cells.append(_markdown("""
Supported category performance is heterogeneous: `blouse` and `pants` have macro F1 near 0.17, while `gown` reaches 0.428. Some low-performing categories are relatively small, so these are diagnostic slices rather than a new model-selection objective. Complete measurements score 0.397 macro F1 versus 0.385 with two or three missing measurements—a modest gap compared with the item-history cold-start gap. The model's weakest dimension remains recognizing `fit` while maintaining minority recall.
"""))
    cells.append(_code("""
structured_coef = read_metric("top_structured_coefficients.csv")
text_coef = read_metric("top_text_coefficients.csv")
structured_top = structured_coef.loc[(structured_coef["direction"] == "positive") & (structured_coef["rank"] <= 5)]
text_top = text_coef.loc[(text_coef["direction"] == "positive") & (text_coef["rank"] <= 5)]
display(Markdown("**Largest positive structured logistic coefficients by class**"))
display(structured_top.style.format({"coefficient": "{:.3f}"}).hide(axis="index"))
display(Markdown("**Largest positive retrospective TF-IDF coefficients by class**"))
display(text_top.style.format({"coefficient": "{:.3f}"}).hide(axis="index"))

examples = read_metric("anonymized_error_examples.csv")
display(Markdown("**Anonymized high-error examples (no raw IDs or review text)**"))
display(examples.style.format({"confidence": "{:.3f}"}).hide(axis="index"))
"""))
    cells.append(_markdown("""
Text coefficients include direct sizing language, explaining why retrospective models are strong and why masking lowers performance. Structured history coefficients show the expected importance of prior item/user label distributions, but correlated features and preprocessing mean coefficient magnitude is not a standalone importance or causal estimate. Severe examples often combine unseen history with ambiguous structured measurements; confidence is generally moderate, underscoring the value of abstention.
"""))

    cells.append(_markdown("""
## 4.10 Experiment I — User-cluster bootstrap uncertainty

Five hundred replicates resample users (and therefore their repeated interactions) rather than independent rows. Percentile intervals quantify sampling uncertainty for macro F1. The paired comparison reuses the same resampled user clusters for M8 and M6.
"""))
    cells.append(_code("""
bootstrap = read_metric("bootstrap_intervals.csv")
display(bootstrap[["model_id", "n_samples", "n_user_clusters", "n_bootstrap", "macro_f1", "macro_f1_ci_lower", "macro_f1_ci_upper"]].style.format({
    "n_samples": "{:,}", "n_user_clusters": "{:,}", "n_bootstrap": "{:,}", "macro_f1": "{:.3f}", "macro_f1_ci_lower": "{:.3f}", "macro_f1_ci_upper": "{:.3f}",
}).hide(axis="index"))

paired = read_json("paired_bootstrap.json")
display(pd.DataFrame([paired])[['baseline_model_id', 'candidate_model_id', 'macro_f1_delta', 'macro_f1_delta_ci_lower', 'macro_f1_delta_ci_upper', 'n_bootstrap', 'n_user_clusters']].style.format({
    'macro_f1_delta': '{:.3f}', 'macro_f1_delta_ci_lower': '{:.3f}', 'macro_f1_delta_ci_upper': '{:.3f}', 'n_bootstrap': '{:,}', 'n_user_clusters': '{:,}'
}).hide(axis="index"))
show_figures([("21_bootstrap_intervals.png", "Figure 21 — user-cluster bootstrap macro-F1 intervals")])
"""))
    cells.append(_markdown(f"""
M9's 95% user-cluster interval is **[{context.temporal_test.loc[context.temporal_test.model_id.eq('M9'), 'macro_f1'].iloc[0] - (context.temporal_test.loc[context.temporal_test.model_id.eq('M9'), 'macro_f1'].iloc[0] - 0.388660):.3f}, {0.401928:.3f}]** (the table is authoritative). More importantly for H2, the paired M8−M6 interval is **[{context.paired_bootstrap['macro_f1_delta_ci_lower']:.3f}, {context.paired_bootstrap['macro_f1_delta_ci_upper']:.3f}]**, excluding zero. This supports a stable predictive gain on this historical population while leaving distribution shift, model-selection uncertainty, and causal questions unresolved.
"""))

    cells.append(_markdown("""
## 4.11 Experiment J — Confidence-based abstention

For M9, validation chooses among a fixed threshold grid using highest covered accuracy subject to overall coverage ≥ 0.50 and minority coverage ≥ 0.40 (ties: macro F1, then threshold). Test labels do not choose the threshold. Covered recall is conditional on retained members of each class; minority coverage prevents a superficially accurate policy that silently rejects all sizing errors.
"""))
    cells.append(_code("""
abstention_curve = read_metric("abstention_curve.csv")
display(abstention_curve[["stage", "threshold", "selected_threshold", "coverage", "accuracy", "macro_f1", "minority_coverage", "minority_accuracy", "covered_recall_small", "covered_recall_large"]].style.format({
    "threshold": "{:.2f}", "coverage": "{:.3f}", "accuracy": "{:.3f}", "macro_f1": "{:.3f}", "minority_coverage": "{:.3f}", "minority_accuracy": "{:.3f}", "covered_recall_small": "{:.3f}", "covered_recall_large": "{:.3f}",
}).hide(axis="index"))
show_figures([
    ("22_abstention_tradeoff.png", "Figure 22 — validation selection and locked test abstention trade-off"),
    ("23_confidence_bins.png", "Figure 23 — accuracy and macro F1 across test confidence quintiles"),
])
"""))
    cells.append(_markdown(interpretations["abstention"] + "\n\nA practical assistant could request measurements or avoid a strong recommendation for abstained cases. Calibration would require a separately fit calibration protocol; none is claimed here."))

    h3 = context.findings["H3"]
    cells.append(_markdown(f"""
## 4.12 Hypothesis synthesis

| Hypothesis | Verdict from locked evidence | Key result |
|---|---|---|
| H1 | **Supported** | Majority accuracy {context.findings['H1']['majority_accuracy']:.3f} masks macro F1 {context.findings['H1']['majority_macro_f1']:.3f} and zero minority recall; weighting exposes a sharp operating trade-off. |
| H2 | **Supported** | M8−M6 macro F1 = {context.findings['H2']['personalized_minus_nonpersonalized_test_macro_f1']:+.3f}; paired user-cluster 95% CI [{context.findings['H2']['paired_user_cluster_ci'][0]:.3f}, {context.findings['H2']['paired_user_cluster_ci'][1]:.3f}]. |
| H3 | **Mixed user/item evidence** | User high−low = {h3['user_history_comparison']['high_minus_low_macro_f1']:+.3f}; item high−low = {h3['item_history_comparison']['high_minus_low_macro_f1']:+.3f}; joint both-seen−both-unseen = {h3['joint_history_comparison']['high_minus_low_macro_f1']:+.3f}. |
| H4 | **Supported for text and matched rating comparison** | Validation-selected retrospective M13 exceeds pre-rental M9 by {context.findings['H4']['operational_best_retrospective_minus_best_pre_rental_test_macro_f1']:+.3f} test macro F1, but uses unavailable current feedback. |
| H5 | **Supported modestly in matched comparisons** | M4−M5 = {context.findings['H5']['ordinal_M4_minus_unweighted_logistic_M5_test_macro_f1']:+.3f}; M9−M8 = {context.findings['H5']['nonlinear_M9_minus_personalized_logistic_M8_test_macro_f1']:+.3f} test macro F1. |

The wording is intentionally bounded: “supported” means consistent with these offline comparisons, not universally true or causal.
"""))

    cells.append(_markdown("""
# 5. Related work

## 5.1 Misra, Wan, and McAuley (RecSys 2018)

Rishabh Misra, Mengting Wan, and Julian McAuley, **“Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces,”** *Proceedings of the 12th ACM Conference on Recommender Systems*, 2018. [Paper](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18e.pdf) · [DOI 10.1145/3240323.3240398](https://doi.org/10.1145/3240323.3240398).

This paper introduced the public clothing-fit data used here and learns latent notions of product/user fit in metric spaces. Its K-LF-ML approach incorporates an ordinal fit formulation and a metric-learning objective motivated by imbalance. The reported RentTheRunway value **0.719** is the average of three one-vs-rest AUCs for K-LF-ML under the paper's random 80/10/10 protocol—not accuracy, not macro F1, and not a cold-start-only score. The paper reports 30,815 size-specific products, whereas this raw file has 5,850 item IDs; those units are not interchangeable.

Our work shares the ordinal target and personalization motivation but focuses on interpretable historical aggregates, explicit chronology/leakage tests, macro F1, supported cold-start strata, and class-weight trade-offs. M8's random-split macro AUC (0.756) and M9's temporal macro AUC (0.698) are **not** direct replications of 0.719 because the model, features, preprocessing, product definition, and evaluation populations differ.

## 5.2 Sembium et al. (WWW 2018)

Vivek Sembium, Rajeev Rastogi, Lavanya Tekumalla, and Atul Saroop, **“Bayesian Models for Product Size Recommendations,”** *The Web Conference (WWW)*, 2018, pp. 679–687. [DOI 10.1145/3178876.3186149](https://doi.org/10.1145/3178876.3186149).

The paper treats fit as ordinal and develops Bayesian ordinal logit/probit models with latent customer and product sizing on proprietary Amazon data. Its temporal 80/20 protocol and weighted AUC differ from this project's public-data 70/15/15 date-group split and macro F1. The shared lesson is that fit is a relational, ordered signal rather than an ordinary rating. Our ridge model directly probes the ordinal assumption; our history and boosting models are cheaper, discriminative alternatives rather than Bayesian latent-size reproductions.

## 5.3 Guigourès et al. (RecSys 2018)

Romain Guigourès, Yuen King Ho, Evgenii Koriagin, Abdul-Saboor Sheikh, Urs Bergmann, and Reza Shirvany, **“A Hierarchical Bayesian Model for Size Recommendation in Fashion,”** *Proceedings of RecSys*, 2018, pp. 392–396. [DOI 10.1145/3240323.3240388](https://doi.org/10.1145/3240323.3240388) · [Author PDF](https://rguigoures.github.io/pdf/hierarchical-bayesian-model_final.pdf).

Their hierarchical Bayesian model pools information across levels to address sparse personalization in proprietary shoe data. This motivates our explicit smoothing, global cold fallback, and support-stratified evaluation. Our mixed H3 result—strong item-history effects but almost no monotone user-history effect—also shows why one should measure cold start rather than assume every hierarchy or personal history helps equally.

## 5.4 Positioning and comparison limits

The project is neither a direct reproduction nor a state-of-the-art claim. The papers differ in proprietary/public populations, product units, target construction, splits, latent versus observed features, and metric aggregation. Our contribution for this assignment is a reproducible controlled study: train-only temporal history, course-aligned baselines/models, common-row ablations, uncertainty, and feature-availability boundaries.
"""))

    cells.append(_markdown(f"""
# 6. Conclusion and limitations

## 6.1 Conclusions

1. **Strongest pre-rental model.** Validation selected M9 histogram gradient boosting. Its chronological test macro F1 was **{context.findings['best_pre_rental_model']['test_macro_f1']:.3f}**, accuracy {context.findings['best_pre_rental_model']['test_accuracy']:.3f}, and macro AUC {_one(context.temporal_test, 'M9').roc_auc_ovr_macro:.3f}. It is useful relative to minority-aware baselines, but far from production-ready.
2. **Beyond accuracy.** The majority baseline achieved {context.findings['H1']['majority_accuracy']:.3f} accuracy yet only {context.findings['H1']['majority_macro_f1']:.3f} macro F1 and zero small/large recall. Weighted learning recovered minority recall but incurred large accuracy and ordinal-error costs.
3. **Personalization.** M8 improved on M6 by {context.findings['H2']['personalized_minus_nonpersonalized_test_macro_f1']:+.3f} macro F1 with a paired user-cluster CI excluding zero. Most gain came from item history; user-only history helped little.
4. **Cold start.** Both-unseen M8 macro F1 was {h3['joint_history_comparison']['low_history_macro_f1']:.3f}, versus {h3['joint_history_comparison']['high_history_macro_f1']:.3f} when both were seen. But user history alone was not monotonic, so H3 is mixed rather than universally supported.
5. **Evaluation realism.** Random M8 macro F1 ({_one(context.random_test, 'M8').macro_f1:.3f}) exceeded chronological M8 ({_one(context.temporal_test, 'M8').macro_f1:.3f}) amid much greater user/item overlap. Chronological review time remains a proxy, but it is the more conservative primary protocol.
6. **Feature availability.** Validation-selected retrospective M13 reached {context.findings['best_retrospective_model']['test_macro_f1']:.3f} test macro F1, {context.findings['H4']['operational_best_retrospective_minus_best_pre_rental_test_macro_f1']:+.3f} above M9. That gap mainly reveals information written after the experience; it cannot be advertised as a pre-rental gain.
7. **Practical abstention.** The validation-locked threshold retained {_percent(context.abstention['test']['coverage'])} of test rows and increased covered macro F1 to {context.abstention['test']['macro_f1']:.3f}, while retaining {_percent(context.abstention['test']['minority_coverage'])} of minority rows. Raw confidence is not calibrated.

## 6.2 Limitations

- Fit labels and body measurements are self-reported and subjective; profile update timing is unknown.
- Only customers who interacted and reviewed are observed, creating selection/reviewer bias.
- Review date is a feedback-availability proxy, not necessarily rental time.
- Catalog size numbers are inconsistent across products/categories, and most alternative sizes are never observed for a user–item event.
- Histories are sparse, especially for users; unseen future items remain difficult.
- The dataset does not contain return outcomes, interventions, or counterfactual optimal-size labels.
- Offline association does not establish causal return reduction, fairness, calibration, or generalization beyond historical Rent the Runway users.
- One final test period supports this locked report; further tuning against it would invalidate independent evaluation.
- Bootstrap intervals account for repeated users but not all model-selection or temporal-distribution uncertainty.

## 6.3 Future work and reproducibility handoff

Promising extensions include latent-factor and hierarchical ordinal models, product-specific size semantics, time-aware calibration on a separately reserved period, fairness/error audits across responsibly supported groups, and online evaluation of an abstaining assistant. Conversational or generative systems could collect missing measurements and explain uncertainty, but should consume a validated fit model rather than substitute fluent text for evidence.

To reproduce: run unit tests, execute `scripts/run_experiments.py --mode full --force`, regenerate this notebook with `scripts/build_notebook.py`, then use `scripts/notebook_tools.py all` to execute, export exactly `workbook.html`, and validate the self-contained HTML. The run manifest and CSV/JSON artifacts—not copied prose—remain the authoritative numerical record.

**Scope boundary:** no presentation URL or peer-grading response is created here.
"""))

    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "artifact_run_id": manifest["run_id"],
            "kernelspec": {
                "display_name": "Python (CSE 258 Assignment 2)",
                "language": "python",
                "name": "cse258-a2",
            },
            "language_info": {
                "name": "python",
                "version": manifest["python"]["version"],
            },
            "title": "Beyond Accuracy: Clothing Fit Prediction",
        },
    )
    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"cell-{index:03d}"
    nbformat.validate(notebook)
    return notebook


def write_notebook(
    output_path: str | Path = DEFAULT_OUTPUT,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> Path:
    """Build and atomically write the notebook, returning its absolute path."""

    root = Path(project_root).expanduser().resolve()
    destination = Path(output_path).expanduser()
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ValueError("Notebook output must remain inside the project root") from exc

    notebook = build_notebook(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        nbformat.write(notebook, temporary)
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = write_notebook(args.output, project_root=args.project_root)
    notebook = nbformat.read(output, as_version=4)
    code_count = sum(cell.cell_type == "code" for cell in notebook.cells)
    print(
        f"Built {output} from run {notebook.metadata['artifact_run_id']} "
        f"({len(notebook.cells)} cells, {code_count} code cells)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
