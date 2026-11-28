"""Programmatic descriptive tables and publication-readable EDA figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import LABEL_NAMES

EXPECTED_RAW_FIELDS = [
    "fit",
    "user_id",
    "item_id",
    "bust size",
    "weight",
    "rating",
    "rented for",
    "review_text",
    "body type",
    "review_summary",
    "category",
    "height",
    "size",
    "age",
    "review_date",
]


def _save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def missingness_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Count absent, null, and blank field values over all raw rows."""

    rows: list[dict[str, Any]] = []
    total = len(raw)
    for field in EXPECTED_RAW_FIELDS:
        if field not in raw:
            missing = total
        else:
            values = raw[field]
            blank = values.astype("string").str.strip().eq("").fillna(False)
            missing = int((values.isna() | blank).sum())
        rows.append(
            {
                "field": field,
                "missing_count": missing,
                "missing_percent": 100.0 * missing / total if total else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("missing_percent", ascending=False, ignore_index=True)


def summarize_dataset(raw: pd.DataFrame, clean: pd.DataFrame) -> dict[str, Any]:
    """Return JSON-safe verified dimensions, interactions, dates, and classes."""

    user_counts = clean.groupby("user_id", observed=True).size()
    item_counts = clean.groupby("item_id", observed=True).size()
    unique_pairs = clean[["user_id", "item_id"]].drop_duplicates().shape[0]
    n_users = int(clean["user_id"].nunique())
    n_items = int(clean["item_id"].nunique())
    possible_pairs = n_users * n_items
    label_counts = clean["fit"].value_counts().reindex(LABEL_NAMES, fill_value=0)
    label_proportions = label_counts / len(clean)
    dates = clean["review_datetime"]
    return {
        "raw_rows": int(len(raw)),
        "cleaned_deduplicated_rows": int(len(clean)),
        "columns": sorted(column for column in raw.columns if not column.startswith("_")),
        "unique_users": n_users,
        "unique_items": n_items,
        "unique_user_item_pairs": int(unique_pairs),
        "repeated_pair_excess_rows": int(len(clean) - unique_pairs),
        "interaction_density_percent": 100.0 * unique_pairs / possible_pairs,
        "interaction_sparsity_percent": 100.0 * (1.0 - unique_pairs / possible_pairs),
        "date_min": dates.min().date().isoformat(),
        "date_max": dates.max().date().isoformat(),
        "label_counts": {name: int(label_counts[name]) for name in LABEL_NAMES},
        "label_proportions": {name: float(label_proportions[name]) for name in LABEL_NAMES},
        "user_interactions": {
            "mean": float(user_counts.mean()),
            "median": float(user_counts.median()),
            "p95": float(user_counts.quantile(0.95)),
            "p99": float(user_counts.quantile(0.99)),
            "max": int(user_counts.max()),
            "singletons": int((user_counts == 1).sum()),
        },
        "item_interactions": {
            "mean": float(item_counts.mean()),
            "median": float(item_counts.median()),
            "p95": float(item_counts.quantile(0.95)),
            "p99": float(item_counts.quantile(0.99)),
            "max": int(item_counts.max()),
            "singletons": int((item_counts == 1).sum()),
        },
        "review_word_count": {
            "mean": float(clean["review_word_count"].mean()),
            "median": float(clean["review_word_count"].median()),
            "p95": float(clean["review_word_count"].quantile(0.95)),
        },
    }


def generate_eda_artifacts(
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    metrics_dir: str | Path,
    figures_dir: str | Path,
    *,
    minimum_category_support: int = 500,
) -> dict[str, list[str]]:
    """Generate all required descriptive tables and ten bounded figures."""

    metrics_dir = Path(metrics_dir)
    figures_dir = Path(figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {"small": "#d95f02", "fit": "#1b9e77", "large": "#7570b3"}

    summary = summarize_dataset(raw, clean)
    summary_path = metrics_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    missing = missingness_table(raw)
    missing_path = metrics_dir / "missingness.csv"
    missing.to_csv(missing_path, index=False)

    table_paths = [summary_path, missing_path]
    figure_paths: list[Path] = []

    # 1. Fit class distribution.
    class_counts = clean["fit"].value_counts().reindex(LABEL_NAMES)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(class_counts.index, class_counts.values, color=[palette[x] for x in class_counts.index])
    ax.bar_label(bars, labels=[f"{n:,}\n({n / len(clean):.1%})" for n in class_counts])
    ax.set(title="Observed fit outcomes are strongly imbalanced", xlabel="Fit label", ylabel="Interactions")
    ax.margins(y=0.18)
    path = figures_dir / "01_fit_class_distribution.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 2. Missingness.
    shown_missing = missing.loc[missing["missing_count"] > 0].sort_values("missing_percent")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(shown_missing["field"], shown_missing["missing_percent"], color="#4c78a8")
    ax.set(title="Missing or blank values in raw fields", xlabel="Missing rows (%)", ylabel="")
    path = figures_dir / "02_missing_values.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 3. User and product interaction frequencies.
    user_counts = clean.groupby("user_id").size()
    item_counts = clean.groupby("item_id").size()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, counts, title in zip(
        axes, [user_counts, item_counts], ["Interactions per user", "Interactions per item"], strict=True
    ):
        bins = np.logspace(0, np.log10(counts.max() + 1), 30)
        ax.hist(counts, bins=bins, color="#4c78a8", alpha=0.85)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(title=title, xlabel="Interaction count (log)", ylabel="Entities (log)")
    path = figures_dir / "03_interaction_frequency.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 4. Top clothing categories.
    category_counts = clean["category"].value_counts().rename_axis("category").reset_index(name="count")
    category_counts.to_csv(metrics_dir / "category_counts.csv", index=False)
    table_paths.append(metrics_dir / "category_counts.csv")
    top_categories = category_counts.head(15).sort_values("count")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_categories["category"], top_categories["count"], color="#59a14f")
    ax.set(title="Most frequent clothing categories", xlabel="Interactions", ylabel="")
    path = figures_dir / "04_category_frequency.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 5. Normalized label composition for supported major categories.
    supported = category_counts.loc[
        category_counts["count"] >= minimum_category_support, "category"
    ].head(15)
    category_fit = pd.crosstab(clean["category"], clean["fit"], normalize="index").reindex(
        index=supported, columns=LABEL_NAMES, fill_value=0
    )
    category_fit.assign(support=clean["category"].value_counts().reindex(supported)).to_csv(
        metrics_dir / "fit_by_major_category.csv"
    )
    table_paths.append(metrics_dir / "fit_by_major_category.csv")
    fig, ax = plt.subplots(figsize=(9, 6))
    category_fit.plot(
        kind="barh", stacked=True, color=[palette[x] for x in LABEL_NAMES], ax=ax, width=0.8
    )
    ax.set(
        title=f"Fit-label proportions by category (support ≥ {minimum_category_support:,})",
        xlabel="Within-category proportion",
        ylabel="",
        xlim=(0, 1),
    )
    ax.legend(title="Fit", loc="lower right")
    path = figures_dir / "05_fit_by_category.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 6. Selected catalog-size distribution by fit (bounded violin sample).
    size_sample = clean[["fit", "size_num"]].dropna()
    if len(size_sample) > 60_000:
        size_sample = size_sample.sample(60_000, random_state=42)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.violinplot(
        data=size_sample,
        x="fit",
        y="size_num",
        order=LABEL_NAMES,
        hue="fit",
        palette=palette,
        legend=False,
        cut=0,
        inner="quartile",
        ax=ax,
    )
    ax.set(title="Selected catalog size by observed fit", xlabel="Fit label", ylabel="Selected size")
    path = figures_dir / "06_size_by_fit.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 7. Height and weight by fit.
    measurement_sample = clean[["fit", "height_inches", "weight_lbs"]]
    if len(measurement_sample) > 80_000:
        measurement_sample = measurement_sample.sample(80_000, random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column, label in zip(
        axes,
        ["height_inches", "weight_lbs"],
        ["Height (inches)", "Weight (lb)"],
        strict=True,
    ):
        sns.boxplot(
            data=measurement_sample,
            x="fit",
            y=column,
            order=LABEL_NAMES,
            hue="fit",
            palette=palette,
            legend=False,
            showfliers=False,
            ax=ax,
        )
        ax.set(xlabel="Fit label", ylabel=label, title=f"{label} by fit")
    path = figures_dir / "07_measurements_by_fit.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 8. Review length by fit (descriptive/post-rental only).
    review_sample = clean[["fit", "review_word_count"]]
    if len(review_sample) > 80_000:
        review_sample = review_sample.sample(80_000, random_state=42)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(
        data=review_sample,
        x="fit",
        y="review_word_count",
        order=LABEL_NAMES,
        hue="fit",
        palette=palette,
        legend=False,
        showfliers=False,
        ax=ax,
    )
    ax.set(title="Review length by fit (post-rental description)", xlabel="Fit label", ylabel="Words")
    path = figures_dir / "08_review_length_by_fit.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 9. Within-fit rating distribution.
    rating_fit = pd.crosstab(clean["fit"], clean["rating_num"], normalize="index").reindex(
        index=LABEL_NAMES
    )
    rating_fit.to_csv(metrics_dir / "rating_by_fit.csv")
    table_paths.append(metrics_dir / "rating_by_fit.csv")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.heatmap(rating_fit, annot=True, fmt=".1%", cmap="Blues", ax=ax)
    ax.set(title="Rating distribution within each fit label (post-rental)", xlabel="Rating", ylabel="Fit")
    path = figures_dir / "09_rating_by_fit.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    # 10. Yearly volume avoids an unreadable 87-month chart in the HTML.
    yearly = clean.groupby(clean["review_datetime"].dt.year).size().rename("interactions")
    yearly.to_csv(metrics_dir / "yearly_volume.csv")
    table_paths.append(metrics_dir / "yearly_volume.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(yearly.index, yearly.values, marker="o", color="#e15759", linewidth=2)
    ax.set(title="Review interaction volume over time", xlabel="Review year", ylabel="Interactions")
    path = figures_dir / "10_yearly_volume.png"
    _save_figure(fig, path)
    figure_paths.append(path)

    return {
        "tables": [str(path) for path in table_paths],
        "figures": [str(path) for path in figure_paths],
    }

