"""Focused regression tests for the deterministic artifact-backed notebook."""

from __future__ import annotations

import nbformat

from scripts.build_notebook import (
    PROJECT_ROOT,
    REQUIRED_FIGURES,
    build_notebook,
    load_artifact_context,
)


def test_artifact_context_requires_one_verified_full_population() -> None:
    context = load_artifact_context(PROJECT_ROOT)

    assert context.manifest["mode"] == "full"
    assert context.manifest["status"] == "FULL_RUN_PASSED"
    assert all(
        context.manifest["experiments"][experiment] == "FULL_RUN_PASSED"
        for experiment in "ABCDEFGHIJ"
    )
    assert context.manifest["run_id"] == context.findings["run_id"]
    assert context.temporal_test["n_samples"].nunique() == 1
    assert int(context.temporal_test["n_samples"].iloc[0]) == int(
        context.splits["chronological"]["sizes"]["test"]
    )


def test_generated_notebook_is_deterministic_complete_and_unexecuted() -> None:
    first = build_notebook(PROJECT_ROOT)
    second = build_notebook(PROJECT_ROOT)

    assert nbformat.writes(first) == nbformat.writes(second)
    nbformat.validate(first)
    assert len(first.cells) >= 50
    assert len({cell.id for cell in first.cells}) == len(first.cells)

    source = "\n".join(cell.source for cell in first.cells)
    required_headings = (
        "# 0. Setup and reproducibility",
        "# 1. Predictive task",
        "# 2. Dataset and exploratory data analysis",
        "# 3. Modeling and implementation",
        "# 4. Evaluation and additional experiments",
        "# 5. Related work",
        "# 6. Conclusion and limitations",
    )
    for heading in required_headings:
        assert heading in source
    for experiment in "ABCDEFGHIJ":
        assert f"Experiment {experiment}" in source
    for figure in REQUIRED_FIGURES:
        assert figure in source

    # The generated notebook must stay repository-relative and clean; execution
    # and export are separate, explicitly verified steps.
    assert str(PROJECT_ROOT) not in source
    for cell in first.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is None
            assert cell.outputs == []


def test_notebook_exposes_implementation_and_availability_boundaries() -> None:
    notebook = build_notebook(PROJECT_ROOT)
    source = "\n".join(cell.source for cell in notebook.cells)

    assert "def parse_height_inches" in source
    assert "def sparse_structured_preprocessor" in source
    assert "def fit_transform_chronological" in source
    assert "assert_pre_rental_features" in source
    assert "not deployable before rental" in source
    assert "Validation—not test—selects" in source
    assert "same-date batching" in source
    assert "paired user-cluster" in source.lower()
