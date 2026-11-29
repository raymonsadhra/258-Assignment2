from __future__ import annotations

import hashlib
import json
import socket
import sys
from pathlib import Path

import nbformat
import pytest

from scripts.notebook_tools import (
    DEFAULT_EXECUTED_NOTEBOOK,
    DEFAULT_NOTEBOOK,
    DEFAULT_REQUIRED_SECTION_PHRASES,
    KERNEL_NAME,
    _update_run_manifest,
    create_local_kernelspec,
    execute_notebook,
    export_workbook_html,
    main,
    run_all,
    validate_workbook_html,
)


def _valid_html(*, image_source: str = "data:image/png;base64,AA==") -> str:
    headings = "".join(f"<h2>{phrase}</h2>" for phrase in DEFAULT_REQUIRED_SECTION_PHRASES)
    return (
        "<!DOCTYPE html>\n"
        "<html><head><title>Workbook</title></head><body>"
        f"{headings}"
        '<div class="jp-OutputArea-output" data-mime-type="text/plain">'
        "<pre>model output</pre>"
        "<table><tr><th>metric</th></tr><tr><td>0.75</td></tr></table>"
        f'<img alt="embedded figure" src="{image_source}"></div>'
        "</body></html>"
    )


def _write_workbook(root: Path, html: str) -> Path:
    workbook = root / "workbook.html"
    workbook.write_text(html, encoding="utf-8")
    return workbook


def test_canonical_notebook_is_the_default_execution_destination() -> None:
    assert DEFAULT_EXECUTED_NOTEBOOK == DEFAULT_NOTEBOOK
    assert len(DEFAULT_REQUIRED_SECTION_PHRASES) == 7
    assert DEFAULT_REQUIRED_SECTION_PHRASES[0] == "Setup"
    assert DEFAULT_REQUIRED_SECTION_PHRASES[-1] == "Conclusion and limitations"


def test_manifest_update_records_hash_reports_and_artifacts(tmp_path: Path) -> None:
    notebook_path = tmp_path / DEFAULT_NOTEBOOK
    notebook_path.parent.mkdir(parents=True)
    notebook_path.write_bytes(b"notebook bytes")
    workbook_path = _write_workbook(tmp_path, _valid_html())
    manifest_path = tmp_path / "artifacts" / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "artifacts": ["artifacts/metrics/existing.csv"],
                "notebook": {
                    "execution_status": "NOT_STARTED",
                    "html_export_status": "NOT_STARTED",
                },
            }
        ),
        encoding="utf-8",
    )
    execute_report = {
        "action": "execute",
        "executed_notebook": str(notebook_path),
        "success": True,
    }
    export_report = {
        "action": "export",
        "workbook_html": str(workbook_path),
        "success": True,
    }
    validation_report = {"action": "validate", "valid": True, "errors": []}

    report = _update_run_manifest(
        project_root=tmp_path,
        execute_report=execute_report,
        export_report=export_report,
        validation_report=validation_report,
    )

    workbook_bytes = workbook_path.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert report["success"] is True
    assert report["artifacts_appended"] == [
        "notebooks/clothing_fit_prediction.ipynb",
        "workbook.html",
    ]
    assert manifest["artifacts"][-2:] == report["artifacts_appended"]
    assert manifest["notebook"]["execution_report"] == execute_report
    assert manifest["notebook"]["html_export_report"] == export_report
    assert manifest["notebook"]["html_validation_report"] == validation_report
    assert manifest["notebook"]["workbook_bytes"] == len(workbook_bytes)
    assert manifest["notebook"]["workbook_sha256"] == hashlib.sha256(
        workbook_bytes
    ).hexdigest()
    assert json.loads(json.dumps(report)) == report


def test_create_local_kernelspec_points_to_exact_interpreter(tmp_path: Path) -> None:
    report = create_local_kernelspec(
        project_root=tmp_path,
        python_executable=sys.executable,
    )
    expected = tmp_path / ".jupyter" / "kernels" / KERNEL_NAME / "kernel.json"

    assert Path(report["kernel_json"]) == expected
    specification = json.loads(expected.read_text(encoding="utf-8"))
    assert Path(specification["argv"][0]) == Path(sys.executable).resolve()
    assert specification["argv"][1:] == [
        "-m",
        "ipykernel_launcher",
        "-f",
        "{connection_file}",
    ]
    assert specification["display_name"] == "Python (CSE 258 Assignment 2)"
    assert specification["language"] == "python"
    assert json.loads(json.dumps(report)) == report


def test_validator_accepts_exact_doctype_outputs_and_embedded_images(
    tmp_path: Path,
) -> None:
    _write_workbook(tmp_path, _valid_html())
    report = validate_workbook_html(project_root=tmp_path)

    assert report["valid"] is True
    assert all(report["checks"].values())
    assert all(report["phrase_presence"].values())
    assert report["local_image_sources"] == []
    assert report["error_markers"] == []
    assert json.loads(json.dumps(report)) == report


@pytest.mark.parametrize(
    ("html", "failed_check"),
    [
        ("\n" + _valid_html(), "exact_doctype"),
        (
            _valid_html().replace("<h2>Related work</h2>", ""),
            "required_section_phrases",
        ),
        (
            _valid_html().replace(
                '<div class="jp-OutputArea-output" data-mime-type="text/plain">'
                "<pre>model output</pre>",
                "<div><pre>model output</pre>",
            ),
            "has_code_outputs",
        ),
        (
            _valid_html().replace(
                '<img alt="embedded figure" src="data:image/png;base64,AA==">',
                "",
            ),
            "has_rendered_figure",
        ),
        (
            _valid_html().replace(
                "<table><tr><th>metric</th></tr><tr><td>0.75</td></tr></table>",
                "",
            ),
            "has_rendered_table",
        ),
        (
            _valid_html().replace(
                "<pre>model output</pre>",
                '<pre class="output_error">Traceback (most recent call last)</pre>',
            ),
            "no_traceback_or_error_outputs",
        ),
        (
            _valid_html(image_source="artifacts/figures/local.png"),
            "no_local_image_sources",
        ),
        (
            _valid_html(image_source="https://example.test/figure.png"),
            "self_contained_image_sources",
        ),
    ],
)
def test_validator_rejects_each_required_failure(
    tmp_path: Path,
    html: str,
    failed_check: str,
) -> None:
    _write_workbook(tmp_path, html)
    report = validate_workbook_html(project_root=tmp_path)

    assert report["valid"] is False
    assert report["checks"][failed_check] is False
    assert report["errors"]
    if failed_check == "no_local_image_sources":
        assert report["local_image_sources"] == ["artifacts/figures/local.png"]
    if failed_check == "self_contained_image_sources":
        assert report["non_self_contained_image_sources"] == [
            "https://example.test/figure.png"
        ]
    if failed_check == "no_traceback_or_error_outputs":
        assert report["error_markers"]


def test_validator_reports_missing_workbook_without_throwing(tmp_path: Path) -> None:
    report = validate_workbook_html(project_root=tmp_path)
    assert report["valid"] is False
    assert report["checks"]["exists"] is False
    assert "Missing workbook HTML" in report["errors"][0]


def test_run_all_executes_canonical_notebook_and_updates_manifest(
    tmp_path: Path,
) -> None:
    # Managed sandboxes may prohibit even loopback sockets, which Jupyter
    # kernels require.  The test runs normally everywhere that can bind one.
    probe = socket.socket()
    try:
        probe.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("environment prohibits the local sockets required by Jupyter")
    finally:
        probe.close()

    notebook_path = tmp_path / "notebooks" / "clothing_fit_prediction.ipynb"
    executed_path = tmp_path / "notebooks" / "tiny.executed.ipynb"
    notebook_path.parent.mkdir(parents=True)
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell(
                "\n".join(f"## {phrase}" for phrase in DEFAULT_REQUIRED_SECTION_PHRASES)
            ),
            nbformat.v4.new_code_cell(
                'print("fresh output")',
                execution_count=99,
                outputs=[
                    nbformat.v4.new_output(
                        "stream", name="stdout", text="stale output\n"
                    )
                ],
            ),
            nbformat.v4.new_code_cell(
                "from IPython.display import HTML, display\n"
                "display(HTML('<table><tr><th>metric</th></tr>"
                "<tr><td>0.75</td></tr></table>'))\n"
                "display(HTML('<img alt=\"embedded figure\" "
                "src=\"data:image/png;base64,AA==\">'))"
            ),
        ]
    )
    nbformat.write(notebook, notebook_path)
    manifest_path = tmp_path / "artifacts" / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "artifacts": ["artifacts/metrics/existing.csv"],
                "notebook": {
                    "execution_status": "NOT_STARTED",
                    "html_export_status": "NOT_STARTED",
                },
            }
        ),
        encoding="utf-8",
    )

    all_report = run_all(
        project_root=tmp_path,
        python_executable=sys.executable,
        timeout=60,
    )
    execution_report = all_report["execute"]
    executed = nbformat.read(notebook_path, as_version=4)
    assert Path(execution_report["input_notebook"]) == notebook_path
    assert Path(execution_report["executed_notebook"]) == notebook_path
    assert execution_report["success"] is True
    assert execution_report["executed_code_cell_count"] == 2
    assert execution_report["error_output_count"] == 0
    assert executed.metadata.kernelspec.name == KERNEL_NAME
    assert [cell.execution_count for cell in executed.cells if cell.cell_type == "code"] == [
        1,
        2,
    ]
    assert executed.cells[1].outputs[0].text == "fresh output\n"
    assert "stale output" not in str(executed.cells[1].outputs)

    export_report = all_report["export"]
    validation_report = all_report["validate"]
    assert all_report["success"] is True
    assert Path(export_report["workbook_html"]) == tmp_path / "workbook.html"
    assert validation_report["valid"] is True
    assert validation_report["rendered_figure_count"] >= 1
    assert validation_report["rendered_table_count"] >= 1
    workbook_bytes = (tmp_path / "workbook.html").read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["notebook"]["execution_status"] == "PASSED"
    assert manifest["notebook"]["html_export_status"] == "PASSED"
    assert manifest["notebook"]["html_validation_status"] == "PASSED"
    assert manifest["notebook"]["executed_notebook_path"] == (
        "notebooks/clothing_fit_prediction.ipynb"
    )
    assert manifest["notebook"]["workbook_html_path"] == "workbook.html"
    assert manifest["notebook"]["workbook_bytes"] == len(workbook_bytes)
    assert manifest["notebook"]["workbook_sha256"] == hashlib.sha256(
        workbook_bytes
    ).hexdigest()
    assert manifest["notebook"]["execution_report"] == execution_report
    assert manifest["notebook"]["html_export_report"] == export_report
    assert manifest["notebook"]["html_validation_report"] == validation_report
    assert manifest["artifacts"][-2:] == [
        "notebooks/clothing_fit_prediction.ipynb",
        "workbook.html",
    ]
    assert json.loads(json.dumps(all_report)) == all_report

    # A caller can still keep a separate executed artifact explicitly.
    separate_report = execute_notebook(
        notebook_path,
        output_path=executed_path,
        project_root=tmp_path,
        python_executable=sys.executable,
        timeout=60,
    )
    assert Path(separate_report["executed_notebook"]) == executed_path
    assert executed_path.is_file()
    assert json.loads(json.dumps(execution_report)) == execution_report
    assert json.loads(json.dumps(export_report)) == export_report


def test_validate_cli_returns_json_and_nonzero_for_invalid_html(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_workbook(tmp_path, _valid_html(image_source="figures/local.png"))
    exit_code = main(["validate", "--project-root", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert report["action"] == "validate"
    assert report["valid"] is False
    assert report["checks"]["no_local_image_sources"] is False
