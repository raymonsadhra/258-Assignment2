#!/usr/bin/env python3
"""Create a local kernel, execute/export the notebook, and audit the HTML.

All paths default to this repository.  The execution path is deliberately
offline: it creates a project-local kernelspec for the requested interpreter,
clears stale outputs, and executes cells sequentially with ``nbclient``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import urlsplit

import nbconvert
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KERNEL_NAME = "cse258-a2"
KERNEL_DISPLAY_NAME = "Python (CSE 258 Assignment 2)"
DEFAULT_NOTEBOOK = Path("notebooks/clothing_fit_prediction.ipynb")
# The canonical deliverable must contain the fresh outputs. Keeping this alias
# preserves the public API while making execution in place the default;
# callers may still pass a distinct output path explicitly.
DEFAULT_EXECUTED_NOTEBOOK = DEFAULT_NOTEBOOK
WORKBOOK_NAME = "workbook.html"
RUN_MANIFEST = Path("artifacts/run_manifest.json")
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_REQUIRED_SECTION_PHRASES = (
    "Setup",
    "Predictive task",
    "Exploratory data analysis",
    "Modeling",
    "Evaluation",
    "Related work",
    "Conclusion and limitations",
)

_OUTPUT_CLASS_MARKERS = {
    "jp-outputarea-output",
    "output_area",
    "output_subarea",
}
_ERROR_CLASS_MARKERS = {
    "output_error",
    "jp-mod-error",
    "jp-error-output",
}
_ERROR_TEXT_MARKERS = (
    "traceback (most recent call last)",
    "an exception has occurred",
)
_ERROR_MIME_MARKERS = {
    "application/vnd.jupyter.error",
    "application/vnd.jupyter.stderr",
}


def _project_root(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {root}")
    return root


def _project_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.resolve()


def _python_executable(executable: str | Path | None) -> Path:
    requested = str(executable) if executable is not None else sys.executable
    candidate = Path(requested).expanduser()
    if not candidate.is_absolute():
        discovered = shutil.which(requested)
        if discovered is None:
            raise FileNotFoundError(f"Python interpreter was not found: {requested}")
        candidate = Path(discovered)
    candidate = candidate.resolve()
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"Python interpreter does not exist: {candidate}")
    if not os.access(candidate, os.X_OK):
        raise PermissionError(f"Python interpreter is not executable: {candidate}")
    return candidate


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_write_notebook(path: Path, notebook: nbformat.NotebookNode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        nbformat.write(notebook, temporary)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_path_value(path: Path, project_root: Path) -> str:
    """Return a portable project-relative path when possible."""

    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def create_local_kernelspec(
    *,
    project_root: str | Path = PROJECT_ROOT,
    python_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Create ``.jupyter/kernels/cse258-a2/kernel.json`` for an interpreter."""

    root = _project_root(project_root)
    interpreter = _python_executable(python_executable)
    kernel_directory = root / ".jupyter" / "kernels" / KERNEL_NAME
    kernel_json = kernel_directory / "kernel.json"
    specification = {
        "argv": [
            str(interpreter),
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ],
        "display_name": KERNEL_DISPLAY_NAME,
        "language": "python",
        "metadata": {"debugger": True},
    }
    _atomic_write_text(
        kernel_json,
        json.dumps(specification, indent=2, sort_keys=True) + "\n",
    )
    return {
        "action": "kernelspec",
        "kernel_name": KERNEL_NAME,
        "kernel_json": str(kernel_json),
        "python_executable": str(interpreter),
        "argv": list(specification["argv"]),
    }


@contextmanager
def _project_jupyter_path(project_root: Path) -> Iterator[None]:
    """Temporarily expose the project-local kernel to Jupyter discovery."""

    key = "JUPYTER_PATH"
    previous = os.environ.get(key)
    local_data_path = str(project_root / ".jupyter")
    os.environ[key] = (
        local_data_path
        if not previous
        else local_data_path + os.pathsep + previous
    )
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _clear_notebook_outputs(notebook: nbformat.NotebookNode) -> None:
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        cell.outputs = []
        cell.execution_count = None
        cell.metadata.pop("execution", None)
    # Widget state belongs to old outputs and must not survive a clean run.
    notebook.metadata.pop("widgets", None)


def _notebook_output_counts(notebook: nbformat.NotebookNode) -> tuple[int, int, int]:
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    executed_cells = sum(cell.execution_count is not None for cell in code_cells)
    output_count = sum(len(cell.get("outputs", [])) for cell in code_cells)
    return len(code_cells), executed_cells, output_count


def _notebook_error_outputs(notebook: nbformat.NotebookNode) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for cell_number, cell in enumerate(notebook.cells, start=1):
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors.append(
                    {
                        "cell_number": cell_number,
                        "ename": str(output.get("ename", "")),
                        "evalue": str(output.get("evalue", "")),
                    }
                )
    return errors


def execute_notebook(
    notebook_path: str | Path = DEFAULT_NOTEBOOK,
    *,
    output_path: str | Path = DEFAULT_EXECUTED_NOTEBOOK,
    project_root: str | Path = PROJECT_ROOT,
    python_executable: str | Path | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Clear and execute a notebook sequentially with the local kernel."""

    if timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    root = _project_root(project_root)
    source = _project_path(notebook_path, root)
    destination = _project_path(output_path, root)
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"Notebook does not exist: {source}")

    kernelspec_report = create_local_kernelspec(
        project_root=root,
        python_executable=python_executable,
    )
    notebook = nbformat.read(source, as_version=4)
    _clear_notebook_outputs(notebook)
    # Make the kernel metadata explicit in the executed artifact, independent
    # of whatever kernel generated the source file.
    notebook.metadata["kernelspec"] = {
        "display_name": KERNEL_DISPLAY_NAME,
        "language": "python",
        "name": KERNEL_NAME,
    }

    started = time.perf_counter()
    client = NotebookClient(
        notebook,
        timeout=int(timeout),
        kernel_name=KERNEL_NAME,
        allow_errors=False,
        record_timing=True,
    )
    with _project_jupyter_path(root):
        client.execute(cwd=str(root))
    duration = time.perf_counter() - started

    errors = _notebook_error_outputs(notebook)
    if errors:
        # ``allow_errors=False`` should already raise, but keep the written
        # artifact contract explicit if nbclient behavior changes.
        raise RuntimeError(f"Notebook execution produced error outputs: {errors}")
    _atomic_write_notebook(destination, notebook)
    code_cells, executed_cells, output_count = _notebook_output_counts(notebook)
    return {
        "action": "execute",
        "input_notebook": str(source),
        "executed_notebook": str(destination),
        "kernel": kernelspec_report,
        "timeout_seconds": int(timeout),
        "duration_seconds": float(duration),
        "code_cell_count": int(code_cells),
        "executed_code_cell_count": int(executed_cells),
        "output_count": int(output_count),
        "error_output_count": 0,
        "success": True,
    }


def export_workbook_html(
    notebook_path: str | Path = DEFAULT_EXECUTED_NOTEBOOK,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Export a notebook via nbconvert to exactly project-root ``workbook.html``."""

    root = _project_root(project_root)
    source = _project_path(notebook_path, root)
    if not source.exists() or not source.is_file():
        raise FileNotFoundError(f"Executed notebook does not exist: {source}")
    destination = root / WORKBOOK_NAME
    notebook = nbformat.read(source, as_version=4)

    started = time.perf_counter()
    # Some lightweight virtual environments expose nbconvert from a base
    # interpreter while omitting that base prefix from Jupyter's data search
    # path.  Supplying the package-adjacent template directory keeps export
    # tied to the installed nbconvert distribution in either layout.
    extra_template_basedirs: list[str] = []
    package_path = Path(nbconvert.__file__).resolve()
    for ancestor in package_path.parents:
        candidate = ancestor / "share" / "jupyter" / "nbconvert" / "templates"
        if candidate.is_dir():
            extra_template_basedirs.append(str(candidate))
            break
    exporter = HTMLExporter(
        template_name="lab",
        extra_template_basedirs=extra_template_basedirs,
        # The lab template imports paths such as ``base/null.j2`` in addition
        # to inheriting the base template, so expose the common template root
        # as a direct Jinja search path too.
        extra_template_paths=extra_template_basedirs,
    )
    exporter.embed_images = True
    html, _resources = exporter.from_notebook_node(
        notebook,
        resources={"metadata": {"path": str(source.parent)}},
    )
    duration = time.perf_counter() - started
    _atomic_write_text(destination, html)
    return {
        "action": "export",
        "input_notebook": str(source),
        "workbook_html": str(destination),
        "bytes": int(destination.stat().st_size),
        "duration_seconds": float(duration),
        "success": True,
    }


class _WorkbookHTMLParser(HTMLParser):
    """Collect visible text, output markers, image sources, and error markers."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.visible_text: list[str] = []
        self.image_sources: list[str] = []
        self.rendered_figure_count = 0
        self.rendered_table_count = 0
        self.has_code_output = False
        self.error_markers: set[str] = set()
        self._suppressed_depth = 0

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        lowered_tag = tag.casefold()
        if lowered_tag in {"script", "style"}:
            self._suppressed_depth += 1
        attributes = {
            key.casefold(): (value or "") for key, value in attrs
        }
        classes = {
            token.casefold() for token in attributes.get("class", "").split()
        }
        if classes & _OUTPUT_CLASS_MARKERS:
            self.has_code_output = True
        error_classes = classes & _ERROR_CLASS_MARKERS
        self.error_markers.update(f"class:{value}" for value in error_classes)

        mime_type = attributes.get("data-mime-type", "").casefold()
        if mime_type:
            # A rendered MIME bundle is also a reliable output marker in
            # nbconvert's current and legacy templates.
            self.has_code_output = True
        if mime_type in _ERROR_MIME_MARKERS:
            self.error_markers.add(f"mime:{mime_type}")

        if lowered_tag in {"img", "source"}:
            for attribute in ("src", "srcset"):
                if attributes.get(attribute):
                    self.image_sources.extend(
                        _split_image_sources(attributes[attribute])
                    )
        if lowered_tag == "img" and attributes.get("src"):
            self.rendered_figure_count += 1
        if lowered_tag == "table":
            self.rendered_table_count += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style"} and self._suppressed_depth:
            self._suppressed_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._suppressed_depth == 0 and data.strip():
            self.visible_text.append(data)


def _split_image_sources(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    # A data URI includes a comma that is not a srcset separator.
    if value.casefold().startswith("data:image/"):
        return [value]
    sources: list[str] = []
    for candidate in value.split(","):
        candidate = candidate.strip()
        if candidate:
            # Strip a srcset width/density descriptor.
            sources.append(candidate.split()[0])
    return sources


def _is_local_image_source(source: str) -> bool:
    normalized = source.strip()
    lowered = normalized.casefold()
    if lowered.startswith("data:image/"):
        return False
    if lowered.startswith("//"):
        return False
    scheme = urlsplit(normalized).scheme.casefold()
    return scheme not in {"http", "https"}


def _is_self_contained_image_source(source: str) -> bool:
    return source.strip().casefold().startswith("data:image/")


def validate_workbook_html(
    *,
    project_root: str | Path = PROJECT_ROOT,
    required_phrases: Sequence[str] = DEFAULT_REQUIRED_SECTION_PHRASES,
) -> dict[str, Any]:
    """Return a JSON-safe structural validation report for ``workbook.html``."""

    root = _project_root(project_root)
    workbook = root / WORKBOOK_NAME
    checks: dict[str, bool] = {
        "exists": workbook.exists() and workbook.is_file(),
        "exact_doctype": False,
        "required_section_phrases": False,
        "has_code_outputs": False,
        "has_rendered_figure": False,
        "has_rendered_table": False,
        "no_traceback_or_error_outputs": False,
        "no_local_image_sources": False,
        "self_contained_image_sources": False,
    }
    report: dict[str, Any] = {
        "action": "validate",
        "workbook_html": str(workbook),
        "required_phrases": list(required_phrases),
        "checks": checks,
        "phrase_presence": {phrase: False for phrase in required_phrases},
        "local_image_sources": [],
        "non_self_contained_image_sources": [],
        "rendered_figure_count": 0,
        "rendered_table_count": 0,
        "error_markers": [],
        "bytes": 0,
        "valid": False,
        "errors": [],
    }
    if not checks["exists"]:
        report["errors"].append(f"Missing workbook HTML: {workbook}")
        return report

    html = workbook.read_text(encoding="utf-8")
    report["bytes"] = len(html.encode("utf-8"))
    checks["exact_doctype"] = html.startswith("<!DOCTYPE html>")
    parser = _WorkbookHTMLParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception as error:  # HTMLParser errors are rare but must be reported.
        report["errors"].append(f"HTML parsing failed: {error}")

    visible_text = re.sub(r"\s+", " ", " ".join(parser.visible_text)).casefold()
    phrase_presence = {
        phrase: phrase.casefold() in visible_text for phrase in required_phrases
    }
    report["phrase_presence"] = phrase_presence
    checks["required_section_phrases"] = all(phrase_presence.values())
    checks["has_code_outputs"] = parser.has_code_output
    report["rendered_figure_count"] = parser.rendered_figure_count
    report["rendered_table_count"] = parser.rendered_table_count
    checks["has_rendered_figure"] = parser.rendered_figure_count >= 1
    checks["has_rendered_table"] = parser.rendered_table_count >= 1

    error_markers = set(parser.error_markers)
    for marker in _ERROR_TEXT_MARKERS:
        if marker in visible_text:
            error_markers.add(f"text:{marker}")
    report["error_markers"] = sorted(error_markers)
    checks["no_traceback_or_error_outputs"] = not error_markers

    local_sources = sorted(
        {source for source in parser.image_sources if _is_local_image_source(source)}
    )
    report["local_image_sources"] = local_sources
    checks["no_local_image_sources"] = not local_sources
    non_self_contained_sources = sorted(
        {
            source
            for source in parser.image_sources
            if not _is_self_contained_image_source(source)
        }
    )
    report["non_self_contained_image_sources"] = non_self_contained_sources
    checks["self_contained_image_sources"] = not non_self_contained_sources

    messages = {
        "exact_doctype": "HTML must start exactly with '<!DOCTYPE html>'",
        "required_section_phrases": "One or more required section phrases are missing",
        "has_code_outputs": "HTML contains no rendered code output",
        "has_rendered_figure": "HTML contains no rendered figure",
        "has_rendered_table": "HTML contains no rendered table",
        "no_traceback_or_error_outputs": "HTML contains traceback or error-output markers",
        "no_local_image_sources": "HTML contains local image source references",
        "self_contained_image_sources": (
            "Every rendered image source must be embedded as a data URI"
        ),
    }
    report["errors"].extend(
        message for name, message in messages.items() if not checks[name]
    )
    report["valid"] = all(checks.values()) and not report["errors"]
    return report


def _update_run_manifest(
    *,
    project_root: Path,
    execute_report: dict[str, Any],
    export_report: dict[str, Any],
    validation_report: dict[str, Any],
) -> dict[str, Any]:
    """Atomically record notebook and workbook completion in the run manifest."""

    manifest_path = project_root / RUN_MANIFEST
    if not manifest_path.exists() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Experiment run manifest does not exist: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Experiment run manifest is invalid JSON: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError("Experiment run manifest must contain a JSON object")

    artifacts = manifest.get("artifacts", [])
    if not isinstance(artifacts, list) or not all(
        isinstance(value, str) for value in artifacts
    ):
        raise ValueError("Experiment run manifest 'artifacts' must be a string list")
    notebook_state = manifest.get("notebook", {})
    if not isinstance(notebook_state, dict):
        raise ValueError("Experiment run manifest 'notebook' must be a JSON object")

    executed_notebook = Path(str(execute_report["executed_notebook"])).resolve()
    workbook = Path(str(export_report["workbook_html"])).resolve()
    if not executed_notebook.is_file():
        raise FileNotFoundError(f"Executed notebook does not exist: {executed_notebook}")
    if not workbook.is_file():
        raise FileNotFoundError(f"Workbook HTML does not exist: {workbook}")

    notebook_artifact = _manifest_path_value(executed_notebook, project_root)
    workbook_artifact = _manifest_path_value(workbook, project_root)
    updated_artifacts = list(artifacts)
    appended_artifacts: list[str] = []
    for artifact in (notebook_artifact, workbook_artifact):
        if artifact not in updated_artifacts:
            updated_artifacts.append(artifact)
            appended_artifacts.append(artifact)

    validation_passed = bool(validation_report.get("valid"))
    workbook_bytes = int(workbook.stat().st_size)
    workbook_sha256 = _sha256_file(workbook)
    notebook_state.update(
        {
            "execution_status": "PASSED",
            "html_export_status": "PASSED",
            "html_validation_status": "PASSED" if validation_passed else "FAILED",
            "executed_notebook_path": notebook_artifact,
            "workbook_html_path": workbook_artifact,
            "execution_report": execute_report,
            "html_export_report": export_report,
            "html_validation_report": validation_report,
            "workbook_sha256": workbook_sha256,
            "workbook_bytes": workbook_bytes,
        }
    )
    manifest["notebook"] = notebook_state
    manifest["artifacts"] = updated_artifacts
    # Complete serialization before replacement so an unexpected non-JSON
    # value can never damage an existing experiment manifest.
    serialized = json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    _atomic_write_text(manifest_path, serialized)
    return {
        "manifest_path": str(manifest_path),
        "execution_status": "PASSED",
        "html_export_status": "PASSED",
        "html_validation_status": "PASSED" if validation_passed else "FAILED",
        "executed_notebook_path": notebook_artifact,
        "workbook_html_path": workbook_artifact,
        "workbook_sha256": workbook_sha256,
        "workbook_bytes": workbook_bytes,
        "artifacts_appended": appended_artifacts,
        "success": validation_passed,
    }


def run_all(
    notebook_path: str | Path = DEFAULT_NOTEBOOK,
    *,
    output_path: str | Path = DEFAULT_EXECUTED_NOTEBOOK,
    project_root: str | Path = PROJECT_ROOT,
    python_executable: str | Path | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    required_phrases: Sequence[str] = DEFAULT_REQUIRED_SECTION_PHRASES,
) -> dict[str, Any]:
    """Execute, export, and validate the complete offline notebook pipeline."""

    execute_report = execute_notebook(
        notebook_path,
        output_path=output_path,
        project_root=project_root,
        python_executable=python_executable,
        timeout=timeout,
    )
    export_report = export_workbook_html(
        output_path,
        project_root=project_root,
    )
    validation_report = validate_workbook_html(
        project_root=project_root,
        required_phrases=required_phrases,
    )
    root = _project_root(project_root)
    manifest_report = _update_run_manifest(
        project_root=root,
        execute_report=execute_report,
        export_report=export_report,
        validation_report=validation_report,
    )
    return {
        "action": "all",
        "execute": execute_report,
        "export": export_report,
        "validate": validation_report,
        "manifest": manifest_report,
        "success": bool(validation_report["valid"]),
    }


def _add_project_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root (defaults to the repository containing this script).",
    )


def _add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    _add_project_root(parser)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument(
        "--executed-notebook", type=Path, default=DEFAULT_EXECUTED_NOTEBOOK
    )
    parser.add_argument("--python-executable", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for execute/export/validate/all."""

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    execute_parser = subparsers.add_parser(
        "execute", help="Create the local kernel and execute a clean notebook."
    )
    _add_execution_arguments(execute_parser)

    export_parser = subparsers.add_parser(
        "export", help="Export an executed notebook to project-root workbook.html."
    )
    _add_project_root(export_parser)
    export_parser.add_argument(
        "--executed-notebook", type=Path, default=DEFAULT_EXECUTED_NOTEBOOK
    )

    validate_parser = subparsers.add_parser(
        "validate", help="Validate project-root workbook.html."
    )
    _add_project_root(validate_parser)
    validate_parser.add_argument(
        "--required-phrase",
        action="append",
        default=None,
        help="Override required visible section phrases; repeat as needed.",
    )

    all_parser = subparsers.add_parser(
        "all", help="Execute, export, and validate in one offline run."
    )
    _add_execution_arguments(all_parser)
    all_parser.add_argument(
        "--required-phrase",
        action="append",
        default=None,
        help="Override required visible section phrases; repeat as needed.",
    )
    return parser


def _required_phrases(arguments: argparse.Namespace) -> Sequence[str]:
    supplied = getattr(arguments, "required_phrase", None)
    return tuple(supplied) if supplied else DEFAULT_REQUIRED_SECTION_PHRASES


def main(argv: Sequence[str] | None = None) -> int:
    """Run one CLI command and print a JSON-safe report."""

    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "execute":
            report = execute_notebook(
                arguments.notebook,
                output_path=arguments.executed_notebook,
                project_root=arguments.project_root,
                python_executable=arguments.python_executable,
                timeout=arguments.timeout,
            )
        elif arguments.command == "export":
            report = export_workbook_html(
                arguments.executed_notebook,
                project_root=arguments.project_root,
            )
        elif arguments.command == "validate":
            report = validate_workbook_html(
                project_root=arguments.project_root,
                required_phrases=_required_phrases(arguments),
            )
        elif arguments.command == "all":
            report = run_all(
                arguments.notebook,
                output_path=arguments.executed_notebook,
                project_root=arguments.project_root,
                python_executable=arguments.python_executable,
                timeout=arguments.timeout,
                required_phrases=_required_phrases(arguments),
            )
        else:  # pragma: no cover - argparse enforces the command set.
            raise AssertionError(f"Unhandled command: {arguments.command}")
    except Exception as error:
        report = {
            "action": arguments.command,
            "success": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 1

    print(json.dumps(report, indent=2, sort_keys=True))
    if arguments.command == "validate":
        return 0 if report["valid"] else 1
    if arguments.command == "all":
        return 0 if report["success"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
