"""Tests for safe JSONL ingestion, integrity checks, and exact deduplication."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data import (
    file_sha256,
    load_jsonl_gzip,
    remove_exact_duplicates,
    validate_gzip,
)


def _write_gzip_lines(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        for line in lines:
            handle.write(f"{line}\n")


def test_load_jsonl_gzip_reports_malformed_and_non_object_rows(tmp_path: Path) -> None:
    path = tmp_path / "records.json.gz"
    _write_gzip_lines(
        path,
        [
            json.dumps({"fit": "fit", "value": 1}),
            "{'fit': 'small'}",  # Python literal is deliberately not valid JSON.
            json.dumps(["not", "an", "object"]),
            json.dumps({"fit": "large", "value": 2}),
        ],
    )

    frame, report = load_jsonl_gzip(path)

    assert frame["fit"].tolist() == ["fit", "large"]
    assert frame["_source_row"].tolist() == [0, 3]
    assert frame["_record_signature"].notna().all()
    assert report["total_lines_read"] == 4
    assert report["valid_object_rows"] == 2
    assert report["malformed_json_rows"] == 1
    assert report["non_object_rows"] == 1
    assert report["malformed_examples"][0]["line"] == 2


def test_remove_exact_duplicates_uses_canonical_record_semantics(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.json.gz"
    _write_gzip_lines(
        path,
        [
            '{"a": 1, "nested": {"x": 2}}',
            ' { "nested": {"x": 2}, "a": 1 } ',
            '{"a": "1", "nested": {"x": 2}}',
            '{"a": 1, "nested": {"x": 3}}',
        ],
    )
    frame, _ = load_jsonl_gzip(path)

    deduplicated, report = remove_exact_duplicates(frame)

    assert deduplicated["_source_row"].tolist() == [0, 2, 3]
    assert report == {
        "input_rows": 4,
        "exact_duplicate_rows_removed": 1,
        "output_rows": 3,
    }


def test_remove_exact_duplicates_requires_loader_signature() -> None:
    with pytest.raises(KeyError, match="_record_signature"):
        remove_exact_duplicates(pd.DataFrame({"fit": ["fit", "fit"]}))


def test_file_checksum_and_gzip_validation(tmp_path: Path) -> None:
    path = tmp_path / "valid.json.gz"
    _write_gzip_lines(path, [json.dumps({"fit": "fit"})])

    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    validate_gzip(path)


def test_validate_gzip_rejects_corruption(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.json.gz"
    path.write_bytes(b"not a gzip stream")

    with pytest.raises((OSError, EOFError)):
        validate_gzip(path)
