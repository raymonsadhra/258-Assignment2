"""Safe acquisition, integrity checks, and JSON-lines loading."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import DATA_PATH, EXPECTED_DATA_SHA256, OFFICIAL_DATA_URL


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest without loading the file into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_gzip(path: str | Path) -> None:
    """Read through a gzip stream so truncation/CRC failures are surfaced."""

    with gzip.open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            pass


def download_dataset(
    destination: str | Path = DATA_PATH,
    url: str = OFFICIAL_DATA_URL,
    expected_sha256: str | None = EXPECTED_DATA_SHA256,
    timeout: tuple[float, float] = (10.0, 120.0),
) -> dict[str, Any]:
    """Download atomically, or validate and reuse an existing local dataset."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        validate_gzip(destination)
        checksum = file_sha256(destination)
        if expected_sha256 and checksum != expected_sha256:
            raise ValueError(
                f"Existing dataset checksum {checksum} does not match {expected_sha256}"
            )
        return {
            "path": str(destination),
            "url": url,
            "bytes": destination.stat().st_size,
            "sha256": checksum,
            "downloaded": False,
        }

    temporary_path: Path | None = None
    try:
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(
                mode="wb", delete=False, dir=destination.parent, suffix=".tmp"
            ) as temporary:
                temporary_path = Path(temporary.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        temporary.write(chunk)
        validate_gzip(temporary_path)
        checksum = file_sha256(temporary_path)
        if expected_sha256 and checksum != expected_sha256:
            raise ValueError(
                f"Downloaded checksum {checksum} does not match {expected_sha256}"
            )
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return {
        "path": str(destination),
        "url": url,
        "bytes": destination.stat().st_size,
        "sha256": file_sha256(destination),
        "downloaded": True,
    }


def load_jsonl_gzip(
    path: str | Path = DATA_PATH,
    *,
    max_rows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load gzip JSONL safely and report malformed/non-object rows.

    `_record_signature` is canonical JSON used only for exact deduplication.
    It is never an estimator feature.
    """

    rows: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    non_object_count = 0
    total_lines = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, start=1):
            total_lines += 1
            if max_rows is not None and len(rows) >= max_rows:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                if len(malformed) < 20:
                    malformed.append(
                        {"line": line_number, "error": str(error), "preview": line[:120]}
                    )
                continue
            if not isinstance(record, dict):
                non_object_count += 1
                continue
            row = dict(record)
            row["_source_row"] = line_number - 1
            row["_record_signature"] = json.dumps(
                record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
            rows.append(row)

    frame = pd.DataFrame.from_records(rows)
    report = {
        "path": str(path),
        "total_lines_read": total_lines,
        "valid_object_rows": len(frame),
        "malformed_json_rows": total_lines - len(frame) - non_object_count,
        "non_object_rows": non_object_count,
        "malformed_examples": malformed,
        "columns": list(frame.columns),
    }
    return frame, report


def remove_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove byte-semantically identical JSON objects before any split."""

    if "_record_signature" not in frame:
        raise KeyError("load_jsonl_gzip must provide _record_signature")
    duplicate_mask = frame.duplicated("_record_signature", keep="first")
    result = frame.loc[~duplicate_mask].copy()
    return result, {
        "input_rows": int(len(frame)),
        "exact_duplicate_rows_removed": int(duplicate_mask.sum()),
        "output_rows": int(len(result)),
    }

