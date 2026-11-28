#!/usr/bin/env python3
"""Download or verify the official Rent the Runway dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import download_dataset  # noqa: E402


if __name__ == "__main__":
    print(json.dumps(download_dataset(), indent=2))

