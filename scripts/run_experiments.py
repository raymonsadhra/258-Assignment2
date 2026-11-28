#!/usr/bin/env python3
"""CLI for smoke or full real-data experiment execution."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(min(8, os.cpu_count() or 1)))

from src.config import ARTIFACT_DIR, RunConfig  # noqa: E402
from src.experiments import run_experiments  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--force", action="store_true", help="rerun even if a valid manifest exists")
    parser.add_argument("--smoke-rows", type=int, default=15_000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = (
        ARTIFACT_DIR / "run_manifest.json"
        if args.mode == "full"
        else ARTIFACT_DIR / "smoke" / "run_manifest.json"
    )
    if manifest_path.exists() and not args.force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_status = "FULL_RUN_PASSED" if args.mode == "full" else "SMOKE_TEST_PASSED"
        if existing.get("mode") == args.mode and existing.get("status") == expected_status:
            print(json.dumps({"reused": True, "manifest": str(manifest_path), "run_id": existing["run_id"]}, indent=2))
            return 0

    config = RunConfig(mode=args.mode, smoke_rows=args.smoke_rows, force=args.force)
    manifest = run_experiments(config)
    print(
        json.dumps(
            {
                "reused": False,
                "run_id": manifest["run_id"],
                "status": manifest["status"],
                "runtime_seconds": manifest["execution_times"]["total_experiment_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
