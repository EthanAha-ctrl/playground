#!/usr/bin/env python3
"""Explicit CUDA-only gate entry point; it never starts formal training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_project01_student import run_cuda_integration_gates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--gate-only", action="store_true", required=True)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/project01_student_cuda_integration_gate.json"),
    )
    args = parser.parse_args()
    report = run_cuda_integration_gates(args.profile, args.report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
