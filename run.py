"""One-command end-to-end execution entrypoint: runs valuation, elasticity, benchmarks, and tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bond_engine.cli import run_evaluation  # noqa: E402


def main() -> int:
    bench_only = "--bench-only" in sys.argv
    run_evaluation(
        data_path=ROOT / "data" / "sample_evaluation.json",
        report_path=ROOT / "artifacts" / "tearsheet.html",
        bench_only=bench_only,
        n_bonds_bench=500,
    )
    if not bench_only:
        exit_code = pytest.main([str(ROOT / "tests"), "-q", "--tb=short"])
        return int(exit_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
