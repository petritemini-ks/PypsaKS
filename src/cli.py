"""Command-line interface for reproducible study execution."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .config import RUN_ANNUAL_OPTIMIZATION, RUN_SEASONAL_WEEKS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pypsa-kosovo",
        description="Run Kosovo power-system scenarios for 2025, 2030 and 2035.",
    )
    parser.add_argument(
        "--economics", action="store_true",
        help="run the additive economics mode (use --economics --help for its options)",
    )
    parser.add_argument(
        "--annual", action=argparse.BooleanOptionalAction,
        default=RUN_ANNUAL_OPTIMIZATION,
        help="enable or disable the 8,760-hour annual optimizations",
    )
    parser.add_argument(
        "--seasonal-weeks", action=argparse.BooleanOptionalAction,
        default=RUN_SEASONAL_WEEKS,
        help="enable or disable January and July one-week optimizations",
    )
    parser.add_argument(
        "--inputs-only", action="store_true",
        help="validate inputs and generate profiles, maps and tables without solving",
    )
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO", help="console logging level",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if "--economics" in tokens:
        from .economics_cli import main as economic_main
        return economic_main([token for token in tokens if token != "--economics"])
    args = build_parser().parse_args(argv)
    # Defer the scientific stack (pandas, Matplotlib, PyPSA adapters) until
    # after argument parsing, so `--help` remains fast and side-effect free.
    from .workflow import StudyOptions, run_all

    run_all(StudyOptions(
        run_annual=bool(args.annual and not args.inputs_only),
        run_seasonal_weeks=bool(args.seasonal_weeks and not args.inputs_only),
        log_level=args.log_level,
    ))
    return 0
