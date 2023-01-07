"""CLI for H-1B visa outcome benchmarking, segment summaries, and dashboard export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from h1b_predictor.data import load_dataset, summarize_segments
from h1b_predictor.modeling import (
    compute_feature_importances,
    compute_logistic_weights,
    evaluate_models,
    results_to_dicts,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``h1b-predictor``."""
    parser = argparse.ArgumentParser(
        prog="h1b-predictor",
        description="Leak-free Stratified K-Fold CV pipeline for FY2019 H-1B visa outcomes.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    eval_p = sub.add_parser("evaluate", help="Run Stratified K-Fold model benchmarks.")
    eval_p.add_argument("--data", type=Path, default=Path("data/2019H1BNumericNew1.csv"))
    eval_p.add_argument("--splits", type=int, default=5)

    sum_p = sub.add_parser("summary", help="Print dataset and segment certification summary.")
    sum_p.add_argument("--data", type=Path, default=Path("data/2019H1BNumericNew1.csv"))

    exp_p = sub.add_parser("export-dashboard", help="Export JSON payload for docs/ dashboard.")
    exp_p.add_argument("--data", type=Path, default=Path("data/2019H1BNumericNew1.csv"))
    exp_p.add_argument("--out", type=Path, default=Path("docs/data/dashboard.json"))
    exp_p.add_argument("--splits", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute CLI subcommands."""
    args = build_parser().parse_args(argv)
    X, y = load_dataset(args.data)

    if args.command == "summary":
        print(json.dumps(summarize_segments(X, y), indent=2))
        return 0

    if args.command == "evaluate":
        results = evaluate_models(X, y, n_splits=args.splits)
        print(json.dumps(results_to_dicts(results), indent=2))
        return 0

    if args.command == "export-dashboard":
        results = evaluate_models(X, y, n_splits=args.splits)
        payload = {
            "cv_splits": args.splits,
            "summary": summarize_segments(X, y),
            "benchmarks": results_to_dicts(results),
            "feature_importances": compute_feature_importances(X, y),
            "logistic_scorer": compute_logistic_weights(X, y),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote dashboard data to {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
