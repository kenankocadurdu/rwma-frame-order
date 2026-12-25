#!/usr/bin/env python3
"""Analyze finished runs: out-of-fold tables, metrics with CIs, contrasts.

    python scripts/analyze.py configs/hmcqu/analysis/main.yaml RUN_DIR ... --out DIR

``scripts/reproduce.py analyze`` calls this with the right runs. The ``kind`` of the
definition selects the analysis: none (models and contrasts, ``rwma.analysis``),
``order`` (reversed and shuffled frames, epoch curves, ``rwma.sensitivity``) or
``threshold`` (threshold chosen on validation, ``rwma.threshold``). The analysis stops
before any computation if runs are missing or if data, code or configs differ.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from rwma.analysis import load_spec, run_analysis
from rwma.sensitivity import load_order_spec, run_order_analysis
from rwma.threshold import load_threshold_spec, run_threshold_analysis

KINDS = {
    None: (load_spec, run_analysis),
    "order": (load_order_spec, run_order_analysis),
    "threshold": (load_threshold_spec, run_threshold_analysis),
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "spec", type=Path, help="configs/<dataset>/analysis/<name>.yaml"
    )
    parser.add_argument("run_dirs", nargs="*", help="run directories")
    parser.add_argument("--runs-file", type=Path, help="one run directory per line")
    parser.add_argument("--out", required=True, help="new or empty output folder")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="accept uncommitted code; the output is marked as not reportable",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="accept synthetic labels; the output is marked as not reportable",
    )
    args = parser.parse_args()
    run_dirs = list(args.run_dirs)
    if args.runs_file:
        run_dirs += [x for x in args.runs_file.read_text().splitlines() if x.strip()]
    kind = (yaml.safe_load(args.spec.read_text()) or {}).get("kind")
    if kind not in KINDS:
        parser.error(f"unknown kind {kind!r}")
    load, run = KINDS[kind]
    result = run(
        load(args.spec),
        run_dirs,
        args.out,
        allow_dirty=args.allow_dirty,
        allow_synthetic=args.allow_synthetic,
    )
    print(
        f"{args.spec.stem}: {result['n_runs']} runs, {result['n_evaluations']} "
        f"evaluations -> {args.out}/summary.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
