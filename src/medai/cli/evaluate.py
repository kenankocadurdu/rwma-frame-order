"""CLI: evaluate a finished run on its held-out test split.

Usage:
    medai-evaluate outputs/<exp>/<timestamp>
    medai-evaluate outputs/<exp>/<timestamp> --name <name> --option key=value ...
    medai-evaluate outputs/<exp>/<timestamp> --name <name> --checkpoint epoch_005
    medai-evaluate outputs/<exp>/<timestamp> --name <name> --subset val

With ``--option`` (repeatable; the value is read as YAML, e.g. ``seed=0`` is an
integer) the task scores the test split with evaluation-time options and the
result goes to ``<run>/eval_<name>/``; ``eval/`` is not touched. ``--checkpoint``
scores a kept epoch checkpoint (``train.checkpoint_epochs``) instead of
``best.pt``, ``--subset val`` the validation subjects instead of the test
subjects; both also need ``--name`` and combine with ``--option``.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import yaml

from medai.evaluate import evaluate_run
from medai.evaluate.evaluator import EVAL_SUBSETS


def parse_options(items: list[str]) -> dict[str, Any]:
    """``["key=value", ...]`` -> ``{key: yaml(value)}``; a key may appear once."""
    options: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"option {item!r} is not key=value")
        if key in options:
            raise ValueError(f"option {key!r} given twice")
        options[key] = yaml.safe_load(value)
    return options


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a finished run.")
    parser.add_argument("run_dir", help="Path to a run directory.")
    parser.add_argument(
        "--bootstrap", type=int, default=None, help="Bootstrap iterations for the CI."
    )
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Evaluation-time task option (repeatable; needs --name).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Writes to eval_<name>/ (needs --option, --checkpoint or --subset val).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        metavar="EPOCH_NNN",
        help="Score a kept epoch checkpoint (e.g. epoch_005) instead of best.pt.",
    )
    parser.add_argument(
        "--subset",
        default=EVAL_SUBSETS[0],
        choices=EVAL_SUBSETS,
        help="Split subset to score (default: test).",
    )
    args = parser.parse_args()
    try:
        options = parse_options(args.option)
    except ValueError as e:
        parser.error(str(e))

    metrics = evaluate_run(
        args.run_dir,
        n_boot=args.bootstrap,
        options=options,
        name=args.name,
        checkpoint=args.checkpoint,
        subset=args.subset,
    )
    print(json.dumps(metrics["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
