"""CLI: train a model from a YAML experiment config.

Usage:
    medai-train <config.yaml>
"""

from __future__ import annotations

import argparse

from medai.config import load_config
from medai.train import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Train one experiment.")
    parser.add_argument("config", help="Path to the experiment YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = run_experiment(cfg)
    print(f"Run complete: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
