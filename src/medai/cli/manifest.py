"""CLI: write or verify a dataset content manifest (per-file SHA-256).

Usage:
    medai-manifest build <dataset_root> <manifest> [--workers N] [--overwrite]
    medai-manifest verify <dataset_root> <manifest> [--quick] [--workers N]

``verify`` exits 1 when files are missing, extra or changed.
"""

from __future__ import annotations

import argparse
import json
import logging

from medai.data.content_manifest import (
    read_content_manifest,
    verify_content_manifest,
    write_content_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dataset content manifest (per-file SHA-256)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Hash every file under a dataset root.")
    verify = sub.add_parser("verify", help="Check a dataset root against a manifest.")
    for p in (build, verify):
        p.add_argument("root", help="Dataset root directory.")
        p.add_argument("manifest", help="Manifest path (outside the dataset root).")
        p.add_argument("--workers", type=int, default=4, help="Hashing threads.")
    build.add_argument(
        "--overwrite", action="store_true", help="Replace an existing manifest."
    )
    verify.add_argument(
        "--quick",
        action="store_true",
        help="File list and sizes only (does not detect same-size edits).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

    if args.command == "build":
        sha = write_content_manifest(
            args.root, args.manifest, workers=args.workers, overwrite=args.overwrite
        )
        entries = read_content_manifest(args.manifest)
        print(
            json.dumps(
                {
                    "manifest": args.manifest,
                    "manifest_sha256": sha,
                    "n_files": len(entries),
                    "total_bytes": sum(e.size for e in entries),
                },
                indent=2,
            )
        )
        return 0

    report = verify_content_manifest(
        args.root, args.manifest, full=not args.quick, workers=args.workers
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
