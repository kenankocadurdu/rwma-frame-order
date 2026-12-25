#!/usr/bin/env python3
"""Extract the 2D images and the label table from the split SegRWMA archive.

    python scripts/extract_segrwma_2d.py --src DOWNLOAD --dst data/SegRWMA/extracted_2d

The archive has 50 parts: ``.z01`` to ``.z49`` and a renamed last part,
``.change2zip``. The parts are not joined on disk: the central directory is read, and
every record is read from the right part and offset. Size and CRC32 of every file are
checked against the central directory. Files are written atomically; files that are
already there and pass the check are skipped. The contrast modes (LVO and MCE) are not
extracted. The report goes next to the output folder, not into it, because every file
in the folder is part of the content manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

BASENAME = "SegmentLevelSegmentation_echo_dataset"
PREFIX = f"{BASENAME}/"
SELECT_2D = re.compile(r"^wallMotion/patient\d+-2D-A[234]C_(image|label)\.nii\.gz$")
EXTRA_FILES = {"wall_motion_gt.xlsx"}


@dataclass(frozen=True)
class Entry:
    name: str
    flags: int
    method: int
    crc: int
    csize: int
    usize: int
    disk: int
    offset: int


class SplitZip:
    """Reads a split zip archive as if the parts were one file."""

    def __init__(self, src: Path) -> None:
        parts = [src / f"{BASENAME}.z{i:02d}" for i in range(1, 100)]
        last = src / f"{BASENAME}.change2zip"
        if not last.exists():
            raise FileNotFoundError(last)
        self.parts = [p for p in parts if p.exists()] + [last]
        self.sizes = [p.stat().st_size for p in self.parts]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.parts))]

    def read(self, disk: int, offset: int, n: int) -> bytes:
        pos = self.starts[disk] + offset
        out = bytearray()
        for part, start, size in zip(self.parts, self.starts, self.sizes, strict=True):
            if n <= 0:
                break
            end = start + size
            if pos >= end:
                continue
            with open(part, "rb") as f:
                f.seek(pos - start)
                chunk = f.read(min(n, end - pos))
            out += chunk
            pos += len(chunk)
            n -= len(chunk)
        if n > 0:
            raise EOFError("the archive is shorter than expected")
        return bytes(out)

    def entries(self) -> list[Entry]:
        with open(self.parts[-1], "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - (1 << 20)))
            tail = f.read()
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise ValueError("no end-of-central-directory record found")
        _, _, cd_disk, _, _, cd_size, cd_off, _ = struct.unpack(
            "<IHHHHIIH", tail[i : i + 22]
        )
        j = tail.rfind(b"PK\x06\x06")
        if j >= 0:
            fields = struct.unpack("<IQHHIIQQQQ", tail[j : j + 56])
            cd_disk, cd_size, cd_off = fields[5], fields[8], fields[9]
        cd = self.read(cd_disk, cd_off, cd_size)

        out: list[Entry] = []
        p = 0
        while p < len(cd) and cd[p : p + 4] == b"PK\x01\x02":
            h = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p : p + 46])
            flags, method, crc = h[3], h[4], h[7]
            csize, usize = h[8], h[9]
            fnl, exl, cml, disk, offset = h[10], h[11], h[12], h[13], h[16]
            name = cd[p + 46 : p + 46 + fnl].decode("utf-8", "replace")
            extra = cd[p + 46 + fnl : p + 46 + fnl + exl]
            q = 0
            while q + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[q : q + 4])
                body = extra[q + 4 : q + 4 + hlen]
                if hid == 0x0001:  # zip64 extended fields
                    r = 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", body[r : r + 8])[0]
                        r += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", body[r : r + 8])[0]
                        r += 8
                    if offset == 0xFFFFFFFF:
                        offset = struct.unpack("<Q", body[r : r + 8])[0]
                        r += 8
                    if disk == 0xFFFF:
                        disk = struct.unpack("<I", body[r : r + 4])[0]
                q += 4 + hlen
            out.append(Entry(name, flags, method, crc, csize, usize, disk, offset))
            p += 46 + fnl + exl + cml
        return out

    def read_entry(self, e: Entry) -> bytes:
        if e.flags & 0x1:
            raise ValueError("encrypted record")
        header = self.read(e.disk, e.offset, 30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("no local header signature")
        fnl, exl = struct.unpack("<HH", header[26:30])
        data = self.read(e.disk, e.offset + 30 + fnl + exl, e.csize)
        if e.method == 8:
            return zlib.decompressobj(-15).decompress(data)
        if e.method == 0:
            return data
        raise ValueError(f"unsupported compression method {e.method}")


def verified(path: Path, e: Entry) -> bool:
    return (
        path.exists()
        and path.stat().st_size == e.usize
        and zlib.crc32(path.read_bytes()) & 0xFFFFFFFF == e.crc
    )


def extract(archive: SplitZip, e: Entry, dst: Path) -> None:
    """Write one record to ``dst``; ValueError if size or CRC32 differ."""
    raw = archive.read_entry(e)
    if len(raw) != e.usize:
        raise ValueError("size differs from the central directory")
    if zlib.crc32(raw) & 0xFFFFFFFF != e.crc:
        raise ValueError("CRC32 differs from the central directory")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(raw)
    os.replace(tmp, dst)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--src", type=Path, required=True, help="folder with the archive parts"
    )
    parser.add_argument("--dst", type=Path, required=True, help="output folder")
    parser.add_argument(
        "--dry-run", action="store_true", help="only list what would be extracted"
    )
    args = parser.parse_args()

    archive = SplitZip(args.src)
    entries = archive.entries()
    selected, irregular = [], []
    for e in entries:
        if not e.name.startswith(PREFIX):
            continue
        rel = e.name[len(PREFIX) :]
        if Path(rel).name.startswith("._") or rel.endswith("/"):
            continue
        if SELECT_2D.match(rel) or rel in EXTRA_FILES:
            selected.append((rel, e))
        elif "-2D-" in rel:
            irregular.append(rel)

    total = sum(e.usize for _, e in selected)
    print(
        f"records in the archive: {len(entries)}; selected: {len(selected)}; "
        f"total: {total / 1e9:.2f} GB"
    )
    if irregular:
        print(f"WARNING: {len(irregular)} unexpected 2D names, e.g. {irregular[:10]}")
    if args.dry_run:
        return 0

    files, failures = [], 0
    for k, (rel, e) in enumerate(selected, 1):
        status = "present, verified"
        if not verified(args.dst / rel, e):
            try:
                extract(archive, e, args.dst / rel)
                status = "extracted, verified"
            except (ValueError, EOFError, zlib.error) as exc:
                status = f"FAILED: {exc}"
                failures += 1
        files.append(
            {"path": rel, "size": e.usize, "crc32": f"{e.crc:08x}", "status": status}
        )
        if k % 100 == 0 or k == len(selected):
            print(f"{k}/{len(selected)} done, {failures} failed", flush=True)

    report = {
        "created_utc": datetime.now(UTC).isoformat(),
        "archive_entries": len(entries),
        "selected": len(selected),
        "irregular_2d_names": irregular,
        "failures": failures,
        "files": files,
    }
    path = args.dst.with_name(f"{args.dst.name}-extraction.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(f"{len(selected)} files, {failures} failed; report: {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
