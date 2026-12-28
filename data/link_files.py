#!/usr/bin/env python3
"""Link the released files to the names that the code reads.

The archives have ``<archive>/<site>/<receiver>/<run>/<band>.csv``, where the archive is ``data`` or ``other-data``. The code reads
``data/<site>/<receiver>/<run>/<band>/power_1mhz_avg_per_minute.csv``. Run this from the repository after you unpack an archive:

    python data/link_files.py
"""
import os
from pathlib import Path

NAME = "power_1mhz_avg_per_minute.csv"
DATA = Path(__file__).resolve().parent


def main() -> None:
    count = 0
    for archive in (DATA, DATA.parent / "other-data"):
        for path in sorted(archive.glob("*/*/*/*.csv")):
            link = DATA / path.relative_to(archive).with_suffix("") / NAME
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.is_symlink() and not link.exists():
                link.symlink_to(os.path.relpath(path, link.parent))
            count += 1
    print(f"{count} files linked")


if __name__ == "__main__":
    main()
