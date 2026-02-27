#!/usr/bin/env python3
"""Download and extract the DBP15K entity alignment dataset.

Source: https://github.com/nju-websoft/JAPE
The archive is extracted into ``data/raw/dbp15k/``.
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

DOWNLOAD_URL = (
    "https://github.com/nju-websoft/JAPE/raw/master/data/dbp15k.tar.gz"
)

# Resolve paths relative to the project root (parent of ``scripts/``).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "dbp15k"

ARCHIVE_NAME = "dbp15k.tar.gz"


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    """Report download progress to stderr."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded / total_size * 100)
        bar_len = 40
        filled = int(bar_len * pct / 100)
        bar = "#" * filled + "-" * (bar_len - filled)
        sys.stderr.write(f"\r  [{bar}] {pct:5.1f}%  ({downloaded:,} / {total_size:,} bytes)")
    else:
        sys.stderr.write(f"\r  Downloaded {downloaded:,} bytes")
    sys.stderr.flush()


def _is_dataset_present() -> bool:
    """Check whether the dataset already appears to be extracted."""
    if not DATA_DIR.is_dir():
        return False
    # Expect at least one language-pair subdirectory with triple files.
    for lang_dir in DATA_DIR.iterdir():
        if lang_dir.is_dir() and (lang_dir / "triples_1").exists():
            return True
    return False


def download_and_extract() -> None:
    """Download dbp15k.tar.gz and extract it into *DATA_DIR*."""
    if _is_dataset_present():
        print(f"Dataset already present at {DATA_DIR} -- skipping download.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / ARCHIVE_NAME
        print(f"Downloading {DOWNLOAD_URL}")
        urllib.request.urlretrieve(DOWNLOAD_URL, archive_path, reporthook=_progress_hook)
        sys.stderr.write("\n")
        print("Download complete.")

        print(f"Extracting to {DATA_DIR} ...")
        with tarfile.open(archive_path, "r:gz") as tar:
            # Safety: filter out absolute paths and parent traversals.
            members = [
                m for m in tar.getmembers()
                if not m.name.startswith("/") and ".." not in m.name
            ]
            tar.extractall(path=tmp, members=members)

        # The archive may nest files under a top-level directory (e.g.
        # ``dbp15k/``).  Detect that and move contents to DATA_DIR.
        extracted_root = Path(tmp)
        subdirs = [p for p in extracted_root.iterdir() if p.is_dir() and p.name != "__MACOSX"]

        # Heuristic: if there is exactly one directory and it contains
        # language-pair folders, treat it as the dataset root.
        source = extracted_root
        if len(subdirs) == 1:
            candidate = subdirs[0]
            inner = [p for p in candidate.iterdir() if p.is_dir()]
            if any((p / "triples_1").exists() for p in inner):
                source = candidate

        # Move language-pair directories into DATA_DIR.
        for item in source.iterdir():
            dest = DATA_DIR / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(item), str(dest))

    print(f"Done. Dataset available at {DATA_DIR}")

    # Print a quick summary of what was extracted.
    for lang_dir in sorted(DATA_DIR.iterdir()):
        if lang_dir.is_dir():
            files = sorted(p.name for p in lang_dir.rglob("*") if p.is_file())
            print(f"  {lang_dir.name}/  ({len(files)} files)")


if __name__ == "__main__":
    download_and_extract()
