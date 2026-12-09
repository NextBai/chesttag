"""SHA256 checksum utilities for model checkpoint sync."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 8192) -> str:
    """Return hex SHA256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir(directory: Path, pattern: str = "*.pt") -> dict[str, str]:
    """Return {relative_path: sha256} for all matching files in directory.

    Keys use POSIX separators so a manifest produced on Windows matches one
    produced on Linux/macOS.
    """
    results = {}
    for p in sorted(directory.rglob(pattern)):
        results[p.relative_to(directory).as_posix()] = sha256_file(p)
    return results


def verify_pair(a: Path, b: Path) -> bool:
    """True if two files have identical SHA256."""
    return sha256_file(a) == sha256_file(b)
