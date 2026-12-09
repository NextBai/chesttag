"""Regression tests for checkpoint SHA256 utilities.

These utilities are used to verify that the inference package ships the same
model bytes as the training/evaluation artefacts. A silent change in the hash
helper would make every downstream checksum check pass or fail incorrectly.
"""
from __future__ import annotations

from pathlib import Path

from src.utils.checkpoint_hash import sha256_dir, sha256_file, verify_pair

# SHA256 of b"abc" (FIPS 180-4 test vector).
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_file_known_vector(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"abc")
    assert sha256_file(path) == ABC_SHA256


def test_sha256_file_is_chunk_size_independent(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"abc" * 100)
    assert sha256_file(path, chunk_size=1) == sha256_file(path, chunk_size=8192)


def test_sha256_dir_returns_relative_paths_sorted(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "a.pt").write_bytes(b"a")
    (tmp_path / "nested" / "b.pt").write_bytes(b"b")
    (tmp_path / "ignored.bin").write_bytes(b"c")

    hashes = sha256_dir(tmp_path)

    assert list(hashes) == ["a.pt", "nested/b.pt"]
    assert hashes["a.pt"] == sha256_file(tmp_path / "a.pt")
    assert hashes["nested/b.pt"] == sha256_file(tmp_path / "nested" / "b.pt")


def test_sha256_dir_respects_pattern(tmp_path: Path) -> None:
    (tmp_path / "a.pt").write_bytes(b"a")
    (tmp_path / "b.safetensors").write_bytes(b"b")

    assert list(sha256_dir(tmp_path, pattern="*.safetensors")) == ["b.safetensors"]


def test_verify_pair_detects_equal_and_different_bytes(tmp_path: Path) -> None:
    left = tmp_path / "left.pt"
    right = tmp_path / "right.pt"
    left.write_bytes(b"same")
    right.write_bytes(b"same")
    assert verify_pair(left, right) is True

    right.write_bytes(b"different")
    assert verify_pair(left, right) is False
