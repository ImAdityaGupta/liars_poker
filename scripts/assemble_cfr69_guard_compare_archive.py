"""Verify and assemble the 20 October guard-comparison replay archive."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "artifacts"
MANIFEST = ROOT / "cfr69_guard_compare_parts_20261020.sha256"
PARTS = ROOT / "cfr69_guard_compare_parts_20261020"
OUTPUT = ROOT / "cfr69_guard_compare_replay_20261020.tgz"
EXPECTED_ARCHIVE_SHA256 = "e4bacaf17660dff87cc22eb8b1fd1abe1c60dc39f0afba17a26bb183e7b194d9"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    entries = []
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        expected, remote_path = line.split(maxsplit=1)
        part = PARTS / Path(remote_path).name
        actual = digest(part)
        if actual != expected:
            raise ValueError(f"Chunk hash mismatch: {part}: {actual} != {expected}")
        entries.append(part)
    if len(entries) != 23:
        raise ValueError(f"Expected 23 chunks; got {len(entries)}")

    temporary = OUTPUT.with_suffix(".verified.tmp")
    with temporary.open("wb") as target:
        for part in entries:
            with part.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(block)
    actual = digest(temporary)
    if actual != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(f"Archive hash mismatch: {actual}")
    temporary.replace(OUTPUT)
    print(f"Verified {len(entries)} chunks and archive {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
