"""Archive saved policies and small provenance files without trainer checkpoints."""

import argparse
import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path


PROVENANCE_NAMES = {
    "manifest.json", "config.json", "summary.json", "evaluations.jsonl",
    "br_evaluations.jsonl", "snapshots.jsonl", "schedule_summaries.jsonl",
}
MAX_PROVENANCE_BYTES = 20 * 1024 * 1024


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def create(root, destination):
    root = root.resolve(strict=True)
    destination = destination.resolve()
    if destination.is_relative_to(root):
        raise ValueError("Archive must be outside the artifact tree")
    policy_dirs = sorted(path.parent for path in root.rglob("metadata.json") if (path.parent / "blobs.npz").is_file())
    files = {file for directory in policy_dirs for file in (directory / "metadata.json", directory / "blobs.npz")}
    files.update(path for path in root.rglob("*") if path.is_file() and path.name in PROVENANCE_NAMES and path.stat().st_size <= MAX_PROVENANCE_BYTES)
    entries = []
    with tarfile.open(destination, "w") as archive:
        for path in sorted(files):
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"File escapes artifact tree: {path}")
            name = path.relative_to(root).as_posix()
            entries.append({"path": name, "bytes": path.stat().st_size, "sha256": digest(path)})
            archive.add(path, arcname=name, recursive=False)
        manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "source": str(root),
                    "policies": len(policy_dirs), "files": entries}
        content = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("POLICY_ARCHIVE_MANIFEST.json")
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))
    print(json.dumps({"policies": len(policy_dirs), "files": len(entries), "archive_bytes": destination.stat().st_size,
                      "archive_sha256": digest(destination), "archive": str(destination)}), flush=True)


def verify(directory):
    directory = directory.resolve(strict=True)
    manifest = json.loads((directory / "POLICY_ARCHIVE_MANIFEST.json").read_text())
    for entry in manifest["files"]:
        path = (directory / entry["path"]).resolve(strict=True)
        if not path.is_relative_to(directory) or path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Archive verification failed: {entry['path']}")
    print(json.dumps({"verified_policies": manifest["policies"], "verified_files": len(manifest["files"])}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    create_parser = subparsers.add_parser("create")
    create_parser.add_argument("root", type=Path)
    create_parser.add_argument("archive", type=Path)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        create(args.root, args.archive)
    else:
        verify(args.directory)


if __name__ == "__main__":
    main()
