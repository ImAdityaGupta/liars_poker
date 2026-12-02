"""Bounded-memory archive member catalog; never extract or deserialize tensors."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path
import tarfile
import zstandard


def catalog(path, output):
    rows = []
    with path.open('rb') as raw, (zstandard.ZstdDecompressor().stream_reader(raw) if path.suffix == '.zst' else gzip.GzipFile(fileobj=raw)) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                if not member.isfile():
                    if member.issym() or member.islnk():
                        rows.append(dict(path=member.name, bytes=0, link=member.linkname))
                    continue
                row = dict(path=member.name.removeprefix('./'), bytes=member.size)
                if member.size <= 32 * 1024**2:
                    digest = hashlib.sha256()
                    with tar.extractfile(member) as data:
                        while chunk := data.read(1024**2):
                            digest.update(chunk)
                    row['sha256'] = digest.hexdigest()
                rows.append(row)
    result = dict(archive=str(path).replace('\\', '/'), archive_bytes=path.stat().st_size,
                  note='Member catalog, not a new archive integrity receipt; no tensor loading', files=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(archive=str(path), members=len(rows), bytes=sum(r['bytes'] for r in rows))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archives', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for path in args.archives:
        output = args.output / (path.name + '.members.json')
        if not output.exists():
            catalog(path, output)
