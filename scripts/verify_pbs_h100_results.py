"""Verify the downloaded small benchmark archive, including every member."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def digest(handle):
    value = hashlib.sha256()
    while block := handle.read(1024 * 1024):
        value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--prefix', default='h100-optimization')
    args = parser.parse_args()
    metadata = json.loads((args.folder / f'{args.prefix}-manifest.json').read_text())
    archive = args.folder / f'{args.prefix}-results.tar.gz'
    assert archive.stat().st_size == metadata['bytes']
    with archive.open('rb') as handle:
        assert digest(handle) == metadata['sha256']
    with tarfile.open(archive, 'r:gz') as bundle:
        members = {member.name: member for member in bundle.getmembers()}
        assert set(members) == {entry['path'] for entry in metadata['files']}
        for entry in metadata['files']:
            member = members[entry['path']]
            assert member.isfile() and member.size == entry['bytes']
            with bundle.extractfile(member) as handle:
                assert digest(handle) == entry['sha256'], member.name
    result = dict(verified=True, bytes=metadata['bytes'], files=len(members), sha256=metadata['sha256'])
    (args.folder / 'verified.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
