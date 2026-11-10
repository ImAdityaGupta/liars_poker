"""Create or stream-verify the approved compact retirement backups."""
import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import zstandard as zstd

BLOCK = 1024**2


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(BLOCK), b''):
        h.update(block)
    return h.hexdigest()


def verify(path, receipt):
    with path.open('rb') as f:
        assert digest(f) == receipt['sha256'], 'Archive SHA mismatch'
    found = {}
    manifest = None
    with path.open('rb') as raw, zstd.ZstdDecompressor().stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for entry in tar:
                assert not entry.name.startswith('/') and '..' not in Path(entry.name).parts
                if entry.name == 'MANIFEST.json':
                    manifest = json.load(tar.extractfile(entry))
                elif entry.isfile():
                    found[entry.name] = {'bytes': entry.size, 'sha256': digest(tar.extractfile(entry))}
                elif entry.islnk():
                    assert entry.linkname in found, entry.linkname
                    found[entry.name] = found[entry.linkname]
                else:
                    raise AssertionError(f'Unexpected archive member {entry.name}')
    assert manifest and found == manifest['files'], 'Member manifest mismatch'
    return dict(verified=True, files=len(found), sha256=receipt['sha256'],
                bytes=path.stat().st_size, policies=manifest['policies'], verified_unix=time.time())


def create(role):
    repo = Path('/root/liars_poker')
    root = repo/'artifacts'/('showdown_rank6_hybrid45_20261031' if role == 'forks' else 'showdown_2v5_meta_20261031')
    assert (root/'PAUSE').exists(), 'Source must remain paused'
    names = (['4v5-control/snapshots/00040000i/average_policy', '5v4-hybrid/snapshots/00037000i/average_policy']
             if role == 'forks' else ['baseline', 'solves/p1_07/policy_02000', 'solves/p2_07/policy_02000',
             'long_solve/solves/p1_04/policy_04000', 'long_solve/solves/p2_04/policy_08000'])
    policies = [root/n for n in names]
    files = set()
    for policy in policies:
        assert (policy/'metadata.json').is_file(), policy
        files.update(p for p in policy.rglob('*') if p.is_file())
    text = {'.json', '.jsonl', '.log', '.csv', '.md', '.txt', '.yaml', '.yml'}
    files.update(p for p in root.rglob('*') if p.is_file() and p.suffix in text)
    # Small copy of the actual loader/experiment code used by these policies.
    files.update((repo/'liars_poker').rglob('*.py'))
    files.update(p for p in (repo/'scripts').glob('*.py') if 'showdown' in p.name)
    entries = {}
    for p in sorted(files):
        assert not p.is_symlink(), p
        with p.open('rb') as f:
            entries[p.relative_to(repo).as_posix()] = dict(bytes=p.stat().st_size, sha256=digest(f))
    manifest = dict(role=role, created=time.time(), files=entries,
                    policies=[p.relative_to(repo).as_posix() for p in policies])
    out = repo/'archive_receipts/showdown_compact_20261103'
    out.mkdir(parents=True, exist_ok=True)
    archive = out/f'{role}.tar.zst'
    assert not archive.exists(), 'Do not overwrite an existing archive'
    with archive.open('xb') as raw, zstd.ZstdCompressor(level=3).stream_writer(raw, closefd=False) as stream:
        with tarfile.open(fileobj=stream, mode='w|', dereference=False) as tar:
            for p in sorted(files):
                tar.add(p, arcname=p.relative_to(repo).as_posix(), recursive=False)
            data = json.dumps(manifest).encode()
            info = tarfile.TarInfo('MANIFEST.json'); info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with archive.open('rb') as f:
        receipt = dict(archive=str(archive), bytes=archive.stat().st_size, sha256=digest(f), role=role)
    receipt['member_verification'] = verify(archive, receipt)
    # Load only the archived policy copies, proving component dependencies are included.
    sys.path.insert(0, str(repo))
    import torch
    from liars_poker.serialization import load_policy
    torch.set_num_threads(1)
    loaded = []
    with tempfile.TemporaryDirectory(prefix=f'{role}_verify_', dir=out) as temp:
        with archive.open('rb') as raw, zstd.ZstdDecompressor().stream_reader(raw) as stream:
            with tarfile.open(fileobj=stream, mode='r|') as tar:
                tar.extractall(temp, filter='data')
        for name in manifest['policies']:
            policy, spec = load_policy(str(Path(temp)/name))
            loaded.append(dict(path=name, type=type(policy).__name__, hand_sizes=spec.hand_sizes))
            del policy
            gc.collect()
    receipt['restored_policy_loads'] = loaded
    (out/f'{role}.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['create', 'verify'])
    ap.add_argument('target')
    ap.add_argument('--receipt')
    args = ap.parse_args()
    if args.mode == 'create':
        create(args.target)
    else:
        result = verify(Path(args.target), json.loads(Path(args.receipt).read_text(encoding='utf-8-sig')))
        Path(args.target+'.contents_verified.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
