"""Archive the authorized 152k hybrid policy and its clean resumable checkpoint."""
import argparse
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path
import zstandard as zstd


def digest(stream):
    h = hashlib.sha256()
    while b := stream.read(2**20):
        h.update(b)
    return h.hexdigest()


def verify(archive, receipt):
    with archive.open('rb') as f:
        assert digest(f) == receipt['sha256']
    found = {}
    with archive.open('rb') as f, zstd.ZstdDecompressor().stream_reader(f) as s:
        with tarfile.open(fileobj=s, mode='r|') as tar:
            for member in tar:
                assert not member.name.startswith('/') and '..' not in Path(member.name).parts
                if member.name == 'BACKUP_MANIFEST.json':
                    manifest = json.load(tar.extractfile(member))
                elif member.isfile():
                    found[member.name] = dict(bytes=member.size, sha256=digest(tar.extractfile(member)))
                else:
                    raise ValueError(f'Unexpected archive member: {member.name}')
    assert found == manifest['files']
    return dict(verified=True, bytes=archive.stat().st_size, sha256=receipt['sha256'],
                files=len(found), policy_update=152000, resume_iteration=manifest['resume_iteration'])


def create(repo, destination):
    root = repo/'artifacts/showdown_rank6_hybrid34_20261029'
    run = root/'5v5-hybrid'
    assert (root/'PAUSE').exists()
    # Wait for the existing trainer to checkpoint, without interrupting a write.
    import fcntl
    with (root/'owner.lock').open('a') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(5)
        state = json.loads((root/'rotation.json').read_text())
        assert state['stage'] == 'paused', state
        policy = run/'snapshots/00152000i'
        checkpoint = run/'latest_checkpoint.pt.zst'
        assert (policy/'READY.json').exists() and checkpoint.exists()
        files = set(p for p in policy.rglob('*') if p.is_file())
        files.add(checkpoint)
        files.update(p for p in run.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.log'))
        files.update(p for p in (run/'sampled_evaluation').glob('*/summary.json'))
        files.update(p for p in root.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl'))
        files.update((repo/'liars_poker').rglob('*.py'))
        files.update((repo/'scripts').glob('*.py'))
        files.update((repo/'configs').rglob('*.json'))
        files.update(p for p in (repo/'requirements.txt', repo/'pyproject.toml', repo/'REMOTE_EXPERIMENTS.md') if p.exists())
        # Dereference component hardlinks so each archived policy is standalone.
        entries = {}
        for path in sorted(files):
            assert not path.is_symlink(), path
            with path.open('rb') as f:
                entries[path.relative_to(repo).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest(f))
        progress = json.loads((run/'controller_state.json').read_text())
        manifest = dict(files=entries, policy_update=152000, resume_iteration=progress['iteration'],
                        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        note='152k published policy, later clean boundary checkpoint; no historical snapshots or raw evaluation trajectories.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        assert not destination.exists()
        with destination.open('xb') as f, zstd.ZstdCompressor(level=3, threads=2).stream_writer(f) as s:
            with tarfile.open(fileobj=s, mode='w|', dereference=True) as tar:
                for path in sorted(files):
                    tar.add(path, arcname=path.relative_to(repo).as_posix(), recursive=False)
                content = json.dumps(manifest).encode()
                info = tarfile.TarInfo('BACKUP_MANIFEST.json'); info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        with destination.open('rb') as f:
            receipt = dict(sha256=digest(f), bytes=destination.stat().st_size, archive=str(destination))
        receipt.update(verify(destination, receipt))
        destination.with_suffix(destination.suffix+'.json').write_text(json.dumps(receipt, indent=2))
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['create','verify']); p.add_argument('archive', type=Path)
    p.add_argument('--repo', type=Path, default=Path('/root/liars_poker'))
    a = p.parse_args()
    if a.mode == 'create':
        create(a.repo, a.archive)
    else:
        receipt = json.loads(a.archive.with_suffix(a.archive.suffix+'.json').read_text())
        result = verify(a.archive, receipt)
        a.archive.with_suffix(a.archive.suffix+'.verified.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
