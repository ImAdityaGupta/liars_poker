"""Compact GPU A preservation, with streaming creation/download/verification.

No deletion, extraction, CUDA use, training launch, or rental lifecycle changes.
Run create via SSH stdin; download and verify run on the laptop.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import tarfile
import threading
import time

import zstandard as zstd


REMOTE_REPO = Path('/root/liars_poker')
RELATIVE_ARCHIVE = 'archive_receipts/gpu_A_retirement_20261129/gpu_A_selected.tar.zst'
SNAPSHOTS = [('5v3', 31000), ('3v5', 30500), ('3v5', 31000)]
MODELS = {
    'pbs_strong_A_20261112': [f'model_slot{i:02d}.pt' for i in range(1, 22)],
    'pbs_depth_A_20261111': ['model_slot01.pt', 'model_slot11.pt', 'model_slot58.pt'],
    'pbs55_seat_A_20261110': ['round0005.pt', 'round0009.pt', 'round0013.pt'],
    'pbs55_representation_learning_20261110': ['round0021.pt'],
}


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def write_json(path, obj):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    temp.replace(path)


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(2**20), b''):
        h.update(block)
    return h.hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return digest(stream)


def selection(repo):
    chosen = {}
    for game, update in SNAPSHOTS:
        folder = repo / f'artifacts/showdown_rank6_hybrid34_20261029/{game}-hybrid/snapshots/{update:08d}i'
        for name in ['READY.json', 'average_policy/metadata.json', 'average_policy/blobs.npz', 'average_policy/hybrid_prefix.pt']:
            assert (folder / name).is_file(), folder / name
        for path in folder.rglob('*'):
            if path.is_file():
                chosen[path] = f'{game}@{update}'
    for run, names in MODELS.items():
        for name in names:
            path = repo / 'artifacts' / run / name
            assert path.is_file(), path
            chosen[path] = 'selected_research_models'
    # Include ALL large training logs, unlike the earlier size-only proposal.
    for path in (repo / 'artifacts').rglob('*'):
        if path.is_file() and not path.is_symlink() and path.suffix in ('.json', '.jsonl', '.log', '.md'):
            chosen.setdefault(path, 'records')
    for game in ['3v4', '4v3', '5v3', '3v5', '5v5']:
        assert repo / f'artifacts/showdown_rank6_hybrid34_20261029/{game}-hybrid/training.jsonl' in chosen
    for folder in ['scripts', 'liars_poker', 'configs']:
        for path in (repo / folder).rglob('*'):
            if path.is_file() and not path.is_symlink() and path.suffix in ('.py', '.sh', '.json', '.yaml', '.yml', '.toml'):
                chosen[path] = 'source_and_config'
    for name in ['pyproject.toml', 'requirements.txt', 'REMOTE_EXPERIMENTS.md']:
        if (repo / name).is_file():
            chosen[repo / name] = 'source_and_config'
    for path in chosen:
        assert not path.is_symlink() and path.resolve().is_relative_to(repo.resolve()), path
    return chosen


def verify(archive, receipt):
    assert archive.stat().st_size == receipt['bytes'], 'Archive size mismatch'
    assert file_digest(archive) == receipt['sha256'], 'Archive SHA-256 mismatch'
    found = set()
    raw_bytes = 0
    with archive.open('rb') as file, zstd.ZstdDecompressor().stream_reader(file) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            first = next(iter(tar))
            assert first.name == 'BACKUP_MANIFEST.json' and first.isfile()
            assert first.size < 16 * 2**20
            manifest = json.load(tar.extractfile(first))
            for member in tar:
                if member is first:
                    continue
                name = PurePosixPath(member.name)
                assert not name.is_absolute() and '..' not in name.parts and '\\' not in member.name
                assert member.isfile() and member.name not in found, member.name
                expected = manifest['files'][member.name]
                assert member.size == expected['bytes'], member.name
                assert digest(tar.extractfile(member)) == expected['sha256'], member.name
                found.add(member.name)
                raw_bytes += member.size
    assert found == set(manifest['files']), 'Missing archived files'
    assert raw_bytes == manifest['raw_bytes']
    return dict(verified=True, files=len(found), raw_bytes=raw_bytes,
                bytes=receipt['bytes'], sha256=receipt['sha256'], utc=utc(),
                verification='Whole archive SHA-256 and every decompressed member size/SHA-256',
                groups=manifest['groups'])


def create():
    repo = REMOTE_REPO
    archive = repo / RELATIVE_ARCHIVE
    archive.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = archive.with_name(archive.name + '.json')
    if archive.exists():
        result = verify(archive, json.loads(receipt_path.read_text()))
        print(json.dumps(result), flush=True)
        return
    chosen = selection(repo)
    entries = {}
    groups = defaultdict(lambda: dict(files=0, raw_bytes=0))
    began = time.monotonic()
    for path, group in sorted(chosen.items()):
        before = path.stat()
        sha = file_digest(path)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), path
        entries[path.relative_to(repo).as_posix()] = dict(bytes=before.st_size, sha256=sha, group=group)
        groups[group]['files'] += 1
        groups[group]['raw_bytes'] += before.st_size
    manifest = dict(instance_id=55757575, created_utc=utc(), files=entries, groups=dict(groups),
                    raw_bytes=sum(x['bytes'] for x in entries.values()),
                    python=platform.python_version(), platform=platform.platform(),
                    installed_packages=sorted((d.metadata.get('Name', ''), d.version) for d in importlib.metadata.distributions()),
                    omissions=['Old replay buffers and optimizer/resumable training states',
                               'Unselected intermediate policies, reconstruction caches and training datasets',
                               '3v4@22500, 4v3@34000 and H152 originals already preserved separately'],
                    note='Original selected playable policies/models, complete text records including large training logs, source/config. Not a resumable training backup.')
    assert shutil.disk_usage(repo).free > manifest['raw_bytes'] + 2 * 2**30
    write_json(archive.parent / 'manifest.json', manifest)
    print(json.dumps(dict(stage='pack', files=len(entries), raw_bytes=manifest['raw_bytes'], groups=dict(groups))), flush=True)
    partial = archive.with_name(archive.name + '.partial')
    # Exclusive creation prevents accidentally replacing a previous partial.
    with partial.open('xb') as file, zstd.ZstdCompressor(level=3, threads=2).stream_writer(file) as stream:
        with tarfile.open(fileobj=stream, mode='w|', dereference=True) as tar:
            content = json.dumps(manifest).encode('utf-8')
            info = tarfile.TarInfo('BACKUP_MANIFEST.json')
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
            for name in entries:
                tar.add(repo / name, arcname=name, recursive=False)
    receipt = dict(bytes=partial.stat().st_size, sha256=file_digest(partial), archive=str(archive))
    result = verify(partial, receipt)
    receipt.update(result, seconds=time.monotonic() - began)
    write_json(receipt_path, receipt)
    partial.replace(archive)
    print(json.dumps(dict(stage='source_verified', **receipt)), flush=True)


def download(args):
    import paramiko
    destination = Path(__file__).resolve().parents[1] / 'artifacts/gpu_A_backup_20261129'
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / 'gpu_A_selected.tar.zst'
    partial = archive.with_name(archive.name + '.part')
    began = time.monotonic()
    remote = (REMOTE_REPO / RELATIVE_ARCHIVE).as_posix()
    for attempt in range(1, 5):
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        try:
            client.connect(args.host, port=args.port, username='root',
                           key_filename=str(Path.home() / '.ssh/arena_key'),
                           look_for_keys=False, allow_agent=False, timeout=30)
            client.get_transport().set_keepalive(30)
            with paramiko.SFTPClient.from_transport(client.get_transport(), window_size=32*2**20,
                                                    max_packet_size=32768) as sftp:
                with sftp.open(remote + '.json', 'rb') as file:
                    receipt = json.loads(file.read(2**20))
                assert receipt['verified'] and receipt['files'] > 2000
                write_json(archive.with_name(archive.name + '.json'), receipt)
                with sftp.open(str(PurePosixPath(remote).parent / 'manifest.json'), 'rb') as file:
                    manifest = json.loads(file.read(16*2**20))
                write_json(destination / 'manifest.json', manifest)
                if archive.exists():
                    assert archive.stat().st_size == receipt['bytes'] and file_digest(archive) == receipt['sha256']
                    break
                offset = partial.stat().st_size if partial.exists() else 0
                assert 0 <= offset <= receipt['bytes']
                assert shutil.disk_usage(destination).free > receipt['bytes'] - offset + 2 * 2**30, 'Laptop needs 2 GiB headroom'
                print(json.dumps(dict(stage='download', attempt=attempt, resume_bytes=offset, total_bytes=receipt['bytes'])), flush=True)
                last_report = 0
                with parallel_blocks(args, remote, offset, receipt['bytes']) as blocks, partial.open('ab') as dst:
                    while offset < receipt['bytes']:
                        end = min(offset + 8*2**20, receipt['bytes'])
                        block = next(blocks)
                        assert len(block) == end - offset, 'Unexpected remote EOF'
                        dst.write(block)
                        offset += len(block)
                        dst.flush()
                        assert offset == end
                        status = dict(stage='download', bytes=offset, total_bytes=receipt['bytes'],
                                      seconds=time.monotonic()-began, utc=utc())
                        write_json(destination / 'transfer_status.json', status)
                        if time.monotonic() - last_report >= 30:
                            print(json.dumps(status), flush=True)
                            last_report = time.monotonic()
                assert file_digest(partial) == receipt['sha256'], 'Downloaded archive SHA mismatch; partial retained'
                partial.replace(archive)
                break
        except (OSError, EOFError, paramiko.SSHException) as error:
            print(json.dumps(dict(stage='retryable_transfer_error', attempt=attempt, error=str(error))), flush=True)
            if attempt == 4:
                raise
            time.sleep(5)
        finally:
            client.close()
    print(json.dumps(dict(stage='verify_all_members', utc=utc())), flush=True)
    result = verify(archive, receipt)
    result.update(stage='verified', seconds=time.monotonic()-began,
                  free_gib=shutil.disk_usage(destination).free / 2**30)
    write_json(destination / 'verified.json', result)
    write_json(destination / 'transfer_status.json', result)
    print(json.dumps(result), flush=True)


from contextlib import contextmanager


@contextmanager
def parallel_blocks(args, remote, offset, total):
    """At most four 8 MiB reads in flight; write only a contiguous prefix.

    Separate SSH connections hide long-distance transfer latency. No eager
    executor.map: that would queue the entire archive and retain large buffers.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    import paramiko
    local = threading.local()
    clients = []
    def read(start):
        if not hasattr(local, 'source'):
            client = paramiko.SSHClient()
            client.load_system_host_keys()
            client.set_missing_host_key_policy(paramiko.RejectPolicy())
            client.connect(args.host, port=args.port, username='root',
                           key_filename=str(Path.home() / '.ssh/arena_key'),
                           look_for_keys=False, allow_agent=False, timeout=30)
            client.get_transport().set_keepalive(30)
            clients.append(client)
            local.sftp = paramiko.SFTPClient.from_transport(client.get_transport(),
                window_size=32*2**20, max_packet_size=32768)
            local.source = local.sftp.open(remote, 'rb')
            local.source.settimeout(60)
        end = min(start + 8*2**20, total)
        chunks = [(j, min(32768, end-j)) for j in range(start, end, 32768)]
        return b''.join(local.source.readv(chunks, max_concurrent_prefetch_requests=128))
    def generate(pool):
        starts = iter(range(offset, total, 8*2**20))
        pending = deque()
        for _ in range(args.workers):
            start = next(starts, None)
            if start is not None:
                pending.append(pool.submit(read, start))
        while pending:
            data = pending.popleft().result()
            # Yield before refilling, keeping memory bounded to workers blocks.
            yield data
            del data
            start = next(starts, None)
            if start is not None:
                pending.append(pool.submit(read, start))
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            yield generate(pool)
    finally:
        for client in clients:
            client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['create', 'download', 'verify'])
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--workers', type=int, choices=[1, 2, 4], default=4)
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    if args.mode == 'create':
        create()
    elif args.mode == 'download':
        assert args.host and args.port
        download(args)
    else:
        assert args.archive
        result = verify(args.archive, json.loads(args.archive.with_name(args.archive.name + '.json').read_text()))
        print(json.dumps(result))
