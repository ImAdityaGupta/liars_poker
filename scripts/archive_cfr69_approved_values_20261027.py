"""Stream and verify only the inactive M/Q/R artifacts approved on 27 October."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zstandard as zstd

ROOT = Path('/root/liars_poker/artifacts').resolve()
OUT = ROOT / 'cfr69_archival_20261027'
PATHS = [
    'cfr69_r_meta_20261024/rolling_checkpoint.pt',
    'cfr69_nested_meta_20261021/solve_m10/checkpoint.pt',
    'cfr69_p2_nested_meta_20261023/solve_q09/checkpoint.pt',
    'cfr69_nested_meta_20261021/leaf_table_bj_16/values.npy',
] + [f'cfr69_nested_meta_20261021/leaf_table_r{i}_full_16/values.npy' for i in range(1, 10)] + [
    'cfr69_p2_nested_meta_20261023/leaf_table_p1_base_16/j_vs_b.npy',
    'cfr69_p2_nested_meta_20261023/leaf_table_p1_base_16/call_vs_b.npy',
]
BLOCK = 4 * 1024**2

def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)

def digest_stream(stream):
    digest = hashlib.sha256()
    size = 0
    while True:
        block = stream.read(BLOCK)
        if not block:
            break
        digest.update(block)
        size += len(block)
    return digest.hexdigest(), size

def signature(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if not args.apply:
        print(json.dumps(PATHS, indent=2))
        return
    OUT.mkdir(exist_ok=True)
    import fcntl
    lock = (OUT / 'archive.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = OUT / 'manifest.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else {
        'started': time.time(), 'free_before': shutil.disk_usage(ROOT).free, 'files': []}
    done = {entry['source'] for entry in state['files'] if entry.get('original_removed')}
    for relative in PATHS:
        source = ROOT / relative
        archive = source.with_name(source.name + '.zst')
        temporary = source.with_name(source.name + '.archiving.tmp')
        record_path = OUT / (relative.replace('/', '__') + '.json')
        if source.is_symlink() or source.resolve().parent != source.parent or not source.resolve().is_relative_to(ROOT):
            raise RuntimeError(f'Unsafe source path: {relative}')
        if relative in done:
            if not archive.is_file():
                raise RuntimeError(f'Missing previously verified archive: {archive}')
            continue
        if not source.is_file():
            raise RuntimeError(f'Missing source: {source}')
        before = signature(source)
        if before[-1] != 1:
            raise RuntimeError(f'Unexpected hard links: {source}')
        save(OUT / 'progress.json', dict(status='compressing', current=relative,
             completed=len(done), total=len(PATHS), updated=time.time()))
        started = time.time()
        source_digest = hashlib.sha256()
        if archive.exists():
            # Recovery after verified publication but before original removal.
            if not record_path.exists():
                raise RuntimeError(f'Untracked pre-existing archive: {archive}')
            with source.open('rb') as handle:
                source_hash, size = digest_stream(handle)
        else:
            if temporary.exists():
                raise RuntimeError(f'Interrupted temporary archive needs review: {temporary}')
            with source.open('rb') as incoming, temporary.open('xb') as outgoing:
                with zstd.ZstdCompressor(level=3, write_checksum=True).stream_writer(outgoing, closefd=False) as writer:
                    while True:
                        data = incoming.read(BLOCK)
                        if not data:
                            break
                        if shutil.disk_usage(ROOT).free < 512 * 1024**2:
                            raise RuntimeError('Insufficient disk headroom; source preserved')
                        source_digest.update(data)
                        writer.write(data)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            source_hash, size = source_digest.hexdigest(), before[2]
        candidate = archive if archive.exists() else temporary
        save(OUT / 'progress.json', dict(status='verifying', current=relative,
             completed=len(done), total=len(PATHS), updated=time.time()))
        with candidate.open('rb') as raw:
            with zstd.ZstdDecompressor().stream_reader(raw) as decoded:
                restored_hash, restored_size = digest_stream(decoded)
        if (source_hash, size) != (restored_hash, restored_size) or signature(source) != before:
            raise RuntimeError(f'Verification failed or source changed: {relative}')
        with candidate.open('rb') as raw:
            archive_hash, archive_size = digest_stream(raw)
        entry = dict(source=relative, archive=str(archive.relative_to(ROOT)),
                     original_bytes=size, archived_bytes=archive_size,
                     sha256=source_hash, archive_sha256=archive_hash,
                     restored_sha256=restored_hash, verified=True,
                     original_removed=False, seconds=time.time()-started)
        save(record_path, entry)
        if candidate == temporary:
            os.replace(temporary, archive)
        if signature(source) != before:
            raise RuntimeError('Source changed before removal')
        source.unlink()
        entry['original_removed'] = True
        save(record_path, entry)
        state['files'] = [x for x in state['files'] if x['source'] != relative] + [entry]
        done.add(relative)
        state['saved_bytes'] = sum(x['original_bytes'] - x['archived_bytes'] for x in state['files'])
        state['free_now'] = shutil.disk_usage(ROOT).free
        save(manifest, state)
        print(json.dumps(entry), flush=True)
    state.update(status='complete', finished=time.time(), free_after=shutil.disk_usage(ROOT).free)
    save(manifest, state)
    save(OUT / 'progress.json', dict(status='complete', completed=len(done), total=len(PATHS),
         saved_bytes=state['saved_bytes'], free_after=state['free_after'], updated=time.time()))
    (OUT / 'RESTORE.md').write_text(
        '# Restore archived artifacts\n\n'
        'Paths in manifest.json are relative to /root/liars_poker/artifacts.\n'
        'Restore only when needed and ensure sufficient disk headroom.\n'
        'Use `zstd -d --keep /absolute/path/file.zst -o /absolute/path/file`.\n'
        'Verify `sha256sum /absolute/path/file` matches manifest sha256.\n'
        'The compressed files preserve the exact original bytes; original loaders\n'
        'require decompression to the original filename before training resume.\n')

if __name__ == '__main__':
    main()
