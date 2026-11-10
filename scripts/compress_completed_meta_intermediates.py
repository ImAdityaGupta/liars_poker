"""Losslessly archive completed intermediate exports; retain final policies in place.

Restore one folder with: zstd -dc policy_00500.tar.zst | tar -x -C its/solve
No resumable checkpoints, active solves, or final exports are archived.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time
import zstandard as zstd

ROOT = Path('/root/liars_poker/artifacts/showdown_2v5_meta_20261031').resolve()

def digest(stream):
    h = hashlib.sha256()
    while chunk := stream.read(8*2**20):
        h.update(chunk)
    return h.hexdigest()

def main():
    with (ROOT/'rotation_owner.lock').open('a') as outer, (ROOT/'owner.lock').open('a') as inner:
        fcntl.flock(outer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(inner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = []
        for solve in sorted((ROOT/'solves').iterdir()):
            if not (solve/'complete.json').is_file():
                continue
            final = 'policy_01000' if solve.name.startswith('attack_') else 'policy_02000'
            assert (solve/final/'READY.json').is_file()
            for folder in sorted(solve.glob('policy_*')):
                if not folder.is_dir() or folder.name >= final:
                    continue
                assert folder.resolve().parent == solve.resolve()
                assert (folder/'READY.json').is_file()
                files = sorted(p for p in folder.rglob('*') if p.is_file())
                assert files and not any(p.is_symlink() for p in folder.rglob('*'))
                expected = {}
                for p in files:
                    with p.open('rb') as f:
                        expected[str(p.relative_to(solve))] = (p.stat().st_size, digest(f))
                archive = folder.with_suffix('.tar.zst'); tmp = archive.with_suffix('.zst.tmp')
                assert not archive.exists(), archive
                with tmp.open('wb') as out:
                    with zstd.ZstdCompressor(level=3, threads=2, write_checksum=True).stream_writer(out) as writer:
                        with tarfile.open(fileobj=writer, mode='w|') as tar:
                            tar.add(folder, arcname=folder.name)
                got = {}
                with tmp.open('rb') as raw, zstd.ZstdDecompressor().stream_reader(raw) as reader:
                    with tarfile.open(fileobj=reader, mode='r|') as tar:
                        for member in tar:
                            if member.isfile():
                                with tar.extractfile(member) as f:
                                    got[member.name] = (member.size, digest(f))
                    while reader.read(8*2**20):
                        pass
                assert expected == got, folder
                tmp.replace(archive)
                record = dict(folder=str(folder), archive=str(archive), verified=True,
                              files=expected, original_bytes=sum(v[0] for v in expected.values()),
                              compressed_bytes=archive.stat().st_size, utc_unix=time.time())
                archive.with_suffix('.zst.json').write_text(json.dumps(record, indent=2))
                # Replace only the byte-for-byte verified intermediate export.
                shutil.rmtree(folder)
                records.append(record)
                print(json.dumps({k:v for k,v in record.items() if k!='files'}), flush=True)
        (ROOT/'intermediate_compression_20261101.json').write_text(json.dumps(records, indent=2))
        print(json.dumps(dict(free_gib=shutil.disk_usage(ROOT).free/2**30)), flush=True)

if __name__ == '__main__':
    main()
