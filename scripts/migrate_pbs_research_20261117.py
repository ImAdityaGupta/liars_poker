"""Small, explicit PBS migration with streamed compression and per-file hashes."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
import zstandard as zstd

RUNS = [
    'pbs_dense_data_20261116', 'pbs_current_half_20261116',
    'pbs_matrix_extension_20261116', 'pbs_pairwise_matrix_20261113',
    'reference_hybrid152k', 'pbs55_20261105/reference74k_import',
    'pbs_call_controls_20261115', 'pbs_n006_d1_20261116',
    'pbs_overnight_review_20261117',
]


def digest(stream):
    h = hashlib.sha256()
    while block := stream.read(2**20): h.update(block)
    return h.hexdigest()


def create(root, archive):
    entries = set()
    for folder in ['scripts', 'liars_poker', 'tests', 'configs', 'docs'] + ['artifacts/'+r for r in RUNS]:
        base = root/folder
        assert base.is_dir(), folder
        entries.update(p for p in base.rglob('*') if p.is_file() and
                       '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.tmp', '.lock'))
    for name in ('pyproject.toml', 'requirements.txt', 'README.md', 'REMOTE_EXPERIMENTS.md'):
        if (root/name).exists(): entries.add(root/name)
    inventory = {}
    for path in sorted(entries):
        # No credentials or external symlink targets belong in this bundle.
        assert not path.is_symlink(), path
        assert path.resolve().is_relative_to(root.resolve()), path
        with path.open('rb') as f:
            inventory[path.relative_to(root).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest(f))
    manifest = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        source_instance=58333403, files=inventory, selection=RUNS,
        purpose='Complete remaining matrix, then N006 D1, then resume dense learner with teacher/student/replay/Adam/RNG/pending PBSs',
        excluded='Unrelated historical experiments, large continuation tables, virtualenv, credentials, caches, Git internals',
        python_packages=subprocess.check_output([__import__('sys').executable, '-m', 'pip', 'freeze'], text=True).splitlines())
    archive.parent.mkdir(parents=True, exist_ok=True)
    assert not archive.exists(), 'Do not overwrite a prior migration bundle'
    with archive.open('xb') as f, zstd.ZstdCompressor(level=3, threads=4).stream_writer(f) as output:
        with tarfile.open(fileobj=output, mode='w|', dereference=True) as tar:
            for path in sorted(entries): tar.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
            data=json.dumps(manifest).encode(); member=tarfile.TarInfo('PBS_MIGRATION_MANIFEST.json');member.size=len(data)
            tar.addfile(member, io.BytesIO(data))
    with archive.open('rb') as f: receipt=dict(sha256=digest(f), bytes=archive.stat().st_size,
        uncompressed_bytes=sum(v['bytes'] for v in inventory.values()), files=len(inventory), archive=str(archive))
    archive.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


def verify(root, archive, extract=False):
    receipt=json.loads(archive.with_suffix('.receipt.json').read_text())
    with archive.open('rb') as f: assert digest(f)==receipt['sha256'], 'Archive checksum mismatch'
    seen={};manifest=None
    with archive.open('rb') as f, zstd.ZstdDecompressor().stream_reader(f) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                assert member.isfile() and not member.name.startswith('/') and '..' not in Path(member.name).parts
                if member.name=='PBS_MIGRATION_MANIFEST.json': manifest=json.load(tar.extractfile(member));continue
                h=hashlib.sha256();count=0;target=root/member.name
                if extract:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # A resumed copy may already contain identical files. Never
                    # overwrite them; the hash check below must prove equality.
                    output=None if target.exists() else target.open('xb')
                else: output=None
                try:
                    with tar.extractfile(member) as source:
                        while block:=source.read(2**20):
                            h.update(block);count+=len(block)
                            if output: output.write(block)
                finally:
                    if output: output.close()
                seen[member.name]=dict(bytes=count,sha256=h.hexdigest())
                if extract:
                    # Verify the bytes actually written, not only the input stream.
                    with target.open('rb') as inp: assert digest(inp)==seen[member.name]['sha256']
    assert manifest is not None and seen==manifest['files'], 'Per-file inventory mismatch'
    result=dict(verified=True, extracted=extract, files=len(seen), bytes=receipt['bytes'], sha256=receipt['sha256'])
    archive.with_suffix('.verified.json').write_text(json.dumps(result,indent=2))
    if extract:(root/'PBS_MIGRATION_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['create','verify','extract']);p.add_argument('archive',type=Path)
    p.add_argument('--root',type=Path,default=Path('/root/liars_poker'));a=p.parse_args()
    if a.action=='create':create(a.root,a.archive)
    else:verify(a.root,a.archive,a.action=='extract')
